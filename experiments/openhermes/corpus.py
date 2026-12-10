"""Sample and partition conversations before fitting any language components."""
import hashlib
import json
import random
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

DATASET = "teknium/OpenHermes-2.5"


def viewer_page(offset, length):
    query = urlencode(dict(dataset=DATASET, config="default", split="train", offset=offset, length=length))
    req = Request("https://datasets-server.huggingface.co/rows?" + query,
                  headers={"User-Agent": "NeuroForge-OpenHermes/1"})
    for attempt in range(4):
        try:
            with urlopen(req, timeout=45) as response:
                return json.load(response)
        except (URLError, TimeoutError) as exc:
            if isinstance(exc, HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def sample_rows(seed):
    first = viewer_page(0, 1)
    total = first["num_rows_total"]
    page_size = 32
    pages = list(range(0, total, page_size))
    random.Random(seed).shuffle(pages)
    for offset in pages:
        page = viewer_page(offset, min(page_size, total - offset))
        for item in page["rows"]:
            if not {"conversations", "system_prompt"}.intersection(item.get("truncated_cells") or []):
                yield item["row_idx"], item["row"]


def conversation(row):
    names = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
             "system": "system"}
    messages = []
    for turn in row.get("conversations") or []:
        role = names.get(turn.get("from"))
        value = turn.get("value")
        if role is None or not isinstance(value, str) or not value.strip():
            return None
        messages.append(dict(role=role, content=value.strip()))
    if not messages:
        return None
    system = row.get("system_prompt")
    if messages[0]["role"] != "system" and isinstance(system, str) and system.strip():
        messages.insert(0, dict(role="system", content=system.strip()))
    dialogue = messages[int(messages[0]["role"] == "system"):]
    if len(dialogue) < 2 or len(dialogue) % 2:
        return None
    if any(m["role"] != ("user", "assistant")[i % 2] for i, m in enumerate(dialogue)):
        return None
    return messages


def key(text):
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def split_rows(rows, train_count, valid_count, seed):
    records, seen = [], set()
    for idx, row in rows:
        messages = conversation(row)
        if not messages:
            continue
        prompts = {key(m["content"]) for m in messages if m["role"] == "user"}
        if seen.intersection(prompts):
            continue
        seen.update(prompts)
        records.append(dict(row=idx, messages=messages))
        if len(records) == train_count + valid_count:
            break
    if len(records) != train_count + valid_count:
        raise ValueError(f"Only {len(records)} distinct eligible conversations available.")
    random.Random(seed + 1).shuffle(records)
    return records[:train_count], records[train_count:]


def fit_tokenizer(records):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=2048, min_frequency=2,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tokenizer.train_from_iterator((m["content"] for record in records for m in record["messages"]),
                                  trainer=trainer)
    return tokenizer


def role_ids(tokenizer):
    base = tokenizer.get_vocab_size()
    return {name: base + i for i, name in enumerate(("start", "user", "assistant", "system", "end"))}


def encode(tokenizer, messages):
    roles = role_ids(tokenizer)
    ids, assistant = [roles["start"]], [False]
    for msg in messages:
        body = tokenizer.encode(msg["content"]).ids + [roles["end"]]
        ids.extend([roles[msg["role"]], *body])
        assistant.extend([False] + [msg["role"] == "assistant"] * len(body))
    return ids, assistant
