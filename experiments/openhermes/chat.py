"""OpenHermes supervised fine-tuning and local multi-turn chat on CPU."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DATASET = "teknium/OpenHermes-2.5"
OUTPUT = Path(__file__).resolve().parent / "runs/default"
PROBES = [
    [{"role": "user", "content": "Explain why ice floats to a ten-year-old in two sentences."}],
    [{"role": "user", "content": "I have rice, beans, and a lime. Suggest a quick lunch in three steps."}],
    [{"role": "user", "content": "My bicycle is named Comet."},
     {"role": "assistant", "content": "Got it. Your bicycle is named Comet."},
     {"role": "user", "content": "What is my bicycle called? Answer with just its name."}],
]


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
    page_size = 16
    pages = list(range(0, total, page_size))
    random.Random(seed).shuffle(pages)
    for offset in pages[:128]:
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


def encode(tokenizer, messages, limit):
    # Use complete replies only. For long conversations retain the complete
    # turns that fit; no fragment is presented to the model as an end of reply.
    ids, labels = [], []
    for i, turn in enumerate(messages):
        if turn["role"] != "assistant":
            continue
        prefix = tokenizer.apply_chat_template(messages[:i], tokenize=True, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(messages[:i+1], tokenize=True, add_generation_prompt=False)
        if full[:len(prefix)] != prefix or prefix[:len(ids)] != ids:
            raise ValueError("Incompatible chat template prefix; cannot safely mask assistant targets")
        if len(full) > limit:
            break
        labels.extend([-100] * (len(prefix) - len(ids)))
        labels.extend(full[len(prefix):])
        ids = full
    if not ids or not any(token >= 0 for token in labels[1:]):
        return None
    return ids, labels


def prepare(tokenizer, rows, train_count, valid_count, limit, seed):
    records, seen = [], set()
    for index, row in rows:
        messages = conversation(row)
        if not messages:
            continue
        prompts = {key(m["content"]) for m in messages if m["role"] == "user"}
        if prompts & seen:
            continue
        encoded = encode(tokenizer, messages, limit)
        if encoded:
            ids, labels = encoded
            records.append(dict(row=index, source=row.get("source"), messages=messages,
                                ids=ids, labels=labels))
            seen.update(prompts)
        if len(records) == train_count + valid_count:
            break
    if len(records) < train_count + valid_count:
        raise ValueError(f"Only {len(records)} eligible conversations. Reduce counts or increase --context.")
    random.Random(seed + 1).shuffle(records)
    return records[:train_count], records[train_count:]


def load_model(revision):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(max(1, min(4, len(os.sched_getaffinity(0)))))
    print(f"Loading {MODEL} on CPU…", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=revision,
                                                 torch_dtype=torch.float32, use_safetensors=True,
                                                 low_cpu_mem_usage=True)
    return tok, model


def reply(model, tok, messages, max_new=192, context=1536):
    import torch
    history = list(messages)
    while True:
        system = {"role": "system", "content": "Answer directly and concisely. Follow the requested format. Say when you are unsure."}
        inputs = tok.apply_chat_template([system, *history], add_generation_prompt=True, return_tensors="pt")
        if inputs.shape[1] + max_new <= context:
            break
        if len(history) < 3:
            raise ValueError("That message is too long for the CPU chat window. Shorten it and retry.")
        history = history[2:]
    model.eval()
    with torch.inference_mode():
        output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                max_new_tokens=max_new, do_sample=False, temperature=1.0, top_p=1.0, top_k=50, use_cache=True,
                                pad_token_id=tok.eos_token_id)
    return tok.decode(output[0, inputs.shape[1]:], skip_special_tokens=True).strip()


def compute_loss(model, record):
    import torch
    return model(input_ids=torch.tensor([record["ids"]]),
                 labels=torch.tensor([record["labels"]]), use_cache=False).loss


def evaluate(model, tokenizer, valid):
    import torch
    loss_sum, targets = 0., 0
    model.eval()
    with torch.inference_mode():
        for record in valid:
            n = sum(token != -100 for token in record["labels"][1:])
            loss_sum += float(compute_loss(model, record)) * n
            targets += n
    nll = loss_sum / targets
    if not math.isfinite(nll):
        raise RuntimeError("Non-finite evaluation loss")
    return dict(assistant_tokens=targets, nll=nll,
                replies=[reply(model, tokenizer, prompt) for prompt in PROBES])


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def train(args):
    import torch
    from huggingface_hub import model_info
    from peft import LoraConfig, get_peft_model
    if args.run.exists():
        raise SystemExit(f"Run already exists: {args.run}. Choose another --run directory.")
    torch.manual_seed(args.seed)
    revision = model_info(MODEL).sha
    tok, model = load_model(revision)
    print("Sampling complete assistant replies from OpenHermes…", flush=True)
    training, valid = prepare(tok, sample_rows(args.seed), args.examples, args.heldout,
                              args.context, args.seed)
    print(f"Loaded {len(training)} training and {len(valid)} held-out conversations. Evaluating baseline…", flush=True)
    before = evaluate(model, tok, valid)
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                             target_modules=["q_proj", "v_proj"], lora_dropout=0.0))
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=5e-5)
    losses = []
    for step, record in enumerate(training, 1):
        opt.zero_grad(set_to_none=True)
        loss = compute_loss(model, record)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        print(f"{step}/{len(training)}  assistant-token loss {losses[-1]:.3f}", flush=True)
    after = evaluate(model, tok, valid)
    report = dict(model=MODEL, revision=revision, dataset=DATASET, seed=args.seed,
                  context=args.context, trainable_parameters=sum(p.numel() for p in params),
                  training_losses=losses, baseline=before, tuned=after, probes=PROBES,
                  selected="adapter" if after["nll"] < before["nll"] else "base")
    args.run.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.run.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        model.save_pretrained(stage / "adapter", safe_serialization=True)
        for name, records in [("train", training), ("heldout", valid)]:
            save_json(stage / (name + ".json"), records)
        save_json(stage / "report.json", report)
        stage.rename(args.run)
    print(f"Held-out assistant-token loss: base {before['nll']:.4f}, tuned {after['nll']:.4f}.")
    for prompt, base, tuned in zip(PROBES, before["replies"], after["replies"]):
        print(f"\nUser: {prompt[-1]['content']}\nBase: {base}\nTuned: {tuned}")
    print(f"\nDefault chat weights: {report['selected']}. Saved run: {args.run}")


def chat(args):
    report_path = args.run / "report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    weights = report.get("selected", "base") if args.weights == "auto" else args.weights
    if weights == "adapter" and not report:
        raise SystemExit("No saved adapter at this path. Run train or choose --weights base.")
    tok, model = load_model(report.get("revision", "main"))
    if weights == "adapter":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.run / "adapter")
    print(f"Chatting with {MODEL} ({weights}).", flush=True)
    if args.prompt:
        answer = reply(model, tok, [dict(role="user", content=args.prompt)], args.max_new_tokens)
        if not answer:
            raise SystemExit("The model generated an empty response.")
        print(answer)
        return
    print("Type /exit to quit or /reset to start a new conversation.")
    messages = []
    while True:
        try:
            text = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if text == "/exit":
            return
        if text == "/reset":
            messages.clear()
            continue
        if not text:
            continue
        turn = dict(role="user", content=text)
        try:
            response = reply(model, tok, messages + [turn], args.max_new_tokens)
        except ValueError as exc:
            print(exc)
            continue
        messages.extend([turn, dict(role="assistant", content=response)])
        print("NeuroForge>", response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["chat", "train"]:
        p = sub.add_parser(name)
        p.add_argument("--run", type=Path, default=OUTPUT)
        if name == "chat":
            p.add_argument("--weights", choices=["auto", "base", "adapter"], default="auto")
            p.add_argument("--max-new-tokens", type=int, choices=range(16, 513), metavar="16..512", default=192)
            p.add_argument("--prompt", help="generate one reply then exit")
        else:
            p.add_argument("--examples", type=int, default=24)
            p.add_argument("--heldout", type=int, default=8)
            p.add_argument("--context", type=int, default=384)
            p.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    if args.command == "chat":
        chat(args)
    else:
        if min(args.examples, args.heldout) < 1 or not 64 <= args.context <= 2048:
            parser.error("Use positive split sizes and --context between 64 and 2048.")
        train(args)


if __name__ == "__main__":
    main()
