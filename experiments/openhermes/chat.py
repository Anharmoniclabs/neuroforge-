"""Train and chat with a randomly initialized NeuroForge causal transformer."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

from corpus import DATASET, encode, fit_tokenizer, role_ids, sample_rows, split_rows

DEFAULT_RUN = Path(__file__).resolve().parent / "runs/scratch"
CONTEXT, WIDTH, HEADS, DEPTH, BATCH = 128, 128, 4, 4, 8
PROBE = "Explain why ice floats in one sentence."


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.mlp = nn.Sequential(nn.Linear(WIDTH, 4*WIDTH), nn.GELU(), nn.Linear(4*WIDTH, WIDTH))

    def forward(self, x):
        b, t, _ = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, t, 3, HEADS, WIDTH // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(attended.transpose(1, 2).reshape(b, t, WIDTH))
        return x + self.mlp(self.norm2(x))


class ScratchLM(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.words = nn.Embedding(vocab, WIDTH)
        self.positions = nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.Sequential(*(Block() for _ in range(DEPTH)))
        self.norm = nn.LayerNorm(WIDTH)
        for mod in self.modules():
            if isinstance(mod, (nn.Embedding, nn.Linear)):
                nn.init.normal_(mod.weight, std=.02)
                if isinstance(mod, nn.Linear):
                    nn.init.zeros_(mod.bias)

    def forward(self, ids):
        x = self.words(ids) + self.positions(torch.arange(ids.size(1)))
        return F.linear(self.norm(self.blocks(x)), self.words.weight)


def write_atomic(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, value):
    write_atomic(path, lambda tmp: tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                                             allow_nan=False), encoding="utf-8"))


def token_stream(tok, records):
    ids, mask = [], []
    for rec in records:
        one, target = encode(tok, rec["messages"])
        ids.extend(one)
        mask.extend(target)
    return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.bool)


@torch.inference_mode()
def validation(model, stream):
    """Score every assistant target in disjoint consecutive context windows."""
    model.eval()
    tokens, assistant = stream
    total, count = 0., 0
    for start in range(0, len(tokens)-1, CONTEXT*BATCH):
        x = tokens[start:start+CONTEXT*BATCH]
        y = tokens[start+1:start+1+len(x)]
        x = x[:len(y)]
        selected = assistant[start+1:start+1+len(y)]
        pad = (-len(x)) % CONTEXT
        inputs = F.pad(x, (0, pad)).reshape(-1, CONTEXT)
        targets = F.pad(y.masked_fill(~selected, -100), (0, pad), value=-100)
        total += F.cross_entropy(model(inputs).flatten(0, 1), targets, reduction="sum").item()
        count += int(selected.sum())
    if not count or not math.isfinite(total):
        raise ValueError("Invalid held-out loss or empty assistant targets")
    return {"assistant_tokens": count, "nll": total/count}


@torch.inference_mode()
def generate(model, tok, messages, limit=64):
    model.eval()
    roles = role_ids(tok)
    ids = encode(tok, messages)[0] + [roles["assistant"]]
    output = []
    for _ in range(limit):
        scores = model(torch.tensor([ids[-CONTEXT:]]))[0, -1]
        token = int(scores.argmax())
        if token >= tok.get_vocab_size():
            break
        output.append(token)
        ids.append(token)
    return tok.decode(output).strip()


def fresh(args):
    print(f"Sampling {args.examples} training and {args.heldout} held-out OpenHermes conversations…", flush=True)
    tr, va = split_rows(sample_rows(args.seed), args.examples, args.heldout, args.seed)
    tok = fit_tokenizer(tr)
    save_json(args.run/"splits.json", {"train": tr, "heldout": va})
    write_atomic(args.run/"tokenizer.json", lambda p: tok.save(str(p)))
    return tok, tr, va


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_state(run):
    state = torch.load(run/"checkpoint.pt", map_location="cpu", weights_only=True)
    if state["format"] != "neuroforge-scratch-v1":
        raise ValueError("Incompatible NeuroForge checkpoint")
    if fingerprint(run/"tokenizer.json") != state["tokenizer_sha256"]:
        raise ValueError("Tokenizer differs from this checkpoint")
    tok = Tokenizer.from_file(str(run/"tokenizer.json"))
    model = ScratchLM(tok.get_vocab_size()+5)
    model.load_state_dict(state["model"])
    return state, tok, model


def train(args):
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run/".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another trainer is writing this run.")
        fit(args)


def fit(args):
    path = args.run/"checkpoint.pt"
    if args.resume:
        if not path.is_file():
            raise SystemExit("No from-scratch checkpoint in this run directory.")
        state, tok, model = load_state(args.run)
        if any(v is not None for v in (args.examples, args.heldout, args.seed)):
            raise SystemExit("Resume uses the saved splits and seed; omit sizing and seed options.")
        if not (args.run/"splits.json").exists():
            print("Restoring the exact pilot conversations from OpenHermes…", flush=True)
            tr, va = split_rows(sample_rows(state["seed"]), state["train_count"], state["heldout_count"], state["seed"])
            data = json.dumps({"train": tr, "heldout": va}, ensure_ascii=False, indent=2).encode()
            if hashlib.sha256(data).hexdigest() != state["splits_sha256"]:
                raise ValueError("OpenHermes rows changed since this run; supply the original splits.json or start a new run.")
            write_atomic(args.run/"splits.json", lambda p: p.write_bytes(data))
        if fingerprint(args.run/"splits.json") != state["splits_sha256"]:
            raise ValueError("Training data differs from checkpoint")
        rows = json.loads((args.run/"splits.json").read_text())
        tr, va = rows["train"], rows["heldout"]
    else:
        if path.exists() or (args.run/"report.json").exists():
            raise SystemExit("Existing run. Use --resume or choose a new --run.")
        args.examples = args.examples or 1024
        args.heldout = args.heldout or 48
        args.seed = 41 if args.seed is None else args.seed
        torch.manual_seed(args.seed)
        tok, tr, va = fresh(args)
        model = ScratchLM(tok.get_vocab_size()+5)
        state = {"format":"neuroforge-scratch-v1", "seed":args.seed, "step":0, "train_count":len(tr), "heldout_count":len(va),
                 "tokenizer_sha256":fingerprint(args.run/"tokenizer.json"),
                 "splits_sha256":fingerprint(args.run/"splits.json")}
    train_ids, _ = token_stream(tok, tr)
    valid = token_stream(tok, va)
    if train_ids.numel() <= CONTEXT:
        raise SystemExit("Training split is shorter than a context window; request more examples.")
    opt = torch.optim.AdamW(model.parameters(), lr=.0006)
    rng = torch.Generator().manual_seed(state["seed"]+7)
    if args.resume:
        opt.load_state_dict(state["optimizer"])
        rng.set_state(state["batch_rng"])
    else:
        state["baseline"] = validation(model, valid)
        print(f"Random-initialization held-out loss {state['baseline']['nll']:.4f}", flush=True)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"{total_params:,} learned parameters | {len(tr)} train / {len(va)} held out | "
          f"{len(train_ids):,} corpus tokens", flush=True)
    stop = state["step"] + args.steps
    model.train()
    positions = torch.arange(CONTEXT)
    for step in range(state["step"]+1, stop+1):
        starts = torch.randint(len(train_ids)-CONTEXT, (BATCH, 1), generator=rng)
        locations = starts + positions
        x, y = train_ids[locations], train_ids[locations+1]
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 50 == 0 or step == stop:
            state.update(step=step, model=model.state_dict(), optimizer=opt.state_dict(), batch_rng=rng.get_state())
            write_atomic(path, lambda p: torch.save(state, p))
            print(f"step {step}/{stop}  train next-token loss {loss.item():.4f}", flush=True)
    after = validation(model, valid)
    output = generate(model, tok, [{"role":"user", "content":PROBE}])
    summary = dict(origin="random initialization", tokenizer="byte-level BPE fit on train split",
                   dataset=DATASET, parameters=total_params, vocab_with_roles=tok.get_vocab_size()+5,
                   architecture=dict(layers=DEPTH,width=WIDTH,heads=HEADS,context=CONTEXT),
                   step=stop, train_examples=len(tr), heldout_examples=len(va), train_corpus_tokens=len(train_ids),
                   training_target_exposures=stop*BATCH*CONTEXT, initialization=state["baseline"],
                   trained=after, prompt=PROBE, greedy_reply=output, tokenizer_sha256=state["tokenizer_sha256"],
                   splits_sha256=state["splits_sha256"], seed=state["seed"])
    save_json(args.run/"report.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def chat(args):
    if not (args.run/"checkpoint.pt").exists():
        raise SystemExit("Train first or download the scratch pilot checkpoint; pass its folder with --run.")
    state, tok, model = load_state(args.run)
    print(f"Loaded NeuroForge from-scratch weights at step {state['step']}.", flush=True)
    if args.prompt:
        print(generate(model, tok, [{"role":"user", "content":args.prompt}]) or "[end of reply]")
        return
    messages = []
    while True:
        try:
            prompt = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if prompt == "/exit":
            return
        if prompt == "/reset":
            messages.clear()
        elif prompt:
            messages.append({"role":"user", "content":prompt})
            response = generate(model, tok, messages)
            messages.append({"role":"assistant", "content":response})
            print("NeuroForge>", response or "[end of reply]")


def main():
    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "chat"):
        p = sub.add_parser(name)
        p.add_argument("--run", type=Path, default=DEFAULT_RUN)
        if name == "train":
            p.add_argument("--steps", type=int, default=600, help="additional updates in this invocation")
            p.add_argument("--examples", type=int, help="training conversations; default 1024")
            p.add_argument("--heldout", type=int, help="held-out conversations; default 48")
            p.add_argument("--seed", type=int)
            p.add_argument("--resume", action="store_true")
        else:
            p.add_argument("--prompt")
    args = parser.parse_args()
    if args.command == "train":
        if args.steps < 1 or any(v is not None and v < 1 for v in (args.examples, args.heldout)):
            parser.error("Steps and split sizes must be positive.")
        train(args)
    else:
        chat(args)


if __name__ == "__main__":
    main()
