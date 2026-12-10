"""Publish an inference-only snapshot of the completed NeuroForge dashboard run."""
import hashlib
import io
import json
import math
import os
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.error import URLError
from urllib.request import urlopen

RUN = "8d7b114dbc"
BRANCH = "checkpoints/" + RUN
PREFIX = "runs/" + RUN
ROOT = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())


def git(*args, data=None, env=None):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], input=data, env=env).decode().strip()


def run_metadata():
    try:
        with urlopen("http://127.0.0.1:8000/api/runs/" + RUN, timeout=8) as res:
            run = json.load(res)
    except URLError as exc:
        raise SystemExit(f"Cannot verify run {RUN} in the dashboard on port 8000: {exc}. Nothing pushed.")
    if (run.get("id"), run.get("status"), run.get("epoch")) != (RUN, "completed", 11):
        raise SystemExit("Run record does not match the completed epoch-11 run. Nothing pushed.")
    return run


def find_checkpoint(run):
    import torch
    start = datetime.fromisoformat(run["started_at"]).timestamp()
    end = datetime.fromisoformat(run["finished_at"]).timestamp()
    folder = ROOT / "backend/checkpoints"
    # Read a stable snapshot from one open file, including the epoch-11 backup
    # retained by the trainer if a later run changed the vocabulary.
    for name in ("latest.pt", "latest.prev.pt"):
        try:
            with (folder / name).open("rb") as f:
                before = os.fstat(f.fileno())
                if not start <= before.st_mtime <= end + 0.01:
                    continue
                content = f.read()
                if os.fstat(f.fileno()).st_mtime_ns != before.st_mtime_ns:
                    continue
        except FileNotFoundError:
            continue
        s = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
        shape = (s.get("epoch"), s.get("hidden_size"), len(s.get("alphabet", [])),
                 sum(v.numel() for v in s["model"].values()))
        if shape == (11, 128, 445, 160637):
            return s, hashlib.sha256(content).hexdigest()
    raise SystemExit("No saved file matches this run's write interval, epoch and parameter count. Nothing pushed.")


def evaluate(saved):
    import torch
    from torch.nn import functional as F
    sys.path.insert(0, str(ROOT / "backend"))
    from app import CharGRU
    alphabet = saved["alphabet"]
    ids = {ch: i for i, ch in enumerate(alphabet)}
    model = CharGRU(len(alphabet), saved["hidden_size"])
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    torch.set_num_threads(1)
    # Newly authored probes. Their strings have not been checked against the private corpus.
    texts = [
        "At noon I put a green notebook beside the kitchen clock. By sunset the notebook had slipped behind the fruit bowl.",
        "A probe rolls across a sheet of ice. When friction is small, the probe takes longer to stop moving.",
        "Nora sorted twelve copper buttons into three boxes. Each box held four buttons when she finished.",
    ]
    prompts = ["User: Why does ice float?\nAssistant:", "User: What can I cook with rice and beans?\nAssistant:",
               "User: My bicycle is named Comet. What is my bicycle called?\nAssistant:"]
    correct = count = possible = 0
    nll = 0.
    replies = []
    window = saved["sequence_length"]
    with torch.inference_mode():
        for text in texts:
            for i in range(1, len(text)):
                possible += 1
                context = text[max(0, i-window):i]
                if text[i] not in ids or any(c not in ids for c in context):
                    continue
                x = torch.tensor([[ids[c] for c in context]])
                logits = model(x)[0, -1]
                target = ids[text[i]]
                nll -= F.log_softmax(logits, dim=-1)[target].item()
                correct += int(logits.argmax().item() == target)
                count += 1
        for prompt in prompts:
            seq = [ids[c] for c in prompt if c in ids]
            if not seq:
                raise ValueError("Prompt outside alphabet")
            out = []
            for _ in range(140):
                idx = model(torch.tensor([seq[-window:]]))[0, -1].argmax().item()
                seq.append(idx)
                out.append(alphabet[idx])
            replies.append(dict(prompt=prompt, completion="".join(out)))
    if not count:
        raise ValueError("No scorable probe targets")
    return dict(external_probe_texts=texts, scored_targets=count, possible_targets=possible,
                next_character_accuracy=correct/count, nll=nll/count, perplexity=math.exp(nll/count),
                greedy_completions=replies)


def publish(files):
    # Build on remote main with a temporary index. Never stage the user's worktree.
    git("fetch", "--quiet", "origin", "refs/heads/main")
    base = git("rev-parse", "FETCH_HEAD")
    ref = "refs/heads/" + BRANCH
    if git("ls-remote", "--heads", "origin", ref):
        git("fetch", "--quiet", "origin", ref)
        existing = json.loads(git("show", "FETCH_HEAD:" + PREFIX + "/model.json"))
        if existing["source_checkpoint_sha256"] == json.loads(files["model.json"])["source_checkpoint_sha256"]:
            print(f"Already published to {BRANCH}.")
            return
        raise SystemExit("The destination branch already contains a different checkpoint. Nothing overwritten.")
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
        git("read-tree", base, env=env)
        for name, data in files.items():
            blob = git("hash-object", "-w", "--stdin", data=data)
            git("update-index", "--add", "--cacheinfo", f"100644,{blob},{PREFIX}/{name}", env=env)
        tree = git("write-tree", env=env)
        commit = git("commit-tree", tree, "-p", base, "-m", "Snapshot and evaluate dashboard CharGRU run " + RUN)
        git("push", "origin", commit + ":" + ref)
    print(f"Published {commit} to {BRANCH}")


def as_json(value):
    return (json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode()


def main():
    import numpy as np
    # Limit the publication to the repository named in the request.
    remote = git("remote", "get-url", "--push", "origin").lower().removesuffix(".git")
    if not remote.endswith(("/anharmoniclabs/neuroforge-", ":anharmoniclabs/neuroforge-")):
        raise SystemExit("Run this in the Anharmoniclabs/neuroforge- Codespace.")
    run = run_metadata()
    saved, digest = find_checkpoint(run)
    archive = io.BytesIO()
    np.savez_compressed(archive, **{k: v.detach().cpu().numpy() for k, v in saved["model"].items()})
    weights = archive.getvalue()
    metadata = dict(run_id=RUN, epoch=11, parameters=160637, architecture="CharGRU",
                    hidden_size=128, sequence_length=saved["sequence_length"], alphabet=saved["alphabet"],
                    source_checkpoint_sha256=digest, weights_sha256=hashlib.sha256(weights).hexdigest(),
                    training_loss=run.get("loss"), dashboard_validation_loss=run.get("val_loss"),
                    started_at=run["started_at"], finished_at=run["finished_at"])
    report = evaluate(saved)
    publish({"weights.npz":weights, "model.json":as_json(metadata), "evaluation.json":as_json(report)})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
