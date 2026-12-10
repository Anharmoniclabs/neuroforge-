"""Ingest a deterministic sample of teknium/OpenHermes-2.5 into the NEUROFORGE corpus.

Writes one document to data/documents/ (picked up by /api/datasets and /api/train)
and a disjoint held-out text file to data/heldout/. Run from the backend directory:

    .venv/bin/python openhermes.py --train-examples 4000 --test-examples 200
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "data" / "documents"
HELDOUT = ROOT / "data" / "heldout"
HF_HOME = ROOT / "data" / "hf_cache"

DATASET = "teknium/OpenHermes-2.5"
PARQUET_REVISION = "refs/convert/parquet"
PARQUET_FILE = "default/train/0000.parquet"
HELDOUT_FILE = "openhermes_test.txt"
ROLES = {"human": "user", "gpt": "assistant", "system": "system"}
TEST_BUCKETS = 100  # prompts whose hash falls in bucket 0 (~1%) are held out


def format_conversation(
    turns: Iterable[dict[str, Any]], max_chars: int, ascii_only: bool = True
) -> tuple[str | None, str | None]:
    """Render a conversation as ChatML text. Returns (text, None) or (None, reason)."""
    parts: list[str] = []
    seen_roles: set[str] = set()
    for turn in turns:
        role = ROLES.get(turn.get("from"))
        value = (turn.get("value") or "").strip()
        if role is None or not value:
            return None, "unusable"
        seen_roles.add(role)
        parts.append(f"<|im_start|>{role}\n{value}<|im_end|>\n")
    if not {"user", "assistant"} <= seen_roles:
        return None, "unusable"
    text = "".join(parts)
    if len(text) > max_chars:
        return None, "too_long"
    if ascii_only and not text.isascii():
        return None, "non_ascii"
    return text, None


def prompt_key(turns: list[dict[str, Any]], seed: int) -> tuple[int, int, str]:
    """Return (priority, split_bucket, prompt_digest) derived from the first user turn.

    Identical prompts share a digest, so duplicates are collapsed and can never
    straddle the train/held-out boundary.
    """
    first = next((t.get("value") or "" for t in turns if t.get("from") == "human"), "")
    normalized = " ".join(first.lower().split())
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    priority = int(hashlib.sha256(f"{seed}:{digest}".encode()).hexdigest()[:16], 16)
    return priority, int(digest[:8], 16) % TEST_BUCKETS, digest


class Sampler:
    """Keeps the `limit` lowest-priority items: an order-independent seeded sample."""

    def __init__(self, limit: int):
        self.limit = limit
        self.heap: list[tuple[int, str, dict[str, Any]]] = []

    def wants(self, priority: int) -> bool:
        return self.limit > 0 and (len(self.heap) < self.limit or priority < -self.heap[0][0])

    def add(self, priority: int, digest: str, item: dict[str, Any]) -> None:
        entry = (-priority, digest, item)
        if len(self.heap) < self.limit:
            heapq.heappush(self.heap, entry)
        else:
            heapq.heapreplace(self.heap, entry)

    def items(self) -> list[dict[str, Any]]:
        return [entry[2] for entry in sorted(self.heap, key=lambda e: -e[0])]


def sample_rows(
    rows: Iterable[dict[str, Any]], train_n: int, test_n: int, seed: int, max_chars: int, ascii_only: bool = True
) -> dict[str, Any]:
    train, test = Sampler(train_n), Sampler(test_n)
    seen: set[str] = set()
    stats = {"rows": 0, "duplicate_prompts": 0, "unusable": 0, "too_long": 0, "non_ascii": 0}
    for row in rows:
        stats["rows"] += 1
        turns = row.get("conversations") or []
        priority, bucket, digest = prompt_key(turns, seed)
        if digest[:16] in seen:
            stats["duplicate_prompts"] += 1
            continue
        seen.add(digest[:16])
        sampler = test if bucket == 0 else train
        if not sampler.wants(priority):
            continue
        text, reason = format_conversation(turns, max_chars, ascii_only)
        if text is None:
            stats[reason] += 1
            continue
        sampler.add(priority, digest, {"text": text, "source": row.get("source"), "category": row.get("category")})
    return {"train": train.items(), "test": test.items(), "stats": stats}


def fetch_parquet() -> tuple[Path, str]:
    os.environ.setdefault("HF_HOME", str(HF_HOME))
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(DATASET, PARQUET_FILE, repo_type="dataset", revision=PARQUET_REVISION))
    return path, path.parent.parent.parent.name


def iter_rows(parquet: Path) -> Iterable[dict[str, Any]]:
    os.environ.setdefault("HF_HOME", str(HF_HOME))
    from datasets import load_dataset

    return load_dataset(
        "parquet",
        data_files=str(parquet),
        split="train",
        streaming=True,
        columns=["conversations", "source", "category"],
    )


def write_outputs(result: dict[str, Any], params: dict[str, Any], snapshot: str) -> dict[str, Any]:
    train_text = "\n".join(item["text"] for item in result["train"])
    test_text = "\n".join(item["text"] for item in result["test"])
    if not train_text:
        raise SystemExit("No usable training examples were found.")

    DOCS.mkdir(parents=True, exist_ok=True)
    HELDOUT.mkdir(parents=True, exist_ok=True)
    for path in DOCS.glob("*.json"):
        try:
            existing = json.loads(path.read_text(encoding="utf-8")).get("source", {})
        except (OSError, ValueError):
            continue
        if isinstance(existing, dict) and existing.get("dataset") == DATASET:
            path.unlink()

    def mix(items: list[dict[str, Any]], key: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in items:
            label = str(item.get(key))
            counts[label] = counts.get(label, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    provenance = {
        "dataset": DATASET,
        "file": f"{PARQUET_REVISION}/{PARQUET_FILE}",
        "snapshot": snapshot,
        "format": "chatml",
        "seed": params["seed"],
        "max_chars_per_example": params["max_chars"],
        "ascii_only": params["ascii_only"],
        "train_examples": len(result["train"]),
        "heldout_examples": len(result["test"]),
        "scan": result["stats"],
        "train_source_mix": mix(result["train"], "source"),
    }
    doc_id = uuid.uuid4().hex[:12]
    record = {
        "id": doc_id,
        "filename": f"openhermes-2.5-sample-{len(result['train'])}.txt",
        "characters": len(train_text),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sha256": hashlib.sha256(train_text.encode("utf-8")).hexdigest(),
        "text": train_text,
        "source": provenance,
    }
    (DOCS / f"{doc_id}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    (HELDOUT / HELDOUT_FILE).write_text(test_text, encoding="utf-8")
    return {"document_id": doc_id, "train_characters": len(train_text), "heldout_characters": len(test_text), **provenance}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-examples", type=int, default=4000)
    parser.add_argument("--test-examples", type=int, default=200)
    parser.add_argument("--max-chars", type=int, default=4000, help="skip conversations longer than this")
    parser.add_argument("--allow-non-ascii", action="store_true", help="keep conversations with non-ASCII characters")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    parquet, snapshot = fetch_parquet()
    print(f"Scanning {parquet.name} (snapshot {snapshot[:10]})...", flush=True)
    result = sample_rows(iter_rows(parquet), args.train_examples, args.test_examples, args.seed, args.max_chars, not args.allow_non_ascii)
    summary = write_outputs(result, {"seed": args.seed, "max_chars": args.max_chars, "ascii_only": not args.allow_non_ascii}, snapshot)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
