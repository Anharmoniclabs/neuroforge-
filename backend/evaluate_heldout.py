import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints/latest.pt"
TEST_FILE = ROOT / "data/heldout/science_test.txt"
OUTPUT = ROOT / "evaluation/heldout-report.json"
if len(sys.argv) > 1:
    TEST_FILE = Path(sys.argv[1]).resolve()
    OUTPUT = ROOT / "evaluation" / f"{TEST_FILE.stem}-report.json"

SEQ = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not CHECKPOINT.exists():
    raise SystemExit(f"Missing checkpoint: {CHECKPOINT}")

if not TEST_FILE.exists():
    raise SystemExit(
        f"Missing test text: {TEST_FILE}\n"
        "Place an unseen scientific .txt file there first."
    )

class CharGRU(nn.Module):
    def __init__(self, vocab_size, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 64)
        self.gru = nn.GRU(64, hidden_size, batch_first=True)
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        x, _ = self.gru(x)
        x = self.norm(x)
        return self.head(x)

torch.manual_seed(42)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)

alphabet = checkpoint["alphabet"]
stoi = {char: i for i, char in enumerate(alphabet)}
hidden_size = checkpoint["hidden_size"]

model = CharGRU(len(alphabet), hidden_size).to(DEVICE)
model.load_state_dict(checkpoint["model"])
model.eval()

text = TEST_FILE.read_text(encoding="utf-8", errors="replace")

if len(text) < 2:
    raise SystemExit("Test file needs at least two characters.")

known = [c for c in text if c in stoi]
unknown = sorted(set(c for c in text if c not in stoi))

coverage = len(known) / len(text)

# Evaluate only contiguous runs of supported characters.
# Never join across unknown characters: that would create false sequences.
runs = []
current = []

for char in text:
    if char in stoi:
        current.append(stoi[char])
    else:
        if len(current) >= 2:
            runs.append(current)
        current = []

if len(current) >= 2:
    runs.append(current)

total_targets = sum(len(run) - 1 for run in runs)

if total_targets == 0:
    raise SystemExit("No evaluable character sequences found.")

total_loss = 0.0
correct = 0
start = time.perf_counter()

with torch.inference_mode():
    for run in runs:
        encoded = torch.tensor(run, dtype=torch.long, device=DEVICE)

        for offset in range(0, len(encoded) - 1, SEQ):
            end = min(offset + SEQ, len(encoded) - 1)

            x = encoded[offset:end].unsqueeze(0)
            y = encoded[offset + 1:end + 1].unsqueeze(0)

            logits = model(x)

            loss = F.cross_entropy(
                logits.reshape(-1, len(alphabet)),
                y.reshape(-1),
                reduction="sum"
            )

            total_loss += loss.item()
            correct += (
                logits.argmax(dim=-1) == y
            ).sum().item()

elapsed = time.perf_counter() - start

nll = total_loss / total_targets
perplexity = math.exp(min(nll, 50))
accuracy = correct / total_targets

report = {
    "checkpoint": str(CHECKPOINT),
    "epoch": int(checkpoint["epoch"]),
    "parameters": sum(p.numel() for p in model.parameters()),
    "device": str(DEVICE),
    "test_file": str(TEST_FILE),
    "test_characters": len(text),
    "vocabulary_size": len(alphabet),
    "known_character_coverage": coverage,
    "unknown_character_count": len(text) - len(known),
    "unknown_characters": unknown[:100],
    "evaluated_targets": total_targets,
    "heldout_nll": nll,
    "heldout_perplexity": perplexity,
    "heldout_accuracy": accuracy,
    "evaluation_seconds": elapsed,
    "targets_per_second": total_targets / max(elapsed, 1e-9),
    "checkpoint_modified": False
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\n=== NEUROFORGE HELD-OUT EVALUATION ===")
print("CHECKPOINT:", CHECKPOINT)
print("EPOCH:", checkpoint["epoch"])
print("PARAMETERS:", report["parameters"])
print("DEVICE:", DEVICE)
print("\n=== TEST DATA ===")
print("CHARACTERS:", len(text))
print("VOCABULARY COVERAGE:", f"{coverage * 100:.2f}%")
print("UNKNOWN CHARACTERS:", len(text) - len(known))
print("EVALUATED TARGETS:", total_targets)
print("\n=== GENERALIZATION RESULTS ===")
print("HELD-OUT NLL:", round(nll, 6))
print("HELD-OUT PERPLEXITY:", round(perplexity, 4))
print("HELD-OUT ACCURACY:", f"{accuracy * 100:.2f}%")
print("TARGETS/SECOND:", round(total_targets / max(elapsed, 1e-9), 2))
print("\nREPORT:", OUTPUT)
print("ORIGINAL CHECKPOINT MODIFIED: NO")
print("EVALUATION COMPLETE")
