from __future__ import annotations

import csv
import io
import json
import os
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pypdf import PdfReader
import pypdfium2 as pdfium
import pytesseract

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DOCS = DATA / "documents"
CHECKPOINTS = ROOT / "checkpoints"
for folder in (DOCS, CHECKPOINTS):
    folder.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="NEUROFORGE API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

runs: dict[str, dict[str, Any]] = {}
run_lock = threading.Lock()
ALLOWED = {".txt", ".md", ".csv", ".json", ".jsonl", ".pdf"}
MAX_UPLOAD = int(os.getenv("NEUROFORGE_MAX_UPLOAD_BYTES", str(1024 * 1024 * 1024)))  # 1 GiB default; configurable


def extract_text(name: str, raw: bytes) -> str:
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(raw))
        embedded = "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()
        # Prefer embedded PDF text; OCR only when the document is image-only.
        if embedded:
            return embedded
        if not shutil.which("tesseract"):
            raise RuntimeError(
                "This PDF contains scanned page images. OCR is required, but the "
                "Tesseract OCR engine is not installed. In Codespaces run: "
                "sudo apt-get update && sudo apt-get install -y tesseract-ocr"
            )
        pdf = pdfium.PdfDocument(raw)
        pages = []
        for page_number in range(len(pdf)):
            page = pdf[page_number]
            bitmap = page.render(scale=2.0)
            image = bitmap.to_pil()
            page_text = pytesseract.image_to_string(image, lang="eng")
            if page_text.strip():
                pages.append(page_text.strip())
        return "\n\n".join(pages)
    decoded = raw.decode("utf-8-sig")
    if suffix in {".txt", ".md"}:
        return decoded
    if suffix == ".csv":
        rows = list(csv.reader(io.StringIO(decoded)))
        return "\n".join(" | ".join(cell.strip() for cell in row) for row in rows)
    if suffix == ".json":
        obj = json.loads(decoded)
        return json.dumps(obj, ensure_ascii=False, indent=2)
    if suffix == ".jsonl":
        lines = [json.loads(line) for line in decoded.splitlines() if line.strip()]
        return "\n".join(json.dumps(item, ensure_ascii=False) for item in lines)
    raise ValueError("Unsupported file type")


def corpus_files() -> list[dict[str, Any]]:
    out = []
    for p in sorted(DOCS.glob("*.json")):
        try:
            item = json.loads(p.read_text(encoding="utf-8"))
            out.append({k: item.get(k) for k in ("id", "filename", "characters", "created_at", "sha256")})
        except Exception:
            continue
    return out


@app.get("/api/health")
def health():
    return {"ok": True, "name": "NEUROFORGE", "torch": torch.__version__, "cuda_available": torch.cuda.is_available(), "device": "cuda" if torch.cuda.is_available() else "cpu"}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    filename = Path(file.filename or "upload.txt").name
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(415, f"Supported formats: {', '.join(sorted(ALLOWED))}")
    raw = await file.read()
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, f"File exceeds the configured upload limit of {MAX_UPLOAD / (1024 * 1024):.0f} MiB")
    try:
        text = extract_text(filename, raw).strip()
    except Exception as exc:
        raise HTTPException(422, f"Could not extract document: {exc}") from exc
    if not text:
        raise HTTPException(422, "No extractable text found. Scanned PDFs need OCR before upload.")
    import hashlib
    doc_id = uuid.uuid4().hex[:12]
    record = {"id": doc_id, "filename": filename, "characters": len(text), "created_at": datetime.now(timezone.utc).isoformat(), "sha256": hashlib.sha256(raw).hexdigest(), "text": text}
    (DOCS / f"{doc_id}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    preview = text[:1600]
    return {"document": {k: record[k] for k in ("id", "filename", "characters", "created_at", "sha256")}, "preview": preview, "truncated": len(text) > len(preview)}


@app.get("/api/datasets")
def datasets():
    docs = corpus_files()
    return {"documents": docs, "count": len(docs), "characters": sum(d["characters"] or 0 for d in docs)}


@app.get("/api/datasets/{doc_id}")
def dataset_detail(doc_id: str):
    path = DOCS / f"{doc_id}.json"
    if not path.exists():
        raise HTTPException(404, "Document not found")
    item = json.loads(path.read_text(encoding="utf-8"))
    return {"document": {k: item[k] for k in ("id", "filename", "characters", "created_at", "sha256")}, "text": item["text"]}


class TrainRequest(BaseModel):
    epochs: int = Field(default=10, ge=1, le=1000)
    sequence_length: int = Field(default=128, ge=16, le=512)
    hidden_size: int = Field(default=128, ge=32, le=512)
    learning_rate: float = Field(default=0.001, gt=0, le=0.1)
    resume: bool = True


class CharGRU(torch.nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, 64)
        self.gru = torch.nn.GRU(64, hidden_size, batch_first=True)
        self.norm = torch.nn.LayerNorm(hidden_size)
        self.head = torch.nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        y, _ = self.gru(self.embedding(x))
        return self.head(self.norm(y))


def train_worker(run_id: str, cfg: TrainRequest):
    def update(**values):
        with run_lock:
            runs[run_id].update(values)
    try:
        docs = [json.loads(p.read_text(encoding="utf-8"))["text"] for p in DOCS.glob("*.json")]
        corpus = "\n\n".join(docs)
        if len(corpus) < cfg.sequence_length + 2:
            raise RuntimeError(f"Need at least {cfg.sequence_length + 2} characters; currently have {len(corpus)}")
        alphabet = sorted(set(corpus))
        stoi = {ch: i for i, ch in enumerate(alphabet)}
        encoded = torch.tensor([stoi[ch] for ch in corpus], dtype=torch.long)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = CharGRU(len(alphabet), cfg.hidden_size).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
        start_epoch = 0
        checkpoint = CHECKPOINTS / "latest.pt"
        if cfg.resume and checkpoint.exists():
            saved = torch.load(checkpoint, map_location=device, weights_only=False)
            if saved.get("alphabet") == alphabet and saved.get("hidden_size") == cfg.hidden_size:
                model.load_state_dict(saved["model"])
                optimizer.load_state_dict(saved["optimizer"])
                start_epoch = int(saved.get("epoch", 0))
        model.train()
        update(status="running", device=str(device), vocab_size=len(alphabet), parameters=sum(p.numel() for p in model.parameters()), corpus_characters=len(corpus), started_at=datetime.now(timezone.utc).isoformat())
        for epoch in range(start_epoch, start_epoch + cfg.epochs):
            with run_lock:
                if runs[run_id].get("stop"):
                    update(status="stopped", epoch=epoch, message="Stopped by user")
                    return
            order = torch.randperm(max(1, len(encoded) - cfg.sequence_length - 1))
            total_loss = 0.0
            batches = 0
            for offset in range(0, len(order), 32):
                indices = order[offset:offset + 32]
                if len(indices) == 0:
                    continue
                x = torch.stack([encoded[i:i + cfg.sequence_length] for i in indices]).to(device)
                y = torch.stack([encoded[i + 1:i + cfg.sequence_length + 1] for i in indices]).to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, len(alphabet)), y.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.detach().cpu())
                batches += 1
            mean_loss = total_loss / max(1, batches)
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch + 1, "alphabet": alphabet, "hidden_size": cfg.hidden_size, "sequence_length": cfg.sequence_length}, checkpoint)
            with run_lock:
                runs[run_id]["history"].append(mean_loss)
                runs[run_id].update(epoch=epoch + 1, loss=mean_loss, checkpoint=str(checkpoint))
        update(status="completed", finished_at=datetime.now(timezone.utc).isoformat(), message="Training finished; latest checkpoint saved.")
    except Exception as exc:
        update(status="failed", error=str(exc))


@app.post("/api/train")
def start_training(cfg: TrainRequest):
    with run_lock:
        if any(r.get("status") == "running" for r in runs.values()):
            raise HTTPException(409, "A training run is already active")
        run_id = uuid.uuid4().hex[:10]
        runs[run_id] = {"id": run_id, "status": "queued", "epoch": 0, "loss": None, "history": [], "stop": False, "created_at": datetime.now(timezone.utc).isoformat()}
    threading.Thread(target=train_worker, args=(run_id, cfg), daemon=True).start()
    return {"run_id": run_id, "status": "queued"}


@app.get("/api/runs")
def list_runs():
    with run_lock:
        return {"runs": [{k: v for k, v in r.items() if k != "stop" and k != "history_append"} | {"history": r.get("history", [])} for r in runs.values()]}


@app.get("/api/runs/{run_id}")
def run_status(run_id: str):
    with run_lock:
        if run_id not in runs:
            raise HTTPException(404, "Run not found")
        r = dict(runs[run_id])
    r.pop("stop", None)
    r.pop("history_append", None)
    return r


@app.post("/api/runs/{run_id}/stop")
def stop_run(run_id: str):
    with run_lock:
        if run_id not in runs:
            raise HTTPException(404, "Run not found")
        runs[run_id]["stop"] = True
    return {"ok": True, "run_id": run_id}


@app.get("/api/model")
def model_info():
    checkpoint = CHECKPOINTS / "latest.pt"
    if not checkpoint.exists():
        return {"trained": False, "layers": [{"name": "Token embedding", "type": "Embedding", "shape": "vocab × 64"}, {"name": "Sequence core", "type": "GRU", "shape": "64 → hidden"}, {"name": "Normalization", "type": "LayerNorm", "shape": "hidden"}, {"name": "Output head", "type": "Linear", "shape": "hidden → vocab"}]}
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = CharGRU(len(saved["alphabet"]), saved["hidden_size"])
    model.load_state_dict(saved["model"])
    return {"trained": True, "epoch": saved["epoch"], "vocab_size": len(saved["alphabet"]), "parameters": sum(p.numel() for p in model.parameters()), "layers": [{"name": "Token embedding", "type": "Embedding", "shape": f'{len(saved["alphabet"])} × 64'}, {"name": "Sequence core", "type": "GRU", "shape": f'64 → {saved["hidden_size"]}'}, {"name": "Normalization", "type": "LayerNorm", "shape": str(saved["hidden_size"])}, {"name": "Output head", "type": "Linear", "shape": f'{saved["hidden_size"]} → {len(saved["alphabet"])}'}]}


# Serve the workbench from the API origin. This avoids cross-origin browser
# requests between separate Codespaces forwarded ports (8080 -> 8000).
app.mount("/", StaticFiles(directory=ROOT.parent / "frontend", html=True), name="frontend")
