from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import pypdfium2 as pdfium
import pytesseract
import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DOCS = DATA / "documents"
CHECKPOINTS = ROOT / "checkpoints"
INCOMING = DATA / "incoming"
for folder in (DOCS, CHECKPOINTS, INCOMING):
    folder.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="NEUROFORGE API", version="0.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

runs: dict[str, dict[str, Any]] = {}
run_lock = threading.Lock()
ALLOWED = {".txt", ".md", ".csv", ".json", ".jsonl", ".pdf"}
MAX_UPLOAD = int(os.getenv("NEUROFORGE_MAX_UPLOAD_BYTES", str(1024 * 1024 * 1024)))
UPLOAD_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def _resolve_upload_path(upload_id: str) -> Path:
    if not UPLOAD_ID_RE.fullmatch(upload_id):
        raise HTTPException(400, "Invalid upload_id")
    matches = [p for p in INCOMING.iterdir() if p.is_file() and p.stem == upload_id]
    if len(matches) != 1:
        raise HTTPException(404, "Upload session not found")
    return matches[0]


def extract_pdf_text(path: Path) -> str:
    reader = PdfReader(str(path), strict=False)
    needs_ocr = []
    pages: list[str] = []
    for index, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        pages.append(text)
        if not text:
            needs_ocr.append(index)
    if needs_ocr and not shutil.which("tesseract"):
        raise RuntimeError(
            f"{len(needs_ocr)} scanned page(s) need OCR. Install it in Codespaces with: "
            "sudo apt-get update && sudo apt-get install -y tesseract-ocr"
        )
    if needs_ocr:
        pdf = pdfium.PdfDocument(str(path))
        for index in needs_ocr:
            bitmap = pdf[index].render(scale=2.0)
            pages[index] = pytesseract.image_to_string(bitmap.to_pil(), lang="eng").strip()
    return "\n\n".join(f"[Page {i + 1}]\n{value}" for i, value in enumerate(pages) if value)


def extract_text(name: str, path: Path) -> str:
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        return extract_pdf_text(path)
    decoded = path.read_text(encoding="utf-8-sig")
    if suffix in {".txt", ".md"}:
        return decoded
    if suffix == ".csv":
        rows = list(csv.reader(io.StringIO(decoded)))
        return "\n".join(" | ".join(cell.strip() for cell in row) for row in rows)
    if suffix == ".json":
        return json.dumps(json.loads(decoded), ensure_ascii=False, indent=2)
    if suffix == ".jsonl":
        lines = [json.loads(line) for line in decoded.splitlines() if line.strip()]
        return "\n".join(json.dumps(item, ensure_ascii=False) for item in lines)
    raise ValueError("Unsupported file type")


def store_document(filename: str, path: Path) -> dict[str, Any]:
    text = extract_text(filename, path).strip()
    if not text:
        raise ValueError(
            "No text could be extracted from this PDF. It may be blank, encrypted, or require a different OCR language."
        )
    doc_id = uuid.uuid4().hex[:12]
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    record = {
        "id": doc_id,
        "filename": filename,
        "characters": len(text),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sha256": digest.hexdigest(),
        "text": text,
    }
    (DOCS / f"{doc_id}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    return {
        "document": {k: record[k] for k in ("id", "filename", "characters", "created_at", "sha256")},
        "preview": text[:1600],
        "truncated": len(text) > 1600,
    }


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
    return {
        "ok": True,
        "name": "NEUROFORGE",
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    filename = Path(file.filename or "upload.txt").name
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(415, f"Supported formats: {', '.join(sorted(ALLOWED))}")
    temp = INCOMING / f"{uuid.uuid4().hex}{suffix}"
    size = 0
    try:
        with temp.open("wb") as out:
            while block := await file.read(1024 * 1024):
                size += len(block)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, f"File exceeds NEUROFORGE_MAX_UPLOAD_BYTES ({MAX_UPLOAD} bytes)")
                out.write(block)
        return store_document(filename, temp)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f"Could not extract document: {exc}") from exc
    finally:
        temp.unlink(missing_ok=True)


@app.post("/api/uploads/init")
async def init_chunked_upload(payload: dict):
    filename = Path(str(payload.get("filename") or "book.pdf")).name
    suffix = Path(filename).suffix.lower()
    size = int(payload.get("size") or 0)
    if suffix not in ALLOWED:
        raise HTTPException(415, f"Supported formats: {', '.join(sorted(ALLOWED))}")
    if size <= 0 or size > MAX_UPLOAD:
        raise HTTPException(413, f"Upload size must be between 1 byte and {MAX_UPLOAD} bytes")
    upload_id = uuid.uuid4().hex
    path = INCOMING / f"{upload_id}{suffix}"
    path.touch()
    return {"upload_id": upload_id, "filename": filename, "size": size, "chunk_bytes": 5 * 1024 * 1024}


@app.put("/api/uploads/{upload_id}/chunk")
async def append_upload_chunk(upload_id: str, request: Request, offset: int):
    path = _resolve_upload_path(upload_id)
    current = path.stat().st_size
    if offset != current:
        raise HTTPException(409, f"Chunk offset mismatch; server expects {current}")
    body = await request.body()
    if not body or current + len(body) > MAX_UPLOAD:
        raise HTTPException(413, "Chunk is empty or upload exceeds configured maximum")
    with path.open("ab") as out:
        out.write(body)
    return {"received": path.stat().st_size}


@app.post("/api/uploads/{upload_id}/complete")
async def complete_chunked_upload(upload_id: str, payload: dict):
    path = _resolve_upload_path(upload_id)
    filename = Path(str(payload.get("filename") or ("book" + path.suffix))).name
    expected = int(payload.get("size") or 0)
    if path.stat().st_size != expected:
        raise HTTPException(409, f"Upload incomplete: received {path.stat().st_size} of {expected} bytes")
    try:
        return store_document(filename, path)
    except Exception as exc:
        raise HTTPException(422, f"Could not extract document: {exc}") from exc
    finally:
        path.unlink(missing_ok=True)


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
    return {
        "document": {k: item[k] for k in ("id", "filename", "characters", "created_at", "sha256")},
        "text": item["text"],
    }


class TrainRequest(BaseModel):
    epochs: int = Field(default=10, ge=1, le=1000)
    sequence_length: int = Field(default=128, ge=16, le=512)
    hidden_size: int = Field(default=128, ge=32, le=512)
    learning_rate: float = Field(default=0.001, gt=0, le=0.1)
    resume: bool = True
    stride: int | None = Field(default=None, ge=1, le=512)
    max_steps_per_epoch: int = Field(default=200, ge=1, le=10000)
    trace_every: int = Field(default=10, ge=1, le=500)
    val_split: float = Field(default=0.1, ge=0.0, le=0.5)


class GenerateRequest(BaseModel):
    prompt: str = ""
    max_new_tokens: int = Field(default=200, ge=1, le=2000)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=40)
    max_new_tokens: int = Field(default=300, ge=1, le=1000)
    temperature: float = Field(default=0.7, ge=0.05, le=2.0)
    top_k: int = Field(default=40, ge=0, le=1000)


class CharGRU(torch.nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, 64)
        self.gru = torch.nn.GRU(64, hidden_size, batch_first=True)
        self.norm = torch.nn.LayerNorm(hidden_size)
        self.head = torch.nn.Linear(hidden_size, vocab_size)

    def forward(self, x, return_trace: bool = False):
        embedded = self.embedding(x)
        recurrent, hidden = self.gru(embedded)
        normalized = self.norm(recurrent)
        logits = self.head(normalized)
        if not return_trace:
            return logits

        def sample(vector, count=7):
            flat = vector.detach().float().reshape(-1)
            indexes = torch.linspace(0, flat.numel() - 1, min(count, flat.numel()), device=flat.device).long()
            return flat[indexes].cpu().tolist()

        trace = {
            "layers": [
                {"name": "Token embedding", "values": sample(embedded[0, -1]), "mean_abs": float(embedded.detach().abs().mean().cpu())},
                {"name": "GRU hidden state", "values": sample(hidden[-1, 0]), "mean_abs": float(hidden.detach().abs().mean().cpu())},
                {"name": "Layer normalization", "values": sample(normalized[0, -1]), "mean_abs": float(normalized.detach().abs().mean().cpu())},
                {"name": "Output logits", "values": sample(logits[0, -1]), "mean_abs": float(logits.detach().abs().mean().cpu())},
            ],
            "input_token_ids": x[0, -8:].detach().cpu().tolist(),
            "predicted_token_id": int(logits[0, -1].argmax().detach().cpu()),
        }
        return logits, trace


def _window_starts(length: int, seq_len: int, stride: int) -> torch.Tensor:
    limit = length - seq_len - 1
    if limit <= 0:
        return torch.tensor([0], dtype=torch.long)
    return torch.arange(0, limit, stride, dtype=torch.long)


def _evaluate_loss(
    model: CharGRU,
    val_encoded: torch.Tensor,
    vocab_size: int,
    seq_len: int,
    stride: int,
    device: torch.device,
    max_batches: int = 32,
) -> float | None:
    if len(val_encoded) < seq_len + 2:
        return None
    starts = _window_starts(len(val_encoded), seq_len, stride)
    model.eval()
    total_loss = 0.0
    batches = 0
    with torch.no_grad():
        for offset in range(0, len(starts), 32):
            if batches >= max_batches:
                break
            indices = starts[offset : offset + 32]
            if len(indices) == 0:
                continue
            x = torch.stack([val_encoded[i : i + seq_len] for i in indices]).to(device)
            y = torch.stack([val_encoded[i + 1 : i + seq_len + 1] for i in indices]).to(device)
            logits = model(x, return_trace=False)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
            total_loss += float(loss.detach().cpu())
            batches += 1
    model.train()
    return total_loss / max(1, batches) if batches > 0 else None


def train_worker(run_id: str, cfg: TrainRequest):
    def update(**values):
        with run_lock:
            runs[run_id].update(values)

    try:
        docs = [json.loads(p.read_text(encoding="utf-8"))["text"] for p in sorted(DOCS.glob("*.json"))]
        corpus = "\n\n".join(docs)
        if len(corpus) < cfg.sequence_length + 2:
            raise RuntimeError(f"Need at least {cfg.sequence_length + 2} characters; currently have {len(corpus)}")

        alphabet = sorted(set(corpus))
        stoi = {ch: i for i, ch in enumerate(alphabet)}
        encoded = torch.tensor([stoi[ch] for ch in corpus], dtype=torch.long)

        val_len = int(len(encoded) * cfg.val_split)
        if val_len >= cfg.sequence_length + 2 and (len(encoded) - val_len) >= cfg.sequence_length + 2:
            train_encoded = encoded[:-val_len]
            val_encoded = encoded[-val_len:]
        else:
            train_encoded = encoded
            val_encoded = torch.empty(0, dtype=torch.long)

        stride = cfg.stride or max(1, cfg.sequence_length // 2)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = CharGRU(len(alphabet), cfg.hidden_size).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)

        start_epoch = 0
        resume_status = "fresh"
        checkpoint = CHECKPOINTS / "latest.pt"
        if cfg.resume and checkpoint.exists():
            saved = torch.load(checkpoint, map_location=device, weights_only=False)
            if saved.get("alphabet") == alphabet and saved.get("hidden_size") == cfg.hidden_size:
                model.load_state_dict(saved["model"])
                optimizer.load_state_dict(saved["optimizer"])
                start_epoch = int(saved.get("epoch", 0))
                resume_status = f"resumed from epoch {start_epoch}"
            else:
                shutil.copy2(checkpoint, CHECKPOINTS / "latest.prev.pt")
                resume_status = "reset: alphabet or hidden_size changed (previous checkpoint backed up to latest.prev.pt)"

        model.train()
        update(
            status="running",
            device=str(device),
            vocab_size=len(alphabet),
            parameters=sum(p.numel() for p in model.parameters()),
            corpus_characters=len(corpus),
            train_characters=len(train_encoded),
            val_characters=len(val_encoded),
            stride=stride,
            resume_status=resume_status,
            started_at=datetime.now(timezone.utc).isoformat(),
        )

        all_starts = _window_starts(len(train_encoded), cfg.sequence_length, stride)
        for epoch in range(start_epoch, start_epoch + cfg.epochs):
            with run_lock:
                if runs[run_id].get("stop"):
                    update(status="stopped", epoch=epoch, message="Stopped by user")
                    return

            perm = torch.randperm(len(all_starts))
            order = all_starts[perm]
            max_samples = cfg.max_steps_per_epoch * 32
            if len(order) > max_samples:
                order = order[:max_samples]

            steps_per_epoch = max(1, (len(order) + 31) // 32)
            total_loss = 0.0
            batches = 0

            for offset in range(0, len(order), 32):
                step = int(offset // 32 + 1)
                indices = order[offset : offset + 32]
                if len(indices) == 0:
                    continue
                x = torch.stack([train_encoded[i : i + cfg.sequence_length] for i in indices]).to(device)
                y = torch.stack([train_encoded[i + 1 : i + cfg.sequence_length + 1] for i in indices]).to(device)

                optimizer.zero_grad(set_to_none=True)
                should_trace = step == 1 or step == steps_per_epoch or (step % cfg.trace_every == 0)
                if should_trace:
                    logits, trace = model(x, return_trace=True)
                else:
                    logits = model(x, return_trace=False)
                    trace = None

                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, len(alphabet)), y.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                loss_val = float(loss.detach().cpu())
                total_loss += loss_val
                batches += 1

                if trace is not None:
                    trace.update(
                        {
                            "step": step,
                            "steps_per_epoch": steps_per_epoch,
                            "loss": loss_val,
                            "activation_note": "Sampled activations from the first sequence in the current training batch.",
                        }
                    )
                    update(trace=trace, step=step, steps_per_epoch=steps_per_epoch, batch_loss=loss_val)

            mean_loss = total_loss / max(1, batches)
            val_loss = _evaluate_loss(model, val_encoded, len(alphabet), cfg.sequence_length, stride, device)

            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch + 1,
                    "alphabet": alphabet,
                    "hidden_size": cfg.hidden_size,
                    "sequence_length": cfg.sequence_length,
                },
                checkpoint,
            )
            with run_lock:
                runs[run_id]["history"].append(mean_loss)
                if val_loss is not None:
                    runs[run_id]["val_history"].append(val_loss)
                runs[run_id].update(
                    epoch=epoch + 1,
                    loss=mean_loss,
                    val_loss=val_loss,
                    checkpoint=str(checkpoint),
                )

        update(
            status="completed",
            finished_at=datetime.now(timezone.utc).isoformat(),
            message="Training finished; latest checkpoint saved.",
        )
    except Exception as exc:
        update(status="failed", error=str(exc))


@app.post("/api/train")
def start_training(cfg: TrainRequest):
    with run_lock:
        if any(r.get("status") == "running" for r in runs.values()):
            raise HTTPException(409, "A training run is already active")
        run_id = uuid.uuid4().hex[:10]
        runs[run_id] = {
            "id": run_id,
            "status": "queued",
            "epoch": 0,
            "loss": None,
            "val_loss": None,
            "history": [],
            "val_history": [],
            "stop": False,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    threading.Thread(target=train_worker, args=(run_id, cfg), daemon=True).start()
    return {"run_id": run_id, "status": "queued"}


@app.post("/api/generate")
def generate_text(req: GenerateRequest):
    checkpoint = CHECKPOINTS / "latest.pt"
    if not checkpoint.exists():
        raise HTTPException(404, "No trained checkpoint found. Run training first.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    alphabet: list[str] = saved["alphabet"]
    stoi = {ch: i for i, ch in enumerate(alphabet)}
    itos = {i: ch for i, ch in enumerate(alphabet)}

    model = CharGRU(len(alphabet), saved["hidden_size"]).to(device)
    model.load_state_dict(saved["model"])
    model.eval()

    prompt_ids = [stoi[ch] for ch in req.prompt if ch in stoi]
    if not prompt_ids:
        prompt_ids = [0]

    seq_len = int(saved.get("sequence_length", 128))
    context = list(prompt_ids)
    generated_chars: list[str] = []

    with torch.no_grad():
        for _ in range(req.max_new_tokens):
            x = torch.tensor([context[-seq_len:]], dtype=torch.long, device=device)
            logits = model(x, return_trace=False)[0, -1] / req.temperature
            probs = torch.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())
            context.append(next_id)
            generated_chars.append(itos[next_id])

    generated = "".join(generated_chars)
    return {
        "prompt": req.prompt,
        "generated": generated,
        "text": req.prompt + generated,
        "epoch": saved.get("epoch"),
    }


CHAT_STOPS = ("<|im_end|>", "<|im_start|>")
CHAT_PROMPT_CHARS = 2000
_model_cache: dict[str, Any] = {}


def _load_checkpoint_model(device: torch.device) -> tuple[CharGRU, dict[str, Any]]:
    checkpoint = CHECKPOINTS / "latest.pt"
    if not checkpoint.exists():
        raise HTTPException(404, "No trained checkpoint found. Run training first.")
    stamp = (str(checkpoint), checkpoint.stat().st_mtime_ns, str(device))
    cached = _model_cache.get("entry")
    if cached and cached[0] == stamp:
        return cached[1], cached[2]
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model = CharGRU(len(saved["alphabet"]), saved["hidden_size"]).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    meta = {"alphabet": saved["alphabet"], "epoch": saved.get("epoch"), "hidden_size": saved["hidden_size"]}
    _model_cache["entry"] = (stamp, model, meta)
    return model, meta


def build_chat_prompt(messages: list[ChatMessage]) -> str:
    turns = "".join(f"<|im_start|>{m.role}\n{m.content.strip()}<|im_end|>\n" for m in messages)
    return (turns + "<|im_start|>assistant\n")[-CHAT_PROMPT_CHARS:]


@app.post("/api/chat")
def chat(req: ChatRequest):
    if req.messages[-1].role != "user":
        raise HTTPException(400, "The last message must come from the user")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = _load_checkpoint_model(device)
    stoi = {ch: i for i, ch in enumerate(meta["alphabet"])}
    itos = meta["alphabet"]

    prompt = build_chat_prompt(req.messages)
    prompt_ids = [stoi[ch] for ch in prompt if ch in stoi]
    if not prompt_ids:
        raise HTTPException(400, "None of the prompt characters are in the model's alphabet")

    generated = ""
    finished = False
    with torch.inference_mode():
        embedded = model.embedding(torch.tensor([prompt_ids], device=device))
        output, hidden = model.gru(embedded)
        logits = model.head(model.norm(output[:, -1]))[0]
        for _ in range(req.max_new_tokens):
            scaled = logits / req.temperature
            if 0 < req.top_k < scaled.numel():
                cutoff = torch.topk(scaled, req.top_k).values[-1]
                scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
            next_id = int(torch.multinomial(torch.softmax(scaled, dim=-1), 1).item())
            generated += itos[next_id]
            stop = next((s for s in CHAT_STOPS if generated.endswith(s)), None)
            if stop:
                generated = generated[: -len(stop)]
                finished = True
                break
            output, hidden = model.gru(model.embedding(torch.tensor([[next_id]], device=device)), hidden)
            logits = model.head(model.norm(output[:, -1]))[0]

    return {
        "reply": generated.strip(),
        "finished": finished,
        "epoch": meta["epoch"],
        "dropped_prompt_characters": len(prompt) - len(prompt_ids),
    }


@app.get("/api/runs")
def list_runs():
    with run_lock:
        return {
            "runs": [
                {k: v for k, v in r.items() if k != "stop" and k != "history_append"}
                | {"history": r.get("history", []), "val_history": r.get("val_history", [])}
                for r in runs.values()
            ]
        }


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
        return {
            "trained": False,
            "layers": [
                {"name": "Token embedding", "type": "Embedding", "shape": "vocab × 64"},
                {"name": "Sequence core", "type": "GRU", "shape": "64 → hidden"},
                {"name": "Normalization", "type": "LayerNorm", "shape": "hidden"},
                {"name": "Output head", "type": "Linear", "shape": "hidden → vocab"},
            ],
        }
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = CharGRU(len(saved["alphabet"]), saved["hidden_size"])
    model.load_state_dict(saved["model"])
    return {
        "trained": True,
        "epoch": saved["epoch"],
        "vocab_size": len(saved["alphabet"]),
        "parameters": sum(p.numel() for p in model.parameters()),
        "layers": [
            {"name": "Token embedding", "type": "Embedding", "shape": f'{len(saved["alphabet"])} × 64'},
            {"name": "Sequence core", "type": "GRU", "shape": f'64 → {saved["hidden_size"]}'},
            {"name": "Normalization", "type": "LayerNorm", "shape": str(saved["hidden_size"])},
            {"name": "Output head", "type": "Linear", "shape": f'{saved["hidden_size"]} → {len(saved["alphabet"])}'},
        ],
    }


app.mount("/", StaticFiles(directory=ROOT.parent / "frontend", html=True), name="frontend")
