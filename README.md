# NEUROFORGE

A standalone, inspectable data-ingestion and neural-training workspace. NEUROFORGE is an independent repository and is not part of Plitz Gaming.

## What this first implementation provides

- Upload PDF, TXT, Markdown, CSV, JSON, and JSONL files.
- Extract and inspect text before accepting it into a local corpus.
- Track dataset provenance and document counts.
- Train a real character-level GRU language model with PyTorch on the accepted corpus.
- Stream training metrics to the dashboard, inspect model structure, and save resumable checkpoints.
- Keep training runs and datasets local to the server process.

## Quick start

Python 3.10+ is recommended.

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

Then open `frontend/index.html` in a browser, or serve the frontend:

```bash
python -m http.server 8080 --directory frontend
```

Set the API URL in the dashboard if the backend is not at `http://127.0.0.1:8000`.

## Important training note

Uploading a document does not automatically create high-quality instruction/answer pairs. This starter trains a next-character language model over accepted text. It is a genuine training loop, but it is not yet an SFT pipeline, a 4B model trainer, or a distributed GPU orchestration system. Review data before training, keep evaluation data separate, and do not treat falling training loss as proof of generalization.

## Project layout

- `frontend/` — upload, corpus review, network view, and live training dashboard.
- `backend/` — FastAPI ingestion API and PyTorch trainer.
- `data/` — local extracted corpus and dataset metadata (created at runtime).
- `checkpoints/` — resumable model checkpoints (created at runtime).

## Safety and data handling

Uploaded documents are processed by the local backend and stored under `backend/data/`. Do not expose the API to the public internet without authentication, upload limits, and a deployment security review.
