# NEUROFORGE

A standalone, inspectable data-ingestion and neural-training workspace. NEUROFORGE is an independent repository and is not part of Plitz Gaming.

## Start the whole workspace

In a GitHub Codespace terminal, from the repository root, run:

```bash
bash scripts/dev.sh
```

This single command creates the backend virtual environment if needed, installs the Python requirements, starts the FastAPI backend on port 8000, and serves the frontend on port 8080. Keep this terminal running. In the Codespaces **Ports** tab, open port 8080; the dashboard detects the matching forwarded port 8000 automatically. You no longer need to paste a backend URL or click Connect.

For a local machine, the same command works with Python 3.10+ and opens the dashboard at `http://127.0.0.1:8080`. Stop both services with Ctrl+C.

The backend API documentation is available at `/docs` on port 8000. A root-page 404 on the API port is expected; use `/docs` or `/api/health`.

## What this first implementation provides

- Upload PDF, TXT, Markdown, CSV, JSON, and JSONL files.
- Extract and inspect text before accepting it into a local corpus.
- Track dataset provenance and document counts.
- Train a real character-level GRU language model with PyTorch on the accepted corpus.
- Stream training metrics to the dashboard, inspect model structure, and save resumable checkpoints.
- Keep training runs and datasets local to the server process.

## Important training note

Uploading a document does not automatically create high-quality instruction/answer pairs. This starter trains a next-character language model over accepted text. It is a genuine training loop, but it is not yet an SFT pipeline, a 4B model trainer, or a distributed GPU orchestration system. Review data before training, keep evaluation data separate, and do not treat falling training loss as proof of generalization.

## Project layout

- `frontend/` — upload, corpus review, network view, and live training dashboard.
- `backend/` — FastAPI ingestion API and PyTorch trainer.
- `scripts/dev.sh` — one-command development launcher.
- `backend/data/` — local extracted corpus (created at runtime).
- `backend/checkpoints/` — resumable model checkpoints (created at runtime).

## Safety and data handling

Uploaded documents are processed by the local backend and stored under `backend/data/`. Do not expose the API to the public internet without authentication, upload limits, and a deployment security review.
