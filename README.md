# NEUROFORGE

A standalone, inspectable data-ingestion and neural-training workspace. NEUROFORGE is an independent repository and is not part of Plitz Gaming.

## Start the whole workspace

In a GitHub Codespace terminal, from the repository root, run:

```bash
bash scripts/dev.sh
```

The launcher creates the backend virtual environment if needed, installs Python requirements, and starts FastAPI on port **8000**. FastAPI serves both the API and the frontend from the same origin. In the Codespaces **Ports** tab, open port **8000** and visit its forwarded URL. Port 8080 is not used. You do not need to configure a separate frontend server.

For a local machine, the same command opens the workbench at `http://127.0.0.1:8000/`. Stop the server with Ctrl+C.

- Workbench: `/`
- Health check: `/api/health`
- API documentation: `/docs`

## What this implementation provides

- Upload PDF, TXT, Markdown, CSV, JSON, and JSONL files.
- Extract and inspect text before accepting it into a local corpus.
- OCR scanned PDF pages when the Tesseract system executable is installed.
- Track dataset provenance and document counts.
- Train a real character-level GRU language model with PyTorch on the accepted corpus.
- Inspect the model's actual layer dimensions in a visual neural-topology view.
- Monitor training status, epoch loss, and compute device.
- Save resumable checkpoints after completed epochs.
- Restore monitoring of an active run when the dashboard is refreshed.

## Important training note

This version trains a next-character language model over accepted text. It is a genuine training loop, but it is not yet an instruction-tuning/SFT pipeline, a 4B model trainer, or a distributed GPU orchestration system. The network drawing samples representative neurons and connections for readability; layer types and dimensions come from the backend model definition. Training loss alone does not prove scientific understanding or generalization. Keep held-out evaluation data separate.

## Project layout

- `frontend/` — corpus ingestion, visual model inspector, training controls, and telemetry.
- `backend/` — FastAPI ingestion API and PyTorch trainer.
- `scripts/dev.sh` — one-command development launcher.
- `backend/data/` — local extracted corpus (created at runtime).
- `backend/checkpoints/` — resumable model checkpoints (created at runtime).

## Safety and data handling

Uploaded documents are processed by the local backend and stored under `backend/data/`. Do not expose the API to the public internet without authentication, upload limits, and a deployment security review.
