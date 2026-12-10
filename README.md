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

## Train a conversational language model from scratch

This CPU terminal experiment fits **its own byte-level BPE tokenizer** on OpenHermes training messages, randomly initializes **every model parameter**, and optimizes next-token prediction over conversations marked with user, system, assistant, and end-of-turn IDs. The web workbench's CharGRU remains a separate model.

```bash
bash scripts/openhermes-chat.sh train
bash scripts/openhermes-chat.sh chat
```

The first run fetches public conversation pages from [teknium/OpenHermes-2.5](https://huggingface.co/datasets/teknium/OpenHermes-2.5) and installs a CPU PyTorch environment. All model and tokenizer construction happens locally. Default pilot: 1,024 training conversations, 48 held out by normalized user prompt, 600 updates, eight 128-token windows per update (614,400 next-token targets including repetitions). The four-layer causal transformer uses width 128, four heads, learned positions, and a tied embedding/output matrix. Conversations are packed with explicit boundary tokens in each split. Both user and assistant text teach the model language. Reported validation loss scores only assistant content and reply endings. This small pilot measures learning and displays raw greedy responses; its usefulness for chat must be judged from those responses.

Results are saved under `experiments/openhermes/runs/scratch`. The checkpoint includes model weights, optimizer, minibatch generator state, and corpus/tokenizer fingerprints. The trainer atomically saves every 50 updates and at the last update. To add 2,000 updates on the same split:

```bash
bash scripts/openhermes-chat.sh train --resume --steps 2000
```

For a fresh larger dataset and training budget, use `train --examples 10000 --heldout 256 --steps 10000 --run experiments/openhermes/runs/larger`. All chat, train and resume commands accept the same `--run` directory. The Codespace pilot samples the public dataset; these counts do not cover its entire contents.

The **Train NeuroForge from scratch** Actions run publishes a **neuroforge-from-scratch** artifact containing the complete checkpoint, tokenizer, and before/after report. Extract it into the default run directory to chat or resume. A downloaded run reconstructs and verifies the original split when resumed. In chat enter `/reset` or `/exit`, or use `chat --prompt 'Explain rain in one sentence.'` for a single reply. Run `bash scripts/openhermes-chat.sh test` for causal masking, tokenizer, and checkpoint regression checks.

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
