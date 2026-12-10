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

## Generate replies and tune on OpenHermes

Run this terminal workflow from the repository root on a Linux x86-64 CPU Codespace. It uses [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) for generative multi-turn chat and [OpenHermes 2.5](https://huggingface.co/datasets/teknium/OpenHermes-2.5) for supervised fine-tuning.

```bash
bash scripts/openhermes-chat.sh chat
```

Ask a question, then ask a follow-up. Enter `/exit` to return to the shell. The first launch downloads a CPU PyTorch environment, tokenizer and model weights. Allow several GB of disk space. The model runs locally after loading. The web dashboard continues to use the CharGRU. To get a single answer, add `--prompt 'Why does ice float?'`.

```bash
bash scripts/openhermes-chat.sh train
bash scripts/openhermes-chat.sh chat
```

Training fetches bounded pages from the Hugging Face dataset viewer, preserves conversation turns, masks the user/system tokens, and learns low-rank adjustments to the attention layers. The CPU pilot takes one optimizer step for each of 24 training conversations and measures assistant-token loss on eight held-out conversations. Short complete replies are favored by its 384-token training window. The base model is already instruction tuned; this pilot tests the effect of an additional small adapter.

The console prints actual baseline and tuned responses for three fixed prompts, including a follow-up that checks conversation memory. Inspect them for relevance, correctness, and instruction following. The run saves a complete adapter, the base revision, both exact data splits, and `report.json` in `experiments/openhermes/runs/default/`. Chat automatically uses the adapter if its held-out loss is lower than the baseline. That is a selection heuristic; review the example answers too. Compare explicitly with `chat --weights base` and `chat --weights adapter`.

The GitHub OpenHermes integration run also provides the tested adapter and report as the `neuroforge-openhermes-pilot` artifact. Download and extract it into `experiments/openhermes/runs/github-pilot` (the directory should contain `report.json` and `adapter/`). Run `bash scripts/openhermes-chat.sh chat --run experiments/openhermes/runs/github-pilot` to reuse those weights. Specify `--weights adapter` to force the tuned weights. To allow a longer answer in chat, set `--max-new-tokens 384`.

For a larger run, use `train --examples 128 --heldout 24 --run experiments/openhermes/runs/pilot-128` and pass the same `--run` to chat. Each run uses a fresh output directory. The dataset's public train split supplies both local partitions; the held-out set measures this tuning run and cannot establish that the pretrained base never encountered those examples.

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

The web workbench trains a next-character language model over accepted text. It is a genuine training loop, but the workbench itself is not an instruction-tuning/SFT pipeline, a 4B model trainer, or a distributed GPU orchestration system. The network drawing samples representative neurons and connections for readability; layer types and dimensions come from the backend model definition. Training loss alone does not prove scientific understanding or generalization. Keep held-out evaluation data separate.

## Project layout

- `frontend/` — corpus ingestion, visual model inspector, training controls, and telemetry.
- `backend/` — FastAPI ingestion API and PyTorch trainer.
- `scripts/dev.sh` — one-command development launcher.
- `backend/data/` — local extracted corpus (created at runtime).
- `backend/checkpoints/` — resumable model checkpoints (created at runtime).

## Safety and data handling

Uploaded documents are processed by the local backend and stored under `backend/data/`. Do not expose the API to the public internet without authentication, upload limits, and a deployment security review.
