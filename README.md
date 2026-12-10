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

## Test the 4D reply graph in Codespaces

From the repository root:

```bash
bash scripts/test-reply-graph.sh
```

The CPU benchmark prints held-out accuracy per training seed and saves a timestamped JSON report in the current directory. It reuses NumPy if available or installs it in a separate cache environment. No running server or GPU is required. A short installation check is `bash scripts/test-reply-graph.sh --steps 3 --seeds 1 --graphs 1`. Use the full defaults for a comparison.

Both arms use the same new 34,506-parameter fixed-reply classifier: signed word and character-trigram hashing into 512 features, a 512-to-64 projection plus bias (32,832 parameters), 64 site/port-specific 4×4 link maps shared over two tanh rounds (1,024), and a 64-to-10 reply head plus bias (650). Its dimensions match the reported lattice run. Its update equation and fixed ten-reply corpus are newly implemented for this experiment. The existing GRU trainer and its checkpoints are independent.

- **Paired experiment:** 16 sites with four distinct neighbors per site. Each control rewires the lattice by swapping endpoints within four port matchings, retaining connectivity, degree, and port count. Requiring a triangle excludes relabeled hypercubes; the benchmark samples this specific family of controls.
- **Training budget:** five initialization seeds, three fixed rewired graphs crossed with each seed, and 200 Adam steps of batch size 32 per model. Within each seed every graph uses identical initial tensors, data encoding, minibatch sequence, optimizer settings, update rule and readout. The lattice is trained once per seed and compared with the average of its three controls.
- **Evaluation:** 80 authored training phrasings and 40 separately authored test phrasings across ten balanced intents. Test prompts are used only after the final update. Accuracy measures selection of the intended reply. Each report includes the dataset and hash, graph ports, starting-weight and batch hashes, predictions, losses, per-seed differences and summary. Predictions are zero-based reply indices in dataset order, with examples grouped by reply in each split.
- **Scope:** the same 40 test prompts recur across seeds; the 15 comparisons are not independent test sets. The dense input projection can distribute language features across sites without preserving input locality. Results describe this classifier on this split, not general language ability.

Supply a fresh split using `--data path/to/replies.json` with the same schema as [the included dataset](experiments/reply_graph/replies.json). Use `--help` for seed, budget, and output options. To run the protocol and gradient checks, use a Python environment with NumPy and run `python -m unittest discover -s experiments/reply_graph`.

## Ingest OpenHermes-2.5

```bash
cd backend && .venv/bin/python openhermes.py --train-examples 4000 --test-examples 200
```

This downloads the dataset's Parquet conversion once (about 800 MB, cached in `backend/data/hf_cache/`), scans all 1,001,551 rows, and draws a seeded sample. Conversations are rendered as ChatML text. The sample is stored as one corpus document, so it appears in the workbench and is used by `/api/train` together with the other accepted documents. Re-running replaces the previous OpenHermes document.

- **Held-out split:** prompts are split by hash before sampling (about 1% go to test), and identical prompts are collapsed, so no exact prompt appears in both sets. Test text goes to `backend/data/heldout/openhermes_test.txt` and is never added to the corpus. Near-duplicate prompts can still cross the split.
- **Filters:** conversations over `--max-chars` (4000) and, by default, those with non-ASCII characters (`--allow-non-ascii` to keep them) are skipped. Counts and the source mix are recorded in the document's `source` field.
- **Evaluate:** `cd backend && .venv/bin/python evaluate_heldout.py data/heldout/openhermes_test.txt` writes `evaluation/openhermes_test-report.json`.
- **Training note:** the trainer is still the character-level GRU. It learns the ChatML surface form, not instruction following.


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
