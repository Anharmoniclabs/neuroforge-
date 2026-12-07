# NEUROFORGE roadmap

## v0.1 — ingestion and first real training loop
- [x] File upload and extraction for PDF/TXT/MD/CSV/JSON/JSONL
- [x] Corpus inventory and text preview
- [x] PyTorch GRU language-model training
- [x] Live epoch-loss telemetry
- [x] Checkpoint save and compatible resume
- [x] Model architecture inspection

## v0.2 — data quality and evaluation
- [ ] Dataset editor, document deletion, deduplication and provenance view
- [ ] Train/validation split with a fixed held-out set
- [ ] Perplexity and sample-generation evaluation
- [ ] Data format adapters for continued pretraining and supervised fine-tuning
- [ ] Replay buffer and explicit anti-forgetting evaluation gates

## v0.3 — scalable training
- [ ] Hugging Face model and tokenizer adapters
- [ ] CUDA mixed precision and gradient accumulation
- [ ] Training queue, cancellation and durable run history
- [ ] Checkpoint browser and rollback
- [ ] Experiment comparison and exportable reports

## Design constraints
1. Never display fabricated metrics or pretend an upload trained a model.
2. Keep source files and extracted text traceable to their origin.
3. Keep evaluation examples separate from training data.
4. Make training objective, model, tokenizer, hardware and checkpoint state visible.
5. A continuous-training loop must have stopping conditions, checkpointing and regression checks.
