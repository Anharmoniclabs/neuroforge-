import time
import pytest
from fastapi.testclient import TestClient

import app as app_module

client = TestClient(app_module.app)


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    docs = tmp_path / "documents"
    checkpoints = tmp_path / "checkpoints"
    incoming = tmp_path / "incoming"
    for folder in (docs, checkpoints, incoming):
        folder.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(app_module, "DOCS", docs)
    monkeypatch.setattr(app_module, "CHECKPOINTS", checkpoints)
    monkeypatch.setattr(app_module, "INCOMING", incoming)
    with app_module.run_lock:
        app_module.runs.clear()


def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["name"] == "NEUROFORGE"


def test_upload_text_and_list_dataset():
    response = client.post(
        "/api/upload",
        files={"file": ("sample.txt", b"Neuroforge test corpus.", "text/plain")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["document"]["filename"] == "sample.txt"
    assert body["document"]["characters"] == len("Neuroforge test corpus.")
    assert "Neuroforge test corpus." in body["preview"]

    datasets = client.get("/api/datasets")
    assert datasets.status_code == 200
    assert datasets.json()["count"] == 1


def test_reject_unsupported_file():
    response = client.post(
        "/api/upload",
        files={"file": ("sample.exe", b"not allowed", "application/octet-stream")},
    )
    assert response.status_code == 415


def test_chunked_upload_and_invalid_id_rejected():
    bad = client.put("/api/uploads/..*/chunk?offset=0", content=b"abc")
    assert bad.status_code == 400

    payload = b"Chunked upload corpus content for Neuroforge."
    init = client.post("/api/uploads/init", json={"filename": "chunked.txt", "size": len(payload)})
    assert init.status_code == 200
    upload_id = init.json()["upload_id"]

    mid = len(payload) // 2
    r1 = client.put(f"/api/uploads/{upload_id}/chunk?offset=0", content=payload[:mid])
    assert r1.status_code == 200
    r2 = client.put(f"/api/uploads/{upload_id}/chunk?offset={mid}", content=payload[mid:])
    assert r2.status_code == 200

    done = client.post(
        f"/api/uploads/{upload_id}/complete",
        json={"filename": "chunked.txt", "size": len(payload)},
    )
    assert done.status_code == 200
    assert done.json()["document"]["characters"] == len(payload)


def test_train_with_validation_and_generate():
    corpus = ("Neuroforge trains a character GRU model cleanly. " * 20).encode("utf-8")
    up = client.post("/api/upload", files={"file": ("corpus.txt", corpus, "text/plain")})
    assert up.status_code == 200

    start = client.post(
        "/api/train",
        json={
            "epochs": 2,
            "sequence_length": 16,
            "hidden_size": 32,
            "max_steps_per_epoch": 5,
            "trace_every": 2,
            "val_split": 0.2,
            "resume": False,
        },
    )
    assert start.status_code == 200
    run_id = start.json()["run_id"]

    status = None
    for _ in range(100):
        status = client.get(f"/api/runs/{run_id}").json()
        if status["status"] in {"completed", "failed"}:
            break
        time.sleep(0.05)

    assert status["status"] == "completed"
    assert len(status["history"]) == 2
    assert status["val_loss"] is not None
    assert len(status["val_history"]) == 2

    gen = client.post("/api/generate", json={"prompt": "Neuro", "max_new_tokens": 20, "temperature": 0.8})
    assert gen.status_code == 200
    assert len(gen.json()["generated"]) == 20


def _write_chat_checkpoint(directory):
    import torch

    alphabet = sorted(set("<|im_start|>user\nassistant<|im_end|>\nHi hello"))
    torch.manual_seed(0)
    model = app_module.CharGRU(len(alphabet), 32)
    torch.save(
        {"model": model.state_dict(), "optimizer": {}, "epoch": 7, "alphabet": alphabet, "hidden_size": 32},
        directory / "latest.pt",
    )


def test_chat_requires_checkpoint_and_user_turn():
    missing = client.post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}]})
    assert missing.status_code == 404
    _write_chat_checkpoint(app_module.CHECKPOINTS)
    wrong_turn = client.post("/api/chat", json={"messages": [{"role": "assistant", "content": "hi"}]})
    assert wrong_turn.status_code == 400


def test_chat_samples_reply_without_leaking_markers():
    _write_chat_checkpoint(app_module.CHECKPOINTS)
    body = {"messages": [{"role": "user", "content": "Hi hello"}], "max_new_tokens": 40, "temperature": 0.7, "top_k": 5}
    response = client.post("/api/chat", json=body)
    assert response.status_code == 200
    data = response.json()
    assert data["epoch"] == 7
    assert len(data["reply"]) <= 40
    assert "<|im_end|>" not in data["reply"] and "<|im_start|>" not in data["reply"]
    assert isinstance(data["finished"], bool)
