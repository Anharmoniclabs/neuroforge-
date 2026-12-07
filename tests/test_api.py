from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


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
    assert datasets.json()["count"] >= 1


def test_reject_unsupported_file():
    response = client.post(
        "/api/upload",
        files={"file": ("sample.exe", b"not allowed", "application/octet-stream")},
    )
    assert response.status_code == 415
