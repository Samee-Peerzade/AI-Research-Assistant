
import pytest
import app.api as api
from fastapi.testclient import TestClient

from app.api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_empty_question(client):
    response = client.post(
        "/ask",
        json={"question": ""}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Please enter a question."


def test_valid_question(client):
    response = client.post(
        "/ask",
        json={"question": "What is an AI agent?"}
    )

    print("STATUS:", response.status_code)
    print("RESPONSE:", response.text)

    assert response.status_code == 200

    data = response.json()

    assert data["question"] == "What is an AI agent?"
    assert len(data["answer"]) > 0
    assert len(data["sources"]) > 0




def test_successful_pdf_upload(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "UPLOAD_FOLDER", tmp_path)

    # Simulate successful PDF indexing without calling OpenAI
    monkeypatch.setattr(api, "index_uploaded_pdf", lambda path: 2)

    response = client.post(
        "/upload",
        files={"file": ("sample.pdf", b"%PDF-1.4 sample content", "application/pdf")}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["message"] == "PDF uploaded and indexed successfully!"
    assert data["filename"].endswith(".pdf")
    assert data["chunks_created"] == 2
    assert len(list(tmp_path.glob("*.pdf"))) == 1


def test_reject_non_pdf_file(client):
    response = client.post(
        "/upload",
        files={"file": ("sample.txt", b"Hello", "text/plain")}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only PDF files are allowed."


def test_empty_pdf_upload(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "UPLOAD_FOLDER", tmp_path)

    response = client.post(
        "/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is empty."
    assert len(list(tmp_path.iterdir())) == 0


def test_pdf_upload_size_limit(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "UPLOAD_FOLDER", tmp_path)
    monkeypatch.setattr(api, "MAX_FILE_SIZE", 5)

    response = client.post(
        "/upload",
        files={"file": ("large.pdf", b"123456789", "application/pdf")}
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "PDF file must be 10 MB or smaller."
    assert len(list(tmp_path.iterdir())) == 0


def test_upload_cleanup_when_indexing_fails(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "UPLOAD_FOLDER", tmp_path)

    def simulate_indexing_failure(path):
        raise ValueError("Simulated indexing failure")

    monkeypatch.setattr(
        api,
        "index_uploaded_pdf",
        simulate_indexing_failure
    )

    response = client.post(
        "/upload",
        files={"file": ("sample.pdf", b"%PDF-1.4 sample content", "application/pdf")}
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "PDF upload or indexing failed."
    assert len(list(tmp_path.iterdir())) == 0
