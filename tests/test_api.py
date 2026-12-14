
import pytest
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