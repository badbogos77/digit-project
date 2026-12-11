import httpx
from fastapi.testclient import TestClient

from app import main

client = TestClient(main.app)


def test_index():
    assert client.get("/").status_code == 200


def test_predict(monkeypatch):
    async def fake(pixels):
        return 7

    monkeypatch.setattr(main, "call_model", fake)
    response = client.post("/predict", json={"pixels": [0] * 64})
    assert response.json() == {"digit": 7}


def test_bad_input():
    assert client.post("/predict", json={"pixels": [0] * 10}).status_code == 422
    assert client.post("/predict", json={"pixels": [99] * 64}).status_code == 422


def test_model_down(monkeypatch):
    async def fail(pixels):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(main, "call_model", fail)
    assert client.post("/predict", json={"pixels": [0] * 64}).status_code == 503