import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import service


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_ten_probabilities(client, test_set):
    response = client.post("/predict", json={"image": test_set[0][0].tolist()})
    result = response.json()
    assert response.status_code == 200
    assert len(result["probabilities"]) == 10
    assert sum(result["probabilities"]) == pytest.approx(1, abs=1e-5)
    assert result["prediction"] == int(np.argmax(result["probabilities"]))


@pytest.mark.parametrize("body, message", [
    ({"image": np.zeros((27, 28)).tolist()}, "28 rows"),
    ({"image": np.full((28, 28), 255).tolist()}, "between"),
    ({"image": [["a"] * 28] * 28}, "valid number"),
    ({}, "Field required"),
])
def test_invalid_input_returns_400(client, body, message):
    response = client.post("/predict", json=body)
    assert response.status_code == 400
    assert message in response.json()["detail"]


def test_model_is_loaded_once(monkeypatch, tmp_path, test_set):
    calls = []
    load_model = service.load_model
    monkeypatch.setattr(service, "load_model", lambda path: calls.append(path) or load_model(path))
    with TestClient(service.create_app("lab10/model", tmp_path / "log.jsonl")) as client:
        for image in test_set[0][:5]:
            client.post("/predict", json={"image": image.tolist()})
    assert len(calls) == 1


def test_every_request_is_logged(client, log_path, test_set):
    client.post("/predict", json={"image": test_set[0][0].tolist()})
    client.post("/predict", json={})
    valid, invalid = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert {"time", "input_hash", "prediction", "confidence", "latency_ms"} <= set(valid)
    assert valid["status"] == 200 and 0 <= valid["prediction"] <= 9
    assert invalid["status"] == 400 and invalid["prediction"] is None