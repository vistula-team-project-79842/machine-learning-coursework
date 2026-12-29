import sys

import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, "lab10/src")
from preprocessing import normalize
from service import create_app


def test_prototype_predicts(tmp_path):
    data = np.load("lab10/tests/test_images.npz")
    images = normalize(data["images"][:100], 0.2862, 0.3531)
    with TestClient(create_app("project/model", tmp_path / "log.jsonl")) as client:
        assert client.get("/health").json()["model"] == "project-baseline-cnn"
        answers = [client.post("/predict", json={"image": image.tolist()}).json() for image in images]
    correct = sum(answer["prediction"] == label for answer, label in zip(answers, data["labels"]))
    assert correct >= 80