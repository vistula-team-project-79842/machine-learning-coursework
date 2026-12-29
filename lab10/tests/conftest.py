import json
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, "lab10/src")
from preprocessing import normalize
from service import create_app


@pytest.fixture(scope="session")
def info():
    with open("lab10/model/model_info.json", encoding="utf-8") as file:
        return json.load(file)


@pytest.fixture(scope="session")
def test_set(info):
    data = np.load("lab10/tests/test_images.npz")
    return normalize(data["images"], info["mean"], info["std"]), data["labels"]


@pytest.fixture
def log_path(tmp_path):
    return tmp_path / "requests.jsonl"


@pytest.fixture
def client(log_path):
    with TestClient(create_app("lab10/model", log_path)) as test_client:
        yield test_client