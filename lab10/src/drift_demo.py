import json
from datetime import datetime, timezone

import numpy as np
from fastapi.testclient import TestClient

from monitoring import check_drift, recent_means
from preprocessing import normalize, value_range
from service import app

REQUESTS = 300
SHIFT = 0.5
REQUEST_LOG = "lab10/logs/requests.jsonl"
DRIFT_LOG = "lab10/logs/drift_checks.jsonl"

info = json.loads(open("lab10/model/model_info.json", encoding="utf-8").read())
reference = np.load("lab10/model/reference_means.npy")
images = normalize(np.load("lab10/tests/test_images.npz")["images"], info["mean"], info["std"])
low, high = value_range(info["mean"], info["std"])
batches = {
    "normal": images[:REQUESTS],
    f"shifted by +{SHIFT}": np.clip(images[REQUESTS:2 * REQUESTS] + SHIFT, low, high),
}

with TestClient(app) as client, open(DRIFT_LOG, "a", encoding="utf-8") as file:
    for name, batch in batches.items():
        for image in batch:
            client.post("/predict", json={"image": image.tolist()}).raise_for_status()
        result = check_drift(reference, recent_means(REQUEST_LOG, REQUESTS))
        level = "ALERT" if result["alert"] else "OK"
        entry = {"time": datetime.now(timezone.utc).isoformat(), "level": level, "inputs": name, **result}
        file.write(json.dumps(entry) + "\n")
        print(f"{level}: {name}, p={result['p_value']:.3g}, PSI={result['psi']:.3f}")