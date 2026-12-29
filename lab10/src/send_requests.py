import json
import sys

import httpx
import numpy as np

from preprocessing import normalize

host = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
model_dir = sys.argv[2] if len(sys.argv) > 2 else "lab10/model"
with open(f"{model_dir}/model_info.json", encoding="utf-8") as file:
    info = json.load(file)
data = np.load("lab10/tests/test_images.npz")
image = normalize(data["images"][0], info["mean"], info["std"])
print("True class:", info["classes"][data["labels"][0]])

print("GET /health:", httpx.get(f"{host}/health").json())
requests = {
    "valid image": image,
    "27 rows": image[:27],
    "raw pixels 0-255": data["images"][0],
}
for name, values in requests.items():
    response = httpx.post(f"{host}/predict", json={"image": values.tolist()})
    print(f"POST /predict, {name}: {response.status_code} {response.json()}")