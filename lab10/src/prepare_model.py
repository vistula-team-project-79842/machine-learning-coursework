import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from torchvision import datasets

from preprocessing import normalize

SOURCE = Path("lab08/checkpoints/baseline.onnx")
MODEL_DIR = Path("lab10/model")
TEST_FILE = Path("lab10/tests/test_images.npz")
MEAN, STD = 0.2860, 0.3530
CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

with open("lab08/results/onnx_validation.csv", newline="") as file:
    accuracy = {row["runtime"]: float(row["test_accuracy"]) for row in csv.DictReader(file)}

MODEL_DIR.mkdir(parents=True, exist_ok=True)
shutil.copyfile(SOURCE, MODEL_DIR / "model.onnx")
info = {
    "name": "fashion-mnist-cnn-baseline",
    "source": "Lab 8 ONNX export of the Lab 7 baseline CNN",
    "sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    "lab8_test_accuracy": accuracy["onnxruntime"],
    "mean": MEAN,
    "std": STD,
    "classes": CLASSES,
}
(MODEL_DIR / "model_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

random = np.random.default_rng(42)
test = datasets.FashionMNIST("data", train=False, download=True)
chosen = np.sort(random.choice(len(test), 1000, replace=False))
np.savez_compressed(TEST_FILE, images=test.data.numpy()[chosen], labels=test.targets.numpy()[chosen])

train = datasets.FashionMNIST("data", train=True, download=True).data.numpy()
chosen = np.sort(random.choice(len(train), 5000, replace=False))
means = normalize(train[chosen], MEAN, STD).mean(axis=(1, 2))
np.save(MODEL_DIR / "reference_means.npy", means.astype(np.float32))

print(f"Model: {MODEL_DIR / 'model.onnx'} ({SOURCE.stat().st_size / 1024:.1f} KB)")
print(f"Lab 8 accuracy: {info['lab8_test_accuracy']}")
print(f"Fixed test images: 1000 ({TEST_FILE.stat().st_size / 1024:.1f} KB)")
print(f"Drift reference: {len(means)} training images, mean brightness {means.mean():.4f}")