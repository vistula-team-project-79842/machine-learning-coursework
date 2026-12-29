import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml

from train_baseline import MODEL_PATH, load_split, make_model

MODEL_DIR = Path("project/model")
CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

with open("project/results/data_config.yaml", encoding="utf-8") as file:
    normalization = yaml.safe_load(file)["normalization_from_train"]
images, labels = load_split(np.load("data/processed/fashion_mnist.npz"), "test", normalization)

model = make_model()
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

MODEL_DIR.mkdir(exist_ok=True)
path = MODEL_DIR / "model.onnx"
torch.onnx.export(
    model, images[:1], str(path), opset_version=17,
    input_names=["image"], output_names=["logits"],
    dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
)
outputs = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(
    None, {"image": images.numpy()}
)[0]
with torch.no_grad():
    difference = float(np.abs(model(images).numpy() - outputs).max())
accuracy = float((outputs.argmax(1) == labels.numpy()).mean())

info = {
    "name": "project-baseline-cnn",
    "source": "project/results/baseline.pt",
    "test_accuracy": round(accuracy, 4),
    **normalization,
    "classes": CLASSES,
}
(MODEL_DIR / "model_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
print(f"Test accuracy: {accuracy:.4f}")
print(f"Largest output difference: {difference:.2e}")
print(f"Size: {path.stat().st_size / 1024:.1f} KB")