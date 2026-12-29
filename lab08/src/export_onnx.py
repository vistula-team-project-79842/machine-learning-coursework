import csv
import time
from pathlib import Path
from statistics import median

import numpy as np
import onnx
import onnxruntime as ort
import torch

from variants import load_model, measure_latency
from common import accuracy, load_data, set_seed

PATH = Path("lab08/checkpoints/baseline.onnx")


def open_session(threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(PATH), options, providers=["CPUExecutionProvider"])


def onnx_latency_ms(session, image, runs=100):
    session.run(None, {"image": image})
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        session.run(None, {"image": image})
        times.append((time.perf_counter() - start) * 1000)
    return median(times)


set_seed()
_, _, test = load_data()
images, labels = test
model = load_model("baseline")

PATH.parent.mkdir(exist_ok=True)
torch.onnx.export(
    model, images[:1], str(PATH), opset_version=17,
    input_names=["image"], output_names=["logits"],
    dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
)
onnx.checker.check_model(onnx.load(str(PATH)))

all_threads = torch.get_num_threads()
session = open_session(0)
with torch.no_grad():
    torch_outputs = model(images).numpy()
onnx_outputs = session.run(None, {"image": images.numpy()})[0]
largest = float(np.abs(torch_outputs - onnx_outputs).max())
onnx_accuracy = float((onnx_outputs.argmax(1) == labels.numpy()).mean())

image = images[:1].numpy()
single = open_session(1)
latency = {
    "pytorch": [measure_latency({"m": model}, all_threads)["m"], measure_latency({"m": model}, 1)["m"]],
    "onnxruntime": [
        median(onnx_latency_ms(session, image) for _ in range(5)),
        median(onnx_latency_ms(single, image) for _ in range(5)),
    ],
}

print(f"Largest output difference on {len(images)} test images: {largest:.2e}")
print(f"Within 1e-4: {largest < 1e-4}")
print(f"ONNX file size: {PATH.stat().st_size / 1024:.1f} KB")
with open("lab08/results/onnx_validation.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "runtime", "test_accuracy", "largest_difference", "within_1e-4",
        "latency_ms_default_threads", "latency_ms_1_thread",
    ])
    writer.writerow([
        "pytorch", f"{accuracy(model, test):.4f}", "", "",
        *[f"{value:.4f}" for value in latency["pytorch"]],
    ])
    writer.writerow([
        "onnxruntime", f"{onnx_accuracy:.4f}", f"{largest:.2e}", largest < 1e-4,
        *[f"{value:.4f}" for value in latency["onnxruntime"]],
    ])
for name, accuracy_value in [("pytorch", accuracy(model, test)), ("onnxruntime", onnx_accuracy)]:
    print(
        f"{name}: accuracy={accuracy_value:.4f}, latency={latency[name][0]:.4f} ms (default threads), "
        f"{latency[name][1]:.4f} ms (1 thread)"
    )