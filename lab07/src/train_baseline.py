import csv
from pathlib import Path

import torch

from common import (
    accuracy, count_parameters, latency_ms, load_data, make_baseline, set_seed, size_kb, train_model
)

set_seed()
train, validation, test = load_data()

model = make_baseline()
train_model(model, train, validation, epochs=5)

Path("lab07/checkpoints").mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), "lab07/checkpoints/baseline.pt")

row = {
    "model": "baseline",
    "test_accuracy": f"{accuracy(model, test):.4f}",
    "parameters": count_parameters(model),
    "size_kb": f"{size_kb(model):.1f}",
    "latency_ms": f"{latency_ms(model):.4f}",
}
with open("lab07/results/baseline.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(row))
    writer.writeheader()
    writer.writerow(row)

for name, value in row.items():
    print(f"{name}: {value}")