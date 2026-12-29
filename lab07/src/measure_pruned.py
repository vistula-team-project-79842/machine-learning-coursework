import csv
from pathlib import Path
from statistics import median

import pandas as pd
import torch

from common import CNN, latency_ms, set_seed

CHECKPOINTS = Path("lab07/checkpoints")


def load_model(name):
    state = torch.load(CHECKPOINTS / f"{name}.pt")
    model = CNN(len(state["conv1.bias"]), len(state["conv2.bias"]), len(state["fc1.bias"]))
    model.load_state_dict(state)
    return model


def to_sparse(tensor):
    if tensor.dim() < 2:
        return tensor
    csr = tensor.flatten(1).to_sparse_csr()
    return {
        "shape": tuple(tensor.shape),
        "row_starts": csr.crow_indices().int(),
        "columns": csr.col_indices().int(),
        "values": csr.values(),
    }


def file_kb(content, filename):
    path = CHECKPOINTS / filename
    torch.save(content, path)
    size = path.stat().st_size / 1024
    path.unlink()
    return size


set_seed()
pruning = pd.read_csv("lab07/results/pruning.csv", dtype={"sparsity": str})
names = ["baseline"] + [f"{m}_{s}" for m, s in zip(pruning["method"], pruning["sparsity"])]
models = {name: load_model(name) for name in names}

latency_ms(models["baseline"])
rounds = [{name: latency_ms(model) for name, model in models.items()} for _ in range(5)]

rows = []
for name, model in models.items():
    state = model.state_dict()
    rows.append([
        name,
        f"{median(result[name] for result in rounds):.4f}",
        f"{file_kb(state, 'dense_size.pt'):.1f}",
        f"{file_kb({key: to_sparse(value) for key, value in state.items()}, 'sparse_size.pt'):.1f}",
    ])

header = ["model", "latency_ms", "dense_kb", "sparse_kb"]
with open("lab07/results/pruned_latency_size.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(header)
    writer.writerows(rows)

print("{:<18}{:>12}{:>12}{:>12}".format(*header))
for row in rows:
    print("{:<18}{:>12}{:>12}{:>12}".format(*row))