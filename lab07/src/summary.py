import copy
import time
from statistics import median

import pandas as pd
import torch
from codecarbon import OfflineEmissionsTracker
from thop import profile

from common import CNN, accuracy, count_parameters, latency_ms, load_data, set_seed

TRAIN_IMAGES = 55000
IMAGES_PER_RUN = 3000

TRAINING_EPOCHS = {
    "baseline": 5,
    "global_0": 8,
    "global_0.9": 8,
    "layer_0.9": 8,
    "structured_0.5": 8,
    "student_plain": 5,
    "student_distilled": 10,
}


def load_model(name):
    state = torch.load(f"lab07/checkpoints/{name}.pt")
    model = CNN(len(state["conv1.bias"]), len(state["conv2.bias"]), len(state["fc1.bias"]))
    model.load_state_dict(state)
    return model.eval()


def start_measuring(task):
    while True:
        try:
            tracker.start_task(task)
            return
        except ZeroDivisionError:
            time.sleep(0.01)


def energy_mj(model, image, task):
    start_measuring(task)
    with torch.no_grad():
        for _ in range(IMAGES_PER_RUN):
            model(image)
    used = tracker.stop_task(task)
    return (used.cpu_energy + used.ram_energy) * 3.6e9 / IMAGES_PER_RUN


set_seed()
_, _, test = load_data()
image = test[0][:1]
models = {name: load_model(name) for name in TRAINING_EPOCHS}
tracker = OfflineEmissionsTracker(country_iso_code="POL", save_to_file=False, log_level="critical")

pruned = pd.read_csv("lab07/results/pruned_latency_size.csv", index_col="model")
students = pd.read_csv("lab07/results/distillation.csv", index_col="model")

latency_ms(models["baseline"])
energy_mj(models["baseline"], image, "warm-up")
latencies = {name: [] for name in models}
energies = {name: [] for name in models}
for run in range(5):
    for name, model in models.items():
        latencies[name].append(latency_ms(model))
        energies[name].append(energy_mj(model, image, f"{name}-{run}"))
tracker.stop()

rows = []
for name, model in models.items():
    macs, _ = profile(copy.deepcopy(model), inputs=(image,), verbose=False)
    if name in pruned.index:
        size = pruned.loc[name, ["dense_kb", "sparse_kb"]].min()
    else:
        size = students.loc[name, "size_kb"]
    rows.append({
        "model": name,
        "test_accuracy": round(accuracy(model, test), 4),
        "data_images_seen": TRAINING_EPOCHS[name] * TRAIN_IMAGES,
        "model_parameters": count_parameters(model),
        "model_nonzero": sum((p != 0).sum().item() for p in model.parameters()),
        "model_size_kb": size,
        "compute_mmacs": round(macs / 1e6, 2),
        "compute_latency_ms": round(median(latencies[name]), 4),
        "energy_mj_per_image": round(median(energies[name]), 2),
    })

table = pd.DataFrame(rows)
table.to_csv("lab07/results/summary.csv", index=False)
print(table.to_string(index=False))