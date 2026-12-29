import csv

import torch

from variants import BACKEND, load_model, measure_latency, to_dynamic
from common import accuracy, load_data, set_seed, size_kb

set_seed()
_, _, test = load_data()

baseline = load_model("baseline")
models = {"baseline": baseline, "dynamic_quant": to_dynamic(baseline)}
print(models["dynamic_quant"])

all_threads = torch.get_num_threads()
latency_all = measure_latency(models, all_threads)
latency_one = measure_latency(models, 1)

print(f"\nBackend: {BACKEND}, default threads: {all_threads}")
with open("lab08/results/dynamic_quantization.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "model", "backend", "test_accuracy", "size_kb",
        f"latency_ms_{all_threads}_threads", "latency_ms_1_thread",
    ])
    for name, model in models.items():
        row = [
            name, "none" if name == "baseline" else BACKEND,
            f"{accuracy(model, test):.4f}", f"{size_kb(model):.1f}",
            f"{latency_all[name]:.4f}", f"{latency_one[name]:.4f}",
        ]
        writer.writerow(row)
        print(
            f"{name}: accuracy={row[2]}, size={row[3]} KB, "
            f"latency={row[4]} ms ({all_threads} threads), {row[5]} ms (1 thread)"
        )