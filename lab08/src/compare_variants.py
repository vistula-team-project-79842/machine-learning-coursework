import matplotlib.pyplot as plt
import pandas as pd
import torch

from variants import load_model, measure_latency, to_dynamic
from static_quantization import calibration_images, to_static
from common import accuracy, load_data, set_seed, size_kb

BUDGETS = {
    "Cloud": (100, 500 * 1024),
    "Edge": (50, 50 * 1024),
    "Mobile": (20, 10 * 1024),
    "TinyML": (10, 100),
}

set_seed()
train, _, test = load_data()
images = calibration_images(train[0])

baseline = load_model("baseline")
pruned = load_model("structured_0.5")
distilled = load_model("student_distilled")
models = {
    "baseline": baseline,
    "pruned": pruned,
    "distilled": distilled,
    "dynamic_quant": to_dynamic(baseline),
    "static_quant": to_static(baseline, images),
    "pruned+quant": to_static(pruned, images),
    "distilled+quant": to_static(distilled, images),
}

all_threads = torch.get_num_threads()
latency_all = measure_latency(models, all_threads)
latency_one = measure_latency(models, 1)

rows = []
for name, model in models.items():
    size = size_kb(model)
    slowest = max(latency_all[name], latency_one[name])
    row = {
        "model": name,
        "test_accuracy": round(accuracy(model, test), 4),
        "size_kb": round(size, 1),
        "latency_ms_default_threads": round(latency_all[name], 4),
        "latency_ms_1_thread": round(latency_one[name], 4),
    }
    for platform, (latency_limit, size_limit) in BUDGETS.items():
        row[platform] = "fits" if slowest <= latency_limit and size <= size_limit else "no"
    rows.append(row)

table = pd.DataFrame(rows)
table.to_csv("lab08/results/variant_comparison.csv", index=False)
print(table.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
colors = plt.get_cmap("tab10").colors
for ax, column, label in [
    (axes[0], "latency_ms_1_thread", "Latency per image, 1 thread (ms)"),
    (axes[1], "size_kb", "Model size (KB, log scale)"),
]:
    for color, row in zip(colors, rows):
        marker = "s" if "quant" in row["model"] else "o"
        ax.scatter(row[column], row["test_accuracy"], s=80, color=color, marker=marker, label=row["model"])
    ax.set_xlabel(label)
    ax.grid(True, alpha=0.4)
axes[0].set_ylabel("Test accuracy")
axes[1].set_xscale("log")
axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
fig.suptitle("Accuracy against latency and size (squares are quantized)")
fig.tight_layout()
fig.savefig("lab08/results/variant_comparison.png", dpi=150)
print("Saved: lab08/results/variant_comparison.csv and variant_comparison.png")