import matplotlib.pyplot as plt
import pandas as pd
import torch

from bench import load_images, load_model, percentiles, set_seed, time_runs

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
MINIMUM_GAIN = 10

set_seed()
model = load_model()
images = load_images(max(BATCH_SIZES))

rows = []
with torch.no_grad():
    for size in BATCH_SIZES:
        batch = images[:size]
        result = percentiles(time_runs(lambda: model(batch)))
        rows.append({
            "batch_size": size,
            **result,
            "ms_per_image": result["p50_ms"] / size,
            "images_per_second": size / result["p50_ms"] * 1000,
        })

table = pd.DataFrame(rows)
table["gain_percent"] = table["images_per_second"].pct_change() * 100
table.round(4).to_csv("lab09/results/batch_throughput.csv", index=False)
print(table.round(3).to_string(index=False))

stopped = table.index[table["gain_percent"] < MINIMUM_GAIN]
if len(stopped):
    limit = table.loc[stopped[0] - 1, "batch_size"]
    print(f"Throughput stops improving after batch size {limit}")
else:
    limit = None
    print("Throughput was still improving at the largest batch size")

figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
left.plot(table["batch_size"], table["images_per_second"], marker="o")
left.set(title="Throughput", ylabel="Images per second")
right.plot(table["batch_size"], table["p50_ms"], marker="o", label="p50")
right.plot(table["batch_size"], table["p95_ms"], marker="o", label="p95")
right.set(title="Time for one batch", ylabel="Latency (ms), log scale", yscale="log")
for axis in (left, right):
    axis.set_xscale("log", base=2)
    axis.set_xticks(BATCH_SIZES, BATCH_SIZES)
    axis.set_xlabel("Batch size")
    if limit:
        axis.axvline(limit, color="tab:red", linestyle="--", label=f"Stops improving ({limit})")
    if axis.get_legend_handles_labels()[0]:
        axis.legend()
figure.tight_layout()
figure.savefig("lab09/results/batch_throughput.png", dpi=150)