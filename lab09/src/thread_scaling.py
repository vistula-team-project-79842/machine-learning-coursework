import matplotlib.pyplot as plt
import pandas as pd
import torch

from bench import load_images, load_model, percentiles, set_seed, time_runs

MAX_THREADS = torch.get_num_threads()
THREADS = [1, 2, 4, 8, MAX_THREADS]
BATCH_SIZES = [1, 128]

set_seed()
model = load_model()
images = load_images(max(BATCH_SIZES))

rows = []
with torch.no_grad():
    for size in BATCH_SIZES:
        batch = images[:size]
        for threads in THREADS:
            torch.set_num_threads(threads)
            result = percentiles(time_runs(lambda: model(batch)))
            rows.append({"batch_size": size, "threads": threads, **result})
torch.set_num_threads(MAX_THREADS)

table = pd.DataFrame(rows)
one_thread = table.groupby("batch_size")["p50_ms"].transform("first")
table["speedup"] = one_thread / table["p50_ms"]
table["efficiency_percent"] = table["speedup"] / table["threads"] * 100
table.round(4).to_csv("lab09/results/thread_scaling.csv", index=False)
print(table.round(3).to_string(index=False))

figure, axis = plt.subplots(figsize=(7, 4.5))
axis.plot(THREADS, THREADS, color="gray", linestyle="--", label="Ideal linear speedup")
for size, group in table.groupby("batch_size"):
    axis.plot(group["threads"], group["speedup"], marker="o", label=f"Batch size {size}")
axis.set(
    title="Speedup against number of threads", xlabel="CPU threads",
    ylabel="Speedup over 1 thread",
)
axis.set_xticks(THREADS)
axis.legend()
figure.tight_layout()
figure.savefig("lab09/results/thread_scaling.png", dpi=150)