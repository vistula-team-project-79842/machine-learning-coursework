import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from bench import percentiles, set_seed, time_runs

MATRIX_SIZES = [128, 256, 512, 1024, 2048]
VECTOR_SIZE = 50_000_000
PEAK_GFLOPS = 896
PEAK_BANDWIDTH = 119.5
BALANCE = PEAK_GFLOPS / PEAK_BANDWIDTH
THREADS = [torch.get_num_threads(), torch.get_num_threads() - 2]


def matrix_multiplication(n):
    a, b, result = torch.randn(n, n), torch.randn(n, n), torch.empty(n, n)
    times = percentiles(time_runs(lambda: torch.mm(a, b, out=result)))
    return times, 2 * n**3, 3 * 4 * n**2


def elementwise_add(n):
    a, b, result = torch.randn(n), torch.randn(n), torch.empty(n)
    times = percentiles(time_runs(lambda: torch.add(a, b, out=result)))
    return times, n, 3 * 4 * n


set_seed()
workloads = [(f"matmul {n}", matrix_multiplication, n) for n in MATRIX_SIZES]
workloads.append(("add", elementwise_add, VECTOR_SIZE))

rows = []
for threads in THREADS:
    torch.set_num_threads(threads)
    for name, function, n in workloads:
        times, flop, data_bytes = function(n)
        intensity = flop / data_bytes
        gflops = flop / times["p50_ms"] / 1e6
        limit = min(PEAK_GFLOPS, intensity * PEAK_BANDWIDTH)
        rows.append({
            "threads": threads,
            "workload": name,
            "p50_ms": times["p50_ms"],
            "p95_ms": times["p95_ms"],
            "gflops": gflops,
            "bandwidth_gb_s": data_bytes / times["p50_ms"] / 1e6,
            "flop_per_byte": intensity,
            "percent_of_limit": gflops / limit * 100,
            "class": "compute-bound" if intensity > BALANCE else "memory-bound",
        })

table = pd.DataFrame(rows)
table.round(4).to_csv("lab09/results/roofline.csv", index=False)
print(table.round(3).to_string(index=False))
print(f"Published limits: {PEAK_GFLOPS} GFLOP/s, {PEAK_BANDWIDTH} GB/s, balance {BALANCE:.1f} FLOP/byte")

x = np.logspace(-1.5, 3, 200)
figure, axis = plt.subplots(figsize=(8, 5))
axis.plot(x, np.minimum(PEAK_GFLOPS, x * PEAK_BANDWIDTH), color="black", label="Published limit")
axis.axvline(BALANCE, color="gray", linestyle="--", label=f"Balance ({BALANCE:.1f} FLOP/byte)")
for threads, marker in zip(THREADS, ["o", "^"]):
    group = table[table["threads"] == threads]
    axis.scatter(group["flop_per_byte"], group["gflops"], marker=marker, label=f"{threads} threads")
for _, row in table[table["threads"] == THREADS[1]].iterrows():
    axis.annotate(
        row["workload"].replace("matmul ", ""), (row["flop_per_byte"], row["gflops"]),
        textcoords="offset points", xytext=(0, -16), ha="center", fontsize=8,
    )
axis.set(
    title="Roofline (numbers are matrix sizes)", xlabel="Operational intensity (FLOP/byte)", ylabel="GFLOP/s",
    xscale="log", yscale="log",
)
axis.legend()
figure.tight_layout()
figure.savefig("lab09/results/roofline.png", dpi=150)