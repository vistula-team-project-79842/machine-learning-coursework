import json
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from bench import load_images, load_model, percentiles, set_seed, time_runs

PROCESSES = 10
FIRST_RUNS = 20


def cold_process():
    set_seed()
    model = load_model()
    image = load_images(1)
    with torch.no_grad():
        times = time_runs(lambda: model(image), runs=FIRST_RUNS, warmup=0)
    print(json.dumps(times.tolist()))


def measure_cold_start():
    rows = []
    for _ in range(PROCESSES):
        result = subprocess.run(
            [sys.executable, "-W", "ignore", __file__, "cold"],
            capture_output=True, text=True, check=True,
        )
        rows.append(json.loads(result.stdout.strip().splitlines()[-1]))
    return np.array(rows)


def main():
    set_seed()
    model = load_model()
    image = load_images(1)
    with torch.no_grad():
        warm = time_runs(lambda: model(image))
    result = percentiles(warm)
    cold = measure_cold_start()

    summary = {
        **result,
        "mean_ms": warm.mean(),
        "min_ms": warm.min(),
        "max_ms": warm.max(),
        "cold_first_run_median_ms": np.median(cold[:, 0]),
        "cold_first_run_min_ms": cold[:, 0].min(),
        "cold_first_run_max_ms": cold[:, 0].max(),
        "cold_second_run_median_ms": np.median(cold[:, 1]),
    }
    summary["cold_slowdown"] = summary["cold_first_run_median_ms"] / result["p50_ms"]
    pd.DataFrame([summary]).round(4).to_csv("lab09/results/single_latency.csv", index=False)
    pd.DataFrame({"run": range(1, len(warm) + 1), "latency_ms": warm.round(4)}).to_csv(
        "lab09/results/single_latency_runs.csv", index=False
    )
    pd.DataFrame(
        cold.round(4), columns=[f"run_{i}" for i in range(1, FIRST_RUNS + 1)]
    ).to_csv("lab09/results/cold_start_runs.csv", index_label="process")

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.hist(warm, bins=30, color="tab:blue")
    for name, color in [("p50", "tab:green"), ("p95", "tab:orange"), ("p99", "tab:red")]:
        value = result[f"{name}_ms"]
        left.axvline(value, color=color, linestyle="--", label=f"{name} = {value:.3f} ms")
    left.set(title="Warm latency, 100 runs", xlabel="Latency (ms)", ylabel="Number of runs")
    left.legend()

    right.plot(range(1, FIRST_RUNS + 1), np.median(cold, axis=0), marker="o")
    right.set(
        title=f"First runs in a new process (median of {PROCESSES})",
        xlabel="Run number", ylabel="Latency (ms), log scale", yscale="log",
    )
    right.set_xticks(range(1, FIRST_RUNS + 1, 2))
    figure.tight_layout()
    figure.savefig("lab09/results/single_latency.png", dpi=150)

    for name, value in summary.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["cold"]:
        cold_process()
    else:
        main()