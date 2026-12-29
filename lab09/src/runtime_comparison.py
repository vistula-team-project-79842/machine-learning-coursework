import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

from bench import load_images, load_model, percentiles, set_seed, time_runs

ROUNDS = 10

set_seed()
model = load_model()
image = load_images(1)
array = image.numpy()
session = ort.InferenceSession("lab08/checkpoints/baseline.onnx", providers=["CPUExecutionProvider"])

runtimes = {
    "PyTorch": lambda: model(image),
    "ONNX Runtime": lambda: session.run(None, {"image": array}),
}
times = {name: [] for name in runtimes}
with torch.no_grad():
    difference = np.abs(model(image).numpy() - session.run(None, {"image": array})[0]).max()
    for round_number in range(ROUNDS):
        order = list(runtimes)
        if round_number % 2:
            order.reverse()
        for name in order:
            times[name].append(time_runs(runtimes[name]))

rounds = pd.DataFrame({name: np.median(values, axis=1) for name, values in times.items()})
rounds.index = pd.RangeIndex(1, ROUNDS + 1, name="round")
rounds.round(4).to_csv("lab09/results/runtime_rounds.csv")

summary = pd.DataFrame([
    {
        "runtime": name,
        **percentiles(np.concatenate(times[name])),
        "round_p50_median_ms": rounds[name].median(),
        "round_p50_min_ms": rounds[name].min(),
        "round_p50_max_ms": rounds[name].max(),
        "round_p50_std_ms": rounds[name].std(),
    }
    for name in runtimes
])
summary.round(4).to_csv("lab09/results/runtime_comparison.csv", index=False)

print(rounds.round(4).to_string())
print()
print(summary.round(4).to_string(index=False))
print(f"\nLargest output difference: {difference:.2e}")

faster, slower = rounds.median().sort_values().index
speedup = rounds[slower].median() / rounds[faster].median()
print(f"{faster} is {speedup:.1f} times faster (median of {ROUNDS} rounds)")
print(f"Slowest {faster} round: {rounds[faster].max():.4f} ms")
print(f"Fastest {slower} round: {rounds[slower].min():.4f} ms")
print("Difference exceeds run-to-run variation:", rounds[faster].max() < rounds[slower].min())

figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
for name in runtimes:
    left.plot(rounds.index, rounds[name], marker="o", label=name)
left.set(title="Median latency of each round", xlabel="Round", ylabel="Latency (ms)", ylim=(0, None))
left.set_xticks(rounds.index)
left.legend()
right.boxplot([np.concatenate(times[name]) for name in runtimes], labels=list(runtimes))
right.set(title=f"All {ROUNDS * 100} runs", ylabel="Latency (ms), log scale", yscale="log")
figure.tight_layout()
figure.savefig("lab09/results/runtime_comparison.png", dpi=150)