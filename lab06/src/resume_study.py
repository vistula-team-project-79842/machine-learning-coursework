import copy
import csv
import sys

import matplotlib.pyplot as plt

from train import load_config, run

config_path = sys.argv[1] if len(sys.argv) > 1 else "lab06/config.yaml"
base = load_config(config_path)
base["mlflow"]["run_name"] = "resume_test"

# 1) Train and stop after epoch 3 (simulated interruption).
print("=== Part 1: train until epoch 3, then stop ===", flush=True)
first = copy.deepcopy(base)
first["training"]["stop_after_epoch"] = 3
first["checkpoint"]["resume"] = False
run(first)

# 2) Start again from the saved checkpoint.
print("\n=== Part 2: resume from the checkpoint ===", flush=True)
second = copy.deepcopy(base)
second["training"]["stop_after_epoch"] = None
second["checkpoint"]["resume"] = True
resumed = run(second)["history"]

# 3) Compare with the uninterrupted baseline run from step 1.
with open("lab06/results/baseline_history.csv") as file:
    baseline = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]

largest = max(
    abs(a[key] - b[key])
    for a, b in zip(baseline, resumed)
    for key in ["train_loss", "validation_loss", "validation_accuracy"]
)
print(f"\nLargest difference to the uninterrupted run: {largest:.2e}")

epochs = [row["epoch"] for row in resumed]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, key, label in [
    (axes[0], "train_loss", "Training loss"),
    (axes[1], "validation_accuracy", "Validation accuracy"),
]:
    ax.plot(epochs, [row[key] for row in baseline], marker="o", linewidth=4, alpha=0.4,
            label="Uninterrupted (baseline)")
    ax.plot(epochs, [row[key] for row in resumed], marker="x", label="Stopped at 3 + resumed")
    ax.axvline(3, color="gray", linestyle="--", label="Interruption")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(label)
    ax.grid(True)
    ax.legend()
fig.suptitle("Checkpoint resume after interruption at epoch 3")
fig.tight_layout()
fig.savefig("lab06/results/resume_study.png", dpi=150)
print("Saved: lab06/results/resume_study.png")