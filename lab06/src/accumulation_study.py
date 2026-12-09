import copy
import csv
import sys

import matplotlib.pyplot as plt

from train import load_config, run

config_path = sys.argv[1] if len(sys.argv) > 1 else "lab06/config.yaml"
base = load_config(config_path)

# Both runs use an effective batch of 256 samples per optimizer step.
experiments = [
    ("batch256", 256, 1),
    ("batch64_accum4", 64, 4),
]

histories = {}
rows = []
for name, batch_size, steps in experiments:
    print(f"\n=== {name} ===", flush=True)
    config = copy.deepcopy(base)
    config["training"]["batch_size"] = batch_size
    config["training"]["accumulation_steps"] = steps
    config["mlflow"]["run_name"] = name

    result = run(config)
    history = result["history"]
    histories[name] = history
    rows.append([
        name, batch_size, steps, batch_size * steps,
        f"{history[-1]['train_loss']:.4f}",
        f"{history[-1]['validation_loss']:.4f}",
        f"{history[-1]['validation_accuracy']:.4f}",
        f"{result['test_accuracy']:.4f}",
    ])

with open("lab06/results/accumulation_study.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "run", "batch_size", "accumulation_steps", "effective_batch",
        "final_train_loss", "final_val_loss", "final_val_accuracy", "test_accuracy",
    ])
    writer.writerows(rows)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name, history in histories.items():
    epochs = [row["epoch"] for row in history]
    axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o", label=name)
    axes[1].plot(epochs, [row["validation_accuracy"] for row in history], marker="o", label=name)
axes[0].set_ylabel("Training loss")
axes[1].set_ylabel("Validation accuracy")
for ax in axes:
    ax.set_xlabel("Epoch")
    ax.grid(True)
    ax.legend()
fig.suptitle("Gradient accumulation: batch 64 x 4 steps vs batch 256")
fig.tight_layout()
fig.savefig("lab06/results/accumulation_study.png", dpi=150)
print("\nSaved: lab06/results/accumulation_study.csv and accumulation_study.png")