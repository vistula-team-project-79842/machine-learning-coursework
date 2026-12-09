import copy
import csv
import sys

import matplotlib.pyplot as plt

from train import load_config, run

config_path = sys.argv[1] if len(sys.argv) > 1 else "lab06/config.yaml"
base = load_config(config_path)
base["training"]["epochs"] = 10

# (group, run name, optimizer, learning rate, scheduler)
experiments = [
    ("schedule", "adam_steplr", "adam", 0.001, "step"),
    ("schedule", "adam_cosine", "adam", 0.001, "cosine"),
    ("schedule", "adam_plateau", "adam", 0.001, "plateau"),
    ("optimizer", "sgd_momentum", "sgd", 0.01, "none"),
    ("optimizer", "adam", "adam", 0.001, "none"),
]

rows = []
histories = {}
for group, name, optimizer, lr, scheduler in experiments:
    print(f"\n=== {name} ===", flush=True)
    config = copy.deepcopy(base)
    config["optimizer"]["name"] = optimizer
    config["optimizer"]["lr"] = lr
    config["scheduler"]["name"] = scheduler
    config["scheduler"]["step_size"] = 5
    config["mlflow"]["run_name"] = name

    result = run(config)
    history = result["history"]
    histories[name] = (group, history)
    rows.append([
        group, name, optimizer, lr, scheduler,
        f"{history[-1]['train_loss']:.4f}",
        f"{max(row['validation_accuracy'] for row in history):.4f}",
        f"{history[-1]['validation_accuracy']:.4f}",
        f"{result['test_accuracy']:.4f}",
    ])

with open("lab06/results/optimizer_study.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "group", "run", "optimizer", "lr", "scheduler",
        "final_train_loss", "best_val_accuracy", "final_val_accuracy", "test_accuracy",
    ])
    writer.writerows(rows)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, group, title in [
    (axes[0], "schedule", "Learning-rate schedules (Adam)"),
    (axes[1], "optimizer", "SGD + momentum vs Adam (no schedule)"),
]:
    for name, (run_group, history) in histories.items():
        if run_group == group:
            ax.plot(
                [row["epoch"] for row in history],
                [row["validation_accuracy"] for row in history],
                marker="o", label=name,
            )
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.grid(True)
    ax.legend()
axes[0].set_ylabel("Validation accuracy")
fig.tight_layout()
fig.savefig("lab06/results/optimizer_study.png", dpi=150)
print("\nSaved: lab06/results/optimizer_study.csv and optimizer_study.png")