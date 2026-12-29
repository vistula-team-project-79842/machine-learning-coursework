import matplotlib.pyplot as plt
import pandas as pd

results = pd.read_csv("lab07/results/pruning.csv")
baseline = pd.read_csv("lab07/results/baseline.csv")["test_accuracy"][0]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for method, ax, color in [
    ("global", axes[0], "tab:blue"),
    ("layer", axes[0], "tab:orange"),
    ("structured", axes[1], "tab:green"),
]:
    data = results[results["method"] == method]
    ax.plot(data["sparsity"], data["accuracy_after_finetune"], marker="o", color=color,
            label=f"{method}, after fine-tuning")
    ax.plot(data["sparsity"], data["accuracy_before_finetune"], marker="x", color=color,
            linestyle="--", alpha=0.6, label=f"{method}, before fine-tuning")

axes[0].set_title("Unstructured pruning")
axes[0].set_xlabel("Fraction of weights set to zero")
axes[0].set_ylabel("Test accuracy")
axes[1].set_title("Structured pruning")
axes[1].set_xlabel("Fraction of filters removed")
for ax in axes:
    ax.axhline(baseline, color="gray", linestyle=":", label="Baseline")
    ax.grid(True)
    ax.legend()
fig.tight_layout()
fig.savefig("lab07/results/pruning_curves.png", dpi=150)
print("Saved: lab07/results/pruning_curves.png")