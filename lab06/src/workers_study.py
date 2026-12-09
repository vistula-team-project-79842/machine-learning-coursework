import csv
import sys
import time
from statistics import median


def time_loading(loader):
    start = time.perf_counter()
    for images, labels in loader:
        pass
    return time.perf_counter() - start


def time_training(loader, model, optimizer, loss_function):
    model.train()
    start = time.perf_counter()
    for images, labels in loader:
        optimizer.zero_grad()
        loss = loss_function(model(images), labels)
        loss.backward()
        optimizer.step()
    return time.perf_counter() - start


def median_seconds(function, runs=5):
    function()  # warm-up
    return median(function() for _ in range(runs))


if __name__ == "__main__":
    # Imports are here so that worker processes do not load them again.
    import matplotlib.pyplot as plt
    from torch import nn

    from model import CNN
    from train import load_config, make_loaders, make_optimizer, set_seed

    config_path = sys.argv[1] if len(sys.argv) > 1 else "lab06/config.yaml"
    config = load_config(config_path)

    rows = []
    for workers in [0, 1, 2, 4, 8]:
        config["data"]["num_workers"] = workers
        set_seed(config["seed"])
        train_loader, _, _, _ = make_loaders(config)
        samples = len(train_loader.dataset)

        model = CNN()
        optimizer = make_optimizer(config, model)
        loss_function = nn.CrossEntropyLoss()

        loading = median_seconds(lambda: time_loading(train_loader))
        training = median_seconds(
            lambda: time_training(train_loader, model, optimizer, loss_function)
        )

        rows.append([
            workers,
            f"{loading:.3f}", f"{samples / loading:.0f}",
            f"{training:.3f}", f"{samples / training:.0f}",
        ])
        print(
            f"num_workers={workers}: loading only {samples / loading:.0f} samples/s, "
            f"training {samples / training:.0f} samples/s",
            flush=True,
        )

    with open("lab06/results/workers_study.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "num_workers",
            "loading_seconds", "loading_samples_per_s",
            "training_seconds", "training_samples_per_s",
        ])
        writer.writerows(rows)

    workers = [row[0] for row in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(workers, [float(row[2]) for row in rows], marker="o", label="Data loading only")
    ax.plot(workers, [float(row[4]) for row in rows], marker="o", label="Full training step")
    ax.set_xlabel("num_workers")
    ax.set_ylabel("Throughput (samples/s)")
    ax.set_title("Effect of num_workers (median of 5 epochs)")
    ax.set_xticks(workers)
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig("lab06/results/workers_study.png", dpi=150)
    print("Saved: lab06/results/workers_study.png")