import json
import random
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch
import yaml
from torch import nn

SEED = 42
EPOCHS = 10
MODEL_PATH = Path("project/results/baseline.pt")


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def make_model():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 7 * 7, 10),
    )


def load_split(data, name, normalization):
    images = torch.from_numpy(data[f"{name}_images"]).float().div(255)
    images = (images - normalization["mean"]) / normalization["std"]
    return images.unsqueeze(1), torch.from_numpy(data[f"{name}_labels"])


def accuracy(model, images, labels):
    model.eval()
    with torch.no_grad():
        predictions = torch.cat([model(batch).argmax(1) for batch in images.split(256)])
    return (predictions == labels).float().mean().item()


def latency_ms(model, image):
    model.eval()
    times = []
    with torch.no_grad():
        model(image)
        for _ in range(100):
            start = time.perf_counter()
            model(image)
            times.append((time.perf_counter() - start) * 1000)
    return median(times)


if __name__ == "__main__":
    set_seed()
    data = np.load("data/processed/fashion_mnist.npz")
    with open("project/results/data_config.yaml", encoding="utf-8") as file:
        normalization = yaml.safe_load(file)["normalization_from_train"]

    train_images, train_labels = load_split(data, "train", normalization)
    validation = load_split(data, "validation", normalization)
    test = load_split(data, "test", normalization)

    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_function = nn.CrossEntropyLoss()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch in torch.randperm(len(train_labels)).split(128):
            optimizer.zero_grad()
            loss_function(model(train_images[batch]), train_labels[batch]).backward()
            optimizer.step()
        scheduler.step()
        print(f"Epoch {epoch}/{EPOCHS}: val_acc={accuracy(model, *validation):.4f}", flush=True)

    torch.save(model.state_dict(), MODEL_PATH)
    metrics = {
        "model": "baseline_cnn_float32",
        "seed": SEED,
        "epochs": EPOCHS,
        "parameters": sum(p.numel() for p in model.parameters()),
        "validation_accuracy": round(accuracy(model, *validation), 4),
        "test_accuracy": round(accuracy(model, *test), 4),
        "latency_ms": round(latency_ms(model, test[0][:1]), 4),
        "size_kb": round(MODEL_PATH.stat().st_size / 1024, 1),
    }
    metrics["meets_latency_limit_50_ms"] = metrics["latency_ms"] <= 50
    metrics["meets_size_limit_5_mb"] = metrics["size_kb"] <= 5 * 1024
    metrics["meets_accuracy_target_0.91"] = metrics["test_accuracy"] >= 0.91

    with open("project/results/metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    print(json.dumps(metrics, indent=2))