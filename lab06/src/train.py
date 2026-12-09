import argparse
import csv
import random
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from model import CNN


def load_config(path):
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def flatten(config, prefix=""):
    flat = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def make_loaders(config):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    root = config["data"]["root"]
    train_full = datasets.FashionMNIST(root=root, train=True, download=True, transform=transform)
    test_set = datasets.FashionMNIST(root=root, train=False, download=True, transform=transform)

    validation_size = config["data"]["validation_size"]
    train_set, validation_set = random_split(
        train_full,
        [len(train_full) - validation_size, validation_size],
        generator=torch.Generator().manual_seed(config["seed"]),
    )

    batch_size = config["training"]["batch_size"]
    workers = config["data"]["num_workers"]
    shuffle_generator = torch.Generator()

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=workers, generator=shuffle_generator,
    )
    validation_loader = DataLoader(validation_set, batch_size=256, num_workers=workers)
    test_loader = DataLoader(test_set, batch_size=256, num_workers=workers)
    return train_loader, validation_loader, test_loader, shuffle_generator


def make_optimizer(config, model):
    settings = config["optimizer"]
    if settings["name"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=settings["lr"])
    if settings["name"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=settings["lr"], momentum=settings["momentum"])
    raise ValueError(f"Unknown optimizer: {settings['name']}")


def make_scheduler(config, optimizer):
    settings = config["scheduler"]
    if settings["name"] == "none":
        return None
    if settings["name"] == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=settings["step_size"], gamma=settings["gamma"]
        )
    if settings["name"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config["training"]["epochs"]
        )
    if settings["name"] == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=settings["gamma"], patience=settings["patience"]
        )
    raise ValueError(f"Unknown scheduler: {settings['name']}")


def evaluate(model, loader, loss_function):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            total_loss += loss_function(outputs, labels).item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def run(config):
    set_seed(config["seed"])
    train_loader, validation_loader, test_loader, shuffle_generator = make_loaders(config)

    model = CNN()
    optimizer = make_optimizer(config, model)
    scheduler = make_scheduler(config, optimizer)
    loss_function = nn.CrossEntropyLoss()

    epochs = config["training"]["epochs"]
    accumulation_steps = config["training"]["accumulation_steps"]
    stop_after_epoch = config["training"]["stop_after_epoch"]

    checkpoint_folder = Path(config["checkpoint"]["folder"])
    checkpoint_folder.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_folder / f"{config['mlflow']['run_name']}.pt"

    start_epoch = 1
    history = []
    run_id = None

    if config["checkpoint"]["resume"] and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        history = checkpoint["history"]
        run_id = checkpoint["mlflow_run_id"]
        print(f"Resumed from {checkpoint_path} at epoch {start_epoch}", flush=True)

    tracking_folder = Path(config["mlflow"]["tracking_folder"]).resolve()
    mlflow.set_tracking_uri(tracking_folder.as_uri())
    mlflow.set_experiment(config["mlflow"]["experiment"])

    with mlflow.start_run(run_id=run_id, run_name=config["mlflow"]["run_name"]) as active_run:
        if run_id is None:
            mlflow.log_params(flatten(config))

        for epoch in range(start_epoch, epochs + 1):
            # Same shuffle order for an epoch, also after resuming.
            shuffle_generator.manual_seed(config["seed"] + epoch)

            model.train()
            total_loss = 0.0
            total_samples = 0
            optimizer.zero_grad()
            start = time.perf_counter()

            for step, (images, labels) in enumerate(train_loader, start=1):
                outputs = model(images)
                loss = loss_function(outputs, labels)
                (loss / accumulation_steps).backward()

                if step % accumulation_steps == 0 or step == len(train_loader):
                    optimizer.step()
                    optimizer.zero_grad()

                total_loss += loss.item() * labels.size(0)
                total_samples += labels.size(0)

            epoch_time = time.perf_counter() - start
            train_loss = total_loss / total_samples
            validation_loss, validation_accuracy = evaluate(model, validation_loader, loss_function)
            learning_rate = optimizer.param_groups[0]["lr"]

            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(validation_loss)
            elif scheduler is not None:
                scheduler.step()

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
                "learning_rate": learning_rate,
                "epoch_seconds": epoch_time,
                "throughput": total_samples / epoch_time,
            }
            history.append(row)
            mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)

            print(
                f"Epoch {epoch}/{epochs}: train_loss={train_loss:.4f}, "
                f"val_loss={validation_loss:.4f}, val_acc={validation_accuracy:.4f}, "
                f"lr={learning_rate:.6f}, {total_samples / epoch_time:.0f} samples/s",
                flush=True,
            )

            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "epoch": epoch,
                "history": history,
                "mlflow_run_id": active_run.info.run_id,
            }, checkpoint_path)

            if stop_after_epoch is not None and epoch == stop_after_epoch:
                print(f"Stopped after epoch {epoch} (simulated interruption)", flush=True)
                return {"history": history, "test_accuracy": None}

        test_loss, test_accuracy = evaluate(model, test_loader, loss_function)
        mlflow.log_metric("test_accuracy", test_accuracy)
        print(f"Test accuracy: {test_accuracy:.4f}", flush=True)

        history_path = Path("lab06/results") / f"{config['mlflow']['run_name']}_history.csv"
        with open(history_path, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

        mlflow.log_artifact(str(history_path))
        mlflow.log_dict(config, "config.yaml")
        mlflow.pytorch.log_model(model, "model")

    return {"history": history, "test_accuracy": test_accuracy}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="lab06/config.yaml")
    arguments = parser.parse_args()
    run(load_config(arguments.config))