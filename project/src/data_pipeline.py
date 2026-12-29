import hashlib
from pathlib import Path

import numpy as np
import yaml
from sklearn.model_selection import train_test_split
from torchvision import datasets

SEED = 42
OUTPUT = Path("data/processed/fashion_mnist.npz")


def sha256(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def load_raw():
    train = datasets.FashionMNIST("data", train=True, download=True)
    test = datasets.FashionMNIST("data", train=False, download=True)
    return train.data.numpy(), train.targets.numpy(), test.data.numpy(), test.targets.numpy()


def validate(name, images, labels, expected_rows):
    checks = {
        "rows": len(images) == len(labels) == expected_rows,
        "image shape 28x28": images.shape[1:] == (28, 28),
        "pixel type uint8": images.dtype == np.uint8,
        "labels 0-9": set(np.unique(labels)) == set(range(10)),
        "no blank images": bool((images.reshape(len(images), -1).max(axis=1) > 0).all()),
    }
    lines = [f"{name}: {check} -> {'OK' if passed else 'VIOLATION'}" for check, passed in checks.items()]
    lines.append(f"{name}: images per class {np.bincount(labels).tolist()}")
    return lines, all(checks.values())


def remove_duplicates(train_images, train_labels, test_images):
    test_hashes = {image.tobytes() for image in test_images}
    seen = set()
    keep = []
    repeated = in_test = 0
    for index, image in enumerate(train_images):
        key = image.tobytes()
        if key in test_hashes:
            in_test += 1
        elif key in seen:
            repeated += 1
        else:
            seen.add(key)
            keep.append(index)
    return train_images[keep], train_labels[keep], repeated, in_test


if __name__ == "__main__":
    train_images, train_labels, test_images, test_labels = load_raw()

    train_report, train_ok = validate("train", train_images, train_labels, 60000)
    test_report, test_ok = validate("test", test_images, test_labels, 10000)
    if not (train_ok and test_ok):
        raise ValueError("\n".join(train_report + test_report))

    train_images, train_labels, repeated, in_test = remove_duplicates(
        train_images, train_labels, test_images
    )
    report = train_report + test_report + [
        f"Train images removed because they repeat another train image: {repeated}",
        f"Train images removed because they also appear in test: {in_test}",
    ]

    train_images, validation_images, train_labels, validation_labels = train_test_split(
        train_images, train_labels, test_size=5000, stratify=train_labels, random_state=SEED
    )
    arrays = {
        "train_images": train_images, "train_labels": train_labels,
        "validation_images": validation_images, "validation_labels": validation_labels,
        "test_images": test_images, "test_labels": test_labels,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT, **arrays)

    config = {
        "dataset": "Fashion-MNIST (torchvision.datasets.FashionMNIST)",
        "seed": SEED,
        "rows": {
            "train": len(train_images), "validation": len(validation_images), "test": len(test_images),
        },
        "normalization_from_train": {
            "mean": round(float(train_images.mean() / 255), 4),
            "std": round(float(train_images.std() / 255), 4),
        },
        "sha256": {name: sha256(array) for name, array in arrays.items()},
    }
    report.append(f"Rows after split: {config['rows']}")

    Path("project/results/data_validation.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    with open("project/results/data_config.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)

    print("\n".join(report))
    print("Normalization:", config["normalization_from_train"])