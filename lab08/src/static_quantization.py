import csv

import torch
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

from variants import BACKEND, load_model, measure_latency
from common import accuracy, load_data, set_seed, size_kb


def calibration_images(train_images):
    chosen = torch.randperm(len(train_images), generator=torch.Generator().manual_seed(42))[:500]
    return train_images[chosen]


def darken(images):
    pixels = images * 0.3530 + 0.2860
    return (pixels * 0.25 - 0.2860) / 0.3530


def to_static(model, images):
    prepared = prepare_fx(model, get_default_qconfig_mapping(BACKEND), images[:1])
    with torch.no_grad():
        prepared(images)
    return convert_fx(prepared)


if __name__ == "__main__":
    set_seed()
    train, _, test = load_data()
    images = calibration_images(train[0])

    baseline = load_model("baseline")
    models = {
        "baseline": baseline,
        "static_quant": to_static(baseline, images),
        "static_quant_dark_calibration": to_static(baseline, darken(images)),
    }

    all_threads = torch.get_num_threads()
    latency_all = measure_latency(models, all_threads)
    latency_one = measure_latency(models, 1)

    print(f"\nBackend: {BACKEND}, calibration images: {len(images)}")
    with open("lab08/results/static_quantization.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "model", "backend", "test_accuracy", "size_kb",
            f"latency_ms_{all_threads}_threads", "latency_ms_1_thread",
        ])
        for name, model in models.items():
            row = [
                name, "none" if name == "baseline" else BACKEND,
                f"{accuracy(model, test):.4f}", f"{size_kb(model):.1f}",
                f"{latency_all[name]:.4f}", f"{latency_one[name]:.4f}",
            ]
            writer.writerow(row)
            print(
                f"{name}: accuracy={row[2]}, size={row[3]} KB, "
                f"latency={row[4]} ms ({all_threads} threads), {row[5]} ms (1 thread)"
            )