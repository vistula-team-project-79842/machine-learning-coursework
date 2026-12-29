import csv

import torch


def quantize(weights, bits, per_channel):
    highest = 2 ** (bits - 1) - 1
    if per_channel:
        largest = weights.abs().flatten(1).max(dim=1).values.view(-1, 1, 1, 1)
    else:
        largest = weights.abs().max()
    scale = largest / highest
    integers = torch.round(weights / scale).clamp(-highest, highest).to(torch.int8)
    return integers, scale


def dequantize(integers, scale):
    return integers.float() * scale


weights = torch.load("lab07/checkpoints/baseline.pt")["conv2.weight"]
print(f"conv2.weight: shape {tuple(weights.shape)}, largest value {weights.abs().max():.4f}")

rows = []
for bits in [8, 4, 2]:
    for name, per_channel in [("per-tensor", False), ("per-channel", True)]:
        integers, scale = quantize(weights, bits, per_channel)
        restored = dequantize(integers, scale)
        mse = ((weights - restored) ** 2).mean().item()
        zeros = (integers == 0).float().mean().item()
        rows.append([bits, name, 2 ** bits - 1, f"{mse:.3e}", f"{zeros:.4f}"])
        print(f"{bits}-bit {name}: MSE={mse:.3e}, weights rounded to zero={zeros:.1%}")

with open("lab08/results/manual_quantization.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["bits", "scaling", "levels", "mse", "fraction_zero"])
    writer.writerows(rows)
print("Saved: lab08/results/manual_quantization.csv")