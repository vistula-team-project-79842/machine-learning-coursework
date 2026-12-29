import csv

import torch

from common import CNN, accuracy, count_parameters, load_data, make_baseline, set_seed, train_model

LAYERS = ["conv1", "conv2", "fc1", "fc2"]


def load_baseline():
    model = make_baseline()
    model.load_state_dict(torch.load("lab07/checkpoints/baseline.pt"))
    return model


def smallest_removed(weights, sparsity):
    magnitudes = weights.abs().flatten()
    mask = torch.ones_like(magnitudes)
    mask[magnitudes.argsort()[:round(sparsity * len(magnitudes))]] = 0
    return mask.view_as(weights)


def make_masks(weights, sparsity, scope):
    if scope == "layer":
        return [smallest_removed(w, sparsity) for w in weights]
    joined = torch.cat([w.flatten() for w in weights])
    parts = smallest_removed(joined, sparsity).split([w.numel() for w in weights])
    return [part.view_as(w) for part, w in zip(parts, weights)]


def prune_weights(sparsity, scope):
    model = load_baseline()
    weights = [getattr(model, name).weight for name in LAYERS]
    masks = make_masks([w.detach() for w in weights], sparsity, scope)
    for weight, mask in zip(weights, masks):
        weight.data.mul_(mask)
        weight.register_hook(lambda gradient, mask=mask: gradient * mask)
    return model


def strongest_filters(weight, fraction):
    norms = weight.flatten(1).norm(dim=1)
    keep = len(norms) - round(fraction * len(norms))
    return norms.argsort(descending=True)[:keep].sort().values


def prune_filters(fraction):
    big = load_baseline()
    keep1 = strongest_filters(big.conv1.weight.detach(), fraction)
    keep2 = strongest_filters(big.conv2.weight.detach(), fraction)
    small = CNN(len(keep1), len(keep2), big.fc1.out_features)

    fc1_weight = big.fc1.weight.detach().view(big.fc1.out_features, -1, 7, 7)
    small.load_state_dict({
        "conv1.weight": big.conv1.weight.detach()[keep1],
        "conv1.bias": big.conv1.bias.detach()[keep1],
        "conv2.weight": big.conv2.weight.detach()[keep2][:, keep1],
        "conv2.bias": big.conv2.bias.detach()[keep2],
        "fc1.weight": fc1_weight[:, keep2].flatten(1),
        "fc1.bias": big.fc1.bias.detach(),
        "fc2.weight": big.fc2.weight.detach(),
        "fc2.bias": big.fc2.bias.detach(),
    })
    return small


def zero_fraction(model):
    weights = [getattr(model, name).weight for name in LAYERS]
    return sum((w == 0).sum().item() for w in weights) / sum(w.numel() for w in weights)


if __name__ == "__main__":
    set_seed()
    train, validation, test = load_data()

    experiments = [("global", s) for s in [0, 0.25, 0.5, 0.75, 0.9, 0.95]]
    experiments += [("layer", s) for s in [0, 0.25, 0.5, 0.75, 0.9, 0.95]]
    experiments += [("structured", s) for s in [0.1, 0.25, 0.5]]

    rows = []
    for method, sparsity in experiments:
        print(f"\n=== {method} {sparsity} ===", flush=True)
        if method == "structured":
            model = prune_filters(sparsity)
        else:
            model = prune_weights(sparsity, method)

        before = accuracy(model, test)
        train_model(model, train, validation, epochs=3, lr=0.0003)
        after = accuracy(model, test)
        torch.save(model.state_dict(), f"lab07/checkpoints/{method}_{sparsity}.pt")

        rows.append([
            method, sparsity, f"{zero_fraction(model):.4f}", count_parameters(model),
            f"{before:.4f}", f"{after:.4f}",
        ])
        print(f"Test accuracy: {before:.4f} before, {after:.4f} after fine-tuning", flush=True)

    with open("lab07/results/pruning.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "method", "sparsity", "measured_zero_fraction", "parameters",
            "accuracy_before_finetune", "accuracy_after_finetune",
        ])
        writer.writerows(rows)
    print("\nSaved: lab07/results/pruning.csv")