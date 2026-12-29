import sys
import time

import numpy as np
import torch
from torchvision import datasets

sys.path.insert(0, "lab07/src")
from common import CNN, set_seed

WARMUP = 10
RUNS = 100


def load_model():
    model = CNN(32, 64, 320)
    model.load_state_dict(torch.load("lab07/checkpoints/baseline.pt"))
    return model.eval()


def load_images(count):
    test = datasets.FashionMNIST("data", train=False, download=True)
    images = test.data[:count].float().div(255).sub(0.2860).div(0.3530)
    return images.unsqueeze(1)


def time_runs(function, runs=RUNS, warmup=WARMUP):
    for _ in range(warmup):
        function()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        function()
        times.append((time.perf_counter() - start) * 1000)
    return np.array(times)


def percentiles(times):
    p50, p95, p99 = np.percentile(times, [50, 95, 99])
    return {"p50_ms": p50, "p95_ms": p95, "p99_ms": p99}