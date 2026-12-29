import sys
from statistics import median

import torch
from torch import nn
from torch.ao.quantization import quantize_dynamic

sys.path.insert(0, "lab07/src")
from common import CNN, latency_ms

BACKEND = "fbgemm"
torch.backends.quantized.engine = BACKEND


def load_model(name):
    state = torch.load(f"lab07/checkpoints/{name}.pt")
    model = CNN(len(state["conv1.bias"]), len(state["conv2.bias"]), len(state["fc1.bias"]))
    model.load_state_dict(state)
    return model.eval()


def to_dynamic(model):
    return quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def measure_latency(models, threads):
    default_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    for model in models.values():
        latency_ms(model)
    rounds = [{name: latency_ms(model) for name, model in models.items()} for _ in range(5)]
    torch.set_num_threads(default_threads)
    return {name: median(result[name] for result in rounds) for name in models}