import io
import random
import time
from statistics import median

import numpy as np
import torch
from torch import nn
from torch.utils.data import random_split
from torchvision import datasets


class CNN(nn.Module):
    def __init__(self, conv1, conv2, hidden):
        super().__init__()
        self.conv1 = nn.Conv2d(1, conv1, 3, padding=1)
        self.conv2 = nn.Conv2d(conv1, conv2, 3, padding=1)
        self.fc1 = nn.Linear(conv2 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = torch.relu(self.fc1(x.flatten(1)))
        return self.fc2(x)


def make_baseline():
    return CNN(32, 64, 320)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_data():
    def to_tensors(dataset):
        images = dataset.data.float().div(255).sub(0.2860).div(0.3530)
        return images.unsqueeze(1), dataset.targets

    train_images, train_labels = to_tensors(datasets.FashionMNIST("data", train=True, download=True))
    test = to_tensors(datasets.FashionMNIST("data", train=False, download=True))

    train_part, validation_part = random_split(
        range(60000), [55000, 5000], generator=torch.Generator().manual_seed(42)
    )
    train = (train_images[train_part.indices], train_labels[train_part.indices])
    validation = (train_images[validation_part.indices], train_labels[validation_part.indices])
    return train, validation, test


def accuracy(model, data):
    model.eval()
    images, labels = data
    correct = 0
    with torch.no_grad():
        for i in range(0, len(labels), 256):
            correct += (model(images[i:i + 256]).argmax(1) == labels[i:i + 256]).sum().item()
    return correct / len(labels)


def train_model(model, train, validation, epochs, lr=0.001, batch_size=128):
    images, labels = train
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_function = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(42 + epoch))
        total_loss = 0.0
        for batch in order.split(batch_size):
            optimizer.zero_grad()
            loss = loss_function(model(images[batch]), labels[batch])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        print(
            f"Epoch {epoch}/{epochs}: train_loss={total_loss / len(labels):.4f}, "
            f"val_acc={accuracy(model, validation):.4f}",
            flush=True,
        )


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def size_kb(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getbuffer().nbytes / 1024


def latency_ms(model, runs=100):
    model.eval()
    image = torch.randn(1, 1, 28, 28, generator=torch.Generator().manual_seed(42))
    times = []
    with torch.no_grad():
        model(image)
        for _ in range(runs):
            start = time.perf_counter()
            model(image)
            times.append((time.perf_counter() - start) * 1000)
    return median(times)