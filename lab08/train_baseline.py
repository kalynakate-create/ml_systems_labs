"""Task 1: train the oversized baseline CNN (~0.9M params) on Fashion-MNIST.
Records accuracy, parameter count, on-disk size, and inference latency.
"""

import os
import time

import torch
import torch.nn as nn

from data import get_dataloaders
from model import BaselineCNN, count_params

SEED = 42
EPOCHS = 10
LR = 0.001
CKPT_PATH = "baseline.pt"


def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
    model.train()
    return correct / total


def measure_latency(model, example, n=100):
    model.eval()
    with torch.no_grad():
        for _ in range(10):
            model(example)
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            model(example)
            times.append(time.perf_counter() - t0)
    model.train()
    times.sort()
    return times[len(times) // 2]  # median


def train_baseline():
    torch.manual_seed(SEED)
    train_loader, test_loader = get_dataloaders(batch_size=128, num_workers=2,
                                                 n_train=6000, n_test=1500)
    model = BaselineCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
        acc = evaluate(model, test_loader)
        print(f"epoch {epoch}: test_acc={acc:.4f}")

    torch.save(model.state_dict(), CKPT_PATH)
    size_kb = os.path.getsize(CKPT_PATH) / 1024
    example = next(iter(test_loader))[0][:1]
    latency_ms = measure_latency(model, example) * 1000

    print(f"\nBaselineCNN: {count_params(model):,} params, "
          f"accuracy={acc:.4f}, size={size_kb:.1f} KB, "
          f"single-image latency (median of 100)={latency_ms:.3f} ms")
    return model, acc, size_kb, latency_ms


if __name__ == "__main__":
    train_baseline()
