import time

import torch
import torch.nn as nn
import torch.optim as optim

from data import get_dataloaders
from model import BaselineCNN, count_params

SEED = 42
EPOCHS = 10
LR = 0.001
CKPT_PATH = "baseline.pt"


def set_seed(seed=SEED):
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        logits = model(x)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / total


def train_baseline():
    set_seed()
    train_loader, test_loader = get_dataloaders(batch_size=128, num_workers=2)

    model = BaselineCNN()
    print(f"BaselineCNN params: {count_params(model):,}")
    opt = optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.perf_counter()
    for epoch in range(EPOCHS):
        model.train()
        for x, y in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        acc = evaluate(model, test_loader)
        print(f"epoch {epoch+1}/{EPOCHS}  test_acc={acc:.4f}")
    train_time = time.perf_counter() - t0

    final_acc = evaluate(model, test_loader)
    torch.save(model.state_dict(), CKPT_PATH)
    print(f"Saved {CKPT_PATH}  final_acc={final_acc:.4f}  train_time={train_time:.1f}s")
    return final_acc, train_time


if __name__ == "__main__":
    train_baseline()
