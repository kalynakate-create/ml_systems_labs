"""Task 6: gradient accumulation. Emulate an effective batch size of 256
using physical batch 64 with 4 accumulation steps, and compare the
resulting training behaviour against true batch-256 training.
"""

import torch
import torch.nn as nn

from data import get_dataloaders
from model import BaselineCNN
from train import evaluate, load_config, set_seed

EPOCHS = 5
EFFECTIVE_BATCH = 256
MICRO_BATCH = 64
ACCUM_STEPS = EFFECTIVE_BATCH // MICRO_BATCH  # 4


def train_true_batch(cfg):
    set_seed(cfg["seed"])
    train_loader, test_loader = get_dataloaders(
        batch_size=EFFECTIVE_BATCH, num_workers=cfg["data"]["num_workers"],
        n_train=cfg["data"]["n_train"], n_test=cfg["data"]["n_test"],
    )
    model = BaselineCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    loss_fn = nn.CrossEntropyLoss()

    losses = []
    for _ in range(EPOCHS):
        epoch_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * x.size(0)
        losses.append(epoch_loss / len(train_loader.dataset))
    acc, _ = evaluate(model, test_loader)
    return losses, acc


def train_grad_accum(cfg):
    set_seed(cfg["seed"])
    train_loader, test_loader = get_dataloaders(
        batch_size=MICRO_BATCH, num_workers=cfg["data"]["num_workers"],
        n_train=cfg["data"]["n_train"], n_test=cfg["data"]["n_test"],
    )
    model = BaselineCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    loss_fn = nn.CrossEntropyLoss()

    losses = []
    for _ in range(EPOCHS):
        epoch_loss = 0.0
        optimizer.zero_grad()
        for i, (x, y) in enumerate(train_loader):
            out = model(x)
            loss = loss_fn(out, y) / ACCUM_STEPS
            loss.backward()
            epoch_loss += loss.item() * ACCUM_STEPS * x.size(0)
            if (i + 1) % ACCUM_STEPS == 0:
                optimizer.step()
                optimizer.zero_grad()
        optimizer.step()  # flush any partial trailing accumulation
        optimizer.zero_grad()
        losses.append(epoch_loss / len(train_loader.dataset))
    acc, _ = evaluate(model, test_loader)
    return losses, acc


def main():
    cfg = load_config("config.yaml")
    true_losses, true_acc = train_true_batch(cfg)
    accum_losses, accum_acc = train_grad_accum(cfg)

    print(f"{'epoch':>6}{'true batch=256':>16}{'accum 64x4':>16}")
    for i, (a, b) in enumerate(zip(true_losses, accum_losses)):
        print(f"{i:>6}{a:>16.4f}{b:>16.4f}")
    print(f"\nfinal test acc: true batch=256 -> {true_acc:.4f}, accum 64x4 -> {accum_acc:.4f}")
    max_diff = max(abs(a - b) for a, b in zip(true_losses, accum_losses))
    print(f"max per-epoch loss difference: {max_diff:.4f}")


if __name__ == "__main__":
    main()
