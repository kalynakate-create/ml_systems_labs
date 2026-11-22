"""Task 3: vary num_workers in [0,1,2,4,8], time one epoch of data loading
+ a cheap no-op "training" step for each, and plot to find the bottleneck.
"""

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from data import get_dataloaders
from model import BaselineCNN
from train import load_config, set_seed

WORKER_COUNTS = [0, 1, 2, 4, 8]


def time_one_epoch(num_workers, cfg):
    set_seed(cfg["seed"])
    train_loader, _ = get_dataloaders(
        batch_size=cfg["data"]["batch_size"], num_workers=num_workers,
        n_train=cfg["data"]["n_train"], n_test=cfg["data"]["n_test"],
    )
    model = BaselineCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.perf_counter()
    for x, y in train_loader:
        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()
    return time.perf_counter() - t0


def main():
    cfg = load_config("config.yaml")
    results = {}
    for nw in WORKER_COUNTS:
        # warm-up run (worker process spin-up cost shouldn't dominate the measurement)
        time_one_epoch(nw, cfg)
        t = time_one_epoch(nw, cfg)
        results[nw] = t
        print(f"num_workers={nw}: {t:.3f}s")

    best = min(results, key=results.get)
    worst = max(results, key=results.get)
    print(f"\nfastest: num_workers={best} ({results[best]:.3f}s)")
    print(f"slowest: num_workers={worst} ({results[worst]:.3f}s)")

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(list(results.keys()), list(results.values()), marker="o")
    ax.set_xlabel("num_workers")
    ax.set_ylabel("epoch time (s)")
    ax.set_title("Epoch time vs num_workers (6000 train images, batch 128)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("worker_study.png", dpi=150)
    print("\nsaved plot to worker_study.png")

    return results


if __name__ == "__main__":
    main()
