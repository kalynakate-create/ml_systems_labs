"""Task 4: batch-size study over [32,64,128,256,512]. Records throughput
(samples/s), peak memory (CPU: resource.getrusage peak RSS; this container
has no GPU so torch.cuda.max_memory_allocated is unavailable), and final
accuracy after 5 epochs.
"""

import resource
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from data import get_dataloaders
from model import BaselineCNN
from train import evaluate, load_config, set_seed

BATCH_SIZES = [32, 64, 128, 256, 512]
EPOCHS = 5


def run_one_batch_size(bs, cfg):
    set_seed(cfg["seed"])
    train_loader, test_loader = get_dataloaders(
        batch_size=bs, num_workers=cfg["data"]["num_workers"],
        n_train=cfg["data"]["n_train"], n_test=cfg["data"]["n_test"],
    )
    model = BaselineCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    loss_fn = nn.CrossEntropyLoss()

    n_samples = 0
    t0 = time.perf_counter()
    for _ in range(EPOCHS):
        for x, y in train_loader:
            optimizer.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
            n_samples += x.size(0)
    elapsed = time.perf_counter() - t0

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KB -> MB on Linux
    test_acc, _ = evaluate(model, test_loader)
    throughput = n_samples / elapsed
    return throughput, peak_rss_mb, test_acc, elapsed


def main():
    cfg = load_config("config.yaml")
    rows = []
    for bs in BATCH_SIZES:
        throughput, peak_mb, acc, elapsed = run_one_batch_size(bs, cfg)
        rows.append((bs, throughput, peak_mb, acc, elapsed))
        print(f"batch_size={bs:>4}: throughput={throughput:8.1f} samples/s  "
              f"peak_rss={peak_mb:7.1f} MB  acc@5ep={acc:.4f}  ({elapsed:.2f}s total)")

    print(f"\n{'batch':>6}{'samples/s':>12}{'peak RSS MB':>14}{'acc@5ep':>10}")
    for bs, thr, mb, acc, _ in rows:
        print(f"{bs:>6}{thr:>12.1f}{mb:>14.1f}{acc:>10.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    bss = [r[0] for r in rows]
    axes[0].plot(bss, [r[1] for r in rows], marker="o")
    axes[0].set_xlabel("batch size"); axes[0].set_ylabel("samples/s"); axes[0].set_title("Throughput")
    axes[1].plot(bss, [r[2] for r in rows], marker="o", color="tab:orange")
    axes[1].set_xlabel("batch size"); axes[1].set_ylabel("peak RSS (MB)"); axes[1].set_title("Peak memory")
    axes[2].plot(bss, [r[3] for r in rows], marker="o", color="tab:green")
    axes[2].set_xlabel("batch size"); axes[2].set_ylabel("accuracy"); axes[2].set_title("Accuracy after 5 epochs")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("batch_study.png", dpi=150)
    print("\nsaved plot to batch_study.png")

    return rows


if __name__ == "__main__":
    main()
