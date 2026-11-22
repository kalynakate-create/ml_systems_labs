"""Task 2: profile one training epoch with torch.profiler and report the
share of time spent on data loading, forward pass, backward pass, and
optimizer step.
"""

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, record_function

from data import get_dataloaders
from model import BaselineCNN
from train import load_config, set_seed


def profile_one_epoch(cfg):
    set_seed(cfg["seed"])
    train_loader, _ = get_dataloaders(
        batch_size=cfg["data"]["batch_size"], num_workers=cfg["data"]["num_workers"],
        n_train=cfg["data"]["n_train"], n_test=cfg["data"]["n_test"],
    )
    model = BaselineCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    loss_fn = nn.CrossEntropyLoss()

    with profile(activities=[ProfilerActivity.CPU], record_shapes=False) as prof:
        data_iter = iter(train_loader)
        for _ in range(len(train_loader)):
            with record_function("data_loading"):
                x, y = next(data_iter)
            with record_function("forward"):
                out = model(x)
                loss = loss_fn(out, y)
            with record_function("backward"):
                optimizer.zero_grad()
                loss.backward()
            with record_function("optimizer_step"):
                optimizer.step()

    events = prof.key_averages()
    buckets = {"data_loading": 0.0, "forward": 0.0, "backward": 0.0, "optimizer_step": 0.0}
    for e in events:
        if e.key in buckets:
            buckets[e.key] += e.cpu_time_total  # microseconds, self time via record_function scope

    total = sum(buckets.values())
    print(f"{'stage':<16}{'time (ms)':>12}{'share':>10}")
    for k, v in buckets.items():
        print(f"{k:<16}{v / 1000:>12.2f}{v / total * 100:>9.1f}%")
    print(f"{'total':<16}{total / 1000:>12.2f}{'100.0%':>10}")

    print("\n=== torch.profiler top-10 ops by self CPU time ===")
    print(events.table(sort_by="self_cpu_time_total", row_limit=10))

    return buckets, total


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    profile_one_epoch(cfg)
