"""Task 5: compare StepLR, CosineAnnealingLR, ReduceLROnPlateau x
SGD+momentum vs Adam, under equal 10-epoch budgets.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from data import get_dataloaders
from model import BaselineCNN
from train import build_optimizer, build_scheduler, evaluate, load_config, set_seed

SCHEDULES = ["step", "cosine", "plateau"]
OPTIMIZERS = ["sgd", "adam"]
EPOCHS = 10


def run_config(optimizer_name, scheduler_name, cfg):
    set_seed(cfg["seed"])
    train_loader, test_loader = get_dataloaders(
        batch_size=cfg["data"]["batch_size"], num_workers=cfg["data"]["num_workers"],
        n_train=cfg["data"]["n_train"], n_test=cfg["data"]["n_test"],
    )
    model = BaselineCNN()
    local_cfg = dict(cfg)
    local_cfg["train"] = dict(cfg["train"], optimizer=optimizer_name, scheduler=scheduler_name,
                               epochs=EPOCHS,
                               lr=0.01 if optimizer_name == "sgd" else 0.001)
    optimizer = build_optimizer(model, local_cfg)
    scheduler = build_scheduler(optimizer, local_cfg)
    loss_fn = nn.CrossEntropyLoss()

    accs = []
    for _ in range(EPOCHS):
        for x, y in train_loader:
            optimizer.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
        test_acc, test_loss = evaluate(model, test_loader)
        accs.append(test_acc)
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(test_loss)
        elif scheduler is not None:
            scheduler.step()
    return accs


def main():
    cfg = load_config("config.yaml")
    results = {}
    for opt in OPTIMIZERS:
        for sched in SCHEDULES:
            accs = run_config(opt, sched, cfg)
            results[(opt, sched)] = accs
            print(f"{opt:>4} + {sched:<8}: final acc={accs[-1]:.4f}  "
                  f"(curve: {[round(a, 3) for a in accs]})")

    print(f"\n{'optimizer':>10}{'scheduler':>12}{'final_acc':>12}{'best_acc':>12}")
    for (opt, sched), accs in results.items():
        print(f"{opt:>10}{sched:>12}{accs[-1]:>12.4f}{max(accs):>12.4f}")

    fig, ax = plt.subplots(figsize=(6, 4))
    for (opt, sched), accs in results.items():
        ax.plot(range(1, EPOCHS + 1), accs, marker="o", label=f"{opt}+{sched}")
    ax.set_xlabel("epoch"); ax.set_ylabel("test accuracy")
    ax.set_title("Optimizer x LR-schedule, 10-epoch budget")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("lr_schedule_study.png", dpi=150)
    print("\nsaved plot to lr_schedule_study.png")

    return results


if __name__ == "__main__":
    main()
