"""Task 1: YAML-config-driven training script with seed, checkpoint saving,
and MLflow experiment logging (params, metrics, artifacts).
"""

import argparse
import os
import time

import mlflow
import torch
import torch.nn as nn
import yaml

from data import get_dataloaders
from model import BaselineCNN, count_params


def set_seed(seed):
    torch.manual_seed(seed)


def build_optimizer(model, cfg):
    if cfg["train"]["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg["train"]["lr"],
                                momentum=cfg["train"]["momentum"])
    return torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])


def build_scheduler(optimizer, cfg):
    kind = cfg["train"]["scheduler"]
    if kind == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg["train"]["step_size"],
                                                gamma=cfg["train"]["gamma"])
    if kind == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["train"]["epochs"])
    if kind == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=1)
    return None


def evaluate(model, loader):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    loss_fn = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            loss_sum += loss_fn(out, y).item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
    model.train()
    return correct / total, loss_sum / total


def train(cfg, start_epoch=0, resume_from=None, log_mlflow=True):
    set_seed(cfg["seed"])
    os.makedirs(cfg["checkpoint"]["dir"], exist_ok=True)

    train_loader, test_loader = get_dataloaders(
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        n_train=cfg["data"]["n_train"],
        n_test=cfg["data"]["n_test"],
    )

    model = BaselineCNN()
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    loss_fn = nn.CrossEntropyLoss()

    if resume_from is not None:
        ckpt = torch.load(resume_from, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        print(f"Resumed from {resume_from} at epoch {ckpt['epoch']}")

    if log_mlflow:
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
        run_ctx = mlflow.start_run()
        mlflow.log_params({
            "seed": cfg["seed"], "batch_size": cfg["data"]["batch_size"],
            "num_workers": cfg["data"]["num_workers"], "optimizer": cfg["train"]["optimizer"],
            "lr": cfg["train"]["lr"], "scheduler": cfg["train"]["scheduler"],
            "epochs": cfg["train"]["epochs"], "model_params": count_params(model),
        })
    else:
        run_ctx = None

    history = []
    for epoch in range(start_epoch, cfg["train"]["epochs"]):
        t0 = time.perf_counter()
        running_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)
        train_loss = running_loss / len(train_loader.dataset)
        test_acc, test_loss = evaluate(model, test_loader)
        epoch_time = time.perf_counter() - t0

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(test_loss)
            else:
                scheduler.step()

        history.append({"epoch": epoch, "train_loss": train_loss,
                         "test_loss": test_loss, "test_acc": test_acc, "time": epoch_time})
        print(f"epoch {epoch}: train_loss={train_loss:.4f} test_loss={test_loss:.4f} "
              f"test_acc={test_acc:.4f} ({epoch_time:.2f}s)")

        if log_mlflow:
            mlflow.log_metrics({"train_loss": train_loss, "test_loss": test_loss,
                                 "test_acc": test_acc, "epoch_time_s": epoch_time}, step=epoch)

        if cfg["checkpoint"]["save_every_epoch"]:
            ckpt_path = os.path.join(cfg["checkpoint"]["dir"], f"epoch_{epoch}.pt")
            torch.save({"epoch": epoch + 1, "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict()}, ckpt_path)

    if log_mlflow:
        final_ckpt = os.path.join(cfg["checkpoint"]["dir"], "final.pt")
        torch.save(model.state_dict(), final_ckpt)
        mlflow.log_artifact(final_ckpt)
        mlflow.end_run()

    return model, history


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--resume", default=None, help="checkpoint path to resume from")
    parser.add_argument("--start-epoch", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    model, history = train(cfg, start_epoch=args.start_epoch, resume_from=args.resume)
    print(f"\nfinal test accuracy: {history[-1]['test_acc']:.4f}")
