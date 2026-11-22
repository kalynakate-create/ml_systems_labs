"""Task 2-3: magnitude pruning (global + per-layer) at sparsity targets
[0, 0.25, 0.5, 0.75, 0.9, 0.95], 3-epoch fine-tune with mask fixed;
structured (whole-filter, L2-norm) pruning at [10%, 25%, 50%]. Plots
accuracy vs sparsity for both, measures latency, and compares dense vs
sparse on-disk size.
"""

import copy
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from data import get_dataloaders
from model import BaselineCNN
from train_baseline import CKPT_PATH, evaluate, measure_latency

SPARSITIES = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95]
STRUCTURED_FRACTIONS = [0.10, 0.25, 0.50]
FINE_TUNE_EPOCHS = 3
LR = 0.0005
PRUNABLE_LAYERS = ["conv1", "conv2", "conv3", "fc1", "fc2"]
CONV_LAYERS = ["conv1", "conv2", "conv3"]


def load_baseline():
    model = BaselineCNN()
    model.load_state_dict(torch.load(CKPT_PATH, weights_only=True))
    return model


def fine_tune(model, train_loader, epochs=FINE_TUNE_EPOCHS, lr=LR):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
    return model


def actual_sparsity(model):
    zeros, total = 0, 0
    for name in PRUNABLE_LAYERS:
        w = getattr(model, name).weight
        zeros += (w == 0).sum().item()
        total += w.numel()
    return zeros / total


def apply_global_magnitude_pruning(model, sparsity):
    if sparsity == 0.0:
        return model
    params = [(getattr(model, name), "weight") for name in PRUNABLE_LAYERS]
    prune.global_unstructured(params, pruning_method=prune.L1Unstructured, amount=sparsity)
    return model


def apply_perlayer_magnitude_pruning(model, sparsity):
    if sparsity == 0.0:
        return model
    for name in PRUNABLE_LAYERS:
        prune.l1_unstructured(getattr(model, name), "weight", amount=sparsity)
    return model


def apply_structured_pruning(model, fraction):
    if fraction == 0.0:
        return model
    for name in CONV_LAYERS:
        prune.ln_structured(getattr(model, name), "weight", amount=fraction, n=2, dim=0)
    return model


def make_permanent(model):
    for name in PRUNABLE_LAYERS:
        module = getattr(model, name)
        if prune.is_pruned(module):
            prune.remove(module, "weight")
    return model


def run_magnitude_sweep(method_name, apply_fn, train_loader, test_loader):
    results = []
    for target_sparsity in SPARSITIES:
        model = load_baseline()
        apply_fn(model, target_sparsity)
        acc_before_ft = evaluate(model, test_loader)
        fine_tune(model, train_loader)
        acc_after_ft = evaluate(model, test_loader)
        real_sparsity = actual_sparsity(model)
        results.append({
            "target_sparsity": target_sparsity, "actual_sparsity": real_sparsity,
            "acc_before_finetune": acc_before_ft, "acc_after_finetune": acc_after_ft,
        })
        print(f"[{method_name}] target={target_sparsity:.2f} actual={real_sparsity:.4f} "
              f"acc_before_ft={acc_before_ft:.4f} acc_after_ft={acc_after_ft:.4f}")
    return results


def run_structured_sweep(train_loader, test_loader):
    results = []
    for fraction in [0.0] + STRUCTURED_FRACTIONS:
        model = load_baseline()
        apply_structured_pruning(model, fraction)
        acc_before_ft = evaluate(model, test_loader)
        fine_tune(model, train_loader)
        acc_after_ft = evaluate(model, test_loader)
        real_sparsity = actual_sparsity(model)
        results.append({
            "filter_fraction": fraction, "actual_sparsity": real_sparsity,
            "acc_before_finetune": acc_before_ft, "acc_after_finetune": acc_after_ft,
        })
        print(f"[structured] filters_removed={fraction:.2f} actual_weight_sparsity={real_sparsity:.4f} "
              f"acc_before_ft={acc_before_ft:.4f} acc_after_ft={acc_after_ft:.4f}")
    return results


def dense_vs_sparse_size(sparsity=0.9):
    """Compare on-disk size of a dense state_dict vs a torch.sparse_coo_tensor
    representation of the same (pruned) weights, at a representative sparsity."""
    model = load_baseline()
    apply_global_magnitude_pruning(model, sparsity)
    make_permanent(model)

    torch.save(model.state_dict(), "pruned_dense.pt")
    dense_size = os.path.getsize("pruned_dense.pt")

    sparse_state = {k: (v.to_sparse() if v.dim() >= 2 else v) for k, v in model.state_dict().items()}
    torch.save(sparse_state, "pruned_sparse.pt")
    sparse_size = os.path.getsize("pruned_sparse.pt")

    return dense_size / 1024, sparse_size / 1024


def measure_pruned_latency(sparsity=0.9):
    model = load_baseline()
    apply_global_magnitude_pruning(model, sparsity)
    make_permanent(model)
    _, test_loader = get_dataloaders(batch_size=256, num_workers=0, n_train=6000, n_test=1500)
    example = next(iter(test_loader))[0][:1]
    return measure_latency(model, example) * 1000


def plot_results(global_results, perlayer_results, structured_results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    ax = axes[0]
    ax.plot([r["actual_sparsity"] for r in global_results],
            [r["acc_after_finetune"] for r in global_results], marker="o", label="global")
    ax.plot([r["actual_sparsity"] for r in perlayer_results],
            [r["acc_after_finetune"] for r in perlayer_results], marker="s", label="per-layer")
    ax.set_xlabel("weight sparsity"); ax.set_ylabel("test accuracy (after 3-epoch fine-tune)")
    ax.set_title("Magnitude pruning: accuracy vs sparsity")
    ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot([r["filter_fraction"] for r in structured_results],
            [r["acc_after_finetune"] for r in structured_results], marker="^", color="tab:green")
    ax.set_xlabel("fraction of filters removed per conv layer"); ax.set_ylabel("test accuracy")
    ax.set_title("Structured (L2-norm filter) pruning")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig("pruning_study.png", dpi=150)
    print("\nsaved plot to pruning_study.png")


def main():
    train_loader, test_loader = get_dataloaders(batch_size=128, num_workers=2,
                                                 n_train=6000, n_test=1500)

    print("=== Global magnitude pruning ===")
    global_results = run_magnitude_sweep("global", apply_global_magnitude_pruning, train_loader, test_loader)

    print("\n=== Per-layer magnitude pruning ===")
    perlayer_results = run_magnitude_sweep("per-layer", apply_perlayer_magnitude_pruning, train_loader, test_loader)

    print("\n=== Structured (whole-filter, L2-norm) pruning ===")
    structured_results = run_structured_sweep(train_loader, test_loader)

    plot_results(global_results, perlayer_results, structured_results)

    print("\n=== Latency and on-disk size (representative sparsity=0.9) ===")
    dense_kb, sparse_kb = dense_vs_sparse_size(0.9)
    latency_ms = measure_pruned_latency(0.9)
    print(f"dense state_dict (zeros kept, still dense tensors): {dense_kb:.1f} KB")
    print(f"sparse (torch.sparse_coo) state_dict:                {sparse_kb:.1f} KB")
    print(f"pruned model single-image latency (median of 100):  {latency_ms:.3f} ms")

    return global_results, perlayer_results, structured_results, dense_kb, sparse_kb, latency_ms


if __name__ == "__main__":
    main()
