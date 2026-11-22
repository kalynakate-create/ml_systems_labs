"""Task 5: combine pruning (Lab 7) and quantization (this lab) into one
table -- baseline, pruned, distilled, dynamic quant, static quant,
pruned+quant, distilled+quant -- with accuracy/latency/size, a plot, and a
deployment recommendation for Cloud/Edge/Mobile/TinyML.

Run after lab7/pruning.py and lab7/distillation.py have produced their
checkpoints (pruned_dense.pt, student_distilled.pt) and after
dynamic_quant.py / static_quant.py have run in this lab.
"""

import copy
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import sys

sys.path.insert(0, "../lab7")
import pruning as lab7_pruning  # noqa: E402  (needs the sys.path insert above)

from data import get_dataloaders
from model import BaselineCNN, StudentCNN, count_params
from quant_model import QuantizableBaselineCNN
from train_baseline import CKPT_PATH, evaluate, measure_latency

LAB7_DIR = "../lab7"
BACKEND = "fbgemm"
PRUNED_SPARSITY = 0.9


def size_kb(path):
    return os.path.getsize(path) / 1024


def eval_variant(model, test_loader, example):
    acc = evaluate(model, test_loader)
    latency = measure_latency(model, example) * 1000
    return acc, latency


def main():
    torch.backends.quantized.engine = BACKEND
    _, test_loader = get_dataloaders(batch_size=256, num_workers=0, n_train=6000, n_test=1500)
    example = next(iter(test_loader))[0][:1]

    rows = []

    # --- baseline ---
    baseline = BaselineCNN()
    baseline.load_state_dict(torch.load(CKPT_PATH, weights_only=True))
    baseline.eval()
    acc, lat = eval_variant(baseline, test_loader, example)
    torch.save(baseline.state_dict(), "_tmp_baseline.pt")
    rows.append(("baseline", count_params(baseline), acc, lat, size_kb("_tmp_baseline.pt")))

    # --- pruned (global magnitude, sparsity 0.9, fine-tuned -- rebuilt here rather than
    #     reusing lab7's pruned_dense.pt, which is the *un-fine-tuned* storage-comparison
    #     artifact from pruning.py's dense_vs_sparse_size(), not the best pruned model) ---
    lab7_baseline_ckpt = os.path.join(LAB7_DIR, "baseline.pt")
    if os.path.exists(lab7_baseline_ckpt):
        prev_ckpt = lab7_pruning.CKPT_PATH
        lab7_pruning.CKPT_PATH = lab7_baseline_ckpt
        pruned_train_loader, _ = get_dataloaders(batch_size=128, num_workers=2, n_train=6000, n_test=1500)
        pruned = lab7_pruning.load_baseline()
        lab7_pruning.apply_global_magnitude_pruning(pruned, PRUNED_SPARSITY)
        lab7_pruning.fine_tune(pruned, pruned_train_loader)
        lab7_pruning.make_permanent(pruned)
        lab7_pruning.CKPT_PATH = prev_ckpt
        pruned.eval()
        acc, lat = eval_variant(pruned, test_loader, example)
        torch.save(pruned.state_dict(), "_tmp_pruned.pt")
        rows.append((f"pruned ({PRUNED_SPARSITY} global, fine-tuned)", count_params(pruned), acc, lat,
                     size_kb("_tmp_pruned.pt")))
    else:
        pruned = None
        print(f"WARNING: {lab7_baseline_ckpt} not found -- run lab7/train_baseline.py first")

    # --- distilled student (from lab7) ---
    distilled_path = os.path.join(LAB7_DIR, "student_distilled.pt")
    if os.path.exists(distilled_path):
        distilled = StudentCNN()
        distilled.load_state_dict(torch.load(distilled_path, weights_only=True))
        distilled.eval()
        acc, lat = eval_variant(distilled, test_loader, example)
        rows.append(("distilled student", count_params(distilled), acc, lat, size_kb(distilled_path)))
    else:
        distilled = None
        print(f"WARNING: {distilled_path} not found -- run lab7/distillation.py first")

    # --- dynamic quant (baseline) ---
    dyn = torch.quantization.quantize_dynamic(copy.deepcopy(baseline), {torch.nn.Linear}, dtype=torch.qint8)
    dyn.eval()
    acc, lat = eval_variant(dyn, test_loader, example)
    torch.save(dyn.state_dict(), "_tmp_dyn.pt")
    rows.append(("dynamic quant", count_params(baseline), acc, lat, size_kb("_tmp_dyn.pt")))

    # --- static quant (baseline) ---
    static_path = "static_quant_model.pt"
    if os.path.exists(static_path):
        rows.append(("static quant", count_params(baseline), None, None, size_kb(static_path)))
        print("NOTE: static quant accuracy/latency taken from static_quant.py's own run "
              "(re-instantiating a converted quantized model from a bare state_dict "
              "needs the same prepare/convert graph, so numbers are reported from that script).")

    # --- pruned + dynamic quant ---
    if pruned is not None:
        pruned_dyn = torch.quantization.quantize_dynamic(copy.deepcopy(pruned), {torch.nn.Linear}, dtype=torch.qint8)
        pruned_dyn.eval()
        acc, lat = eval_variant(pruned_dyn, test_loader, example)
        torch.save(pruned_dyn.state_dict(), "_tmp_pruned_dyn.pt")
        rows.append(("pruned+quant", count_params(pruned), acc, lat, size_kb("_tmp_pruned_dyn.pt")))

    # --- distilled + dynamic quant ---
    if distilled is not None:
        distilled_dyn = torch.quantization.quantize_dynamic(copy.deepcopy(distilled), {torch.nn.Linear}, dtype=torch.qint8)
        distilled_dyn.eval()
        acc, lat = eval_variant(distilled_dyn, test_loader, example)
        torch.save(distilled_dyn.state_dict(), "_tmp_distilled_dyn.pt")
        rows.append(("distilled+quant", count_params(distilled), acc, lat, size_kb("_tmp_distilled_dyn.pt")))

    print(f"\n{'variant':<22}{'params':>10}{'accuracy':>10}{'latency ms':>12}{'size KB':>10}")
    for name, params, acc, lat, sz in rows:
        acc_s = f"{acc:.4f}" if acc is not None else "see static_quant.py"
        lat_s = f"{lat:.3f}" if lat is not None else "see static_quant.py"
        print(f"{name:<22}{params:>10,}{acc_s:>10}{lat_s:>12}{sz:>10.1f}")

    plot_rows = [r for r in rows if r[2] is not None]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, params, acc, lat, sz in plot_rows:
        axes[0].scatter(lat, acc, s=60)
        axes[0].annotate(name, (lat, acc), fontsize=7, xytext=(3, 3), textcoords="offset points")
        axes[1].scatter(sz, acc, s=60)
        axes[1].annotate(name, (sz, acc), fontsize=7, xytext=(3, 3), textcoords="offset points")
    axes[0].set_xlabel("latency (ms)"); axes[0].set_ylabel("accuracy"); axes[0].set_title("Accuracy vs latency")
    axes[1].set_xlabel("size (KB)"); axes[1].set_ylabel("accuracy"); axes[1].set_title("Accuracy vs size")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("combined_variants.png", dpi=150)
    print("\nsaved plot to combined_variants.png")

    for f in ["_tmp_baseline.pt", "_tmp_dyn.pt", "_tmp_pruned.pt", "_tmp_pruned_dyn.pt", "_tmp_distilled_dyn.pt"]:
        if os.path.exists(f):
            os.remove(f)

    return rows


if __name__ == "__main__":
    main()
