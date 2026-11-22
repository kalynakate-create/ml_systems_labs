"""Task 4: knowledge distillation. Teacher = oversized baseline (frozen,
eval mode). Student = ~100k-param CNN, trained two ways: plain (CE loss on
labels only) and distilled (CE + KL-divergence against the teacher's
softened logits, T=4, alpha=0.5). Compares accuracy, size, latency.
"""

import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import get_dataloaders
from model import BaselineCNN, StudentCNN, count_params
from train_baseline import CKPT_PATH, evaluate, measure_latency

SEED = 42
EPOCHS = 10
LR = 0.001
T = 4.0
ALPHA = 0.5


def load_teacher():
    model = BaselineCNN()
    model.load_state_dict(torch.load(CKPT_PATH, weights_only=True))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def distillation_loss(student_logits, teacher_logits, labels, T=T, alpha=ALPHA):
    ce = F.cross_entropy(student_logits, labels)
    student_log_probs = F.log_softmax(student_logits / T, dim=1)
    teacher_probs = F.softmax(teacher_logits / T, dim=1)
    kd = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (T ** 2)
    return alpha * ce + (1 - alpha) * kd


def train_student(train_loader, test_loader, teacher=None, tag=""):
    torch.manual_seed(SEED)
    model = StudentCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        for x, y in train_loader:
            optimizer.zero_grad()
            student_logits = model(x)
            if teacher is not None:
                with torch.no_grad():
                    teacher_logits = teacher(x)
                loss = distillation_loss(student_logits, teacher_logits, y)
            else:
                loss = F.cross_entropy(student_logits, y)
            loss.backward()
            optimizer.step()
        acc = evaluate(model, test_loader)
        print(f"[{tag}] epoch {epoch}: test_acc={acc:.4f}")

    ckpt_path = f"student_{tag}.pt"
    torch.save(model.state_dict(), ckpt_path)
    size_kb = os.path.getsize(ckpt_path) / 1024
    example = next(iter(test_loader))[0][:1]
    latency_ms = measure_latency(model, example) * 1000
    return model, acc, size_kb, latency_ms


def main():
    train_loader, test_loader = get_dataloaders(batch_size=128, num_workers=2,
                                                 n_train=6000, n_test=1500)
    teacher = load_teacher()
    teacher_acc = evaluate(teacher, test_loader)
    print(f"teacher (BaselineCNN) accuracy: {teacher_acc:.4f}, "
          f"{count_params(teacher):,} params\n")

    print("=== Student WITHOUT teacher (plain CE) ===")
    plain_model, plain_acc, plain_size, plain_latency = train_student(
        train_loader, test_loader, teacher=None, tag="plain")

    print("\n=== Student WITH teacher (distillation, T=4, alpha=0.5) ===")
    distilled_model, distilled_acc, distilled_size, distilled_latency = train_student(
        train_loader, test_loader, teacher=teacher, tag="distilled")

    print(f"\n{'variant':<18}{'params':>10}{'accuracy':>10}{'size KB':>10}{'latency ms':>12}")
    print(f"{'teacher':<18}{count_params(teacher):>10,}{teacher_acc:>10.4f}{'-':>10}{'-':>12}")
    print(f"{'student plain':<18}{count_params(plain_model):>10,}{plain_acc:>10.4f}"
          f"{plain_size:>10.1f}{plain_latency:>12.3f}")
    print(f"{'student distilled':<18}{count_params(distilled_model):>10,}{distilled_acc:>10.4f}"
          f"{distilled_size:>10.1f}{distilled_latency:>12.3f}")
    print(f"\ndistillation gain: {distilled_acc - plain_acc:+.4f} accuracy "
          f"at equal student size/latency")


if __name__ == "__main__":
    main()
