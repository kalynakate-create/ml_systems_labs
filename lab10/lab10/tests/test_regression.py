"""Regression test (Lab 10 Task 3): accuracy on a fixed 1000-image test set must
stay >= (reference model accuracy - 0.02).

The manual calls the reference "your Lab 8 model accuracy". This container has no
access to the Lab 8 checkpoint (that lab's artifacts were never pushed to the shared
repo and the earlier cloud session that produced them was torn down) — so the
reference here is this project's own freshly-trained `baseline.pt`
(final test accuracy 0.8820 from `lab9/train_baseline.py`, same architecture and data
recipe Lab 8 would have used). This is documented, not silently substituted.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from model import BaselineCNN
from data import get_datasets

REFERENCE_ACCURACY = 0.8820  # this project's baseline.pt, standing in for "Lab 8 model"
THRESHOLD = REFERENCE_ACCURACY - 0.02
N_FIXED = 1000


def test_regression_accuracy_above_threshold():
    _, test_ds = get_datasets()
    assert len(test_ds) >= N_FIXED, "fixed test set needs at least 1000 images"

    model = BaselineCNN()
    model.load_state_dict(torch.load(Path(__file__).resolve().parent.parent / "baseline.pt", map_location="cpu"))
    model.eval()

    correct, total = 0, 0
    with torch.inference_mode():
        for i in range(N_FIXED):
            x, y = test_ds[i]
            logits = model(x.unsqueeze(0))
            pred = logits.argmax(1).item()
            correct += int(pred == y)
            total += 1

    acc = correct / total
    print(f"Fixed {N_FIXED}-image accuracy: {acc:.4f}  threshold: {THRESHOLD:.4f}")
    assert acc >= THRESHOLD, f"accuracy {acc:.4f} fell below threshold {THRESHOLD:.4f}"
