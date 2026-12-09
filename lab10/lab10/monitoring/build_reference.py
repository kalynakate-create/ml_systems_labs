"""Builds the training-time reference distribution used by drift_check.py.

Monitored feature: mean pixel intensity per image (a simple, interpretable
scalar summary of each input — the same kind of per-feature univariate check
real drift monitors run per input dimension, applied here to one dimension
for a one-input-image-at-a-time service).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import get_datasets

OUT_PATH = Path(__file__).resolve().parent / "reference_distribution.json"


def main():
    train_ds, _ = get_datasets()
    means = []
    for i in range(len(train_ds)):
        x, _ = train_ds[i]
        # x is already normalized by the training transform; convert back to
        # raw [0,1] pixel space so it is directly comparable to what the API
        # receives and logs.
        raw = x * 0.3530 + 0.2860
        means.append(float(raw.mean().item()))

    with open(OUT_PATH, "w") as f:
        json.dump(means, f)
    print(f"Saved {len(means)} reference mean-pixel-intensity values to {OUT_PATH}")
    print(f"Reference mean={sum(means)/len(means):.4f}")


if __name__ == "__main__":
    main()
