"""Demonstrates drift_check.py actually firing: sends a batch of normal-looking
requests (no alert expected), then a batch of brightness-shifted requests
simulating a real covariate shift (e.g. a camera/lighting change upstream),
and shows the alert correctly staying silent for the first batch and firing
for the second.
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from app.main import app, LOG_PATH
from data import get_datasets
from drift_check import check_drift

N_PER_BATCH = 200


def real_images_as_raw_pixels(n):
    """Real Fashion-MNIST test images, converted back to raw [0,1] pixel space
    (the API's input contract), so the 'normal' simulated batch actually looks
    like production traffic instead of unrelated random noise."""
    _, test_ds = get_datasets()
    out = []
    for i in range(n):
        x, _ = test_ds[i]
        raw = (x * 0.3530 + 0.2860).clamp(0, 1)
        out.append(raw.squeeze(0).tolist())
    return out


def shifted_pixels(base, shift):
    return [[min(1.0, max(0.0, v + shift)) for v in row] for row in base]


def send_batch(client, base_images, shift, label):
    print(f"\nSending {len(base_images)} requests ({label}, shift={shift})...")
    for img in base_images:
        pixels = shifted_pixels(img, shift) if shift else img
        client.post("/predict", json={"pixels": pixels})


def main():
    random.seed(42)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("")  # clean slate for this demo

    base_images = real_images_as_raw_pixels(N_PER_BATCH)

    with TestClient(app) as client:
        send_batch(client, base_images, shift=0.0, label="normal traffic (real test images)")
        print("\n--- Drift check after NORMAL batch ---")
        normal_result = check_drift(window=N_PER_BATCH)

        send_batch(client, base_images, shift=0.35, label="DRIFTED traffic (same images, simulated brightness shift)")
        print("\n--- Drift check after DRIFTED batch ---")
        drift_result = check_drift(window=N_PER_BATCH)

    print("\n=== Summary ===")
    print(f"Normal batch  -> alert={normal_result['alert']}  (expected: False)")
    print(f"Drifted batch -> alert={drift_result['alert']}  (expected: True)")

    with open(Path(__file__).resolve().parent / "drift_demo_results.json", "w") as f:
        json.dump({"normal_batch": normal_result, "drifted_batch": drift_result}, f, indent=2)
    print("\nSaved drift_demo_results.json")


if __name__ == "__main__":
    main()
