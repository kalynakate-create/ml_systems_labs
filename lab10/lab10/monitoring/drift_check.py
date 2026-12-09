"""Drift check (Lab 10 Task 6): compares the recent logged input distribution
against the training reference distribution with a KS test and PSI.

Alert if p < 0.01 (KS) or PSI > 0.2, exactly per the manual's stated thresholds.
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parent.parent
REFERENCE_PATH = Path(__file__).resolve().parent / "reference_distribution.json"
LOG_PATH = ROOT / "logs" / "requests.jsonl"

P_THRESHOLD = 0.01
PSI_THRESHOLD = 0.2


def load_reference():
    with open(REFERENCE_PATH) as f:
        return np.array(json.load(f))


def load_recent_logged_means(window=None):
    means = []
    with open(LOG_PATH) as f:
        for line in f:
            entry = json.loads(line)
            if "input_mean_pixel" in entry:
                means.append(entry["input_mean_pixel"])
    if window is not None:
        means = means[-window:]
    return np.array(means)


def compute_psi(reference: np.ndarray, recent: np.ndarray, bins=10):
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    rec_counts, _ = np.histogram(recent, bins=edges)
    ref_pct = np.clip(ref_counts / ref_counts.sum(), 1e-6, None)
    rec_pct = np.clip(rec_counts / rec_counts.sum(), 1e-6, None)
    psi = np.sum((rec_pct - ref_pct) * np.log(rec_pct / ref_pct))
    return float(psi)


def check_drift(window=None, verbose=True):
    reference = load_reference()
    recent = load_recent_logged_means(window=window)
    if len(recent) == 0:
        raise RuntimeError(f"No logged requests found at {LOG_PATH}")

    stat, p_value = ks_2samp(reference, recent)
    psi = compute_psi(reference, recent)

    alert = (p_value < P_THRESHOLD) or (psi > PSI_THRESHOLD)

    if verbose:
        print(f"reference n={len(reference)}  recent n={len(recent)}")
        print(f"reference mean={reference.mean():.4f}  recent mean={recent.mean():.4f}")
        print(f"KS statistic={stat:.4f}  p-value={p_value:.6f}  (alert if < {P_THRESHOLD})")
        print(f"PSI={psi:.4f}  (alert if > {PSI_THRESHOLD})")
        print(f"ALERT: {'YES - DRIFT DETECTED' if alert else 'no'}")

    return {
        "ks_statistic": float(stat),
        "p_value": float(p_value),
        "psi": psi,
        "alert": bool(alert),
        "reference_mean": float(reference.mean()),
        "recent_mean": float(recent.mean()),
    }


if __name__ == "__main__":
    import sys
    window = int(sys.argv[1]) if len(sys.argv) > 1 else None
    check_drift(window=window)
