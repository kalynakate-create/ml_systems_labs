import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model import BaselineCNN

WARMUP = 10
REPS = 100
SEED = 42
CKPT_PATH = "baseline.pt"


def load_model():
    model = BaselineCNN()
    model.load_state_dict(torch.load(CKPT_PATH, map_location="cpu"))
    model.eval()
    return model


def time_single_sample(model, x, n, warmup):
    times = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        for _ in range(n):
            t0 = time.perf_counter()
            model(x)
            times.append(time.perf_counter() - t0)
    return np.array(times)


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    model = load_model()
    x = torch.randn(1, 1, 28, 28)

    # Cold-start: time the very first call (process-fresh model, no warm-up at all)
    cold_model = load_model()
    with torch.inference_mode():
        t0 = time.perf_counter()
        cold_model(x)
        cold_time = time.perf_counter() - t0

    times = time_single_sample(model, x, REPS, WARMUP) * 1000  # ms
    p50, p95, p99 = np.percentile(times, [50, 95, 99])

    print(f"Cold-start (1st call, no warm-up): {cold_time*1000:.3f} ms")
    print(f"Warm p50: {p50:.3f} ms   p95: {p95:.3f} ms   p99: {p99:.3f} ms")
    print(f"min={times.min():.3f} ms  max={times.max():.3f} ms  mean={times.mean():.3f} ms  std={times.std():.3f} ms")
    print(f"cold-start / warm p50 ratio: {(cold_time*1000)/p50:.1f}x")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(times, bins=30, color="#4C72B0", edgecolor="white")
    for val, label, color in [(p50, "p50", "green"), (p95, "p95", "orange"), (p99, "p99", "red")]:
        ax.axvline(val, color=color, linestyle="--", label=f"{label}={val:.2f}ms")
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Count")
    ax.set_title(f"Single-sample inference latency (n={REPS}, warm-up={WARMUP}, 1 thread)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("latency_histogram.png", dpi=150)
    print("Saved latency_histogram.png")

    with open("latency_results.txt", "w") as f:
        f.write(f"cold_start_ms={cold_time*1000:.4f}\n")
        f.write(f"p50_ms={p50:.4f}\np95_ms={p95:.4f}\np99_ms={p99:.4f}\n")
        f.write(f"min_ms={times.min():.4f}\nmax_ms={times.max():.4f}\n")
        f.write(f"mean_ms={times.mean():.4f}\nstd_ms={times.std():.4f}\n")


if __name__ == "__main__":
    main()
