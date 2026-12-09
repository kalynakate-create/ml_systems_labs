import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model import BaselineCNN

WARMUP = 10
REPS = 30
BATCH = 64
CKPT_PATH = "baseline.pt"

MAX_THREADS = os.cpu_count()
THREAD_COUNTS = sorted(set([t for t in [1, 2, 4, 8] if t <= MAX_THREADS] + [MAX_THREADS]))


def time_threads(n_threads, model, x):
    torch.set_num_threads(n_threads)
    with torch.inference_mode():
        for _ in range(WARMUP):
            model(x)
        times = []
        for _ in range(REPS):
            t0 = time.perf_counter()
            model(x)
            times.append(time.perf_counter() - t0)
    return np.median(times)


def main():
    print(f"CPU count (os.cpu_count()): {MAX_THREADS}")
    torch.manual_seed(42)
    model = BaselineCNN()
    model.load_state_dict(torch.load(CKPT_PATH, map_location="cpu"))
    model.eval()
    x = torch.randn(BATCH, 1, 28, 28)

    times = {}
    for t in THREAD_COUNTS:
        med = time_threads(t, model, x)
        times[t] = med
        print(f"threads={t:2d}  median_latency={med*1000:8.3f} ms")

    base_time = times[THREAD_COUNTS[0]]
    base_threads = THREAD_COUNTS[0]
    speedup = [ base_time / times[t] for t in THREAD_COUNTS ]
    ideal = [ t / base_threads for t in THREAD_COUNTS ]

    print(f"Measured speedup (relative to {base_threads} thread): {[f'{s:.2f}x' for s in speedup]}")
    print(f"Ideal linear speedup:                   {[f'{s:.2f}x' for s in ideal]}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(THREAD_COUNTS, speedup, marker="o", label="measured", color="#4C72B0")
    ax.plot(THREAD_COUNTS, ideal, marker="x", linestyle="--", label="ideal linear", color="gray")
    ax.set_xlabel("Thread count")
    ax.set_ylabel(f"Speedup vs {base_threads} thread")
    ax.set_title(f"CPU thread scaling (batch={BATCH}, {MAX_THREADS} logical CPUs available)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("thread_scaling.png", dpi=150)
    print("Saved thread_scaling.png")

    with open("thread_scaling_results.txt", "w") as f:
        f.write(f"cpu_count={MAX_THREADS}\n")
        for t in THREAD_COUNTS:
            f.write(f"threads={t}\tmedian_ms={times[t]*1000:.4f}\tspeedup={base_time/times[t]:.3f}\tideal={t/base_threads:.3f}\n")


if __name__ == "__main__":
    main()
