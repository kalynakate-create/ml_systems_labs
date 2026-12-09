import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model import BaselineCNN

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
WARMUP = 10
REPS = 30
CKPT_PATH = "baseline.pt"


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model = BaselineCNN()
    model.load_state_dict(torch.load(CKPT_PATH, map_location="cpu"))
    model.eval()

    throughputs = []
    for bs in BATCH_SIZES:
        x = torch.randn(bs, 1, 28, 28)
        with torch.inference_mode():
            for _ in range(WARMUP):
                model(x)
            times = []
            for _ in range(REPS):
                t0 = time.perf_counter()
                model(x)
                times.append(time.perf_counter() - t0)
        median_time = np.median(times)
        throughput = bs / median_time
        throughputs.append(throughput)
        print(f"batch={bs:4d}  median_latency={median_time*1000:8.3f} ms  throughput={throughput:9.1f} samples/s")

    # Identify saturation: where marginal throughput gain per doubling drops below 10%
    gains = [ (throughputs[i] - throughputs[i-1]) / throughputs[i-1] for i in range(1, len(throughputs)) ]
    saturation_idx = None
    for i, g in enumerate(gains):
        if g < 0.10:
            saturation_idx = i + 1
            break
    sat_bs = BATCH_SIZES[saturation_idx] if saturation_idx is not None else None
    print(f"Throughput gain per doubling: {[f'{g*100:.1f}%' for g in gains]}")
    print(f"Saturation (first <10% marginal gain) at batch size: {sat_bs}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(BATCH_SIZES, throughputs, marker="o", color="#4C72B0")
    if sat_bs:
        ax.axvline(sat_bs, color="red", linestyle="--", label=f"saturation ~{sat_bs}")
        ax.legend()
    ax.set_xscale("log", base=2)
    ax.set_xticks(BATCH_SIZES)
    ax.set_xticklabels(BATCH_SIZES)
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Throughput (samples/s)")
    ax.set_title("Throughput vs batch size (4 threads)")
    fig.tight_layout()
    fig.savefig("throughput_batch.png", dpi=150)
    print("Saved throughput_batch.png")

    with open("throughput_results.txt", "w") as f:
        for bs, t in zip(BATCH_SIZES, throughputs):
            f.write(f"batch={bs}\tthroughput={t:.2f}\n")
        f.write(f"saturation_batch_size={sat_bs}\n")


if __name__ == "__main__":
    main()
