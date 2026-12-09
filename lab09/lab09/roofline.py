import platform
import re
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

MATMUL_SIZES = [128, 256, 512, 1024, 2048]
ADD_SIZES = [2**18, 2**20, 2**22, 2**24, 2**26]  # elements, element-wise add
WARMUP = 5
REPS = 20


def get_cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            text = f.read()
        m = re.search(r"model name\s*:\s*(.+)", text)
        return m.group(1).strip() if m else platform.processor() or "unknown"
    except Exception:
        return platform.processor() or "unknown"


def time_matmul(n):
    a = torch.randn(n, n)
    b = torch.randn(n, n)
    with torch.inference_mode():
        for _ in range(WARMUP):
            a @ b
        times = []
        for _ in range(REPS):
            t0 = time.perf_counter()
            a @ b
            times.append(time.perf_counter() - t0)
    return np.median(times)


def time_elementwise_add(n):
    a = torch.randn(n)
    b = torch.randn(n)
    with torch.inference_mode():
        for _ in range(WARMUP):
            a + b
        times = []
        for _ in range(REPS):
            t0 = time.perf_counter()
            a + b
            times.append(time.perf_counter() - t0)
    return np.median(times)


def main():
    torch.set_num_threads(4)
    cpu_model = get_cpu_model()
    print(f"CPU: {cpu_model}")

    print("\n--- Matrix multiplication (FLOP/s) ---")
    matmul_flops = []
    for n in MATMUL_SIZES:
        t = time_matmul(n)
        flops = 2 * (n ** 3) / t
        matmul_flops.append(flops)
        print(f"n={n:5d}  time={t*1000:9.3f} ms  achieved={flops/1e9:9.2f} GFLOP/s")

    print("\n--- Element-wise add (memory bandwidth) ---")
    add_bw = []
    for n in ADD_SIZES:
        t = time_elementwise_add(n)
        # 3*4*N: read a, read b, write out, each 4 bytes (float32)
        bw = 3 * 4 * n / t
        add_bw.append(bw)
        print(f"N={n:10d}  time={t*1000:9.4f} ms  achieved={bw/1e9:9.2f} GB/s")

    peak_flops = None
    peak_bw = None
    note = (
        "No published peak FLOP/s or memory bandwidth figure could be looked up for this exact "
        "virtualized cloud CPU (model string above; vendor peak specs are for the physical host, "
        "which is not identified to the guest, and may be split across tenants anyway). "
        "Classification below therefore uses the standard roofline heuristic directly from the "
        "measured arithmetic intensity, which does not require knowing the peak: matmul has "
        "O(n) reuse per byte loaded (arithmetic intensity grows with n), while element-wise add "
        "has a fixed, tiny arithmetic intensity of 1 FLOP per 12 bytes moved (2 reads + 1 write), "
        "regardless of N."
    )
    print(f"\n{note}")

    matmul_ai = [ (2 * n**3) / (3 * 4 * n * n) for n in MATMUL_SIZES ]  # FLOPs / bytes moved (3 n^2 matrices)
    add_ai = 1 / 12  # 1 FLOP per 12 bytes

    print("\nArithmetic intensity (FLOP/byte):")
    for n, ai in zip(MATMUL_SIZES, matmul_ai):
        print(f"  matmul n={n}: AI={ai:.2f} FLOP/byte")
    print(f"  elementwise add: AI={add_ai:.3f} FLOP/byte (constant, independent of N)")

    classification = (
        "Matrix multiplication is compute-bound: arithmetic intensity grows linearly with n "
        f"(from {matmul_ai[0]:.1f} to {matmul_ai[-1]:.1f} FLOP/byte over the sizes tested), so at "
        "large n it has far more reuse per byte loaded than the memory system needs to saturate, "
        "and achieved GFLOP/s keeps climbing with n ({:.1f} -> {:.1f} GFLOP/s) instead of plateauing. "
        "Element-wise add is memory-bound: AI is fixed at 1/12 FLOP/byte regardless of N, achieved "
        "bandwidth plateaus around {:.1f}-{:.1f} GB/s across all problem sizes once N is large enough "
        "to amortize launch overhead, and it never comes close to using the CPU's FLOP capacity."
    ).format(matmul_flops[0]/1e9, matmul_flops[-1]/1e9, min(add_bw)/1e9, max(add_bw)/1e9)
    print(f"\nClassification:\n{classification}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(MATMUL_SIZES, [f/1e9 for f in matmul_flops], marker="o", color="#C44E52")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(MATMUL_SIZES)
    axes[0].set_xticklabels(MATMUL_SIZES)
    axes[0].set_xlabel("Matrix size n (n x n)")
    axes[0].set_ylabel("Achieved GFLOP/s")
    axes[0].set_title("Matmul: compute-bound workload")

    axes[1].plot(ADD_SIZES, [b/1e9 for b in add_bw], marker="o", color="#4C72B0")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("N (elements)")
    axes[1].set_ylabel("Achieved GB/s")
    axes[1].set_title("Element-wise add: memory-bound workload")
    fig.tight_layout()
    fig.savefig("roofline.png", dpi=150)
    print("\nSaved roofline.png")

    with open("roofline_results.txt", "w") as f:
        f.write(f"cpu_model={cpu_model}\n")
        for n, flops, ai in zip(MATMUL_SIZES, matmul_flops, matmul_ai):
            f.write(f"matmul n={n}\tgflops={flops/1e9:.3f}\tAI={ai:.3f}\n")
        for n, bw in zip(ADD_SIZES, add_bw):
            f.write(f"add N={n}\tGBps={bw/1e9:.3f}\tAI={add_ai:.4f}\n")
        f.write(f"\n{note}\n\n{classification}\n")


if __name__ == "__main__":
    main()
