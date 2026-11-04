"""Part 6: inspect a PyTorch model's graph, compare eager vs compiled/traced
execution after warm-up, and measure the cost of a non-contiguous tensor view.
"""

import statistics
import time

import torch
import torch.nn as nn

BATCH = 256
IN_DIM = 64
HIDDEN = 128
OUT_DIM = 16
N_WARMUP = 10
N_TIMED = 100


class SmallModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(IN_DIM, HIDDEN)
        self.l2 = nn.Linear(HIDDEN, OUT_DIM)

    def forward(self, x):
        return self.l2(torch.relu(self.l1(x)))


def inspect_graph(model, x):
    print("=== torch.jit.trace graph ===")
    traced = torch.jit.trace(model, x)
    print(traced.graph)
    return traced


def time_fn(fn, x, n):
    # warm-up
    for _ in range(N_WARMUP):
        fn(x)
    times = []
    for _ in range(n):
        start = time.perf_counter()
        fn(x)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def bench_eager_vs_compiled():
    torch.manual_seed(0)
    model = SmallModel().eval()
    x = torch.randn(BATCH, IN_DIM)

    with torch.no_grad():
        traced = inspect_graph(model, x)

        eager_fn = lambda inp: model(inp)
        traced_fn = lambda inp: traced(inp)

        compiled_fn = None
        compile_error = None
        try:
            compiled_model = torch.compile(model)
            compiled_fn = lambda inp: compiled_model(inp)
            compiled_fn(x)  # trigger compilation
        except Exception as e:  # pragma: no cover - environment dependent
            compile_error = e

        t_eager = time_fn(eager_fn, x, N_TIMED)
        t_traced = time_fn(traced_fn, x, N_TIMED)

        print(f"\nmedian eager forward  : {t_eager * 1e6:.1f} us")
        print(f"median traced forward : {t_traced * 1e6:.1f} us")

        if compiled_fn is not None:
            t_compiled = time_fn(compiled_fn, x, N_TIMED)
            print(f"median compiled forward: {t_compiled * 1e6:.1f} us")
        else:
            print(f"torch.compile unavailable in this environment ({compile_error!r}); "
                  "using jit.trace as the compiled-execution comparison instead.")


def inspect_contiguity():
    print("\n=== tensor shape / dtype / contiguity ===")
    x = torch.randn(64, 128)
    print(f"x            : shape={tuple(x.shape)} dtype={x.dtype} contiguous={x.is_contiguous()}")

    xt = x.t()
    print(f"x.t()        : shape={tuple(xt.shape)} dtype={xt.dtype} contiguous={xt.is_contiguous()}")

    def matmul_bench(a, b, n=200):
        for _ in range(N_WARMUP):
            a @ b
        times = []
        for _ in range(n):
            start = time.perf_counter()
            a @ b
            times.append(time.perf_counter() - start)
        return statistics.median(times)

    w = torch.randn(128, 32)
    t_contig = matmul_bench(x, w)

    w_t = torch.randn(32, 128).t()  # non-contiguous view, shape (128, 32)
    t_noncontig = matmul_bench(x, w_t)

    print(f"\nmedian matmul, contiguous rhs    : {t_contig * 1e6:.1f} us")
    print(f"median matmul, non-contiguous rhs: {t_noncontig * 1e6:.1f} us")
    print(f"non-contiguous overhead: {(t_noncontig / t_contig - 1) * 100:+.1f}%")


def main():
    bench_eager_vs_compiled()
    inspect_contiguity()


if __name__ == "__main__":
    main()
