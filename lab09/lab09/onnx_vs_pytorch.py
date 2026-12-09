import time

import numpy as np
import onnxruntime as ort
import torch

from model import BaselineCNN

WARMUP = 10
REPS = 100
CKPT_PATH = "baseline.pt"
ONNX_PATH = "baseline.onnx"


def export_onnx(model):
    example = torch.randn(1, 1, 28, 28)
    torch.onnx.export(
        model, example, ONNX_PATH,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )


def time_pytorch(model, x, n, warmup):
    times = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        for _ in range(n):
            t0 = time.perf_counter()
            model(x)
            times.append(time.perf_counter() - t0)
    return np.array(times)


def time_onnx(sess, x_np, n, warmup):
    times = []
    for _ in range(warmup):
        sess.run(None, {"input": x_np})
    for _ in range(n):
        t0 = time.perf_counter()
        sess.run(None, {"input": x_np})
        times.append(time.perf_counter() - t0)
    return np.array(times)


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = BaselineCNN()
    model.load_state_dict(torch.load(CKPT_PATH, map_location="cpu"))
    model.eval()

    export_onnx(model)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(ONNX_PATH, sess_options=so, providers=["CPUExecutionProvider"])

    x = torch.randn(1, 1, 28, 28)
    x_np = x.numpy()

    # Verify numerical agreement first
    with torch.inference_mode():
        torch_out = model(x).numpy()
    onnx_out = sess.run(None, {"input": x_np})[0]
    max_diff = np.abs(torch_out - onnx_out).max()
    print(f"Max abs diff PyTorch vs ONNX Runtime output: {max_diff:.2e}")

    pt_times = time_pytorch(model, x, REPS, WARMUP) * 1000
    ort_times = time_onnx(sess, x_np, REPS, WARMUP) * 1000

    pt_p50, pt_p95, pt_p99 = np.percentile(pt_times, [50, 95, 99])
    ort_p50, ort_p95, ort_p99 = np.percentile(ort_times, [50, 95, 99])

    print(f"\nPyTorch eager:  p50={pt_p50:.3f} ms  p95={pt_p95:.3f} ms  p99={pt_p99:.3f} ms  std={pt_times.std():.3f} ms")
    print(f"ONNX Runtime:   p50={ort_p50:.3f} ms  p95={ort_p95:.3f} ms  p99={ort_p99:.3f} ms  std={ort_times.std():.3f} ms")

    diff_p50 = pt_p50 - ort_p50
    # run-to-run variation proxy: std of each system's own repeated measurements
    noise = max(pt_times.std(), ort_times.std())
    exceeds_noise = abs(diff_p50) > noise
    print(f"\np50 difference (PyTorch - ONNX): {diff_p50:+.3f} ms")
    print(f"Run-to-run std (max of the two systems): {noise:.3f} ms")
    print(f"Does the difference exceed run-to-run variation? {'YES' if exceeds_noise else 'NO'}")

    verdict = (
        f"The median latency difference ({diff_p50:+.3f} ms) is "
        f"{'larger' if exceeds_noise else 'smaller'} than the run-to-run standard deviation observed on "
        f"either system ({noise:.3f} ms), so this difference "
        f"{'can' if exceeds_noise else 'cannot'} be called a real effect rather than measurement noise "
        "on this tiny single-sample workload. For a model this small, per-call Python/session overhead "
        "dominates actual compute, which is why the two runtimes land close together."
    )
    print(f"\n{verdict}")

    with open("onnx_vs_pytorch_results.txt", "w") as f:
        f.write(f"max_output_diff={max_diff:.6e}\n")
        f.write(f"pytorch_p50_ms={pt_p50:.4f}\npytorch_p95_ms={pt_p95:.4f}\npytorch_p99_ms={pt_p99:.4f}\npytorch_std_ms={pt_times.std():.4f}\n")
        f.write(f"onnxrt_p50_ms={ort_p50:.4f}\nonnxrt_p95_ms={ort_p95:.4f}\nonnxrt_p99_ms={ort_p99:.4f}\nonnxrt_std_ms={ort_times.std():.4f}\n")
        f.write(f"p50_diff_ms={diff_p50:.4f}\nexceeds_noise={exceeds_noise}\n\n{verdict}\n")


if __name__ == "__main__":
    main()
