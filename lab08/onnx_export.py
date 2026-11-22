"""Task 4: export the fp32 baseline to ONNX, verify numerical agreement
within 1e-4, run it in ONNX Runtime and measure latency.
"""

import time

import numpy as np
import onnxruntime as ort
import torch

from data import get_dataloaders
from model import BaselineCNN
from train_baseline import CKPT_PATH, measure_latency

ONNX_PATH = "baseline.onnx"


def export_and_verify():
    model = BaselineCNN()
    model.load_state_dict(torch.load(CKPT_PATH, weights_only=True))
    model.eval()

    _, test_loader = get_dataloaders(batch_size=256, num_workers=0, n_train=6000, n_test=1500)
    example = next(iter(test_loader))[0][:8]

    torch.onnx.export(
        model, example, ONNX_PATH,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,  # legacy TorchScript-based exporter; avoids the onnxscript dependency
    )
    print(f"exported to {ONNX_PATH}")

    with torch.no_grad():
        torch_out = model(example).numpy()

    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    onnx_out = sess.run(["logits"], {"input": example.numpy()})[0]

    max_abs_diff = np.abs(torch_out - onnx_out).max()
    print(f"max abs diff (PyTorch vs ONNX Runtime): {max_abs_diff:.3e}")
    assert max_abs_diff < 1e-4, "ONNX export does not match PyTorch within 1e-4"
    print("PASS: ONNX output matches PyTorch within 1e-4")

    single = example[:1]
    pt_latency_ms = measure_latency(model, single) * 1000

    single_np = single.numpy()
    for _ in range(10):
        sess.run(["logits"], {"input": single_np})
    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        sess.run(["logits"], {"input": single_np})
        times.append(time.perf_counter() - t0)
    times.sort()
    onnx_latency_ms = times[len(times) // 2] * 1000

    print(f"\n{'runtime':<20}{'latency ms':>12}")
    print(f"{'PyTorch eager':<20}{pt_latency_ms:>12.3f}")
    print(f"{'ONNX Runtime':<20}{onnx_latency_ms:>12.3f}")
    print(f"\nONNX Runtime is {pt_latency_ms / onnx_latency_ms:.2f}x the speed of PyTorch eager "
          f"for single-image inference")

    return max_abs_diff, pt_latency_ms, onnx_latency_ms


if __name__ == "__main__":
    export_and_verify()
