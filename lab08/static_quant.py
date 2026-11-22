"""Task 3: static (post-training) quantization. Calibrated on 500 random
training images -- the calibration pass runs activations through the
observers to learn per-layer activation ranges, so the subset must look
like real inference-time inputs; calibrating on e.g. all-zero or
out-of-distribution images would produce activation scales that clip or
waste precision on the actual data the model sees in deployment.
"""

import copy
import os

import torch

from data import get_calibration_images, get_dataloaders
from model import BaselineCNN
from quant_model import QuantizableBaselineCNN
from train_baseline import CKPT_PATH, evaluate, measure_latency

BACKEND = "fbgemm"


def main():
    torch.backends.quantized.engine = BACKEND

    baseline_state = torch.load(CKPT_PATH, weights_only=True)
    fp32_model = BaselineCNN()
    fp32_model.load_state_dict(baseline_state)
    fp32_model.eval()

    _, test_loader = get_dataloaders(batch_size=256, num_workers=0, n_train=6000, n_test=1500)
    fp32_acc = evaluate(fp32_model, test_loader)
    example = next(iter(test_loader))[0][:1]
    fp32_latency = measure_latency(fp32_model, example) * 1000
    torch.save(fp32_model.state_dict(), "fp32_model.pt")
    fp32_size = os.path.getsize("fp32_model.pt") / 1024

    quant_model = QuantizableBaselineCNN()
    quant_model.load_from_baseline_state_dict(baseline_state)
    quant_model.eval()
    quant_model.qconfig = torch.quantization.get_default_qconfig(BACKEND)
    torch.quantization.prepare(quant_model, inplace=True)

    calibration_images = get_calibration_images(n=500)
    print(f"calibrating on {calibration_images.size(0)} random training images...")
    with torch.no_grad():
        for i in range(0, calibration_images.size(0), 64):
            quant_model(calibration_images[i:i + 64])

    torch.quantization.convert(quant_model, inplace=True)
    quant_model.eval()

    quant_acc = evaluate(quant_model, test_loader)
    torch.save(quant_model.state_dict(), "static_quant_model.pt")
    quant_size = os.path.getsize("static_quant_model.pt") / 1024
    quant_latency = measure_latency(quant_model, example) * 1000

    print(f"\n{'variant':<20}{'accuracy':>10}{'size KB':>10}{'latency ms':>12}")
    print(f"{'fp32 baseline':<20}{fp32_acc:>10.4f}{fp32_size:>10.1f}{fp32_latency:>12.3f}")
    print(f"{'static quant':<20}{quant_acc:>10.4f}{quant_size:>10.1f}{quant_latency:>12.3f}")
    print(f"\nsize reduction: {(1 - quant_size / fp32_size) * 100:.1f}% "
          f"(conv AND linear layers both quantized here, unlike dynamic quant)")
    print(f"accuracy change: {quant_acc - fp32_acc:+.4f}")
    print(f"latency change: {(quant_latency / fp32_latency - 1) * 100:+.1f}%")


if __name__ == "__main__":
    main()
