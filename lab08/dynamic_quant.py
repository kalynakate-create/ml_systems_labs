"""Task 2: post-training dynamic quantization. fbgemm backend (this
container is x86-64 Linux; qnnpack is the Apple-Silicon/ARM equivalent).
Dynamic quantization in PyTorch only quantizes nn.Linear/RNN-family layers
(weights to int8, activations quantized on-the-fly per batch) -- Conv2d
stays fp32, which is relevant to how much speedup/size reduction a
conv-heavy model can actually get from it.
"""

import os
import time

import torch

from data import get_dataloaders
from model import BaselineCNN
from train_baseline import CKPT_PATH, evaluate, measure_latency

BACKEND = "fbgemm"  # Intel/AMD x86-64; qnnpack for Apple Silicon / ARM


def main():
    torch.backends.quantized.engine = BACKEND
    print(f"quantization backend: {BACKEND}")

    model = BaselineCNN()
    model.load_state_dict(torch.load(CKPT_PATH, weights_only=True))
    model.eval()

    _, test_loader = get_dataloaders(batch_size=256, num_workers=0, n_train=6000, n_test=1500)

    fp32_acc = evaluate(model, test_loader)
    torch.save(model.state_dict(), "fp32_model.pt")
    fp32_size = os.path.getsize("fp32_model.pt") / 1024
    example = next(iter(test_loader))[0][:1]
    fp32_latency = measure_latency(model, example) * 1000

    quantized_model = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8)
    quantized_model.eval()

    quant_acc = evaluate(quantized_model, test_loader)
    torch.save(quantized_model.state_dict(), "dynamic_quant_model.pt")
    quant_size = os.path.getsize("dynamic_quant_model.pt") / 1024
    quant_latency = measure_latency(quantized_model, example) * 1000

    print(f"\n{'variant':<20}{'accuracy':>10}{'size KB':>10}{'latency ms':>12}")
    print(f"{'fp32 baseline':<20}{fp32_acc:>10.4f}{fp32_size:>10.1f}{fp32_latency:>12.3f}")
    print(f"{'dynamic quant':<20}{quant_acc:>10.4f}{quant_size:>10.1f}{quant_latency:>12.3f}")
    print(f"\nsize reduction: {(1 - quant_size / fp32_size) * 100:.1f}%  "
          f"(fc1/fc2 -> int8; conv1-3 untouched -- quantize_dynamic only "
          f"targets nn.Linear, not nn.Conv2d)")
    print(f"accuracy change: {quant_acc - fp32_acc:+.4f}")
    print(f"latency change: {(quant_latency / fp32_latency - 1) * 100:+.1f}%")


if __name__ == "__main__":
    main()
