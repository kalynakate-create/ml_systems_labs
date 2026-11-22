"""Task 1: quantize one weight tensor by hand at multiple bit widths.
Symmetric quantization: scale = max(abs(W)) / (2^(bits-1) - 1), zero-point 0.
Map to int, map back (dequantize), measure MSE. Compares per-tensor vs
per-channel (per-output-channel) scaling.
"""

import torch

from model import BaselineCNN
from train_baseline import CKPT_PATH

BIT_WIDTHS = [8, 4, 2]


def qlevels(bits):
    return 2 ** (bits - 1) - 1  # symmetric signed range: [-qmax, qmax]


def quantize_per_tensor(W, bits):
    qmax = qlevels(bits)
    scale = W.abs().max() / qmax
    if scale == 0:
        return W.clone(), scale
    q = torch.clamp(torch.round(W / scale), -qmax - 1, qmax)
    return q * scale, scale


def quantize_per_channel(W, bits, channel_dim=0):
    qmax = qlevels(bits)
    dims = [d for d in range(W.dim()) if d != channel_dim]
    scale = W.abs().amax(dim=dims, keepdim=True) / qmax
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.clamp(torch.round(W / scale), -qmax - 1, qmax)
    return q * scale, scale


def mse(a, b):
    return ((a - b) ** 2).mean().item()


def main():
    model = BaselineCNN()
    model.load_state_dict(torch.load(CKPT_PATH, weights_only=True))
    W = model.fc1.weight.data  # shape (128, 6272) -- a representative large weight tensor

    print(f"Quantizing fc1.weight, shape={tuple(W.shape)}, "
          f"range=[{W.min().item():.4f}, {W.max().item():.4f}]\n")
    print(f"{'bits':>5}{'per-tensor MSE':>18}{'per-channel MSE':>18}")
    for bits in BIT_WIDTHS:
        W_pt, scale_pt = quantize_per_tensor(W, bits)
        W_pc, scale_pc = quantize_per_channel(W, bits)
        mse_pt = mse(W, W_pt)
        mse_pc = mse(W, W_pc)
        print(f"{bits:>5}{mse_pt:>18.3e}{mse_pc:>18.3e}")

    print("\nPer-channel scaling consistently gives lower (or equal) MSE than "
          "per-tensor: a single global scale is set by the single largest-magnitude "
          "weight in the whole tensor, so every other output channel is quantized "
          "with a step size calibrated to a different channel's range, wasting "
          "precision on channels with smaller weight magnitudes. Per-channel scaling "
          "gives each output channel (row of fc1.weight) its own scale, so each "
          "channel uses its full available int range regardless of what the other "
          "channels look like.")


if __name__ == "__main__":
    main()
