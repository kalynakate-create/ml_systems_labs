# Lab 9: Benchmarking and acceleration concepts

Measures single-sample latency, throughput/batch scaling, CPU thread scaling, a
roofline-style compute-vs-memory-bound classification, a CodeCarbon energy/carbon
estimate, and PyTorch vs ONNX Runtime latency, all for the Fashion-MNIST `BaselineCNN`
used throughout this project.

## Why this lab retrains the model from scratch

This container has no access to the checkpoints produced in Labs 6-8 (those labs'
outputs were never pushed to the shared git repo, per instruction, and the cloud
session that built them was torn down). `model.py`/`data.py`/`train_baseline.py` here
rebuild the identical architecture and the same seeded 6000/1500 Fashion-MNIST
subsample, and train a fresh `baseline.pt` (final test accuracy 0.8820 after 10
epochs) so every benchmark below has a real, non-trivial model to measure, not a
placeholder. Lab 10 reuses this same checkpoint for the same reason.

## Files

- `model.py`, `data.py`, `train_baseline.py` — shared model/data/training (produces `baseline.pt`).
- `benchmark_protocol.md` — Task 1: written protocol, before any measurement was taken.
- `latency_benchmark.py` — Task 2: single-sample p50/p95/p99 + histogram + cold-start.
- `throughput_batch.py` — Task 3: throughput vs batch size [1..128] + saturation point.
- `thread_scaling.py` — Task 4: CPU thread count vs ideal linear speedup.
- `roofline.py` — Task 5: matmul FLOP/s + element-wise add bandwidth + compute/memory-bound classification.
- `energy_carbon.py` — Task 6: CodeCarbon estimate for one training epoch and one inference pass.
- `onnx_vs_pytorch.py` — Task 7: PyTorch eager vs ONNX Runtime, same protocol.
- `report.md` — full write-up with all measured numbers.

## Run order

```
python3 train_baseline.py
python3 latency_benchmark.py
python3 throughput_batch.py
python3 thread_scaling.py
python3 roofline.py
python3 energy_carbon.py
python3 onnx_vs_pytorch.py
```

Run them one at a time, not concurrently — see `benchmark_protocol.md` for why.
