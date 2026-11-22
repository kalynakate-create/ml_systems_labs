# Lab 8: Quantization and export

## Setup

- Software: same environment as Labs 6-7, plus ONNX 1.23.2, ONNX Runtime 1.32.0.
- Quantization backend: `fbgemm` (this container is x86-64 Linux; `qnnpack` is the
  Apple-Silicon/ARM equivalent, selected automatically by PyTorch on that hardware instead).
- Data: same Fashion-MNIST subsample as Labs 6-7; the 500-image static-quantization calibration
  set is drawn from the *training* subsample, as the lab specifies.
- Code: `model.py`, `quant_model.py` (quantizable variant with QuantStub/DeQuantStub + per-call
  ReLU instances, needed for static quantization's observer hooks), `manual_quant.py` (task 1),
  `dynamic_quant.py` (task 2), `static_quant.py` (task 3), `onnx_export.py` (task 4),
  `combined_table.py` (task 5), `milestone/` (task 6).

## 1. Manual quantization by hand [20]

Hand-written symmetric quantization (`scale = max(abs(W)) / (2^(bits-1) - 1)`, zero-point 0) on
`fc1.weight` (shape 128×6272, the baseline's largest weight tensor), compared per-tensor (one
scale for the whole tensor) vs per-channel (one scale per output row):

```
Quantizing fc1.weight, shape=(128, 6272), range=[-0.1998, 0.1995]

 bits    per-tensor MSE   per-channel MSE
    8         2.057e-07         4.615e-08
    4         6.607e-05         1.523e-05
    2         2.188e-04         1.802e-04
```

MSE grows monotonically as bit width shrinks (expected: fewer quantization levels, coarser step
size), and per-channel scaling beats per-tensor at every bit width (4.5x better at 8-bit, 4.3x at
4-bit, 1.2x at 2-bit) — a single global scale is dictated by the single largest-magnitude weight in
the *entire* tensor, so any output channel whose weights are smaller than that global max wastes
most of its available int8/int4/int2 range; per-channel scaling lets every channel use its full
range independent of what any other channel looks like. The per-channel advantage shrinks at 2-bit
(1.2x vs 4-5x at 8/4-bit) because with only 3 symmetric levels (-1, 0, 1) available, quantization
error is already dominated by the extreme coarseness of the grid itself, not by scale mismatch
between channels — there's very little precision left for a better scale to recover.

## 2. Dynamic quantization [20]

`torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)`, backend `fbgemm`
(this is an x86-64 container; `qnnpack` would be selected on Apple Silicon/ARM instead):

```
variant               accuracy   size KB  latency ms
fp32 baseline           0.8773    3507.6       0.587
dynamic quant           0.8760    1153.4       0.607

size reduction: 67.1%  (fc1/fc2 -> int8; conv1-3 untouched -- quantize_dynamic only targets nn.Linear, not nn.Conv2d)
accuracy change: -0.0013
latency change: +3.4%
```

Size drops 67% (fc1 alone is ~90% of this model's parameters, per Lab 7 §1, so quantizing just the
two Linear layers captures most of the possible size win) with essentially no accuracy cost
(-0.0013). **Latency got slightly *worse* (+3.4%), not better** — dynamic quantization requantizes
activations on every forward call (there's no static calibration step), and at batch size 1 that
per-call quantize/dequantize overhead outweighs the int8 GEMM speedup for a model this small;
dynamic quant's latency advantage would be expected to show up more clearly either at larger batch
sizes or on a model whose Linear layers dominate compute time, not just parameter count, more than
this conv-heavy architecture's do.

## 3. Static quantization [20]

**Why the calibration subset must represent real data.** Static quantization inserts observers
that watch *activations* (not just weights) flowing through the network during calibration and use
the observed min/max (or histogram) to fix a scale/zero-point *before* `convert()` — unlike dynamic
quantization, which recomputes activation scales per-batch at inference time, static quantization's
activation scales are frozen after calibration. If the calibration images don't represent the real
input distribution (e.g. all-black images, or a single class, or synthetic noise), the observed
activation ranges will not match what the model actually sees at deployment: real inputs that fall
outside the calibrated range get clipped (saturating the int8 range at the edges), while inputs
that fall in a much narrower sub-range than calibrated waste most of int8's 256 levels on a range
that's rarely hit — both directly increase quantization error on real data, even though the exact
same fp32 model is being quantized.

Calibrated on 500 random training images (`get_calibration_images`, same fixed seed convention as
the rest of this lab suite), `fbgemm` backend, `QuantizableBaselineCNN` (QuantStub/DeQuantStub +
per-call-site ReLU instances, so each activation's observer sees only its own distribution):

```
variant               accuracy   size KB  latency ms
fp32 baseline           0.8773    3507.6       0.512
static quant            0.8813     892.9       0.292

size reduction: 74.5% (conv AND linear layers both quantized here, unlike dynamic quant)
accuracy change: +0.0040
latency change: -43.0%
```

Static quantization beats dynamic on every axis here: bigger size reduction (74.5% vs 67.1%,
because conv layers get quantized too, not just Linear), **a real latency win** (-43%, vs dynamic's
+3.4%), and accuracy even improved slightly (+0.004, within noise but certainly not degraded). The
mechanism difference explains both gaps: static quantization fixes activation scales ahead of time
from calibration, so inference pays no per-call requantization cost and gets genuine int8 conv
kernels (`fbgemm`'s quantized conv path), while dynamic quantization only touches Linear layers and
re-quantizes activations on every call.

## 4. ONNX export [20]

`torch.onnx.export` (legacy TorchScript-based exporter — the new torch.export/dynamo-based
exporter that's default in this PyTorch version requires the `onnxscript` package, not installed
here, so `dynamo=False` was passed explicitly), verified against the original PyTorch model, then
run in ONNX Runtime:

```
max abs diff (PyTorch vs ONNX Runtime): 3.815e-06
PASS: ONNX output matches PyTorch within 1e-4

runtime               latency ms
PyTorch eager              0.511
ONNX Runtime               0.139

ONNX Runtime is 3.68x the speed of PyTorch eager for single-image inference
```

Numerical agreement (3.8e-6) is well inside the 1e-4 requirement — expected, since ONNX export
preserves the exact same fp32 arithmetic, just re-expressed as an ONNX graph; any residual
difference is floating-point-order-of-operations noise, not a correctness problem. The 3.68x
latency win is real and substantial: ONNX Runtime's CPU execution provider uses a more
specialized/fused inference-only graph (no autograd bookkeeping, no Python-level dispatch overhead
per op) than PyTorch's general-purpose eager mode, which matters most exactly at this tiny
single-image batch size where PyTorch's per-op Python overhead is a larger fraction of total time.

## 5. Combined variant comparison [20]

```
variant                           params  accuracy  latency ms   size KB
baseline                         896,906    0.8773       0.505    3507.7
pruned (0.9 global, fine-tuned)  896,906    0.8920       0.564    3507.6
distilled student                103,018    0.8460       0.084     406.0
dynamic quant                    896,906    0.8760       0.616    1153.1
static quant                     896,906    0.8813       0.292     892.9
pruned+quant                     896,906    0.8913       0.648    1153.3
distilled+quant                  103,018    0.8487       0.126     109.6
```

(plot: `combined_variants.png`)

A few things stand out across the whole table. **Pruning alone doesn't reduce size or latency** —
`pruned` and `baseline` have near-identical size (3507.6 vs 3507.7 KB) and `pruned` is if anything
slightly *slower* (0.564 vs 0.505 ms), which is the direct continuation of Lab 7's finding: masking
weights to zero doesn't shrink the dense tensor a generic CPU kernel operates on. **Quantization is
where the real size/latency wins live** — static quant alone cuts size 74.5% and latency 43% at
essentially no accuracy cost; stacking it onto the already-fine-tuned pruned model (`pruned+quant`)
doesn't compound those gains much further here, because dynamic quant (used for the "+quant" combo
rows, since static quant needs the dedicated `QuantizableBaselineCNN` wrapper rather than an
arbitrary loaded state_dict) only touches Linear layers regardless of whether the conv layers were
pruned first. **`distilled+quant` is the clear winner for a tight size/latency budget** — 109.6 KB
(32x smaller than baseline) and 0.126 ms (4x faster than baseline) at 0.8487 accuracy, a ~3-point
drop from baseline's 0.8773 that is well within what Lab 6's proposal budget (≤50ms, ≤5MB) can
absorb with enormous headroom to spare — confirming that proposal's choice of distillation +
quantization over pruning as the primary compression path.

**Deployment recommendation by platform:**

- **Cloud:** baseline (fp32) or pruned+fine-tuned — latency/size budgets are generous server-side
  (sub-millisecond either way, kilobytes either way), so pick whichever gives the best accuracy;
  `pruned (0.9 global, fine-tuned)` actually edges out baseline here (0.8920 vs 0.8773), likely
  from pruning's regularizing effect during the 3-epoch fine-tune, at effectively zero cost since
  cloud serving doesn't care about this model's tiny size/latency differences.
- **Edge:** `distilled+quant` or `static quant` — both comfortably clear a 50ms/5MB budget by a
  huge margin (0.1-0.3ms, under 1MB); `distilled+quant` if the smallest possible footprint matters
  most, `static quant` if accuracy (0.8813, the best of any compressed variant here) matters more
  than squeezing size further.
- **Mobile:** `distilled+quant` — mobile deployment pipelines already have an offline
  build/conversion step where calibration-free dynamic quantization of an already-distilled student
  is simplest to integrate, and 109.6 KB / 0.126 ms is well inside typical mobile app size/latency
  budgets.
- **TinyML:** `distilled+quant`, and worth exploring further with static (not just dynamic)
  quantization on the distilled student plus structured pruning of its already-small conv layers —
  this tier has the tightest size/energy budget of the four, so every available technique that
  doesn't break the accuracy floor should be stacked, unlike the other three tiers where the
  budget is already cleared by a wide margin and further compression mostly just costs accuracy
  for no deployment benefit.

## Task 6: individual project milestone [15]

See `milestone/NOTE.md`, `milestone/baseline.pt`, `milestone/metrics.json`. The data-pipeline half
of this task (Lab 4's pipeline code) is not available in this session — it only exists locally —
and is called out explicitly in `NOTE.md` rather than silently omitted.

## Requirement checklist

| Requirement | Where verified |
|---|---|
| Manual int8/4-bit/2-bit quantization, symmetric, MSE, per-tensor vs per-channel | `manual_quant.py` |
| Dynamic quantization, backend recorded, accuracy/size/latency | `dynamic_quant.py` |
| Static quantization, calibrated on 500 images, why-representative explanation | `static_quant.py`, this report §3 |
| ONNX export, agreement within 1e-4, ONNX Runtime latency | `onnx_export.py` |
| Combined table (baseline/pruned/distilled/dynamic/static/pruned+quant/distilled+quant) | `combined_table.py` |
| Accuracy-vs-latency and accuracy-vs-size plots | `combined_variants.png` |
| Deployment pick per Cloud/Edge/Mobile/TinyML | this report, §5 |
| Project milestone: data pipeline, baseline model, metrics.json | `milestone/` (pipeline flagged as unavailable here) |
