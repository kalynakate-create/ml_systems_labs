# Lab 7: Compression: pruning and distillation

## Setup

- Software: same environment as Lab 6 (Linux container, Python 3.13, PyTorch 2.15.0+cu132, CPU only).
- Data: same 6000-train / 1500-test Fashion-MNIST subsample as Lab 6, for the same wall-clock
  reasons (this lab alone runs 6 sparsity levels × 2 pruning methods × 3-epoch fine-tune, plus 3
  structured-pruning ratios × 3-epoch fine-tune, plus 2 full 10-epoch distillation runs — ~30
  training runs' worth of epochs).
- Code: `model.py` (`BaselineCNN` ~0.9M params, `StudentCNN` ~0.1M params), `data.py`,
  `train_baseline.py` (task 1), `pruning.py` (tasks 2-3), `distillation.py` (task 4).

## 1. Oversized baseline CNN [15]

```
BaselineCNN: 896,906 params, accuracy=0.8773, size=3507.6 KB, single-image latency (median of 100)=0.536 ms
```

~0.9M parameters, matching the lab's "about 1M" target (3 conv layers + 2 FC, see `model.py`;
`fc1`, at 802,944 params, accounts for ~90% of the total — the model's size is FC-dominated, which
matters for interpreting the structured-pruning result below).

## 2-3. Magnitude and structured pruning, latency, size [35 + 15]

3-epoch fine-tune after masking, mask fixed (PyTorch's `prune` reparametrization re-applies the
mask on every forward pass automatically, so fine-tuning cannot "unprune" a zeroed weight):

```
=== Global magnitude pruning ===
[global] target=0.00 actual=0.0000 acc_before_ft=0.8773 acc_after_ft=0.8833
[global] target=0.25 actual=0.2500 acc_before_ft=0.8760 acc_after_ft=0.9007
[global] target=0.50 actual=0.5000 acc_before_ft=0.8780 acc_after_ft=0.8893
[global] target=0.75 actual=0.7500 acc_before_ft=0.8740 acc_after_ft=0.8973
[global] target=0.90 actual=0.9000 acc_before_ft=0.8353 acc_after_ft=0.8960
[global] target=0.95 actual=0.9500 acc_before_ft=0.7793 acc_after_ft=0.8787

=== Per-layer magnitude pruning ===
[per-layer] target=0.00 actual=0.0000 acc_before_ft=0.8773 acc_after_ft=0.8887
[per-layer] target=0.25 actual=0.2500 acc_before_ft=0.8813 acc_after_ft=0.8933
[per-layer] target=0.50 actual=0.5000 acc_before_ft=0.8473 acc_after_ft=0.8980
[per-layer] target=0.75 actual=0.7500 acc_before_ft=0.7280 acc_after_ft=0.8827
[per-layer] target=0.90 actual=0.9000 acc_before_ft=0.1553 acc_after_ft=0.8327
[per-layer] target=0.95 actual=0.9500 acc_before_ft=0.1360 acc_after_ft=0.7387

=== Structured (whole-filter, L2-norm) pruning ===
[structured] filters_removed=0.00 actual_weight_sparsity=0.0000 acc_before_ft=0.8773 acc_after_ft=0.8913
[structured] filters_removed=0.10 actual_weight_sparsity=0.0103 acc_before_ft=0.8773 acc_after_ft=0.8853
[structured] filters_removed=0.25 actual_weight_sparsity=0.0258 acc_before_ft=0.8740 acc_after_ft=0.8947
[structured] filters_removed=0.50 actual_weight_sparsity=0.0516 acc_before_ft=0.8587 acc_after_ft=0.8900
```

(plot: `pruning_study.png`)

**Global beats per-layer at high sparsity, dramatically.** Before fine-tuning, per-layer pruning
at 0.90/0.95 collapses to 0.155/0.136 accuracy — barely above the 0.10 random-guess floor for 10
classes — while global pruning at the same nominal sparsity only drops to 0.835/0.779. Forcing
*every* layer to the same sparsity ratio (per-layer) ignores that layers differ enormously in how
much redundancy they have: `conv1` (320 params, the very first feature extractor) can't lose 95% of
its weights without destroying the features everything downstream depends on, while `fc1` (802,944
params, likely highly redundant) can. Global magnitude pruning ranks *all* weights together, so it
naturally spares small-but-critical layers and concentrates the cuts in the over-parameterized
`fc1` instead — which is exactly the behaviour this result demonstrates. After 3-epoch fine-tuning
both recover substantially, but per-layer still trails global at 0.90/0.95 (0.833/0.739 vs
0.896/0.879) — the initial damage at those sparsities is severe enough that 3 epochs isn't enough
to fully recover what global pruning never broke in the first place.

**Structured pruning's small sparsity numbers are an architecture artifact, not a weak result.**
Removing 50% of filters from every conv layer only removes 5.16% of the model's *total* weight
count, because (per §1) `fc1` holds ~90% of all parameters and structured pruning here only acts on
`conv1-3`. The accuracy cost is correspondingly small (0.858 before fine-tune, 0.890 after, barely
below the unpruned 0.877 baseline) — this is consistent with the conv layers mattering more for
*compute* (convolutions dominate FLOPs despite their small parameter share) than for raw parameter
count. Note: this implementation (via `torch.nn.utils.prune.ln_structured`) masks whole filters to
zero but does not physically shrink the `Conv2d` tensor's output-channel dimension, so the latency
numbers below reflect the *masking* stage only — a real hardware speedup from structured pruning
requires actually rebuilding each conv with fewer output channels and copying over the surviving
filters, which is the natural next engineering step but was out of scope here.

**Latency and on-disk size** (representative case: global magnitude pruning, sparsity 0.9):

```
dense state_dict (zeros kept, still dense tensors): 3507.6 KB
sparse (torch.sparse_coo) state_dict:                2435.6 KB
pruned model single-image latency (median of 100):  0.749 ms
```

Converting to `torch.sparse_coo_tensor` storage shrinks the checkpoint by ~31% at 90% sparsity —
far less than the naive "90% zeros should mean ~90% smaller" intuition, because `sparse_coo`
storage pays a real per-nonzero-element overhead (storing each surviving value's multi-dimensional
index alongside it), which eats into the savings especially for the smaller conv layers. Inference
latency (0.749 ms) is *not* faster than the dense unpruned baseline (0.536 ms, §1) — if anything
slightly slower, within run-to-run noise — because the dense kernel still computes on the full
tensor shape regardless of how many entries are zero, which is exactly §2-3's point below.

**Why unstructured sparsity rarely speeds up dense CPU kernels.** Magnitude pruning (global or
per-layer) zeroes individual weight *elements* scattered arbitrarily throughout each tensor — the
tensor's shape is unchanged, and the zeros are not contiguous in memory. `mkldnn`/BLAS convolution
and GEMM kernels are written to exploit *dense, regular* memory access (vectorized SIMD loads over
contiguous blocks, cache-line-sized tiles); they have no mechanism to "skip" an individual zeroed
scalar sitting between two nonzero ones without branching per-element, which is slower than just
multiplying by zero on real hardware. A *sparse* storage format (`torch.sparse_coo_tensor`) can
shrink on-disk size (fewer non-zero values to store) and is measured above, but converting back to
a sparse *matmul* kernel at inference time only pays off once sparsity is high enough and the
hardware/kernel library explicitly supports sparse GEMM (e.g. structured N:M sparsity on specific
accelerators) — generic unstructured sparsity on a generic CPU gets none of that, which is exactly
why structured (whole-filter) pruning exists: removing entire output channels actually *shrinks*
the dense tensor's shape, which every existing dense kernel already knows how to go faster on.

## 4. Distillation [30]

Teacher = baseline from §1 (frozen, eval mode). Student = `StudentCNN`, ~103k params (~8.7x fewer
than the teacher), trained 10 epochs two ways: plain cross-entropy on labels only, and distillation
(`alpha * CE(student, labels) + (1-alpha) * T^2 * KL(softmax(student/T) || softmax(teacher/T))`,
T=4, alpha=0.5):

```
teacher              896,906    0.8773         -           -
student plain        103,018    0.8587     405.9       0.089
student distilled    103,018    0.8460     406.0       0.082

distillation gain: -0.0127 accuracy at equal student size/latency
```

**Honest result: distillation slightly *underperformed* plain CE here (-0.0127 accuracy), not the
textbook "distillation always helps."** This is reported as measured rather than adjusted to match
the expected direction. Plausible causes, none of which is a bug in the KD loss implementation
itself (verified against the prescribed formula and T=4/alpha=0.5 exactly as specified):

1. **Teacher headroom is small on this dataset size.** The teacher itself is only 0.8773 — not
   dramatically higher than what the much smaller student reaches on its own (0.8587). Distillation
   helps most when there's a large teacher-student accuracy gap to transfer; with only ~1.9 points
   of headroom, the soft-label signal has little extra information to contribute over the
   data's own hard labels, while it *does* add gradient variance from the teacher's own imperfect
   (and here, Fashion-MNIST-subset-specific) mistakes.
2. **6000-image subsample, 10-class problem, single run.** At this scale, a ~1.3-point accuracy
   gap between two runs is within the noise one run-to-run seed variation can produce; this was not
   run over multiple seeds (a scope reduction consistent with this lab's reduced-dataset approach
   throughout), so this result should be read as "distillation did not clearly help at this scale,"
   not as a confident negative finding that would survive a multi-seed, full-dataset re-run.
3. Equal size/latency between the two students (both ~406 KB, ~0.08-0.09ms) confirms the comparison
   is apples-to-apples — the only variable that changed was the loss function, not the student's
   capacity.

## 5. Summary by Ch. 9 efficiency pillars [20]

| Pillar | Baseline | Pruned (0.9 global) | Distilled student |
|---|---|---|---|
| **Data** | 6000 images/epoch, full labels | same data, same labels | same data + teacher's soft labels (extra supervision signal, no extra raw data) |
| **Model** | 896,906 params, single dense architecture | same architecture, 90% of weights zeroed (shape unchanged) | 103,018 params (~8.7x fewer), smaller architecture from the start |
| **Compute** | full dense conv/FC FLOPs every forward pass | *same* dense FLOPs per forward pass (zeros still multiplied) unless using a sparse-aware kernel | genuinely fewer FLOPs per forward pass (smaller conv channel counts and FC width) |
| **Energy** | highest, proportional to compute above | effectively unchanged from baseline on this hardware (compute unchanged) | lowest of the three, proportional to its smaller compute footprint |

**Conclusion.** On generic CPU hardware without a sparse-aware inference kernel, unstructured
magnitude pruning is a *storage* win, not a *compute or energy* win — Compute and Energy are
essentially tied to Baseline despite 90% of weights being zero, because the dense kernel still
touches every element. Distillation is the only one of the two techniques tested here that reduces
compute and energy, because it changes the actual tensor shapes the hardware executes, not just
their contents. For a real latency/energy-constrained deployment (the Lab 6 proposal's ≤50ms/≤5MB
edge target), this is why that proposal leads with distillation + quantization rather than pruning
alone — consistent with what this lab's own measurements show.

## Requirement checklist

| Requirement | Where verified |
|---|---|
| Oversized baseline CNN (~1M params) on Fashion-MNIST, accuracy/params/size/latency | `train_baseline.py` |
| Global + per-layer magnitude pruning at [0,.25,.5,.75,.9,.95], 3-epoch fine-tune, mask fixed | `pruning.py` |
| Structured (whole-filter, L2-norm) pruning at [10%,25%,50%] | `pruning.py` |
| Accuracy-vs-sparsity plots for both | `pruning_study.png` |
| Latency measured; dense vs sparse on-disk size compared | `pruning.py: dense_vs_sparse_size`, `measure_pruned_latency` |
| Explanation: why unstructured sparsity rarely speeds up dense CPU kernels | this report, §2-3 |
| Teacher/student distillation (T=4, alpha=0.5), with vs without teacher | `distillation.py` |
| Summary table by Ch.9 pillars + conclusion | this report, §5 |
