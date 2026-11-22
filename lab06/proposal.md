# Individual Project Proposal

**Student:** Kalyna Kateryna
**Student ID:** 72354

## Problem

Build an image classifier for Fashion-MNIST-style garment categories (10 classes: T-shirt, trouser,
pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot) that is small and fast enough to run
on a resource-constrained edge device (e.g. a retail/warehouse camera doing on-device garment
sorting, with no cloud round-trip). The project extends the Lab 6-8 pipeline (training, pruning,
distillation, quantization) on this same dataset into a single deployable artifact.

## Dataset

Fashion-MNIST (Zalando Research), 70,000 grayscale 28×28 images, 10 balanced classes. Public,
no licensing constraints, small enough to iterate on quickly while still needing real compression
work to hit the deployment budget below (unlike raw MNIST, a plain linear classifier does not get
acceptable accuracy, so the compression story is not trivial).

## Success metric

Top-1 test accuracy ≥ 90% (the oversized baseline CNN from Lab 7 reaches this on the full dataset),
measured on the standard 10,000-image Fashion-MNIST test split, after compression — i.e. the metric
applies to the final deployed variant, not just the uncompressed baseline.

## Deployment constraints

- **Latency:** ≤ 50 ms per inference on a single CPU core (no GPU assumed at the edge).
- **Size:** ≤ 5 MB on disk for the deployed model artifact.
- Target platform: Edge/Mobile tier (per the Lab 8 Cloud/Edge/Mobile/TinyML framing) — a
  single-board device or phone-class CPU, not a server.

## Planned optimization

A combination, informed directly by Labs 7-8's findings on this same model family:

1. **Knowledge distillation** (Lab 7) to a ~100k-parameter student — cuts parameter count ~9x
   versus the oversized baseline with most of the accuracy retained via the teacher's soft labels.
2. **Post-training dynamic or static int8 quantization** (Lab 8) on top of the distilled student —
   roughly a further 4x size reduction (fp32 → int8) with latency benefit that depends on whether
   the backend (`fbgemm` on this x86 environment) has fused int8 kernels for the layers involved.

Magnitude/structured pruning (also covered in Lab 7) is deliberately *not* the primary lever here:
Lab 7's own latency analysis shows unstructured pruning reduces parameter count but not CPU
latency unless paired with a sparse-aware kernel, which is not guaranteed to be available on an
arbitrary edge runtime — distillation + quantization is the more portable path to the latency and
size budgets above.

## Student / ID

Kalyna Kateryna, 72354
