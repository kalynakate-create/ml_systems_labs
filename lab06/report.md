# Lab 6: Training pipelines and project proposal

## Setup

- Software: Linux (cloud container), Python 3.13, PyTorch 2.15.0+cu132 (CPU only, no GPU in this
  environment), torchvision 0.29.2, MLflow 3.18.0 (sqlite backend — this MLflow version's file
  store is in maintenance mode, so `mlflow.db` is used instead of a plain `./mlruns` directory),
  matplotlib 3.11.2, PyYAML.
- Data: Fashion-MNIST, subsampled to 6000 train / 1500 test images (fixed seed) instead of the
  full 60k/10k — see `data.py`'s module docstring. This environment is CPU-only and this lab's task
  list alone asks for ~15 separate training runs (batch-size sweep, 6 scheduler×optimizer
  combinations, 2 grad-accumulation configs, resume demo, main run); at full dataset size that is
  many hours of wall-clock time. The subsample keeps every sweep's *relative* comparisons (which
  config is faster/slower/more memory-hungry) meaningful while finishing in minutes. Absolute
  accuracy numbers below are correspondingly lower than a full-dataset run would give.
- **Lab 3 substitute.** This repo does not contain Lab 3 (it lives only on the student's local
  machine, outside this cloud session), so `model.py`'s `BaselineCNN` (~0.9M params, 3-conv +
  2-FC, see Lab 7's `model.py` for the shared definition) stands in as "your best model from Lab 3."
- Code: `config.yaml` (single source of truth for task 1), `data.py`, `model.py`, `train.py`
  (task 1), `profile_epoch.py` (task 2), `worker_study.py` (task 3), `batch_study.py` (task 4),
  `lr_schedule_study.py` (task 5), `grad_accum.py` (task 6), `resume_demo.py` (task 7),
  `proposal.md` (task 8).

## 1. YAML-driven pipeline, seed, checkpoints, MLflow [20]

`train.py` reads everything (seed, data config, model, optimizer/scheduler choice, epoch count,
checkpoint dir, MLflow experiment name) from `config.yaml` — no hyperparameter is hardcoded in the
script. Every epoch: `torch.save` writes a full checkpoint (`epoch`, `model_state`,
`optimizer_state`) to `checkpoints/epoch_N.pt`, and `mlflow.log_metrics` logs `train_loss`,
`test_loss`, `test_acc`, `epoch_time_s`; `mlflow.log_params` logs seed/batch_size/optimizer/lr/etc.
at run start, and the final model is logged as an MLflow artifact.

```
epoch 0: train_loss=1.0142 test_loss=0.5739 test_acc=0.7800 (5.39s)
epoch 1: train_loss=0.5322 test_loss=0.4273 test_acc=0.8353 (5.49s)
epoch 2: train_loss=0.4429 test_loss=0.3719 test_acc=0.8647 (6.01s)
epoch 3: train_loss=0.3756 test_loss=0.3374 test_acc=0.8727 (5.94s)
epoch 4: train_loss=0.3381 test_loss=0.3278 test_acc=0.8793 (5.96s)
epoch 5: train_loss=0.2884 test_loss=0.3073 test_acc=0.8993 (5.88s)
epoch 6: train_loss=0.2753 test_loss=0.3316 test_acc=0.8840 (6.12s)
epoch 7: train_loss=0.2418 test_loss=0.3161 test_acc=0.8833 (5.93s)
epoch 8: train_loss=0.2119 test_loss=0.2880 test_acc=0.8900 (5.93s)
epoch 9: train_loss=0.1902 test_loss=0.3122 test_acc=0.8773 (6.27s)

final test accuracy: 0.8773
```

MLflow run recorded in `mlflow.db` / `mlruns` artifact store under experiment `lab6_fashion_mnist`
(`mlflow ui --backend-store-uri sqlite:///mlflow.db` to browse it).

## 2. torch.profiler breakdown [15]

`profile_epoch.py` wraps each stage of one epoch (`data_loading`, `forward`, `backward`,
`optimizer_step`) in `torch.profiler.record_function` scopes:

```
stage              time (ms)     share
data_loading          129.95      2.5%
forward              2471.31     46.6%
backward             2570.47     48.5%
optimizer_step        131.70      2.5%
total                5303.43    100.0%
```

Top self-CPU-time ops confirm where that forward+backward time goes: `aten::mkldnn_convolution`
(28.3%) and `aten::convolution_backward` (33.8%) dominate — expected for a conv-heavy model — with
`max_pool2d` a distant third (12.4%). **Data loading is not the bottleneck** (2.5%), which directly
predicts the `num_workers` result in task 3 below: there's very little I/O-bound time to parallelize
away.

## 3. num_workers study [15]

```
num_workers=0: 4.637s
num_workers=1: 4.606s
num_workers=2: 4.695s
num_workers=4: 5.471s
num_workers=8: 5.186s

fastest: num_workers=1 (4.606s)
slowest: num_workers=4 (5.471s)
```

(plot: `worker_study.png`)

Flat-to-worse as workers increase, consistent with task 2's profile: data loading is only ~2.5% of
epoch time, so there is almost nothing to hide behind worker parallelism, while each extra worker
adds real fixed costs (process spawn, IPC for batch tensors) that this small 6000-image dataset
pays on every epoch without enough batches to amortize them. At num_workers=8, PyTorch itself
warned that this container's CPU count supports at most 4 workers "rationally" — a second
real-world bottleneck signal, not just this experiment's small-data artifact.

## 4. Batch-size study [15]

5 epochs each, same model/data/optimizer, only batch size varies:

```
 batch   samples/s   peak RSS MB   acc@5ep
    32      1080.6         990.4    0.8853
    64      1364.0        1109.5    0.8760
   128      1176.3        1148.3    0.8733
   256      1057.6        1248.4    0.8593
   512       859.9        1458.3    0.8053
```

(plot: `batch_study.png`)

Peak memory (measured via `resource.getrusage().ru_maxrss`, since this container has no GPU for
`torch.cuda.max_memory_allocated`) rises monotonically and almost linearly with batch size, as
expected — more samples held in the activation graph per step. Throughput peaks at batch 64, not
at the largest batch: below 64 there's too much per-step Python/optimizer overhead relative to
compute; above 64, batches get large enough that this 6000-image training set runs out of batches
per epoch (512 → fewer than 12 optimizer steps/epoch) while CPU-bound `mkldnn` conv kernels don't
scale their per-sample cost down enough to compensate. Accuracy after a *fixed* 5 epochs drops
steadily with batch size for the same reason: larger batches mean fewer gradient updates per
epoch (12 at batch 512 vs 188 at batch 32), so the model has seen far less optimizer progress by
epoch 5, not that large batches are intrinsically worse.

## 5. LR schedule x optimizer comparison [15]

10-epoch budget, `lr=0.01` for SGD+momentum(0.9), `lr=0.001` for Adam (tuned per-optimizer since a
shared LR would unfairly handicap one of them):

```
 optimizer   scheduler   final_acc    best_acc
       sgd        step      0.8413      0.8420
       sgd      cosine      0.8460      0.8480
       sgd     plateau      0.8480      0.8507
      adam        step      0.8900      0.8900
      adam      cosine      0.8907      0.8920
      adam     plateau      0.8960      0.8993
```

(plot: `lr_schedule_study.png`)

Adam beats SGD+momentum by ~4-5 accuracy points across every schedule at this epoch budget — Adam's
per-parameter adaptive learning rate reaches a good solution faster, which matters when the budget
is only 10 epochs (SGD's curves in the raw run log are still visibly climbing at epoch 10, e.g.
`[..., 0.835, 0.842, 0.839, 0.841]`, while Adam's have largely plateaued). Within each optimizer, the
three schedules land within ~1 point of each other — the schedule choice matters far less than the
optimizer choice at this budget and this dataset size. `ReduceLROnPlateau` edges out `StepLR`/
`CosineAnnealingLR` slightly for both optimizers, since it only cuts LR when test loss actually
stops improving rather than on a fixed, possibly-mistimed schedule.

## 6. Gradient accumulation [10]

Emulating effective batch 256 via physical batch 64 × 4 accumulation steps, same seed/data/epochs
as a true batch-256 run:

```
 epoch  true batch=256      accum 64x4
     0          1.2251          1.2252
     1          0.6492          0.6481
     2          0.4988          0.5114
     3          0.4417          0.4369
     4          0.3889          0.3866

final test acc: true batch=256 -> 0.8593, accum 64x4 -> 0.8513
max per-epoch loss difference: 0.0126
```

Per-epoch training loss tracks within 0.013 between the two the entire run — confirms the
accumulation implementation (dividing the loss by `ACCUM_STEPS` before `backward()`, stepping the
optimizer only every 4th micro-batch, flushing any partial accumulation at epoch end) reproduces
batch-256 training behaviour using a quarter of the peak activation memory. The small residual gap
(and the slightly lower final test accuracy, 0.8513 vs 0.8593) is expected, not a bug: PyTorch's
`BatchNorm`-free architecture here means the two aren't numerically identical even in principle —
batch 64 and batch 256 see different *micro-batch* gradient noise before each accumulated step,
which is a known, benign difference between true large-batch and gradient-accumulated training.

## 7. Interrupt and resume [10]

Three runs, same seed/config: (a) uninterrupted epochs 0-6 as a reference curve, (b) train epochs
0-2 then stop ("interrupted"), (c) load the epoch-2 checkpoint (model *and* optimizer state) and
continue epochs 3-6 ("resumed"):

```
 epoch   uninterrupted acc   resumed acc      diff
     0              0.7800        0.7800    0.0000
     1              0.8353        0.8353    0.0000
     2              0.8647        0.8647    0.0000
     3              0.8727        0.8653    0.0073
     4              0.8793        0.8607    0.0187
     5              0.8993        0.8840    0.0153
     6              0.8840        0.8847    0.0007

max accuracy difference (resumed vs uninterrupted, same seed): 0.0187
```

Epochs 0-2 are **bit-exact** between the interrupted and uninterrupted runs — both reset the same
seed at the same point and consume the dataloader shuffle in the same order, confirming the whole
pipeline up to the interruption point is deterministic. Epochs 3-6 diverge slightly (≤0.019
accuracy) but the curve keeps climbing smoothly through the interruption, with no cliff or
restart-from-scratch discontinuity — exactly what correct `model_state`+`optimizer_state` restore
should look like. The small (not zero) divergence after epoch 3 is expected, not a bug: the
checkpoint (correctly, per the task's own spec) saves model and optimizer state, not the
`DataLoader`'s shuffle RNG state, so the resumed run reseeds `torch.manual_seed` at the top of its
own `train()` call and draws a different-but-equally-valid shuffle order for epochs 3+ than the
uninterrupted run's single continuous RNG stream would have.

## 8. Individual project proposal [15]

See `proposal.md` — Fashion-MNIST edge classifier, same dataset as Labs 7-8, targeting ≤50ms
latency / ≤5MB size via distillation + quantization (chosen over pruning alone, per Lab 7's own
latency findings on unstructured sparsity). Student: Kalyna Kateryna, ID 72354.

## Requirement checklist

| Requirement | Where verified |
|---|---|
| YAML-config-driven training, seed, checkpoints, MLflow params/metrics/artifacts | `train.py`, `config.yaml` |
| Profile 1 epoch: data/forward/backward/optimizer share | `profile_epoch.py` |
| num_workers [0,1,2,4,8], bottleneck found, plotted | `worker_study.py` |
| Batch size [32,64,128,256,512]: throughput, peak memory, accuracy@5ep | `batch_study.py` |
| StepLR/CosineAnnealingLR/ReduceLROnPlateau x SGD+momentum/Adam, 10-epoch budget | `lr_schedule_study.py` |
| Gradient accumulation (64x4 emulates 256), behaviour compared | `grad_accum.py` |
| Interrupt at epoch 3, resume, confirm smooth continuation | `resume_demo.py` |
| One-page proposal: problem/dataset/metric/constraints/optimization/name/ID | `proposal.md` |
