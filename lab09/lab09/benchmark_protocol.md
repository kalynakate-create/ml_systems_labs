# Benchmark Protocol (written before measuring)

Written per the Ch. 12.4 "Benchmark Components" checklist, before any numbers below were collected.

## Workload under test
Single-sample inference on `BaselineCNN` (lab9/model.py), the same 896,906-parameter
Fashion-MNIST CNN architecture used in the earlier labs of this project, trained fresh in this
container on the standard 6000-train/1500-test subsample (seed 42) because the checkpoints from
the compression labs were not pushed to the shared repo and this is a new container (see
`lab9/README.md`). Input: a single `1x1x28x28` float32 tensor, normalized the same way as training.

## Metric
- Latency: wall-clock time per inference call, reported as p50/p95/p99 over repeated calls (not a
  single run — Ch. 12.9 warns that a single measurement hides tail behavior).
- Throughput: samples/second at a given batch size.

## Fixed parameters
- Warm-up iterations: 10 (discarded, not included in any statistic).
- Measured repetitions: 100 per configuration.
- Seed: 42 (data subsampling, model init, and any shuffling).
- Timer: `time.perf_counter()` (monotonic, sub-microsecond resolution on this platform).
- `torch.inference_mode()` used around every timed call (no autograd bookkeeping).

## Controlled conditions
This is a cloud CPU-only container, not a laptop, so the manual's "close apps / plug in laptop"
checklist items are adapted to the equivalent controls available here:
- No other user process was intentionally started during measurement.
- Each benchmark script is run as its own process, sequentially (not concurrently with another
  benchmark script), to avoid cross-contaminating CPU caches / scheduler contention.
- `torch.set_num_threads()` is pinned explicitly in every script that is not itself a thread-count
  sweep, so thread-count is a controlled variable everywhere except Task 4.
- CPU model/flags are recorded (see `lab9/report.md`, "Environment" section) since "controlled
  conditions" only means something relative to a stated machine.
- Container CPU allocation is shared/virtualized infrastructure, not a dedicated bare-metal
  benchmark rig — run-to-run noise is expected to be higher than on a quiet laptop, which is
  exactly why percentiles (not a single run) are reported throughout, and why Task 7's comparison
  explicitly checks whether a difference exceeds run-to-run variation before claiming anything.

## What "done correctly" looks like for this protocol
1. Warm-up before every timed block, every time, never skipped "just this once."
2. Percentiles, not means, for latency (a mean hides the p99 tail that actually hurts a user).
3. Every plot/number names its exact configuration (batch size, thread count, repetitions) so a
   result can be reproduced or falsified.
4. Any comparison between two systems (Task 7) states the spread of repeated runs on *each* system
   before claiming one is faster than the other.
