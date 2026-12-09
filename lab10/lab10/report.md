# Lab 10 Report: Deployment and MLOps

## Setup

- Model served: `BaselineCNN` (896,906 params), same checkpoint as Lab 9's
  `baseline.pt` (final offline test accuracy 0.8820) — see Lab 9's report for why
  this project retrains fresh in this container instead of reusing a Lab 8 artifact.
- Service: FastAPI + Uvicorn, single worker, CPU-only.
- Load testing: Locust 2.48.0, headless mode, against a real running Uvicorn
  instance on `127.0.0.1:8001`.
- CI: GitHub Actions workflow is written and present (`.github/workflows/ci.yml`),
  but **this repo is not pushed from inside this session** (standing instruction:
  the student pushes herself), so GitHub's own CI never actually ran it here. Both
  "passing" and "deliberately failing" runs required by Task 5 were produced by
  running the exact same `pytest` command the workflow runs, locally, in this
  container — captured verbatim in `ci_passing_run.txt` / `ci_failing_run.txt`.
  Once pushed, this workflow will run for real on GitHub's own runners.

## 1. Model artifact and schema

Final model artifact: `baseline.pt` (fp32 `BaselineCNN`, 896,906 params, 0.8820 test
accuracy). Input schema: 28x28 grayscale image, pixel intensity in `[0, 1]`
(raw, client-side, pre-normalization) — the service itself owns normalization
(`app/preprocessing.py`, mean=0.2860/std=0.3530, the exact constants used at
training time), so a client never has to replicate the model's internal
preprocessing. Output schema: 10 class probabilities (softmax) + the argmax class
name + confidence.

## 2. FastAPI service

`app/main.py`: the model is loaded exactly once, in a `lifespan` startup hook, into
a module-level global — not reloaded per-request. `/health` reports `{"status":
"ok", "model_loaded": true}`. `/predict` validates shape (must be exactly 28 rows
of 28 columns) and range (`[0, 1]`, tolerance 1e-6) before touching the model, and
returns **HTTP 400** with a specific message naming what was wrong
(`"Expected 28 rows, got 10"`, `"Pixel values must be in [0.0, 1.0], got min=-0.10
max=0.90"`) rather than a generic 422/500. A structurally malformed request (e.g.
missing the `pixels` field entirely) still gets pydantic's own 422, which is the
correct status for "this isn't even the right JSON shape" versus 400 for "this is
the right shape but semantically invalid input" — see `test_predict_rejects_
missing_field` vs the three dedicated 400 tests in `tests/test_api.py`.

## 3. Tests

16 tests, all passing (`ci_passing_run.txt`):

- **Preprocessing unit tests** (`tests/test_preprocessing.py`, 8 tests): shape
  validation (row count, column count), range validation (above/below `[0,1]`),
  exact normalization arithmetic (hardcoded expected value, independent of the
  module's own constants — see Task 5 for why that independence matters),
  postprocessing (probabilities sum to 1, valid index/confidence range).
- **API tests** (`tests/test_api.py`, 6 tests): `/health`, a valid `/predict` call,
  three distinct 400-triggering bad inputs, one 422-triggering malformed request.
- **Regression test** (`tests/test_regression.py`, 1 test): accuracy on a **fixed
  1000-image** slice of the test set must be ≥ reference accuracy − 0.02. Reference
  = 0.8820 (this project's own `baseline.pt`, standing in for "the Lab 8 model" per
  Lab 9/10's shared README note), so **threshold = 0.8620**. Measured accuracy on
  the fixed 1000 images: **0.8820** (same model evaluated on a subset of its own
  Lab-9 test split) — comfortably above threshold.

## 4. Load test vs offline numbers

| Concurrency | p50 | p95 | p99 | Throughput (req/s) | Failures |
|---|---|---|---|---|---|
| 1 | 4.0 ms | 5.0 ms | 6.0 ms | 255.0 | 0 |
| 10 | 28.0 ms | 37.0 ms | 43.0 ms | 343.9 | 0 |
| 50 | 120.0 ms | 170.0 ms | 210.0 ms | 380.5 | 0 |
| 100 | 240.0 ms | 330.0 ms | 420.0 ms | 370.6 | 0 |

Compared with Lab 9's **offline** single-sample p50 of **0.647 ms** (1 thread, pure
model forward pass, no HTTP): the **online p50 at concurrency 1 is 4.0 ms — about
6x higher**. That gap is entirely the HTTP/service layer: JSON (de)serialization,
Starlette routing, pydantic validation, and a loopback HTTP round trip, none of
which the offline benchmark pays for. From concurrency 10 onward, latency grows
roughly linearly with concurrency (28 → 120 → 240 ms as concurrency goes 10 → 50 →
100) while throughput plateaus around 350-380 req/s — the single Uvicorn worker
process serializes CPU-bound model forward passes, so adding concurrent clients
past that point mostly queues requests rather than raising throughput. Zero request
failures at every concurrency level tested. See `load_test.png`.

## 5. CI (GitHub Actions)

`.github/workflows/ci.yml` installs dependencies and runs `pytest tests/ -v` on
every push, working directory `lab10/`.

**Passing run** (`ci_passing_run.txt`): all 16 tests pass.

**Deliberately failing run** (`ci_failing_run.txt`): `app/preprocessing.py`'s `STD`
constant was changed from `0.3530` to `0.1234` (simulating someone committing a
wrong normalization constant, e.g. after a bad merge). The **first** attempt at this
demo did not actually fail: `test_preprocess_applies_correct_normalization`
originally recomputed its "expected" value by importing `MEAN`/`STD` straight from
`app.preprocessing` itself, so it silently tracked whatever the (now-wrong) constant
was and still passed — a real bug in the *test*, not just a contrived miss. This was
caught and fixed by hardcoding the expected training-time constants (`0.2860`,
`0.3530`) directly in the test file instead of re-deriving them from the module
under test. After that fix, the same deliberate `STD` bug correctly produces 1
failure (`test_preprocess_applies_correct_normalization`), 15 passes — exactly the
kind of regression CI exists to catch. The bug was reverted immediately after
capturing the failing run; the committed `app/preprocessing.py` is correct.

## 6. Monitoring

- **Request logging**: every `/predict` call appends one line to
  `logs/requests.jsonl` — `time`, `input_hash` (sha256, truncated), `input_mean_
  pixel` (the monitored drift feature), `prediction`, `confidence`, `latency_ms`.
  400 lines are currently in the committed log, produced by `simulate_drift.py`.
- **Drift detection** (`monitoring/drift_check.py`): compares the mean-pixel-
  intensity distribution of recent logged requests against a reference built from
  all 6000 training images (`monitoring/build_reference.py`), using both
  `scipy.stats.ks_2samp` and a PSI computed over 10 reference-quantile bins. Alert
  if `p < 0.01` or `PSI > 0.2`.
- **Drift demonstration** (`monitoring/simulate_drift.py`): 200 real Fashion-MNIST
  test images sent as "normal" traffic, then the *same* 200 images with pixel
  values shifted by +0.35 (simulated brightness/lighting shift) sent as "drifted"
  traffic.

  | Batch | Recent mean | KS p-value | PSI | Alert |
  |---|---|---|---|---|
  | Normal (unmodified test images) | 0.2878 (ref: 0.2879) | 0.9839 | 0.020 | **No** |
  | Drifted (+0.35 shift) | 0.5955 | 0.0000 | 11.00 | **Yes** |

  Exactly the required behavior: no false alarm on real, undrifted production-like
  traffic, and a clear alert on genuine covariate shift (`drift_demo_results.json`).
- **Retraining trigger policy** (`monitoring/retraining_policy.md`): retrain if (a)
  drift alert fires on **3 consecutive days**, or (b) measured accuracy drops more
  than 5 points absolute below 0.8820 (i.e. below 0.8320). The 3-day streak logic is
  implemented and demonstrated, not just described, in
  `monitoring/retraining_trigger.py` (`retraining_trigger_demo.txt`): a scattered
  2-alerts-in-7-days history does *not* trigger (trailing streak 0), while 3 alerts
  in a row does (trailing streak 3) — including a case where an *earlier* 2-day
  streak gets broken by a clean day and correctly does not carry over.

### Two sources of hidden technical debt in this system

1. **Normalization constants duplicated with no single source of truth.** The
   mean/std used to normalize inputs exist as literals in two independent places:
   `app/preprocessing.py` (serving) and `data.py`'s `_TRANSFORM` (training). Nothing
   enforces they stay equal — a future retrain that changes the normalization (e.g.
   to adapt to a new data source) can silently desynchronize serving from training
   with no test catching it except by luck, because the only test that checks this
   (`test_preprocess_applies_correct_normalization`) was *itself* found to
   re-derive its expected value from the same constants it should be checking (see
   Task 5) until that was fixed by hand. This is exactly Sculley et al.'s
   "correction cascade" / undeclared-consumer pattern: two consumers of the same
   logical value with no shared, enforced definition.
2. **The regression threshold is a frozen literal with no live provenance.** The
   0.8620 accuracy floor in `tests/test_regression.py` is a hardcoded number derived
   once, by hand, from a specific training run's reported accuracy (0.8820 −
   0.02) — not computed from any artifact the test can trace back to (a manifest,
   a metrics file shipped alongside the checkpoint, an MLflow run ID). If
   `baseline.pt` is ever replaced by a differently-trained checkpoint, nothing
   forces the threshold to be revisited; it will keep silently gating against a
   number that no longer describes any model this system has ever actually served.
   This is unstable data dependency debt: the test's correctness depends on an
   invisible, undocumented link between a literal in test code and the history of
   a specific file that may no longer exist (exactly what happened to the actual
   Lab 8 checkpoint in this project, which is why this lab's reference had to be
   substituted with Lab 9's `baseline.pt` in the first place).

## 7. Commit

Docker was not built (optional per the manual). This lab's deliverable is the
working FastAPI service + test suite + CI workflow + monitoring pipeline above,
constituting the individual project's deployed-prototype milestone. Per the
student's standing instruction for this whole project, this session does not push
to git — the student commits and pushes this work herself.

## Requirement checklist

| Task | Requirement | Status |
|---|---|---|
| 1 | Model artifact + input/output schema | Done |
| 2 | FastAPI `/predict` + `/health`, validation, 400 errors, load-once | Done — `app/main.py` |
| 3 | pytest: preprocessing + API + regression tests | Done — 16/16 passing |
| 4 | Locust load test, concurrency 1/10/50/100, compare to Lab 9 offline | Done — ~6x online/offline gap at concurrency 1, explained |
| 5 | GitHub Actions CI, one passing + one deliberately failing run | Done — `ci_passing_run.txt` / `ci_failing_run.txt` |
| 6 | Logging, drift detection (KS/PSI), simulated drift, retraining policy, tech debt | Done — `monitoring/` |
| 7 | Commit (Docker optional) | Student pushes herself per standing instruction |
