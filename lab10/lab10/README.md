# Lab 10: Deployment and MLOps

A FastAPI inference service for the Fashion-MNIST `BaselineCNN`, with a pytest suite
(unit + API + regression), a Locust load test, a GitHub Actions CI workflow, and
request logging / drift detection / a retraining trigger policy.

## Files

- `app/main.py` — FastAPI app: loads the model once at startup (`lifespan`), `/health`,
  `/predict` (validates shape/range, returns 400 on bad input), logs every request.
- `app/preprocessing.py` — input validation + normalization + output postprocessing
  (the "preprocessing" unit tests target this module directly).
- `app/schemas.py` — pydantic request/response models.
- `model.py`, `data.py`, `baseline.pt` — same Fashion-MNIST `BaselineCNN` checkpoint
  used in Lab 9 (see Lab 9's README for why it's retrained fresh in this container).
- `tests/` — `test_preprocessing.py`, `test_api.py` (FastAPI `TestClient`),
  `test_regression.py` (fixed 1000-image accuracy floor).
- `locustfile.py`, `load_test.py` — Locust load test across concurrency [1,10,50,100].
- `.github/workflows/ci.yml` — installs deps, runs `pytest` on every push.
- `ci_passing_run.txt` / `ci_failing_run.txt` — captured local runs demonstrating the
  suite passing, and catching a deliberately introduced bug (see `report.md` Task 5
  for exactly what was broken and why the first attempt didn't catch it).
- `monitoring/` — `build_reference.py` (training input distribution),
  `drift_check.py` (KS test + PSI vs `logs/requests.jsonl`), `simulate_drift.py`
  (demonstrates no-alert on normal traffic, alert on simulated drift),
  `retraining_policy.md` + `retraining_trigger.py` (3-consecutive-day logic).
- `logs/requests.jsonl` — real log produced by `simulate_drift.py` (200 normal + 200
  drifted requests), kept as evidence the logging + drift pipeline actually ran.
- `report.md` — full write-up with real measured numbers for every task.

## Run order

```
python3 monitoring/build_reference.py
python3 -m pytest tests/ -v
python3 load_test.py
python3 monitoring/simulate_drift.py
python3 monitoring/retraining_trigger.py
```

`app/main.py` can be served directly with `python3 -m uvicorn app.main:app --reload`
from the `lab10/` directory.
