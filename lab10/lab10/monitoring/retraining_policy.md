# Retraining Trigger Policy

## Trigger conditions (either one fires a retrain)

1. **Drift alert for 3 consecutive days.** `drift_check.py` is run once per day
   against that day's logged `/predict` traffic (the `logs/requests.jsonl` window
   covering the last 24h). Each day's result (`alert: true/false`) is appended to a
   rolling state file (`monitoring/drift_alert_history.json`, a simple list of the
   last 7 days' booleans). If the **3 most recent consecutive days** are all `true`,
   retraining is triggered. A single day's alert does not trigger retraining on its
   own — one noisy day can easily happen from a small, non-representative traffic
   sample (see the Task 6 drift demo: a 200-image window already reached PSI=11 on
   real drift, so the detector is sensitive; the 3-day rule exists specifically to
   filter one-off sampling noise from a real, sustained distribution shift).
2. **Accuracy drop >5% (absolute).** The regression test's reference is this
   project's `baseline.pt` accuracy (0.8820, see `tests/test_regression.py`). If a
   periodic re-evaluation against a held-out labeled batch (not simulated here —
   this requires fresh ground truth labels, which production traffic does not carry
   by itself) shows accuracy below `0.8820 - 0.05 = 0.8320`, retraining is triggered
   immediately, regardless of the drift-alert streak.

## Why both conditions, not just one

Drift detection (Task 6, this file's sibling `drift_check.py`) monitors the *input*
distribution and can fire before any accuracy impact is visible — it is a leading
indicator, useful for catching a problem early, but an input can drift without
hurting accuracy (e.g. a brightness shift the model happens to be robust to), which
is why it alone needs 3 consecutive days before acting. Accuracy is the *actual*
quantity that matters and is monitored directly wherever ground truth becomes
available, and does not need a 3-day filter because it is a direct measurement of
system quality, not a proxy inferred from input statistics.

## What "retrain" means in practice here

Not implemented in this lab (out of scope for a milestone prototype), but the policy
assumes: pull the most recent N days of production inputs that passed drift/accuracy
checks as newly-labeled training data (requires a labeling step), retrain
`BaselineCNN` from the current checkpoint (not from scratch, to control compute cost),
re-run the full `tests/` regression suite against the new checkpoint before it can
replace the one `app/main.py` loads, and only promote it if the regression test
passes against the *same* fixed 1000-image set used today.
