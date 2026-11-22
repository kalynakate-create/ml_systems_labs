# Task 6: individual project milestone — status

Task 6 asks to commit three things: (1) the project's data pipeline from Lab 4,
(2) a trained baseline model, (3) `metrics.json`.

**(2) and (3) are in this folder** — the Fashion-MNIST baseline CNN from Lab 7/8
(`BaselineCNN`, 896,906 params) matches the project proposal in `lab6/proposal.md`
(same Fashion-MNIST edge-classifier project), so it stands in as the project's
trained baseline. `baseline.pt` is the checkpoint, `metrics.json` has its accuracy,
size, and latency.

**(1) is not in this folder.** Lab 4's data pipeline (`config.yaml`, `src/ingest.py`,
`validate.py`, etc., per the Lab 4 report you shared) is not part of this cloud
session or this repo — it only exists on your local machine. Copy your actual
Lab 4 pipeline folder into `lab8/milestone/data_pipeline/` yourself before
committing this milestone; I can't fabricate pipeline code I've never seen and
pass it off as your Lab 4 submission.
