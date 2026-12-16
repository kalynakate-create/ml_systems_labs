"""
Lab 11 — Task 3: Fairness on Adult dataset
Sensitive attributes: sex, race (evaluation only).
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ── Load Adult dataset ──

columns = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
df = pd.read_csv(url, names=columns, sep=r",\s*", engine="python", na_values="?")
df.dropna(inplace=True)

df["label"] = (df["income"] == ">50K").astype(int)

sensitive_cols = ["sex", "race"]
sensitive = df[sensitive_cols].copy()

feature_cols = [c for c in columns if c not in ["income"]]
df_encoded = pd.get_dummies(df[feature_cols], drop_first=True)

scaler = StandardScaler()
X = scaler.fit_transform(df_encoded)
y = df["label"].values

X_train, X_test, y_train, y_test, sens_train, sens_test = train_test_split(
    X, y, sensitive, test_size=0.2, random_state=42
)

# ── Train baseline model ──

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(f"Overall accuracy: {accuracy_score(y_test, y_pred):.4f}\n")

# ── Per-group metrics ──

def compute_group_metrics(y_true, y_pred, group_series):
    results = []
    for group_val in sorted(group_series.unique()):
        mask = group_series.values == group_val
        yt = y_true[mask]
        yp = y_pred[mask]
        n = mask.sum()
        acc = accuracy_score(yt, yp)
        pos_rate = yp.mean()
        tp = ((yp == 1) & (yt == 1)).sum()
        fn = ((yp == 0) & (yt == 1)).sum()
        fp = ((yp == 1) & (yt == 0)).sum()
        tn = ((yp == 0) & (yt == 0)).sum()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        results.append({
            "group": group_val, "n": n, "accuracy": acc,
            "positive_rate": pos_rate, "TPR": tpr, "FPR": fpr
        })
    return pd.DataFrame(results)

for attr in sensitive_cols:
    print(f"=== Fairness by {attr} ===")
    metrics = compute_group_metrics(y_test, y_pred, sens_test[attr])
    print(metrics.to_string(index=False))

    dp_diff = metrics["positive_rate"].max() - metrics["positive_rate"].min()
    tpr_diff = metrics["TPR"].max() - metrics["TPR"].min()
    fpr_diff = metrics["FPR"].max() - metrics["FPR"].min()
    eo_diff = max(tpr_diff, fpr_diff)

    print(f"\nDemographic parity difference: {dp_diff:.4f}")
    print(f"Equalized odds difference:     {eo_diff:.4f}")
    print(f"  (TPR diff: {tpr_diff:.4f}, FPR diff: {fpr_diff:.4f})\n")

# ── Mitigation: reweighting by sex ──

print("=== Mitigation: sample reweighting by sex ===\n")

sex_train = sens_train["sex"].values
weights = np.ones(len(y_train), dtype=float)
for sex_val in np.unique(sex_train):
    mask = sex_train == sex_val
    for label_val in [0, 1]:
        lmask = mask & (y_train == label_val)
        expected = mask.sum() * (y_train == label_val).mean()
        actual = lmask.sum()
        if actual > 0:
            weights[lmask] = expected / actual

model_rw = LogisticRegression(max_iter=1000, random_state=42)
model_rw.fit(X_train, y_train, sample_weight=weights)
y_pred_rw = model_rw.predict(X_test)

print(f"Overall accuracy after reweighting: {accuracy_score(y_test, y_pred_rw):.4f}\n")

for attr in sensitive_cols:
    print(f"=== After reweighting — fairness by {attr} ===")
    metrics_rw = compute_group_metrics(y_test, y_pred_rw, sens_test[attr])
    print(metrics_rw.to_string(index=False))

    dp_diff_rw = metrics_rw["positive_rate"].max() - metrics_rw["positive_rate"].min()
    tpr_diff_rw = metrics_rw["TPR"].max() - metrics_rw["TPR"].min()
    fpr_diff_rw = metrics_rw["FPR"].max() - metrics_rw["FPR"].min()
    eo_diff_rw = max(tpr_diff_rw, fpr_diff_rw)

    print(f"\nDemographic parity difference: {dp_diff_rw:.4f}")
    print(f"Equalized odds difference:     {eo_diff_rw:.4f}\n")

print("Trade-off: reweighting typically reduces demographic parity difference")
print("at a small cost to overall accuracy.")
