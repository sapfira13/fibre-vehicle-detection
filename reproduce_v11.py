import csv

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from fibre_vehicle_detection.cycle_das import (
    DATA,
    PRED,
    features,
    fit,
    predict,
    rows,
    transform,
)

ap = average_precision_score


def clock(k, t):
    def phi(p, b):
        a = t * 2 * np.pi / p
        return np.stack([np.sin(a), np.cos(a), b * np.sin(2 * a), b * np.cos(2 * a)], 1)

    def fit(p, b):
        x = phi(p, b)
        m = LogisticRegression(C=0.25).fit(x[:k], y[:k])
        d = m.decision_function(x)
        return (np.logaddexp(0, d[:k]) - y[:k] * d[:k]).sum() + 2 * (m.coef_**2).sum(), d

    p = min(range(60, 151, 2), key=lambda p: fit(p, 0)[0])
    return 0.5 * fit(p, 0.5)[1][k:], p


def crop(blocks):
    return np.nan_to_num(blocks[1].reshape(-1, 2, 47, 8)[:, :, 28:]).reshape(
        len(blocks[1]), -1
    )


def model(k, test):
    sc = StandardScaler().fit(crop(X)[:k])
    m = LogisticRegression(C=0.01, class_weight="balanced", max_iter=500).fit(
        transform(sc, crop(X)[:k]), y[:k]
    )
    return (
        0.75 * predict(fit(X, y[:k]), test)
        + 0.25 * m.predict_proba(transform(sc, crop(test)))[:, 1]
    )


labels = rows(DATA / "train/train_query_labels.csv")
start = int(labels[0]["query_time_us"])
ids, X = features("train")
assert ids == [r["query_id"] for r in labels]
y = np.array([int(r["p_vehicle"]) for r in labels])
t = np.array([(int(r["query_time_us"]) - start) / 1e6 for r in labels])
for k in (300, 405, 510, 615, 336, 504, 672):
    gap = 120 if k % 168 else 0
    sl = slice(gap, gap + (105 if gap else 168))
    c, p = clock(k, t)
    b = model(k, [v[k:] for v in X])
    print(
        k,
        p,
        [round(ap(y[k:][sl], (logit(b) + w * c)[sl]), 4) for w in (0, 0.25, 0.5, 1, 2)],
    )
base = rows(PRED / "submission_v9_das.csv")
template = rows(DATA / "sample_submission.csv")
new = {}
for split in ("public_test", "private_test"):
    query = rows(DATA / split / "query_index.csv")
    tt = np.array([(int(r["query_time_us"]) - start) / 1e6 for r in query])
    c, p = clock(len(y), np.r_[t, tt])
    prior = y.mean()
    delta = c - 0.5 * logit(prior)
    keys, test = features(split)
    b = model(len(y), test)
    scores = expit(logit(b) + delta)
    print(split, p, len(set(b.argsort()[-20:]) - set(scores.argsort()[-20:])))
    new.update(zip(keys, zip(b, scores, strict=True), strict=True))
assert len(new) == len(template) == len(set(r["query_id"] for r in template)) == 1110
out = []
for r, q in zip(base, template, strict=True):
    key = r["query_id"]
    assert key == q["query_id"] and list(r) == list(q)
    before, score = new[key]
    assert abs(before - float(r["p_das"])) < 1e-6
    row = dict(r, p_das=format(score, ".9f"))
    assert all(0 <= float(row[k]) <= 1 for k in row if k != "query_id")
    out.append(row)
path = PRED / "submission_v11_das_clock.csv"
with path.open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(template[0]))
    writer.writeheader()
    writer.writerows(out)
assert rows(path) == out
print(path)
