import csv

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap

from fibre_vehicle_detection.cycle_das import DATA, PRED, ROOT, OmegaConf, rows
from fibre_vehicle_detection.data.optical_reader import (
    PM1000_STOKES,
    read_pm1000,
    unit_vectors,
)


def build(split):
    p = DATA / split
    qrows = rows(p / "query_index.csv")
    t = np.array([int(r["query_time_us"]) for r in qrows])
    pm = read_pm1000(
        p / "PM1000", OmegaConf.load(ROOT / "configs/preprocess/pm1000.yaml")
    )
    v = pm["timestamp_us"]
    s = unit_vectors(np.stack([pm[k] for k in PM1000_STOKES], 1))
    f = []
    for q in t:
        i, j = v.searchsorted([q - 1000000, q], side="right")
        if j - i < 20 or np.diff(v[i:j]).max() > 80000:
            f.append([np.nan] * 5)
            continue
        r = s[i:j]
        time = (v[i:j] - q) / 1e6
        trend = np.stack([np.ones(len(time)), time], 1)
        r = r - trend @ np.linalg.lstsq(trend, r, rcond=None)[0]
        spec = (
            np.sum(
                abs(np.exp(-2j * np.pi * np.arange(1, 21)[:, None] * time) @ r) ** 2,
                axis=1,
            )
            / len(time) ** 2
        )
        f.append(
            [
                spec[:2].sum(),
                spec[2:5].sum(),
                spec[5:10].sum(),
                spec[10:15].sum(),
                spec[15:].sum(),
            ]
        )

    x = np.log(np.maximum(f, 1e-20))
    return [r["query_id"] for r in qrows], np.c_[x, x[:, 4] - x[:, 2]]


ids, X = build("train")
labels = {
    r["query_id"]: int(r["p_vehicle"])
    for r in rows(DATA / "train/train_query_labels.csv")
}
y = np.array([labels[i] for i in ids])


def candidates(train, y0, test):
    med = np.nanmedian(train, axis=0)

    def scale(x):
        return np.nan_to_num((x - med) / np.nanstd(train, axis=0)).clip(-3, 3)

    z = scale(train)
    a = scale(test)
    model = ExtraTreesClassifier(
        n_estimators=200, min_samples_leaf=40, random_state=42
    ).fit(z, y0)
    tree = (model.predict_proba(a)[:, 1] - y0.mean()) / y0.mean()
    lr = LogisticRegression(C=0.05).fit(np.c_[z, z * z], y0)
    return np.stack([a[:, -1], np.tanh(a[:, -1]), tree, np.c_[a, a * a] @ lr.coef_[0]])


for k in (336, 504, 672, 300, 405, 510, 615):
    start = k if k % 168 == 0 else k + 120
    sl = slice(start, start + (168 if k % 168 == 0 else 105))
    h = np.exp(2j * np.pi * np.arange(len(y))[:, None] / np.arange(75, 111, 0.1))
    j = np.argmax(abs(y[:k] @ h[:k]))
    c = (h[sl, j] * np.exp(-1j * np.angle(y[:k] @ h[:k, j]))).real
    b = np.exp(1.8 * (c - 1))
    a = candidates(X[:k], y[:k], X[sl])
    print(
        k,
        round(ap(y[sl], b), 4),
        np.round([ap(y[sl], b + 0.1 * b * (1 - b) * r) for r in a], 4),
        np.round([ap(y[sl], r) for r in a], 4),
    )
base = rows(PRED / "submission_v9_das.csv")
old = {r["query_id"]: float(r["p_pm1000"]) for r in base}
scores = {}
for split in ("public_test", "private_test"):
    keys, test = build(split)
    b = np.array([old[key] for key in keys])
    r = candidates(X, y, test)[1]
    z = b + 0.1 * b * (1 - b) * r
    print(
        split,
        len(keys),
        np.isfinite(test[:, 5]).sum(),
        np.max(abs(z - b)),
        len(set(b.argsort()[-20:]) - set(z.argsort()[-20:])),
    )
    scores.update(zip(keys, z, strict=True))
template = rows(DATA / "sample_submission.csv")
assert len(template) == len(scores) == len(old) == 1110
out = []
for row, q in zip(base, template, strict=True):
    key = row["query_id"]
    assert key == q["query_id"] and list(row) == list(q)
    item = dict(row, p_pm1000=format(scores[key], ".9f"))
    assert all(0 <= float(item[k]) <= 1 for k in item if k != "query_id")
    out.append(item)
path = PRED / "submission_v13_pm1000.csv"
with path.open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
assert rows(path) == out
print(path)
