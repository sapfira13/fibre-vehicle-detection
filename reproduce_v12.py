import csv

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from sklearn.preprocessing import StandardScaler

from fibre_vehicle_detection.cycle_das import (
    DATA,
    PRED,
    ROOT,
    OmegaConf,
    features,
    fit,
    mean_valid,
    predict,
    read_das_split,
    rows,
    transform,
)


def fine(split):
    cfg = OmegaConf.load(ROOT / "configs/preprocess/das.yaml")
    cfg.row_pool_factor = 2
    x, e = read_das_split(DATA / split, cfg)
    times = [int(r["query_time_us"]) for r in rows(DATA / split / "query_index.csv")]
    ends = e.searchsorted(times, "right")
    assert min(ends) >= 800 and max(times - e[ends - 800]) < 119e6
    x = x[:2, 88:184]
    z = np.stack(
        [
            mean_valid(x[:, :, i - 200 : i].reshape(2, 96, 40, 5))
            - mean_valid(x[:, :, i - 800 : i - 100])[..., None]
            for i in ends
        ]
    )
    return np.nan_to_num(z)


def detail(z):
    v = z.reshape(len(z), 2, 24, 4, 40).mean(3)[:, :, 6:]
    return v[..., -4:] - v[..., -16:-4].mean(-1, keepdims=True)


def lr(train, test, k):
    x = train[:k].reshape(k, -1)
    sc = StandardScaler().fit(x)
    m = LogisticRegression(C=0.01, class_weight="balanced", max_iter=500).fit(
        transform(sc, x), y[:k]
    )
    return m.predict_proba(transform(sc, test.reshape(len(test), -1)))[:, 1]


def crop(x):
    return np.nan_to_num(x[1].reshape(-1, 2, 47, 8)[:, :, 28:])


ids, X = features("train")
labels = rows(DATA / "train/train_query_labels.csv")
assert ids == [r["query_id"] for r in labels]
y = np.array([int(r["p_vehicle"]) for r in labels])
z = fine("train")


def base(k, test):
    return 0.75 * predict(fit(X, y[:k]), test) + 0.25 * lr(crop(X), crop(test), k)


for k in (336, 504, 672, 300, 405, 510, 615):
    start = k if k % 168 == 0 else k + 120
    sl = slice(start, start + (168 if start == k else 105))
    b = base(k, [v[sl] for v in X])
    p = lr(detail(z), detail(z[sl]), k)
    print(k, ap(y[sl], b), ap(y[sl], 0.8 * b + 0.2 * p))
v9 = rows(PRED / "submission_v9_das.csv")
old = {r["query_id"]: float(r["p_das"]) for r in v9}
scores = {}
for split in ("public_test", "private_test"):
    keys, test = features(split)
    b = np.array([old[key] for key in keys])
    assert np.allclose(b, base(len(y), test), rtol=0, atol=1e-6)
    p = lr(detail(z), detail(fine(split)), len(y))
    result = 0.8 * b + 0.2 * p
    print(split, len(set(b.argsort()[-20:]) - set(result.argsort()[-20:])))
    scores.update(zip(keys, result, strict=True))
template = rows(DATA / "sample_submission.csv")
assert len(template) == len(scores) == len(old) == 1110
out = []
for r, q in zip(v9, template, strict=True):
    key = r["query_id"]
    assert key == q["query_id"] and list(r) == list(q)
    row = dict(r, p_das=format(scores[key], ".9f"))
    assert all(0 <= float(row[c]) <= 1 for c in row if c != "query_id")
    out.append(row)
path = PRED / "submission_v12_das_local.csv"
with path.open("x", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
assert rows(path) == out
print(path)
