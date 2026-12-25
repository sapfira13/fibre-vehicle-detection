import csv

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from fibre_vehicle_detection.cycle_das import (
    DATA,
    PRED,
    features,
    fit,
    predict,
    rows,
    transform,
)

threads = threadpool_limits(limits=1)
ids, X = features("train")
labels = rows(DATA / "train/train_query_labels.csv")
assert ids == [r["query_id"] for r in labels]
y = np.array([int(r["p_vehicle"]) for r in labels])


def raw(blocks):
    return np.nan_to_num(blocks[1].reshape(-1, 2, 47, 8))


specs = [
    (lo, hi, n)
    for lo in (16, 20, 24, 26, 28, 30, 32, 34)
    for hi in (32, 36, 40, 44, 47)
    if hi - lo >= 6
    for n in (2, 4, 6, 8)
]
weights = [0.1, 0.2, 0.3]


def spatial(a, b, labels, spec):
    lo, hi, n = spec

    def cut(x):
        return x[:, :, lo:hi, -n:].reshape(len(x), -1)

    x = cut(a)
    sc = StandardScaler().fit(x)
    m = LogisticRegression(C=0.01, class_weight="balanced", max_iter=500).fit(
        transform(sc, x), labels
    )
    return m.predict_proba(transform(sc, cut(b)))[:, 1]


def evaluate(train, val):
    xx = [v[train] for v in X]
    vv = [v[val] for v in X]
    a, b = raw(xx), raw(vv)
    base = 0.75 * predict(fit(xx, y[train]), vv) + 0.25 * spatial(
        a, b, y[train], (28, 47, 8)
    )
    ref = ap(y[val], base)
    scores = []
    for spec in specs:
        prob = spatial(a, b, y[train], spec)
        scores.extend(ap(y[val], base + w * (prob - base)) for w in weights)
    return ref, np.array(scores)


ix = np.arange(len(y))
settings = [(*s, w) for s in specs for w in weights]


def choose(matrix):
    gain = matrix.mean(0) - 0.5 * matrix.std(0)
    return int(gain.argmax())


refs = []
results = []
for k in (336, 504, 672):
    ref, sc = evaluate(ix[:k], ix[k : k + 168])
    if results:
        print(
            "nested",
            settings[choose(np.array(results))],
            ref,
            sc[choose(np.array(results))],
        )
    refs.append(ref)
    results.append(sc - ref)
g = np.array(results)
best = choose(g)
print("trials", len(settings), "base", refs, "choice", settings[best], g[:, best] + refs)
for j in np.argsort(g.mean(0) - 0.5 * g.std(0))[-6:]:
    print(settings[j], np.round(g[:, j], 4))
spec = settings[best][:3]
weight = settings[best][-1]
for bounds in [[340, 417, 495, 620, 710, 840]]:
    for lo, hi in zip(bounds, bounds[1:]):
        tr = ix[(ix < lo - 41) | (ix >= hi + 41)]
        val = ix[lo:hi]
        prev = specs
        specs = [spec]
        ref, sc = evaluate(tr, val)
        specs = prev
        print("blocked", lo, hi, y[val].sum(), ref, sc[weights.index(weight)])
base = rows(PRED / "submission_v9_das.csv")
old = {r["query_id"]: float(r["p_das"]) for r in base}
scores = {}
for split in ("public_test", "private_test"):
    keys, test = features(split)
    b = np.array([old[key] for key in keys])
    v9 = 0.75 * predict(fit(X, y), test) + 0.25 * spatial(
        raw(X), raw(test), y, (28, 47, 8)
    )
    assert np.allclose(v9, b, atol=1e-6, rtol=0)
    p = spatial(raw(X), raw(test), y, spec)
    z = b + weight * (p - b)
    print(split, len(keys), len(set(b.argsort()[-20:]) - set(z.argsort()[-20:])))
    scores.update(zip(keys, z, strict=True))
template = rows(DATA / "sample_submission.csv")
assert len(template) == len(scores) == len(old) == 1110
out = []
for row, q in zip(base, template, strict=True):
    key = row["query_id"]
    assert key == q["query_id"] and list(row) == list(q)
    item = dict(row, p_das=format(scores[key], ".9f"))
    assert all(0 <= float(item[k]) <= 1 for k in item if k != "query_id")
    out.append(item)
path = PRED / "submission_v15_das_short.csv"
with path.open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
assert rows(path) == out
print(path)
