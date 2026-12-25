import csv

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score as ap
from sklearn.preprocessing import StandardScaler

from fibre_vehicle_detection.cycle_das import DATA, PRED, rows

D2 = DATA.parent / "Extra_Data" / "Day 2"


def pm(folder):
    cols = ["timestamp_us", "S1", "S2", "S3", "valid_sample"]
    d = pd.concat(
        [
            pd.read_csv(p, usecols=cols)
            for p in sorted((folder / "PM1000").glob("RUN_*/C*/PM1000_*.csv"))
        ]
    )
    d = d[d.valid_sample == 1].sort_values("timestamp_us")
    t = d.timestamp_us.to_numpy()
    s = d[["S1", "S2", "S3"]].to_numpy()
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    result = {}
    for q in np.unique((t + 999999) // 1000000):
        i, j = t.searchsorted([q * 1000000 - 1000000, q * 1000000], side="right")
        if j - i < 20 or np.diff(t[i:j]).max() > 80000:
            continue
        h = (t[i:j] - q * 1000000) / 1e6
        m = np.stack([np.ones(len(h)), h], 1)
        r = s[i:j] - m @ np.linalg.lstsq(m, s[i:j], rcond=None)[0]
        a = (
            np.sum(
                abs(np.exp(-2j * np.pi * np.arange(1, 21)[:, None] * h) @ r) ** 2, axis=1
            )
            / len(h) ** 2
        )
        result[q] = np.log(
            np.maximum(
                [a[:2].sum(), a[2:5].sum(), a[5:10].sum(), a[10:15].sum(), a[15:].sum()],
                1e-20,
            )
        )
    df = pd.DataFrame.from_dict(result, orient="index")
    print(
        "PM",
        folder.name,
        len(t),
        len(df),
        np.round(df.median().values, 3),
        np.round(np.percentile(np.exp(df[4] - df[2]), [5, 50, 95]), 3),
    )
    return df


day2 = pm(D2)
train = pm(DATA / "train")


def run(n):
    def windows(df):
        idx = np.arange(df.index.min(), df.index.max() + 1)
        v = df.reindex(idx).values
        w = np.lib.stride_tricks.sliding_window_view(v, n + 1, axis=0).transpose(0, 2, 1)
        ok = np.isfinite(w).all((1, 2))
        return idx[n:][ok], w[ok]

    idx, w = windows(day2)

    def inputs(w):
        return np.c_[w[:, -1], w[:, -2], w[:, -4:].mean(1), w.mean(1)]

    sc = StandardScaler().fit(inputs(w[:, :n]))
    model = Ridge(alpha=100).fit(sc.transform(inputs(w[:, :n])), w[:, n])

    def residual(w):
        return w[:, n] - model.predict(sc.transform(inputs(w[:, :n])))

    rsc = StandardScaler().fit(residual(w))

    def anomalies(i, w):
        z = rsc.transform(residual(w))
        err = (z * z).mean(1)
        high = i[err > 3]
        return pd.DataFrame(np.c_[z, err, z[:, 4] - z[:, 2]], index=i)

    def build(split):
        q = rows(DATA / split / "query_index.csv")
        t = np.array([int(a["query_time_us"]) // 1000000 for a in q])
        i, w0 = windows(train if split == "train" else pm(DATA / split))
        return [a["query_id"] for a in q], anomalies(i, w0).reindex(t).values, None

    ids, X, W = build("train")
    labels = {
        r["query_id"]: int(r["p_vehicle"])
        for r in rows(DATA / "train/train_query_labels.csv")
    }
    y = np.array([labels[i] for i in ids])

    def signal(k, test):
        m = LogisticRegression(C=0.05).fit(np.nan_to_num(X[:k]).clip(-4, 4), y[:k])
        return np.tanh(np.nan_to_num(test).clip(-4, 4) @ m.coef_[0])

    results = []
    for k in (336, 504, 672, 300, 405, 510, 615):
        start = k if k % 168 == 0 else k + 120
        sl = slice(start, start + (168 if k % 168 == 0 else 105))
        h = np.exp(2j * np.pi * np.arange(len(y))[:, None] / np.arange(75, 111, 0.1))
        j = np.argmax(abs(y[:k] @ h[:k]))
        c = (h[sl, j] * np.exp(-1j * np.angle(y[:k] @ h[:k, j]))).real
        b = np.exp(1.8 * (c - 1))
        z = np.nan_to_num(X[sl])
        results.append(
            [ap(y[sl], b + w * b * (1 - b) * signal(k, z)) for w in (0.15, 0.30)]
        )
    print(
        n,
        np.round(np.mean(results[:3], 0), 6),
        np.round(np.mean(results[3:], 0), 6),
        np.round(results, 5),
    )
    return build, signal, len(y)


for n in (4, 12, 16, 24):
    run(n)
build, signal, count = run(8)
base = rows(PRED / "submission_v9_das.csv")
old = {r["query_id"]: float(r["p_pm1000"]) for r in base}
prev = rows(PRED / "submission_v16_pm_day2.csv")
prior = {r["query_id"]: float(r["p_pm1000"]) for r in prev}
scores = {}
for split in ("public_test", "private_test"):
    keys, test, _ = build(split)
    b = np.array([old[key] for key in keys])
    delta = 0.15 * b * (1 - b) * signal(count, test)
    v16 = np.array([prior[key] for key in keys])
    assert np.allclose(v16, b + delta, rtol=0, atol=1e-8)
    z = b + 2 * delta
    print(
        "changed ranks",
        sum(z.argsort() != v16.argsort()),
        "top20 replaced",
        len(set(z.argsort()[-20:]) - set(v16.argsort()[-20:])),
    )
    print(
        split,
        len(keys),
        np.isfinite(test[:, 0]).sum(),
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
path = PRED / "submission_v17_pm_day2.csv"
with path.open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
assert rows(path) == out
assert all(
    all(r[k] == v[k] for k in r if k != "p_pm1000")
    for r, v in zip(out, prev, strict=True)
)
print(path)
