import csv

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score as ap
from sklearn.preprocessing import StandardScaler

from fibre_vehicle_detection.cycle_das import DATA, PRED, rows
from fibre_vehicle_detection.data.optical_reader import angle_deg, unit_vectors


def captures(folder):
    d = pd.read_csv(folder / "Coherent receiver/stokes.csv", low_memory=False)
    d = d[d.quality_status == "ok"].sort_values("capture_end_upper_unix_us")
    t = d.capture_end_upper_unix_us.to_numpy()
    lower = d.capture_start_lower_unix_us.to_numpy()
    a, b = [unit_vectors(d[[f"p{j}_s{i}" for i in (1, 2, 3)]].to_numpy()) for j in (0, 1)]
    step = (angle_deg(a[1:], a[:-1]) + angle_deg(b[1:], b[:-1])) / 2
    sep = 180 - angle_deg(a, b)
    vals = np.c_[
        step,
        abs(np.diff(sep)),
        sep[1:],
        d[["p0_evm", "p1_evm"]].mean(axis=1).values[1:],
        d[["p0_spread_deg", "p1_spread_deg"]].mean(axis=1).values[1:],
    ]
    w = np.lib.stride_tricks.sliding_window_view(
        np.log(np.maximum(vals, 1e-6)), 9, axis=0
    ).transpose(0, 2, 1)
    i = np.arange(9, len(t))
    ok = (
        (t[i] - np.lib.stride_tricks.sliding_window_view(lower, 10).min(1) <= 110e6)
        & (d.run.values[i] == d.run.values[i - 9])
        & np.isfinite(w).all((1, 2))
    )
    ok &= np.lib.stride_tricks.sliding_window_view(np.diff(t), 9).max(1) <= 10e6
    pre = w[:, :8]
    z = ((w - pre.mean(1)[:, None]) / (pre.std(1)[:, None] + 0.01)).clip(-5, 5)
    print(folder.name, len(t), sum(ok))
    return t[i], ok, z[:, :8].reshape(len(i), -1), z[:, 8]


def predict_next(data, end=np.inf):
    t, ok, x, y = data
    use = ok & (t <= end)
    return Ridge(alpha=100).fit(x[use], y[use])


def make(model, data, q):
    t, ok, x, y = data
    diff = y - model.predict(np.nan_to_num(x))
    i = t.searchsorted(q, "right") - 1
    valid = (i >= 0) & ok[i] & (q - t[i] < 6e6)
    return np.c_[diff, abs(diff), np.mean(diff**2, 1)][i], valid


def correction(model, k, data, q):
    x, ok = make(model, train, times[:k])
    sc = StandardScaler().fit(x[ok])

    def tr(v):
        return sc.transform(v).clip(-4, 4)

    m = LogisticRegression(C=0.025).fit(tr(x[ok]), labels[:k][ok])
    v, good = make(model, data, q)
    r = np.zeros(len(q))
    r[good] = np.tanh(tr(v[good]) @ m.coef_[0])
    return r, good


day2 = captures(DATA.parent / "Extra_Data" / "Day 2")
ssl = predict_next(day2)
train = captures(DATA / "train")
r = rows(DATA / "train/train_query_labels.csv")
times = np.array([int(a["query_time_us"]) for a in r])
labels = np.array([int(a["p_vehicle"]) for a in r])
weight = 0.15
t, ok, x, y = train
print(
    "Day1 MSE mean / Day2 ridge",
    np.mean(y[ok] ** 2),
    np.mean((y[ok] - ssl.predict(x[ok])) ** 2),
)
for k in (336, 504, 672, 300, 405, 510, 615):
    start = k if k % 168 == 0 else k + 120
    sl = slice(start, start + (168 if k % 168 == 0 else 105))
    h = np.exp(2j * np.pi * np.arange(len(labels))[:, None] / np.arange(75, 111, 0.1))
    j = np.argmax(abs(labels[:k] @ h[:k]))
    c = (h[sl, j] * np.exp(-1j * np.angle(labels[:k] @ h[:k, j]))).real
    b = np.exp(1.8 * (c - 1))
    values = [ap(labels[sl], b)]
    for model in (predict_next(train, times[k - 1]), ssl):
        adj, ok = correction(model, k, train, times[sl])
        values.append(ap(labels[sl], b + weight * b * (1 - b) * adj))
    print(k, np.round(values, 6))
base = rows(PRED / "submission_v16_pm_day2.csv")
old = {r["query_id"]: float(r["p_coherent"]) for r in base}
scores = {}
for split in ("public_test", "private_test"):
    q = rows(DATA / split / "query_index.csv")
    keys = [r["query_id"] for r in q]
    tt = np.array([int(r["query_time_us"]) for r in q])
    adj, ok = correction(ssl, len(labels), captures(DATA / split), tt)
    b = np.array([old[key] for key in keys])
    z = b + weight * b * (1 - b) * adj
    print(
        split,
        len(keys),
        ok.sum(),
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
    item = dict(row, p_coherent=format(scores[key], ".9f"))
    assert all(0 <= float(item[k]) <= 1 for k in item if k != "query_id")
    out.append(item)
path = PRED / "submission_v18_coherent_day2.csv"
with path.open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
assert rows(path) == out
assert all(
    all(r[k] == v[k] for k in r if k != "p_coherent")
    for r, v in zip(out, base, strict=True)
)
print(path)
