import csv

import numpy as np
from scipy.stats import rankdata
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
    assert np.all(np.diff(t) == 1000000)
    for q in np.arange(t[0] - 119000000, t[-1], 1000000):
        i, j = v.searchsorted([q - 1000000, q], side="right")
        if j - i < 20 or np.diff(v[i:j]).max() > 80000:
            f.append(np.nan)
            continue
        time = (v[i:j] - q) / 1e6
        m = np.stack([np.ones(len(time)), time], 1)
        r = s[i:j] - m @ np.linalg.lstsq(m, s[i:j], rcond=None)[0]
        power = np.sum(
            abs(np.exp(-2j * np.pi * np.arange(1, 21)[:, None] * time) @ r) ** 2, axis=1
        )
        f.append(power[15:].sum() / max(power[5:10].sum(), 1e-20))
    history = np.lib.stride_tricks.sliding_window_view(np.array(f), 119)[:, ::-1]
    return [r["query_id"] for r in qrows], (t - start) / 1e6, history


def estimate(k):
    periods = np.round(np.arange(75, 111, 0.1), 1)
    h = np.exp(2j * np.pi * np.flatnonzero(y[:k])[:, None] / periods).mean(0)
    j = abs(h).argmax()
    return periods[j], np.angle(h[j])


def adaptive(t, h, p, phi):
    theta = 2 * np.pi * t / p - phi
    weights = np.maximum(rankdata(h[:, :100], axis=1, nan_policy="omit") - 75, 0)
    weights = np.nan_to_num(weights)
    wave = np.exp(1j * (theta[:, None] - 2 * np.pi * np.arange(1, 101) / p))
    phase = np.angle(1 + 0.5 * (wave * weights).sum(1) / np.maximum(weights.sum(1), 1))
    offsets = np.arange(-4, 5)
    ix = int(round(p)) + offsets[:, None] + np.arange(12)
    assert ix.max() < 119
    now = rankdata(h[:, :12], axis=1) - 6.5
    prev = rankdata(h[:, ix], axis=2) - 6.5
    corr = (now[:, None] * prev).sum(2) / 143
    valid = np.isfinite(corr).all(1) & np.isfinite(h[:, :100]).all(1)
    change = offsets[corr.argmax(1)]
    delta = phase + np.pi * change / p
    return (
        np.exp(1.8 * (np.cos(theta) - 1)),
        np.exp(1.8 * (np.cos(theta - delta) - 1)),
        valid,
    )


labels = rows(DATA / "train/train_query_labels.csv")
start = int(labels[0]["query_time_us"])
y = np.array([int(r["p_vehicle"]) for r in labels])
ids, t, h = build("train")
assert ids == [r["query_id"] for r in labels]
weight = 0.15
for k in (300, 405, 510, 615, 336, 504, 672):
    gap = 120 if k % 168 else 0
    sl = slice(k + gap, k + gap + (105 if gap else 168))
    b, a, ok = adaptive(t[sl], h[sl], *estimate(k))
    print(k, ap(y[sl], b), ap(y[sl], np.where(ok, (1 - weight) * b + weight * a, b)))
base = rows(PRED / "submission_v9_das.csv")
old = {r["query_id"]: float(r["p_pm1000"]) for r in base}
scores = {}
print("period", estimate(len(y)))
for split in ("public_test", "private_test"):
    keys, t, h = build(split)
    _, a, ok = adaptive(t, h, *estimate(len(y)))
    b = np.array([old[key] for key in keys])
    z = np.where(ok, (1 - weight) * b + weight * a, b)
    print(
        split, len(keys), ok.sum(), len(set(b.argsort()[-20:]) - set(z.argsort()[-20:]))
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
path = PRED / "submission_v14_pm_adaptive.csv"
with path.open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
assert rows(path) == out
print(path)
