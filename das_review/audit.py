import csv

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from fibre_vehicle_detection.cycle_das import (
    DATA,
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


labels = rows(DATA / "train/train_query_labels.csv")
start = int(labels[0]["query_time_us"])
ids, X = features("train")
assert ids == [r["query_id"] for r in labels]
y = np.array([int(r["p_vehicle"]) for r in labels])
t = np.array([(int(r["query_time_us"]) - start) / 1e6 for r in labels])

from pathlib import Path

from omegaconf import OmegaConf
from scipy.stats import rankdata

from fibre_vehicle_detection.data.optical_reader import (
    COHERENT_POLARISATIONS,
    COHERENT_TIME,
    PM1000_STOKES,
    PM1000_TIME,
    angle_deg,
    read_coherent,
    read_pm1000,
    unit_vectors,
)


def optical():
    cfg = OmegaConf.load("configs/preprocess/fusion.yaml")
    name = "train"
    p = DATA / name
    t = np.loadtxt(
        p / "query_index.csv", delimiter=",", skiprows=1, usecols=3, dtype=np.int64
    )
    pm = read_pm1000(p / "PM1000", cfg)
    c = read_coherent(p / "Coherent receiver/stokes.csv")
    a, b = [
        unit_vectors(np.stack([c[k] for k in ks], 1)) for ks in COHERENT_POLARISATIONS
    ]

    def step(a, b):
        return angle_deg(a[1:], b[:-1])

    direct = (step(a, a) + step(b, b)) / 2
    sep = 180 - angle_deg(a, b)
    u = c[COHERENT_TIME]
    v = pm[PM1000_TIME]

    ix = u.searchsorted(t, "right") - 1
    assert ix.min() > 0
    s = unit_vectors(np.stack([pm[k] for k in PM1000_STOKES], 1))
    f = []
    for q in t:
        i, j = v.searchsorted([q - 1000000, q], side="right")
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

    f = np.array(f)
    return dict(
        pm_ratio=f[:, 4] / f[:, 2],
        pm_low=f[:, 2],
        pm_high=f[:, 4],
        coh_step=direct[ix - 1],
        coh_age=(t - u[ix]) / 1e6,
        coh_sep=abs(np.diff(sep))[ix - 1],
    )


def spatial(k, lo):
    z = raw[:, :, lo:].reshape(len(y), -1)
    z = transform(StandardScaler().fit(z[:k]), z)
    return (
        LogisticRegression(C=0.01, class_weight="balanced", max_iter=500)
        .fit(z[:k], y[:k])
        .predict_proba(z[k : k + 168])[:, 1]
    )


raw = np.nan_to_num(X[1].reshape(-1, 2, 47, 8))
r = raw[:, :, 28:]
strength = r[:, 0].mean(1)
pos = r[:, 0].mean(2).argmax(1) + 28
physical = dict(
    rms=r[:, 0].mean((1, 2)),
    phase=r[:, 1].mean((1, 2)),
    peak=strength.max(1),
    lag=(7.5 - strength.argmax(1)) * 0.25,
    row=pos,
    duration=(strength > 0.3).sum(1) * 0.25,
    rise=strength[:, 4:].mean(1) - strength[:, :4].mean(1),
    contrast=r[:, 0].mean((1, 2)) - raw[:, 0, :28].mean((1, 2)),
    shift=r[:, 0, :, 4:].mean(2).argmax(1) - r[:, 0, :, :4].mean(2).argmax(1),
)
opt = optical()


def meta(z, k):
    sc = StandardScaler().fit(z[168:k])
    zz = transform(sc, z)
    return (
        LogisticRegression(C=0.1, max_iter=500)
        .fit(zz[168:k], y[168:k])
        .predict_proba(zz[k : k + 168])[:, 1]
    )


hist = []
out = []
for k in (168, 336, 504, 672):
    sl = slice(k, k + 168)
    b = predict(fit(X, y[:k]), [v[sl] for v in X])
    a = 0.75 * b + 0.25 * spatial(k, 23)
    d = 0.75 * b + 0.25 * spatial(k, 28)
    delta = clock(k, t)[0][:168] - 0.5 * logit(y[:k].mean())
    w = expit(logit(d) + delta)
    hist.append(np.c_[b, a, d, w])
    if k == 168:
        continue
    scores = dict(V4=b, V8=a, V9=d, V11=w)
    ranks = {key: rankdata(-v, method="ordinal") for key, v in scores.items()}
    z = np.vstack([np.zeros((168, 4)), *hist])
    scores["stack"] = meta(z, k)
    scores["physics"] = meta(
        np.column_stack([z, *[x[: k + 168] for x in physical.values()]]), k
    )
    for key, cols in [
        ("PM", ["pm_ratio", "pm_low", "pm_high"]),
        ("COH", ["coh_step", "coh_sep"]),
        ("fusion", ["pm_ratio", "pm_low", "pm_high", "coh_step", "coh_sep"]),
    ]:
        scores[key] = meta(np.column_stack([opt[n] for n in cols]), k)
    print(k, [(name, round(ap(y[sl], p), 4)) for name, p in scores.items()])
    for j in range(168):
        i = k + j
        rank = {name + "_rank": int(x[j]) for name, x in ranks.items()}
        hits = sum(v <= 10 for v in rank.values())
        group = (
            ("all" if hits == 4 else "miss" if hits == 0 else "some")
            if y[i]
            else ("fp" if hits else "other")
        )
        out.append(
            dict(
                id=ids[i],
                sec=i,
                label=y[i],
                fold=k,
                group=group,
                **rank,
                **{n: v[j] for n, v in scores.items()},
                **{n: v[i] for n, v in {**physical, **opt}.items()},
            )
        )
for g in ["all", "some", "miss", "fp", "other"]:
    sub = [o for o in out if o["group"] == g]
    print(
        g,
        len(sub),
        {
            n: round(float(np.median([o[n] for o in sub])), 4)
            for n in [*physical, "pm_ratio", "coh_step"]
        }
        if sub
        else "",
    )
print([(o["sec"], o["V4_rank"], o["V9_rank"]) for o in out if o["label"]])
for o in out:
    i = o["sec"]
    o["nearest_offset"] = int(
        i - np.flatnonzero(y)[np.argmin(abs(i - np.flatnonzero(y)))]
    )
fp = [o for o in out if o["V9_rank"] <= 10 and not o["label"]]
print("within 2", sum(abs(o["nearest_offset"]) <= 2 for o in fp))
for o in out:
    if o["label"] and (abs(o["V4_rank"] - o["V9_rank"]) >= 4 or o["sec"] == 463):
        print(
            o["sec"],
            [round(float(o[n]), 3) for n in ("rms", "phase", "row", "lag", "contrast")],
        )
for key in ("PM", "COH", "fusion", "V9"):
    print(
        key,
        [
            o["sec"]
            for o in out
            if o["label"]
            and sum(v[key] > o[key] for v in out if v["fold"] == o["fold"]) < 10
        ],
    )
for o in out:
    if o["label"] and o["V4_rank"] != o["V9_rank"]:
        print(o["sec"], o["V4_rank"] - o["V9_rank"], o["row"], o["lag"])
for k in (336, 504, 672):
    b = np.array([o["V9"] for o in out if o["fold"] == k])
    for lo in (28, 33, 38):
        z = raw[:, :, lo : lo + 9].reshape(len(y), -1)
        z = transform(StandardScaler().fit(z[:k]), z)
        p = (
            LogisticRegression(C=0.01, class_weight="balanced")
            .fit(z[:k], y[:k])
            .predict_proba(z[k : k + 168])[:, 1]
        )
        print(
            "local",
            k,
            lo,
            [round(ap(y[k : k + 168], (1 - w) * b + w * p), 4) for w in (0.1, 0.25)],
        )
for mode in ("delay", "smooth", "suppress", "two"):
    for w in (0.25, 0.5, 0.75, 1):
        vals = []
        for k in (336, 504, 672):
            a = np.array([o["V9"] for o in out if o["fold"] == k])
            prev = np.r_[a[0], a[:-1]]
            prev2 = np.r_[a[:2], a[:-2]]
            score = {
                "delay": (1 - w) * a + w * prev,
                "smooth": (1 - w) * a + w * (prev + prev2) / 2,
                "suppress": a - w * prev,
                "two": (1 - w) * a + w * prev2,
            }[mode]
            vals.append(ap(y[k : k + 168], score))
        print(mode, w, np.round(vals, 4), round(np.mean(vals), 4))

for key, group in [
    ("up", [o for o in out if o["label"] and o["V4_rank"] > o["V9_rank"]]),
    ("down", [o for o in out if o["label"] and o["V4_rank"] < o["V9_rank"]]),
    ("same", [o for o in out if o["label"] and o["V4_rank"] == o["V9_rank"]]),
    ("false", fp),
    ("negative", [o for o in out if not o["label"]]),
]:
    print("row28", key, len(group), sum(o["row"] <= 31 for o in group))
for name, group in [
    ("seconds", out),
    ("events", [o for o in out if o["label"] or o["group"] == "fp"]),
]:
    with (Path(__file__).parent / (name + ".csv")).open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(group)
