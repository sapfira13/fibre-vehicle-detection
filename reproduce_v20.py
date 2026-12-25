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


def windows(df):
    idx = np.arange(df.index.min(), df.index.max() + 1)
    v = df.reindex(idx).values
    w = np.lib.stride_tricks.sliding_window_view(v, 9, axis=0).transpose(0, 2, 1)
    ok = np.isfinite(w).all((1, 2))
    return idx[8:][ok], w[ok]


idx, w = windows(pm(D2))


def inputs(w):
    return np.c_[w[:, -1], w[:, -2], w[:, -4:].mean(1), w.mean(1)]


sc = StandardScaler().fit(inputs(w[:, :8]))
model = Ridge(alpha=100).fit(sc.transform(inputs(w[:, :8])), w[:, 8])


def residual(w):
    return w[:, 8] - model.predict(sc.transform(inputs(w[:, :8])))


rsc = StandardScaler().fit(residual(w))


def anomalies(i, w):
    z = rsc.transform(residual(w))
    err = (z * z).mean(1)
    high = i[err > 3]
    print(
        "windows",
        len(i),
        "error",
        np.percentile(err, [50, 95, 99]),
        "high",
        len(high),
        "clusters",
        int(len(high) > 0) + sum(np.diff(high) > 5),
    )
    return pd.DataFrame(np.c_[z, err, z[:, 4] - z[:, 2]], index=i)


anomalies(idx, w)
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
        (t[i] - np.lib.stride_tricks.sliding_window_view(lower, 10).min(1) <= 105e6)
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


ssl = predict_next(captures(D2))


def build(split):
    folder = DATA / split
    q = rows(folder / "query_index.csv")
    t = np.array([int(r["query_time_us"]) for r in q])
    assert np.all(t % 1000000 == 0)
    pmdata = anomalies(*windows(pm(folder)))
    cd = captures(folder)

    def joint(lag):
        a = pmdata.reindex(t // 1000000 - max(lag, 0)).values
        c, ok = make(ssl, cd, t + min(lag, 0) * 1000000)
        valid = ok & np.isfinite(a).all(1)
        m = np.log1p(a[:, 5])
        n = np.log1p(c[:, -1])
        return np.c_[a, c, m * n, abs(m - n), a[:, 6] * c[:, 0]], valid

    return [r["query_id"] for r in q], {
        lag: joint(lag) for lag in (0, -2, 2, -5, 5, -8, 8)
    }


ids, train = build("train")
r = rows(DATA / "train/train_query_labels.csv")
assert ids == [v["query_id"] for v in r]
labels = np.array([int(v["p_vehicle"]) for v in r])


def correction(k, data, sl, lag):
    x, ok = train[lag]
    use = ok[:k]
    sc = StandardScaler().fit(x[:k][use])
    m = LogisticRegression(C=0.015).fit(
        sc.transform(x[:k][use]).clip(-4, 4), labels[:k][use]
    )
    v, good = data[lag]
    v, good = v[sl], good[sl]
    result = np.zeros(len(v))
    result[good] = np.tanh(sc.transform(v[good]).clip(-4, 4) @ m.coef_[0])
    return result


# Adaptation of linj44r-cell/ofc2027-fibre-sensing: causal PM and coherent templates
def avg(a, axis):
    count = np.isfinite(a).sum(axis)
    return np.nansum(a, axis) / np.where(count > 0, count, np.nan)


def optical(split):
    folder = DATA / split
    t = np.array([int(r["query_time_us"]) for r in rows(folder / "query_index.csv")])
    pm = pd.concat(
        [pd.read_csv(p) for p in (folder / "PM1000").glob("RUN_*/C*/PM1000_*.csv")]
    )
    pm = pm[pm.valid_sample == 1].sort_values("timestamp_us")
    u = pm.timestamp_us.values
    s = unit_vectors(pm[["S1", "S2", "S3"]].values)
    dop = pm.DOP.values
    power = pm.power_uw.values
    vals = []
    for end in np.arange(t[0] - 59500000, t[-1] + 1, 500000):
        i, j = u.searchsorted([end - 500000, end], side="right")
        if j - i < 5:
            vals.append([np.nan] * 8)
            continue
        v = s[i:j]
        delta = np.linalg.norm(np.diff(v, axis=0), axis=1)
        vel = angle_deg(v[1:], v[:-1]) / np.maximum(np.diff(u[i:j]) * 1e-6, 0.001)
        vals.append(
            [
                delta.mean(),
                delta.max(),
                np.linalg.norm(v - v.mean(0), axis=1).mean(),
                np.linalg.norm(v[-1] - v[0]),
                dop[i:j].std(),
                power[i:j].std(),
                vel.mean(),
                np.ptp(dop[i:j]),
            ]
        )
    c = pd.read_csv(folder / "Coherent receiver/stokes.csv", low_memory=False)
    c = c[c.quality_status == "ok"].sort_values("capture_end_upper_unix_us")
    lo = c.capture_start_lower_unix_us.values
    hi = c.capture_end_upper_unix_us.values
    vec = [unit_vectors(c[[f"p{j}_s{i}" for i in (1, 2, 3)]].values) for j in (0, 1)]
    qual = c[["p0_spread_deg", "p1_spread_deg", "p0_evm", "p1_evm"]].values
    cv = []
    for end in np.arange(t[0] - 59000000, t[-1] + 1, 1000000):
        ix = np.flatnonzero((lo >= end - 10000000) & (hi <= end))
        if len(ix) < 2 or end - hi[ix[-1]] > 3000000:
            cv.append([np.nan] * 8)
            continue
        i, j = ix[-2:]
        diff = [np.linalg.norm(v[j] - v[i]) for v in vec]
        cv.append(
            np.r_[diff, qual[j], np.linalg.norm(vec[0][j] - vec[1][j]), np.mean(diff)]
        )

    def block(v, rate, bounds):
        a = np.log(np.maximum(v, 1e-12))
        x = a[np.arange(rate * 60 - 1, len(a), rate)[:, None] - np.arange(60 * rate)]
        bg = avg(x[:, 20 * rate :], 1)
        m = [avg(x[:, i * rate : j * rate], 1) for i, j in zip(bounds, bounds[1:])]
        f = np.hstack(
            [
                m[0] - m[1],
                m[1] - m[2],
                m[2] - m[3],
                m[0] - bg,
                np.nanmax(x[:, : 4 * rate], 1) - bg,
            ]
        )
        shape = x[:, : 16 * rate].reshape(len(t), 16, rate, 8).mean(2) - bg[:, None]
        return f, shape.reshape(len(t), -1)

    return block(vals, 2, [0, 2, 5, 9, 16]), block(cv, 1, [0, 2, 6, 12, 20])


O = optical("train")


def meta(k, test):
    parts = []
    for (x, a), (v, b) in zip(O, test):

        def tr(x, v):
            sc = StandardScaler().fit(x[:k])
            return [np.nan_to_num(sc.transform(z)).clip(-4, 4) for z in (x[:k], v)]

        z, u = tr(x, v)
        m = LogisticRegression(C=0.004).fit(z, labels[:k])
        z, w = tr(a, b)
        template = z[labels[:k] == 1].mean(0) - z[labels[:k] == 0].mean(0)
        cosine = (
            w
            @ template
            / np.maximum(np.linalg.norm(w, axis=1) * np.linalg.norm(template), 1e-9)
        )
        parts.extend([u @ m.coef_[0], cosine])
    return np.stack(parts, 1)


def subset(sl):
    return [(x[sl], a[sl]) for x, a in O]


def stack(k, test):
    m = np.vstack([meta(i, subset(slice(i, min(i + 60, k)))) for i in range(168, k, 60)])
    sc = StandardScaler().fit(m)
    lr = LogisticRegression(C=0.025).fit(sc.transform(m), labels[168:k])
    z = sc.transform(meta(k, test)).clip(-4, 4)
    return (
        np.tanh(z @ lr.coef_[0]),
        np.tanh(z[:, 1::2].mean(1)),
        np.tanh(z[:, ::2].mean(1)),
    )


weight = 0.1
for k in (336, 504, 672, 300, 405, 510, 615):
    start = k if k % 168 == 0 else k + 120
    sl = slice(start, start + (168 if k % 168 == 0 else 105))
    h = np.exp(2j * np.pi * np.arange(len(labels))[:, None] / np.arange(75, 111, 0.1))
    j = np.argmax(abs(labels[:k] @ h[:k]))
    c = (h[sl, j] * np.exp(-1j * np.angle(labels[:k] @ h[:k, j]))).real
    b = np.exp(1.8 * (c - 1))
    ref = b + 0.1 * b * (1 - b) * correction(k, train, sl, -2)
    print(
        k,
        np.round(
            [
                ap(labels[sl], ref + 0.1 * ref * (1 - ref) * adj)
                for adj in (0, *stack(k, subset(sl)))
            ],
            6,
        ),
    )

base = rows(PRED / "submission_v19_fusion_day2.csv")
old = {r["query_id"]: float(r["p_fusion"]) for r in base}
scores = {}
for split in ("public_test", "private_test"):
    keys = [r["query_id"] for r in rows(DATA / split / "query_index.csv")]
    b = np.array([old[key] for key in keys])
    adj = stack(len(labels), optical(split))[2]
    z = b + 0.1 * b * (1 - b) * adj
    print(
        split,
        len(keys),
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
    item = dict(row, p_fusion=format(scores[key], ".9f"))
    assert all(0 <= float(item[k]) <= 1 for k in item if k != "query_id")
    out.append(item)
path = PRED / "submission_v20_optical.csv"
with path.open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
assert rows(path) == out
assert all(
    all(r[k] == v[k] for k in r if k != "p_fusion")
    for r, v in zip(out, base, strict=True)
)
print(path)
