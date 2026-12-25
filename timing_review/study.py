import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from fibre_vehicle_detection.cycle_das import DATA, ROOT, OmegaConf, read_das_split, rows
from fibre_vehicle_detection.data.optical_reader import (
    COHERENT_POLARISATIONS,
    COHERENT_TIME,
    PM1000_STOKES,
    angle_deg,
    read_coherent,
    read_pm1000,
    unit_vectors,
)

out = Path(__file__).parent


def save(name, items):
    with (out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


p = DATA / "train"
labels = rows(p / "train_query_labels.csv")
start = int(labels[0]["query_time_us"])
y = np.array([int(r["p_vehicle"]) for r in labels])


def sec(v):
    return (v - start) / 1e6


assert np.array_equal(
    sec(np.array([int(r["query_time_us"]) for r in labels])), np.arange(840)
)
pm = read_pm1000(p / "PM1000", OmegaConf.load(ROOT / "configs/preprocess/fusion.yaml"))
c = read_coherent(p / "Coherent receiver/stokes.csv")
u = sec(c[COHERENT_TIME])
v = sec(pm["timestamp_us"])


def vector(data, names):
    return unit_vectors(np.stack([data[k] for k in names], 1))


a, b = [vector(c, ks) for ks in COHERENT_POLARISATIONS]


def step(x):
    return angle_deg(x[1:], x[:-1])


s = vector(pm, PM1000_STOKES)
ct = u[1:]
C = dict(
    step=(step(a) + step(b)) / 2,
    separation=abs(np.diff(angle_deg(a, b))),
    evm=(c["p0_evm"] + c["p1_evm"])[1:] / 2,
    spread=(c["p0_spread_deg"] + c["p1_spread_deg"])[1:] / 2,
)
x, e = read_das_split(p, OmegaConf.load(ROOT / "configs/preprocess/das.yaml"))
e = sec(e)
grid = np.arange(-100, 839.01, 0.25)
D = []
P = []
for t in grid:
    i, j = e.searchsorted([t - 1, t], side="right")
    r = np.nanmean(x[:2, 28:, i:j], axis=2)
    D.append([r[0].mean(), r[1].mean(), r[0].max(), r[0, :4].mean() - r[0, 4:].mean()])
    i, j = v.searchsorted([t - 1, t], side="right")
    h = v[i:j] - t
    z = s[i:j]
    m = np.c_[np.ones(len(h)), h]
    z = z - m @ np.linalg.lstsq(m, z, rcond=None)[0]
    power = (
        np.sum(abs(np.exp(-2j * np.pi * np.arange(1, 21)[:, None] * h) @ z) ** 2, axis=1)
        / len(h) ** 2
    )
    P.append(
        [
            step(s[i:j]).mean(),
            power[15:].sum() / power[5:10].sum(),
            np.linalg.norm(z.std(0)),
            pm["power_dbm"][i:j].std(),
        ]
    )
D = dict(zip(["rms", "phase", "peak", "contrast"], np.array(D).T))
P = dict(zip(["pm_step", "ratio", "jitter", "power"], np.array(P).T))


def at(arr, t):
    return arr[np.searchsorted(grid, t, "right") - 1]


lags = np.arange(-12, 12.01, 0.25)


def normalized(x):
    r = rankdata(x, axis=-1)
    return (r - r.mean(-1, keepdims=True)) / np.linalg.norm(
        r - r.mean(-1, keepdims=True), axis=-1, keepdims=True
    )


summary = []
curves = []
for pair, left, right, times in [
    ("DAS_PM", D, P, grid),
    ("DAS_COH", D, C, ct),
    ("PM_COH", P, C, ct),
]:
    for lo, hi in [(0, 840), (0, 210), (210, 420), (420, 630), (630, 840)]:
        mask = (times >= lo + 12) & (times < hi - 12)
        t = times[mask]
        A = normalized(
            np.stack([at(val, t[None, :] - lags[:, None]) for val in left.values()])
        )
        B = normalized(np.stack([val[mask] for val in right.values()]))
        # Circular shifts of the entire second instrument preserve within-instrument dependence.
        shifts = np.unique(np.linspace(0, len(t) - 1, min(len(t), 401)).astype(int))
        corr = np.fft.irfft(
            np.fft.rfft(A)[:, None] * np.fft.rfft(B)[None, :, None].conj(), n=len(t)
        )[..., shifts]
        obs = corr[..., 0]
        assert np.allclose(obs, np.einsum("iln,jn->ijl", A, B))
        null = np.max(abs(corr), axis=(0, 1, 2))
        for i, key in enumerate(left):
            for j, key2 in enumerate(right):
                vals = obs[i, j]
                for lag, rho in zip(lags, vals):
                    curves.append(
                        dict(
                            pair=pair,
                            lo=lo,
                            hi=hi,
                            left=key,
                            right=key2,
                            lag=lag,
                            rho=round(rho, 6),
                        )
                    )
        i, j, h = np.unravel_index(abs(obs).argmax(), obs.shape)
        if hi - lo == 840:
            ref = (i, j, h)
        row = dict(
            pair=pair,
            lo=lo,
            hi=hi,
            n=len(t),
            left=list(left)[i],
            right=list(right)[j],
            lag=lags[h],
            rho=round(obs[i, j, h], 4),
            shift_fraction=round(np.mean(null >= null[0]), 4),
            ref_rho=round(obs[ref], 4),
        )
        print(*row.values())
        summary.append(row)
save("peaks.csv", summary)
save("curves.csv", curves)
# Estimate delay on first 2/3 of each block, check final third with a gap.
drift = []
for pair, left, right, times in [
    ("DAS_PM", D, P, grid),
    ("DAS_COH", D, C, ct),
    ("PM_COH", P, C, ct),
]:
    for lo in range(0, 840, 210):
        t0 = lo + 12
        mask = (times >= t0) & (times < lo + 198)
        t = times[mask]
        fit = t < lo + 112
        hold = t >= lo + 138
        a0 = np.stack([at(val, t[None, :] - lags[:, None]) for val in left.values()])
        b0 = np.stack([val[mask] for val in right.values()])

        def compare(sub):
            return np.einsum(
                "iln,jn->ijl", normalized(a0[..., sub]), normalized(b0[:, sub])
            )

        train = compare(fit)
        val = compare(hold)
        i, j, h = np.unravel_index(abs(train).argmax(), train.shape)
        row = dict(
            pair=pair,
            lo=lo,
            left=list(left)[i],
            right=list(right)[j],
            lag=lags[h],
            train=train[i, j, h],
            held=val[i, j, h],
            zero=val[i, j, 48],
        )
        drift.append(row)
        print(
            pair,
            lo,
            list(left)[i],
            list(right)[j],
            lags[h],
            np.round([train[i, j, h], val[i, j, h]], 3),
        )
save("local_transfer.csv", drift)
periods = np.round(np.arange(75, 111, 0.1), 1)


def estimate(idx):
    hits = idx[y[idx] == 1]
    h = np.exp(2j * np.pi * hits[:, None] / periods).mean(0)
    j = np.argmax(abs(h))
    return periods[j], np.angle(h[j]), abs(h[j])


period_rows = []
for length in [420, 840]:
    for stop in range(420, 841, 105):
        idx = np.arange(stop - length if length == 420 else 0, stop)
        period, angle, strength = estimate(idx)
        print("period", idx[0], stop, y[idx].sum(), period, round(strength, 3))
        period_rows.append(
            dict(
                start=idx[0],
                end=stop,
                n=y[idx].sum(),
                period=period,
                concentration=strength,
            )
        )
save("periods.csv", period_rows)
print(
    "leave block out",
    [
        estimate(np.delete(np.arange(840), np.arange(i, i + 105)))[0]
        for i in range(0, 840, 105)
    ],
)


# Prior 100 s, ending 1 s before query. Avoid holding a capture across missing intervals.
def correction(t, p, phi):
    tau = t[:, None] - np.arange(1, 101)
    wave = np.exp(1j * (2 * np.pi * tau / p - phi))

    def resultant(signal):
        weight = rankdata(signal, axis=1)
        weight = np.maximum(weight - 75, 0)
        return (wave * weight).sum(1) / weight.sum(1)

    das = resultant(at(D["rms"], tau))
    pm = resultant(at(P["ratio"], tau))
    coh = []
    for end in t:
        ix = (ct > end - 101) & (ct <= end - 1) & (u[:-1] >= end - 115)
        w = rankdata(C["step"][ix]) / max(1, ix.sum())
        w = np.maximum(w - 0.75, 0)
        coh.append(
            np.sum(w * np.exp(1j * (2 * np.pi * ct[ix] / p - phi))) / max(1e-8, w.sum())
        )
    coh = np.asarray(coh)
    return [np.angle(1 + 0.5 * z) for z in [das, pm, coh, (pm + coh) / 2]]


scores = []
for k in [300, 405, 510, 615, 336, 504, 672]:
    gap = 120 if k % 168 else 0
    t = np.arange(k + gap, k + gap + (105 if gap else 168))
    p, phi, _ = estimate(np.arange(k))
    theta = 2 * np.pi * t / p - phi
    shifts = correction(t, p, phi)
    vals = [average_precision_score(y[t], np.cos(theta - d)) for d in [0, *shifts]]
    print("AP", k, p, np.round(vals, 4))
    scores.append(
        dict(
            train=k,
            gap=gap,
            period=p,
            base=vals[0],
            das=vals[1],
            pm=vals[2],
            coh=vals[3],
            fusion=vals[4],
        )
    )
save("adapt.csv", scores)
# Vary the lag linearly between block centres, keep the same channel pair.
linear = []
for pair in ["DAS_PM", "DAS_COH", "PM_COH"]:
    mat = np.array(
        [r["rho"] for r in curves if r["pair"] == pair and r["hi"] - r["lo"] == 210]
    ).reshape(4, 16, 97)
    slopes = np.arange(-8, 9)
    intercept = np.arange(0, 97)
    candidates = [(a, b) for a in intercept for b in slopes if 0 <= a + 3 * b <= 96]
    for n in [2, 3]:
        for mode in ["fixed", "linear"]:
            opts = [(a, b) for a, b in candidates if mode == "linear" or b == 0]
            train = np.array(
                [np.mean([mat[i, :, a + i * b] for i in range(n)], 0) for a, b in opts]
            )
            j, f = np.unravel_index(abs(train).argmax(), train.shape)
            a, b = opts[j]
            test = mat[n, f, a + n * b]
            print(pair, n, mode, f, lags[a], b * 0.25, round(train[j, f], 3), test)
            linear.append(
                dict(
                    pair=pair,
                    blocks=n,
                    mode=mode,
                    feature=f,
                    lag0=lags[a],
                    delta_per_210s=b * 0.25,
                    fit=train[j, f],
                    test=test,
                )
            )
save("drift.csv", linear)
# Re-estimate period from sensor recurrence alone over previous 113 seconds.
period_scores = []
controls = []
for k in [300, 405, 510, 615, 336, 504, 672]:
    gap = 120 if k % 168 else 0
    t = np.arange(k + gap, k + gap + (105 if gap else 168))
    p, phi, _ = estimate(np.arange(k))
    theta = 2 * np.pi * t / p - phi
    shifts = correction(t, p, phi)
    tau = t[:, None] - np.arange(1, 13)
    offsets = np.arange(-4, 5)

    def recent(values):
        now = rankdata(at(values, tau), axis=1) - 6.5
        prev = (
            rankdata(
                at(values, tau[:, None] - np.rint(p) - offsets[None, :, None]), axis=2
            )
            - 6.5
        )
        corr = (now[:, None] * prev).sum(2) / 143
        return offsets[corr.argmax(1)]

    for name, signal, shift in zip(["DAS", "PM"], [D["rms"], P["ratio"]], shifts):
        change = recent(signal)
        assert np.rint(p) + 4 + 12 + 1 < 120
        vals = [
            average_precision_score(y[t], np.cos(theta - d))
            for d in (
                0,
                shift,
                2 * np.pi * 0.5 * change / p,
                shift + 2 * np.pi * 0.5 * change / p,
            )
        ]
        print("period adjust", name, k, np.round(vals, 4))
        if name == "PM":
            controls.append(
                [
                    average_precision_score(
                        y[t],
                        np.cos(theta - np.roll(shift + 2 * np.pi * 0.5 * change / p, i)),
                    )
                    for i in range(len(t))
                ]
            )
        period_scores.append(
            dict(
                sensor=name,
                k=k,
                gap=gap,
                base=vals[0],
                phase=vals[1],
                period=vals[2],
                both=vals[3],
            )
        )
save("period_adapt.csv", period_scores)

for group in [controls[:4], controls[4:]]:
    means = np.mean(group, axis=0)
    print("shift control", means[0], np.median(means), np.mean(means >= means[0]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axs = plt.subplots(3, 1, figsize=(11, 9), layout="constrained")
for ax, pair in zip(axs, ["DAS_PM", "DAS_COH", "PM_COH"]):
    best = next(r for r in summary if r["pair"] == pair)
    for n in range(5):
        vals = [
            r["rho"]
            for r in curves
            if r["pair"] == pair
            and r["left"] == best["left"]
            and r["right"] == best["right"]
            and r["hi"] - r["lo"] == (840 if n == 0 else 210)
            and r["lo"] == max(0, n - 1) * 210
        ]
        ax.plot(
            lags,
            vals,
            label="Вся запись" if not n else f"{210 * (n - 1)}–{210 * n} с",
            lw=2.8 if not n else 1.1,
            color="black" if not n else None,
        )
    ax.set_title(pair + "   /   " + best["left"] + " → " + best["right"], loc="left")
    ax.set(ylim=(-0.5, 0.5), ylabel="ρ Спирмена", xticks=np.arange(-12, 13, 2))
    ax.axhline(0, color="gray", lw=0.6)
    ax.grid(alpha=0.15)
axs[0].legend(ncol=5, fontsize=9)
axs[-1].set_xlabel("Сдвиг, с. При положительном значении второй сигнал измерен позже")
fig.savefig(out / "lags.png", dpi=145)
fig, ax = plt.subplots(2, 1, figsize=(11, 6), layout="constrained")
hits = np.flatnonzero(y)
ax[0].scatter(hits, ((hits + 48.05) % 96.1) - 48.05, s=30)
ax[0].set(
    xlabel="Секунды от начала train",
    ylabel="Фаза в секундах",
    title="42 положительные секунды относительно цикла 96,1 с",
)
for key in ["base", "phase", "period", "both"]:
    vals = [r[key] for r in period_scores if r["sensor"] == "PM"]
    ax[1].plot(
        range(7),
        vals,
        "o-",
        label=dict(
            base="Без коррекции", phase="Фаза", period="Период", both="Обе поправки"
        )[key],
    )
ax[1].axvline(3.5, color="grey", ls="--")
ax[1].set_xticks(range(7), ["300", "405", "510", "615", "336", "504", "672"])
ax[1].set(
    ylabel="AP",
    xlabel="Объём обучения, с. Слева разрыв 120 с, справа без разрыва",
    title="Коррекция по PM1000",
)
ax[1].legend(ncol=4, fontsize=9)
for a in ax:
    a.grid(alpha=0.2)
fig.savefig(out / "cycle.png", dpi=145)
