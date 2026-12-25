"""Run: python -m fibre_vehicle_detection.cycle_das (needs scikit-learn)."""

import csv
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from fibre_vehicle_detection.data.das_reader import read_das_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data" / "Competition_Data"
PRED = ROOT / "predictions"
MODELS = ((1, 0.01), (2, 0.1))
NEW_WEIGHT = 0.6


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def mean_valid(values):
    count = np.isfinite(values).sum(axis=-1)
    return np.divide(
        np.nansum(values, axis=-1),
        count,
        out=np.full(count.shape, np.nan),
        where=count > 0,
    )


def features(split):
    cfg = OmegaConf.load(ROOT / "configs/preprocess/das.yaml")
    folder = DATA / split
    queries = rows(folder / "query_index.csv")
    times = np.array([int(r["query_time_us"]) for r in queries])
    x, edges = read_das_split(folder, cfg)
    ends = edges.searchsorted(times, side="right")
    if ends.min() < 800 or np.any(times - edges[ends - 800] > 119_000_000):
        raise ValueError("Insufficient contiguous DAS history")
    # Only completed bins. Background spans roughly 40 to 5 seconds ago.
    windows = np.stack([x[:2, :, i - 800 : i] for i in ends])
    background = mean_valid(windows[..., :-100])[..., None]
    blocks = []
    for seconds, _ in MODELS:
        recent = windows[..., -20 * seconds :] - background
        blocks.append(mean_valid(recent.reshape(len(times), -1, 5)))
    return [r["query_id"] for r in queries], blocks


def transform(scaler, block):
    return np.nan_to_num(scaler.transform(block).clip(-5, 5))


def fit(blocks, labels):
    models = []
    for block, (_, strength) in zip(blocks, MODELS, strict=True):
        train = block[: len(labels)]
        scaler = StandardScaler().fit(train)
        model = LogisticRegression(C=strength, class_weight="balanced", max_iter=500)
        model.fit(transform(scaler, train), labels)
        models.append((scaler, model))
    return models


def predict(models, blocks):
    return np.mean(
        [
            model.predict_proba(transform(scaler, block))[:, 1]
            for (scaler, model), block in zip(models, blocks, strict=True)
        ],
        axis=0,
    )


def main():
    ids, train = features("train")
    labels = rows(DATA / "train/train_query_labels.csv")
    label_map = {r["query_id"]: int(r["p_vehicle"]) for r in labels}
    y = np.array([label_map[key] for key in ids])
    for k in (336, 504, 672):
        models = fit(train, y[:k])
        val = [b[k : k + 168] for b in train]
        score = average_precision_score(y[k : k + 168], predict(models, val))
        print(k, "short DAS AP", score)
    models = fit(train, y)
    predictions = {}
    for split in ("public_test", "private_test"):
        keys, test = features(split)
        predictions.update(zip(keys, predict(models, test), strict=True))
    template = rows(DATA / "sample_submission.csv")
    base = rows(PRED / "submission_cycle_wide.csv")
    if len(predictions) != 1110 or len(template) != len(predictions):
        raise ValueError("Unexpected test length")
    for row, expected in zip(base, template, strict=True):
        key = row["query_id"]
        if list(row) != list(expected) or key != expected["query_id"]:
            raise ValueError("Submission template mismatch")
        score = NEW_WEIGHT * predictions[key] + (1 - NEW_WEIGHT) * float(row["p_das"])
        row["p_das"] = f"{score:.8f}"
        if not all(0 <= float(row[c]) <= 1 for c in row if c != "query_id"):
            raise ValueError(key)
    output = PRED / "submission_cycle_wide_das_v2.csv"
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(template[0]))
        writer.writeheader()
        writer.writerows(base)
    print(output)


if __name__ == "__main__":
    main()
