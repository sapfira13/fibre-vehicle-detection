"""Turning the optical polarisation streams into feature timelines.

Both instruments measure the state of polarisation (SOP) of light that has
travelled through the whole fibre: the PM1000 polarimeter samples it about
50 times per second, the coherent receiver gives one Stokes estimate per
captured waveform, about once every one or two seconds and with gaps.

Each stream is put on the same uniform time grid as the DAS features: one
column per `column_us`, labelled by its right edge, shape [channel, 1, time].
A column only uses observations recorded at or before its right edge, so the
features are causal. Column names follow the README files of the competition
data.
"""

import csv
from pathlib import Path

import numpy as np
from omegaconf import DictConfig

from fibre_vehicle_detection.constants import MICROSECONDS_PER_SECOND

PM1000_SENSOR = "pm1000"
COHERENT_SENSOR = "coherent"
STOKES_COMPONENTS = 3

PM1000_TIME = "timestamp_us"
PM1000_STOKES = ("S1", "S2", "S3")
PM1000_DOP = "DOP"
PM1000_POWER_DBM = "power_dbm"
PM1000_VALID = "valid_sample"

COHERENT_TIME = "capture_end_upper_unix_us"
COHERENT_STATUS = "quality_status"
COHERENT_STATUS_OK = "ok"
COHERENT_POLARISATIONS = (("p0_s1", "p0_s2", "p0_s3"), ("p1_s1", "p1_s2", "p1_s3"))
COHERENT_QUALITY = ("p0_evm", "p1_evm", "p0_spread_deg", "p1_spread_deg")

PM1000_FEATURE_NAMES = (
    "s1_highpass",
    "s2_highpass",
    "s3_highpass",
    "sop_step_deg",
    "sop_jitter_deg",
    "power_highpass_db",
    "power_std_db",
    "dop",
    "sample_count",
)
COHERENT_FEATURE_NAMES = (
    "p0_s1_highpass",
    "p0_s2_highpass",
    "p0_s3_highpass",
    "p1_s1_highpass",
    "p1_s2_highpass",
    "p1_s3_highpass",
    "p0_sop_step_deg",
    "p1_sop_step_deg",
    "p0_evm",
    "p1_evm",
    "p0_spread_deg",
    "p1_spread_deg",
)


def read_csv_columns(csv_path: Path, columns: list[str]) -> dict[str, np.ndarray]:
    """Read selected columns of a CSV file; numbers as float64, other values as text."""
    with csv_path.open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    result = {}
    for column in columns:
        values = [row[column] for row in rows]
        try:
            result[column] = np.array(values, dtype=np.float64)
        except ValueError:
            result[column] = np.array(values)
    return result


def unit_vectors(vectors: np.ndarray) -> np.ndarray:
    """Normalise Stokes vectors to the unit (Poincare) sphere; zero rows become NaN."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    safe = np.where(norms > 0, norms, np.nan)
    return vectors / safe


def angle_deg(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Angle on the Poincare sphere between two arrays of unit Stokes vectors."""
    cosine = np.clip(np.sum(first * second, axis=-1), -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def time_grid(start_us: int, stop_us: int, column_us: int) -> np.ndarray:
    """Right edges of uniform columns covering [start_us, stop_us], on whole multiples."""
    first_edge = -(-start_us // column_us) * column_us
    last_edge = (stop_us // column_us) * column_us
    return np.arange(first_edge, last_edge + 1, column_us, dtype=np.int64)


def column_index(times_us: np.ndarray, edges: np.ndarray, column_us: int) -> np.ndarray:
    """Column of each observation: the one whose (left, right] interval holds it."""
    offsets = times_us.astype(np.int64) - (edges[0] - column_us)
    index = -(-offsets // column_us) - 1
    index[(index < 0) | (index >= len(edges))] = -1
    return index


def column_sums(values: np.ndarray, index: np.ndarray, column_count: int) -> np.ndarray:
    """Sum of values per column (observations with index -1 are dropped)."""
    kept = index >= 0
    return np.bincount(index[kept], weights=values[kept], minlength=column_count)


def column_means(values: np.ndarray, index: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Mean per column, NaN for columns without observations."""
    sums = column_sums(values, index, len(counts))
    means = np.full(len(counts), np.nan)
    np.divide(sums, counts, out=means, where=counts > 0)
    return means


def causal_highpass(
    values: np.ndarray, times_us: np.ndarray, window_seconds: float
) -> np.ndarray:
    """Subtract the mean of the observations in the preceding window (inclusive).

    Removes the slow drift of the polarisation state, keeping the fast changes.
    Uses only the past, so it can be computed at query time. NaN values are skipped.
    """
    finite = np.isfinite(values)
    sums = np.concatenate([[0.0], np.cumsum(np.where(finite, values, 0.0))])
    counts = np.concatenate([[0], np.cumsum(finite)])
    window_us = window_seconds * MICROSECONDS_PER_SECOND
    starts = np.searchsorted(times_us, times_us - window_us, side="right")
    ends = np.arange(1, len(values) + 1)
    window_counts = counts[ends] - counts[starts]
    window_means = np.full(len(values), np.nan)
    np.divide(
        sums[ends] - sums[starts],
        window_counts,
        out=window_means,
        where=window_counts > 0,
    )
    return values - window_means


def read_pm1000(pm1000_dir: Path, preprocess_cfg: DictConfig) -> dict[str, np.ndarray]:
    """Read all PM1000 sample files of a split, keep valid samples, sort by time."""
    files = sorted(pm1000_dir.glob(preprocess_cfg.pm1000_glob))
    if not files:
        raise FileNotFoundError(f"No PM1000 files in {pm1000_dir}")
    columns = [PM1000_TIME, *PM1000_STOKES, PM1000_DOP, PM1000_POWER_DBM, PM1000_VALID]
    parts = [read_csv_columns(path, columns) for path in files]
    samples = {
        column: np.concatenate([part[column] for part in parts]) for column in columns
    }
    keep = samples[PM1000_VALID] > 0
    order = np.argsort(samples[PM1000_TIME][keep], kind="stable")
    return {column: values[keep][order] for column, values in samples.items()}


def pm1000_features(
    samples: dict[str, np.ndarray], edges: np.ndarray, preprocess_cfg: DictConfig
) -> np.ndarray:
    """PM1000 feature timeline [len(PM1000_FEATURE_NAMES), time]."""
    column_us = int(preprocess_cfg.column_us)
    column_count = len(edges)
    index = column_index(samples[PM1000_TIME], edges, column_us)
    counts = np.bincount(index[index >= 0], minlength=column_count).astype(np.float64)

    stokes = unit_vectors(np.stack([samples[name] for name in PM1000_STOKES], axis=-1))
    mean_stokes = unit_vectors(
        np.stack(
            [
                column_means(stokes[:, axis], index, counts)
                for axis in range(STOKES_COMPONENTS)
            ],
            axis=-1,
        )
    )
    sop_step = np.full(column_count, np.nan)
    sop_step[1:] = angle_deg(mean_stokes[1:], mean_stokes[:-1])

    sample_mean = np.where(index[:, np.newaxis] >= 0, mean_stokes[index], np.nan)
    jitter = column_means(np.nan_to_num(angle_deg(stokes, sample_mean)), index, counts)

    power = samples[PM1000_POWER_DBM]
    power_mean = column_means(power, index, counts)
    power_square = column_means(power**2, index, counts)
    power_std = np.sqrt(np.maximum(power_square - power_mean**2, 0.0))

    highpass_seconds = preprocess_cfg.highpass_seconds
    highpass = [
        causal_highpass(mean_stokes[:, axis], edges, highpass_seconds)
        for axis in range(STOKES_COMPONENTS)
    ]
    return np.stack(
        [
            *highpass,
            sop_step,
            jitter,
            causal_highpass(power_mean, edges, highpass_seconds),
            power_std,
            column_means(samples[PM1000_DOP], index, counts),
            counts,
        ]
    )


def read_coherent(coherent_file: Path) -> dict[str, np.ndarray]:
    """Read the coherent receiver Stokes table, keep good captures, sort by end time."""
    if not coherent_file.is_file():
        raise FileNotFoundError(f"No coherent receiver table {coherent_file}")
    columns = [
        COHERENT_TIME,
        COHERENT_STATUS,
        *COHERENT_POLARISATIONS[0],
        *COHERENT_POLARISATIONS[1],
        *COHERENT_QUALITY,
    ]
    captures = read_csv_columns(coherent_file, columns)
    keep = (captures[COHERENT_STATUS] == COHERENT_STATUS_OK) & np.isfinite(
        captures[COHERENT_TIME]
    )
    order = np.argsort(captures[COHERENT_TIME][keep], kind="stable")
    return {column: values[keep][order] for column, values in captures.items()}


def coherent_capture_features(
    captures: dict[str, np.ndarray], preprocess_cfg: DictConfig
) -> np.ndarray:
    """Per-capture features [capture, 12]: high-passed Stokes, SOP step, quality.

    The SOP step is the angle to the previous capture, not divided by the time
    between captures: the step is mostly measurement noise, and dividing it by a
    short gap would make periods of fast capturing look like fast SOP changes.
    """
    times = captures[COHERENT_TIME].astype(np.int64)
    highpass_columns = []
    step_columns = []
    for names in COHERENT_POLARISATIONS:
        stokes = unit_vectors(np.stack([captures[name] for name in names], axis=-1))
        highpass_columns.extend(
            causal_highpass(stokes[:, axis], times, preprocess_cfg.highpass_seconds)
            for axis in range(STOKES_COMPONENTS)
        )
        step = np.full(len(times), np.nan)
        step[1:] = angle_deg(stokes[1:], stokes[:-1])
        step_columns.append(step)
    quality_columns = [captures[name] for name in COHERENT_QUALITY]
    return np.stack([*highpass_columns, *step_columns, *quality_columns], axis=-1)


def coherent_features(
    captures: dict[str, np.ndarray], edges: np.ndarray, preprocess_cfg: DictConfig
) -> np.ndarray:
    """Coherent feature timeline [len(COHERENT_FEATURE_NAMES), time].

    Each column holds the latest capture that ended at or before its right edge
    (sample and hold). Captures older than `max_hold_seconds` count as missing
    (NaN). The capture age is deliberately not a feature: the capture schedule
    changes during the recording and would let the model learn the schedule
    instead of the traffic (see notebooks/eda_optical.ipynb, section 8).
    """
    times = captures[COHERENT_TIME].astype(np.int64)
    per_capture = coherent_capture_features(captures, preprocess_cfg)
    latest = np.searchsorted(times, edges, side="right") - 1
    has_capture = latest >= 0
    safe_latest = np.clip(latest, 0, None)
    age_seconds = (edges - times[safe_latest]) / MICROSECONDS_PER_SECOND
    usable = has_capture & (age_seconds <= preprocess_cfg.max_hold_seconds)

    held = np.full((len(edges), per_capture.shape[1]), np.nan)
    held[usable] = per_capture[safe_latest[usable]]
    return held.T


def optical_time_range(
    pm1000: dict[str, np.ndarray] | None, coherent: dict[str, np.ndarray] | None
) -> tuple[int, int]:
    """First and last observation time over the streams that are used."""
    times = []
    if pm1000 is not None:
        times.append(pm1000[PM1000_TIME])
    if coherent is not None:
        times.append(coherent[COHERENT_TIME])
    joined = np.concatenate(times)
    return int(joined.min()), int(joined.max())


def read_optical_split(
    split_dir: Path, preprocess_cfg: DictConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Feature timeline [channel, 1, time] and right edges for one split.

    `preprocess_cfg.sensors` says which streams are used: PM1000, the coherent
    receiver or both (fusion: channels are stacked on the common grid).
    """
    sensors = set(preprocess_cfg.sensors)
    pm1000 = None
    coherent = None
    if PM1000_SENSOR in sensors:
        pm1000 = read_pm1000(split_dir / preprocess_cfg.pm1000_subdir, preprocess_cfg)
    if COHERENT_SENSOR in sensors:
        coherent = read_coherent(
            split_dir / preprocess_cfg.coherent_subdir / preprocess_cfg.coherent_file
        )
    start_us, stop_us = optical_time_range(pm1000, coherent)
    edges = time_grid(start_us, stop_us, int(preprocess_cfg.column_us))

    blocks = []
    if pm1000 is not None:
        blocks.append(pm1000_features(pm1000, edges, preprocess_cfg))
    if coherent is not None:
        blocks.append(coherent_features(coherent, edges, preprocess_cfg))
    features = np.concatenate(blocks)[:, np.newaxis, :].astype(np.float32)
    return features, edges
