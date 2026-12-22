"""Cutting fixed-length DAS windows that end at a query time."""

import csv
from pathlib import Path

import numpy as np
from omegaconf import DictConfig

from fibre_vehicle_detection.constants import MICROSECONDS_PER_SECOND


def window_column_count(preprocess_cfg: DictConfig) -> int:
    """Number of time bins in one model input window."""
    if preprocess_cfg.window_seconds > preprocess_cfg.max_history_seconds:
        raise ValueError("window_seconds exceeds the permitted sensor history")
    return int(preprocess_cfg.window_seconds * MICROSECONDS_PER_SECOND) // int(
        preprocess_cfg.column_us
    )


def extract_window(
    features: np.ndarray,
    edges: np.ndarray,
    query_time_us: int,
    column_count: int,
    column_us: int,
) -> np.ndarray:
    """Return features for the `column_count` bins ending at the query time.

    Each slot takes the latest bin whose right edge is at or before the slot end,
    so only data available by the query time are used. A slot with no bin in the
    preceding `column_us` (a recording gap) is returned as NaN.
    """
    offsets = np.arange(column_count - 1, -1, -1, dtype=np.int64) * column_us
    target_edges = query_time_us - offsets
    positions = np.searchsorted(edges, target_edges, side="right") - 1
    found = positions >= 0
    safe_positions = np.clip(positions, 0, None)
    close_enough = (target_edges - edges[safe_positions]) < column_us
    usable = found & close_enough

    window = np.full((*features.shape[:-1], column_count), np.nan, dtype=np.float32)
    window[..., usable] = features[..., safe_positions[usable]]
    return window


def fill_missing(window: np.ndarray, fill_values: np.ndarray) -> np.ndarray:
    """Replace NaN entries with per-channel, per-location fill values."""
    return np.where(np.isfinite(window), window, fill_values).astype(np.float32)


def read_queries(
    csv_path: Path, data_cfg: DictConfig, with_labels: bool
) -> tuple[list[str], np.ndarray, np.ndarray | None]:
    """Read query ids, query times and, optionally, labels in file order."""
    with csv_path.open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    query_ids = [row[data_cfg.query_id_column] for row in rows]
    query_times = np.array([int(row[data_cfg.query_time_column]) for row in rows])
    labels = None
    if with_labels:
        labels = np.array([float(row[data_cfg.label_column]) for row in rows])
    return query_ids, query_times, labels
