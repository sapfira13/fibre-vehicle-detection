"""Reading DAS PNG chunks and turning them into a pooled feature timeline.

Decoding follows the README shipped with the competition data: 16-bit pixels,
pixel code 0 marks invalid data, phase RMS uses a fixed logarithmic encoding.
"""

import json
import logging
from pathlib import Path

import numpy as np
from omegaconf import DictConfig
from PIL import Image

from fibre_vehicle_detection.constants import EDGES_FILE_KEY, FEATURES_FILE_KEY

logger = logging.getLogger(__name__)

INVALID_PIXEL_CODE = 0
RMS_CODE_RANGE = 65534


def read_png(path: Path) -> np.ndarray:
    """Read a 16-bit grayscale PNG as float64 pixel codes."""
    with Image.open(path) as image:
        return np.asarray(image, dtype=np.float64)


def decode_phase_rms(pixels: np.ndarray, metadata: dict) -> np.ndarray:
    """Decode phase RMS pixel codes into radians."""
    rms_floor = metadata["rms_floor_rad"]
    log_span = np.log1p(metadata["rms_max_rad"] / rms_floor)
    return rms_floor * np.expm1((pixels - 1) * log_span / RMS_CODE_RANGE)


def decode_phase_mean(pixels: np.ndarray, metadata: dict) -> np.ndarray:
    """Decode mean phase pixel codes into radians."""
    return pixels * metadata["native_scale_rad_per_count"] + metadata["native_offset_rad"]


def wrapped_abs_step(phase: np.ndarray) -> np.ndarray:
    """Absolute phase change between neighbouring time bins, wrapped to [0, pi]."""
    step = np.full_like(phase, np.nan)
    raw_step = np.diff(phase, axis=1)
    step[:, 1:] = np.abs((raw_step + np.pi) % (2 * np.pi) - np.pi)
    return step


def pool_rows(values: np.ndarray, valid: np.ndarray, factor: int) -> np.ndarray:
    """Average groups of `factor` neighbouring fibre locations, ignoring invalid ones."""
    kept_rows = (values.shape[0] // factor) * factor
    grouped_values = np.where(valid, values, 0.0)[:kept_rows]
    grouped_values = grouped_values.reshape(-1, factor, values.shape[1])
    counts = valid[:kept_rows].reshape(-1, factor, values.shape[1]).sum(axis=1)
    sums = grouped_values.sum(axis=1)
    pooled = np.full(sums.shape, np.nan)
    np.divide(sums, counts, out=pooled, where=counts > 0)
    return pooled


def distance_rows(metadata: dict, preprocess_cfg: DictConfig) -> np.ndarray:
    """Mask of fibre locations inside the configured distance range."""
    distance_m = np.asarray(metadata["location_row_m"])
    return (distance_m >= preprocess_cfg.distance_min_m) & (
        distance_m <= preprocess_cfg.distance_max_m
    )


def read_chunk(
    chunk_dir: Path, preprocess_cfg: DictConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Turn one DAS chunk into pooled features [channel, location, time] and edges."""
    metadata = json.loads((chunk_dir / "metadata.json").read_text())
    images = metadata["images"]
    rows = distance_rows(metadata, preprocess_cfg)
    mean_pixels = read_png(chunk_dir / images["phase_mean"]["filename"])[rows]
    rms_pixels = read_png(chunk_dir / images["phase_rms"]["filename"])[rows]

    valid = (mean_pixels != INVALID_PIXEL_CODE) & (rms_pixels != INVALID_PIXEL_CODE)
    log_rms = np.log(
        decode_phase_rms(rms_pixels, metadata) + preprocess_cfg.rms_epsilon_rad
    )
    phase_step = wrapped_abs_step(decode_phase_mean(mean_pixels, metadata))
    step_valid = valid & np.isfinite(phase_step)
    step_valid[:, 1:] &= valid[:, :-1]

    factor = preprocess_cfg.row_pool_factor
    pooled_rms = pool_rows(log_rms, valid, factor)
    pooled_step = pool_rows(np.nan_to_num(phase_step), step_valid, factor)
    pooled_valid = pool_rows(valid.astype(np.float64), np.ones_like(valid), factor)

    features = np.stack([pooled_rms, pooled_step, pooled_valid]).astype(np.float32)
    edges = np.asarray(metadata["timestamp_us"], dtype=np.int64)
    if edges.shape[0] != features.shape[-1]:
        raise ValueError(f"Column count mismatch in {chunk_dir}")
    return features, edges


def read_split_features(
    das_dir: Path, preprocess_cfg: DictConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Read all DAS chunks of one split and join them along time."""
    chunk_dirs = sorted(das_dir.glob("UTC_*"))
    if not chunk_dirs:
        raise FileNotFoundError(f"No DAS chunks in {das_dir}")
    chunks = [read_chunk(chunk_dir, preprocess_cfg) for chunk_dir in chunk_dirs]
    features = np.concatenate([chunk[0] for chunk in chunks], axis=-1)
    edges = np.concatenate([chunk[1] for chunk in chunks])
    order = np.argsort(edges, kind="stable")
    return features[..., order], edges[order]


def load_or_build_features(
    das_dir: Path, cache_path: Path, preprocess_cfg: DictConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Load cached split features or build and cache them."""
    if cache_path.is_file():
        with np.load(cache_path) as cached:
            return cached[FEATURES_FILE_KEY], cached[EDGES_FILE_KEY]
    logger.info("Preprocessing DAS chunks from %s", das_dir)
    features, edges = read_split_features(das_dir, preprocess_cfg)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **{FEATURES_FILE_KEY: features, EDGES_FILE_KEY: edges})
    return features, edges
