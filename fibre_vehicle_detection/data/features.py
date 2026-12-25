"""Feature timelines of one split for the configured sensor, with an on-disk cache."""

import logging
from pathlib import Path

import numpy as np
from omegaconf import DictConfig

from fibre_vehicle_detection.constants import EDGES_FILE_KEY, FEATURES_FILE_KEY
from fibre_vehicle_detection.data.das_reader import read_das_split
from fibre_vehicle_detection.data.optical_reader import read_optical_split

LOGGER = logging.getLogger(__name__)

DAS_SENSOR = "das"


def build_features(split_dir: Path, preprocess_cfg: DictConfig):
    """Read the raw recordings of a split into features [channel, row, time]."""
    if preprocess_cfg.name == DAS_SENSOR:
        return read_das_split(split_dir, preprocess_cfg)
    return read_optical_split(split_dir, preprocess_cfg)


def features_cache_path(
    processed_dir: Path, split_dir: Path, preprocess_cfg: DictConfig
) -> Path:
    """Cache file of one split for one sensor configuration."""
    return processed_dir / f"{split_dir.name}_{preprocess_cfg.name}.npz"


def load_or_build_features(
    split_dir: Path, cache_path: Path, preprocess_cfg: DictConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Load cached split features or build and cache them."""
    if cache_path.is_file():
        with np.load(cache_path) as cached:
            return cached[FEATURES_FILE_KEY], cached[EDGES_FILE_KEY]
    LOGGER.info("Preprocessing %s recordings from %s", preprocess_cfg.name, split_dir)
    features, edges = build_features(split_dir, preprocess_cfg)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **{FEATURES_FILE_KEY: features, EDGES_FILE_KEY: edges})
    return features, edges
