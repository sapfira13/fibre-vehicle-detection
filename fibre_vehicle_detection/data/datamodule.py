"""Dataset and LightningDataModule for DAS vehicle detection."""

import lightning.pytorch as pl
import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset

from fibre_vehicle_detection.data.das_reader import load_or_build_features
from fibre_vehicle_detection.data.download import ensure_raw_data
from fibre_vehicle_detection.data.windows import (
    extract_window,
    fill_missing,
    read_queries,
    window_column_count,
)
from fibre_vehicle_detection.paths import resolve_path

MIN_FEATURE_STD = 1e-6


class DasWindowDataset(Dataset):
    """Windows of DAS features that end at each query time."""

    def __init__(
        self,
        features: np.ndarray,
        edges: np.ndarray,
        query_times: np.ndarray,
        labels: np.ndarray | None,
        fill_values: np.ndarray,
        noise_scale: np.ndarray,
        preprocess_cfg: DictConfig,
        augment_cfg: DictConfig | None = None,
        seed: int = 0,
    ) -> None:
        self.features = features
        self.edges = edges
        self.query_times = query_times
        self.labels = labels
        self.fill_values = fill_values[..., np.newaxis]
        self.noise_scale = noise_scale[..., np.newaxis]
        self.column_count = window_column_count(preprocess_cfg)
        self.column_us = int(preprocess_cfg.column_us)
        self.augment_cfg = augment_cfg
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.query_times)

    def _window_end(self, index: int) -> int:
        query_time = int(self.query_times[index])
        if self.augment_cfg is None or self.augment_cfg.shift_jitter_columns == 0:
            return query_time
        shift = self.rng.integers(0, self.augment_cfg.shift_jitter_columns + 1)
        return query_time - int(shift) * self.column_us

    def __getitem__(self, index: int):
        window = extract_window(
            self.features,
            self.edges,
            self._window_end(index),
            self.column_count,
            self.column_us,
        )
        window = fill_missing(window, self.fill_values)
        if self.augment_cfg is not None and self.augment_cfg.noise_std > 0:
            noise = self.rng.normal(0.0, self.augment_cfg.noise_std, window.shape)
            window = window + (noise * self.noise_scale).astype(np.float32)
        window_tensor = torch.from_numpy(window)
        if self.labels is None:
            return window_tensor
        return window_tensor, torch.tensor(self.labels[index], dtype=torch.float32)


def feature_statistics(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel, per-location mean and std over time, ignoring missing values."""
    finite = np.isfinite(features)
    counts = finite.sum(axis=-1)
    safe_counts = np.maximum(counts, 1)
    sums = np.where(finite, features, 0.0).sum(axis=-1)
    means = sums / safe_counts
    squares = np.where(finite, (features - means[..., np.newaxis]) ** 2, 0.0).sum(axis=-1)
    stds = np.sqrt(squares / safe_counts)
    means = np.where(counts > 0, means, 0.0)
    stds = np.where(counts > 1, np.maximum(stds, MIN_FEATURE_STD), 1.0)
    return means.astype(np.float32), stds.astype(np.float32)


def chronological_split(query_times: np.ndarray, val_fraction: float):
    """Split query indices by time: the earliest part trains, the latest validates."""
    order = np.argsort(query_times, kind="stable")
    val_count = int(round(len(order) * val_fraction))
    return order[: len(order) - val_count], order[len(order) - val_count :]


class DasDataModule(pl.LightningDataModule):
    """Loads the labelled training split and serves train/validation windows."""

    def __init__(
        self, data_cfg: DictConfig, preprocess_cfg: DictConfig, train_cfg: DictConfig
    ):
        super().__init__()
        self.data_cfg = data_cfg
        self.preprocess_cfg = preprocess_cfg
        self.train_cfg = train_cfg
        self.channel_mean = None
        self.channel_std = None
        self.pos_weight = 1.0
        self.train_dataset = None
        self.val_dataset = None

    def split_dir(self):
        return resolve_path(self.data_cfg.raw_dir) / self.data_cfg.train_split

    def cache_path(self):
        processed_dir = resolve_path(self.data_cfg.processed_dir)
        return processed_dir / f"{self.data_cfg.train_split}.npz"

    def prepare_data(self) -> None:
        ensure_raw_data(self.data_cfg)
        load_or_build_features(
            self.split_dir() / self.data_cfg.das_subdir,
            self.cache_path(),
            self.preprocess_cfg,
        )

    def setup(self, stage: str | None = None) -> None:
        if self.train_dataset is not None:
            return
        features, edges = load_or_build_features(
            self.split_dir() / self.data_cfg.das_subdir,
            self.cache_path(),
            self.preprocess_cfg,
        )
        _, query_times, labels = read_queries(
            self.split_dir() / self.data_cfg.labels_file, self.data_cfg, with_labels=True
        )
        train_idx, val_idx = chronological_split(query_times, self.train_cfg.val_fraction)

        last_train_time = query_times[train_idx].max()
        self.channel_mean, self.channel_std = feature_statistics(
            features[..., edges <= last_train_time]
        )
        train_labels = labels[train_idx]
        positives = max(train_labels.sum(), 1.0)
        self.pos_weight = (
            float((len(train_labels) - positives) / positives)
            if self.train_cfg.pos_weight == "auto"
            else float(self.train_cfg.pos_weight)
        )

        common = {
            "features": features,
            "edges": edges,
            "fill_values": self.channel_mean,
            "noise_scale": self.channel_std,
            "preprocess_cfg": self.preprocess_cfg,
        }
        self.train_dataset = DasWindowDataset(
            query_times=query_times[train_idx],
            labels=train_labels,
            augment_cfg=self.train_cfg,
            **common,
        )
        self.val_dataset = DasWindowDataset(
            query_times=query_times[val_idx], labels=labels[val_idx], **common
        )

    def input_shape(self) -> tuple[int, int, int]:
        sample, _ = self.val_dataset[0]
        return tuple(sample.shape)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.train_cfg.batch_size,
            shuffle=True,
            num_workers=self.train_cfg.num_workers,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.train_cfg.batch_size,
            shuffle=False,
            num_workers=self.train_cfg.num_workers,
        )
