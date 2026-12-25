"""Batch inference with a trained checkpoint on one folder of recordings."""

import csv
import logging
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from torchmetrics.functional.classification import binary_average_precision

from fibre_vehicle_detection.data.datamodule import WindowDataset
from fibre_vehicle_detection.data.download import (
    ensure_raw_data,
    has_split_data,
    pull_with_dvc,
)
from fibre_vehicle_detection.data.features import (
    features_cache_path,
    load_or_build_features,
)
from fibre_vehicle_detection.data.windows import read_queries
from fibre_vehicle_detection.models.lightning_module import VehicleDetectorModule
from fibre_vehicle_detection.paths import resolve_path

LOGGER = logging.getLogger(__name__)


def ensure_checkpoint(checkpoint_path: Path, models_remote: str) -> Path:
    """Use a local checkpoint, otherwise pull it from the DVC model storage."""
    if not checkpoint_path.is_file():
        pull_with_dvc(checkpoint_path, models_remote)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint {checkpoint_path} not found: run the train command first"
        )
    return checkpoint_path


def ensure_input_dir(
    data_dir: Path, data_cfg: DictConfig, sensor_subdirs: list[str]
) -> Path:
    """Make sure the folder to predict on exists, pulling the raw data if needed."""
    subdirs = list(sensor_subdirs)
    if not has_split_data(data_dir, subdirs, data_cfg.query_file):
        ensure_raw_data(data_cfg, subdirs)
    if not has_split_data(data_dir, subdirs, data_cfg.query_file):
        raise FileNotFoundError(f"{data_dir} has no {subdirs} folders or query index")
    return data_dir


def load_detector(checkpoint_path: Path, device: torch.device) -> VehicleDetectorModule:
    """Load a trained module in evaluation mode."""
    module = VehicleDetectorModule.load_from_checkpoint(
        checkpoint_path, map_location=device
    )
    module.eval()
    return module


def build_inference_dataset(
    cfg: DictConfig, data_dir: Path, module: VehicleDetectorModule
) -> tuple[list[str], WindowDataset]:
    """Prepare windows for every query in the folder's query index."""
    cache_path = features_cache_path(
        resolve_path(cfg.data.processed_dir), data_dir, cfg.preprocess
    )
    features, edges = load_or_build_features(data_dir, cache_path, cfg.preprocess)
    query_ids, query_times, _ = read_queries(
        data_dir / cfg.data.query_file, cfg.data, with_labels=False
    )
    channel_mean = module.detector.channel_mean.squeeze(-1).cpu().numpy()
    channel_std = module.detector.channel_std.squeeze(-1).cpu().numpy()
    dataset = WindowDataset(
        features=features,
        edges=edges,
        query_times=query_times,
        labels=None,
        fill_values=channel_mean,
        noise_scale=channel_std,
        preprocess_cfg=cfg.preprocess,
    )
    return query_ids, dataset


def predict(
    module: VehicleDetectorModule, dataset: WindowDataset, batch_size: int
) -> np.ndarray:
    """Vehicle probabilities for all windows of a dataset."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    probabilities = []
    with torch.no_grad():
        for windows in loader:
            logits = module(windows.to(module.device))
            probabilities.append(torch.sigmoid(logits).cpu())
    return torch.cat(probabilities).numpy()


def write_predictions(
    output_path: Path,
    query_ids: list[str],
    probabilities: np.ndarray,
    column: str,
    decimals: int,
) -> None:
    """Save predictions as a CSV with query_id and probability columns."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["query_id", column])
        for query_id, probability in zip(query_ids, probabilities, strict=True):
            writer.writerow([query_id, round(float(probability), decimals)])


def report_average_precision(
    labels_path: Path, cfg: DictConfig, query_ids: list[str], probabilities: np.ndarray
) -> None:
    """Log AP when the folder also has labels (useful on the training split)."""
    label_ids, _, labels = read_queries(labels_path, cfg.data, with_labels=True)
    label_by_id = dict(zip(label_ids, labels, strict=True))
    targets = torch.tensor([label_by_id[query_id] for query_id in query_ids]).int()
    score = binary_average_precision(torch.from_numpy(probabilities), targets)
    LOGGER.info("Average precision on %s: %.4f", labels_path.parent.name, float(score))


def run_inference(cfg: DictConfig) -> Path:
    """Predict a vehicle probability for each query and write them to CSV."""
    data_dir = ensure_input_dir(
        resolve_path(cfg.infer.data_dir), cfg.data, cfg.preprocess.sensor_subdirs
    )
    checkpoint_path = ensure_checkpoint(
        resolve_path(cfg.infer.checkpoint_path), cfg.export.models_dvc_remote
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module = load_detector(checkpoint_path, device)
    query_ids, dataset = build_inference_dataset(cfg, data_dir, module)
    probabilities = predict(module, dataset, cfg.infer.batch_size)

    output_path = resolve_path(cfg.infer.output_path)
    write_predictions(
        output_path,
        query_ids,
        probabilities,
        cfg.infer.prediction_column,
        cfg.infer.probability_decimals,
    )
    labels_path = data_dir / cfg.data.labels_file
    if labels_path.is_file():
        report_average_precision(labels_path, cfg, query_ids, probabilities)
    LOGGER.info("Predictions written to %s", output_path)
    return output_path
