"""Single command-line entry point of the project.

Usage: `python -m fibre_vehicle_detection.commands <command> [overrides]`.

Every command accepts Hydra overrides as extra arguments, for example
`python -m fibre_vehicle_detection.commands train train.max_epochs=5`.
The sensor (task) is chosen with `preprocess=das|pm1000|coherent|fusion`.
"""

import logging

import fire
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from fibre_vehicle_detection.constants import CONFIG_DIR, CONFIG_NAME
from fibre_vehicle_detection.data.download import ensure_raw_data
from fibre_vehicle_detection.data.features import (
    features_cache_path,
    load_or_build_features,
)
from fibre_vehicle_detection.export.onnx_export import export_onnx, model_input_shape
from fibre_vehicle_detection.export.tensorrt_export import build_tensorrt_engine
from fibre_vehicle_detection.export.triton import prepare_model_repository, query_triton
from fibre_vehicle_detection.inference.infer import (
    build_inference_dataset,
    ensure_checkpoint,
    ensure_input_dir,
    load_detector,
    predict,
    run_inference,
)
from fibre_vehicle_detection.paths import resolve_path
from fibre_vehicle_detection.training.train import run_training

LOGGER = logging.getLogger(__name__)

HYDRA_VERSION_BASE = "1.3"


def load_config(overrides: tuple[str, ...]) -> DictConfig:
    """Compose the Hydra config with command-line overrides."""
    with initialize_config_dir(
        config_dir=str(CONFIG_DIR), version_base=HYDRA_VERSION_BASE
    ):
        return compose(config_name=CONFIG_NAME, overrides=list(overrides))


def download_data(*overrides: str) -> None:
    """Get the raw training split via DVC, or from the public archives."""
    cfg = load_config(overrides)
    LOGGER.info(
        "Raw data is in %s", ensure_raw_data(cfg.data, cfg.preprocess.sensor_subdirs)
    )


def preprocess(*overrides: str) -> None:
    """Turn the raw recordings of the training split into a cached feature timeline."""
    cfg = load_config(overrides)
    raw_dir = ensure_raw_data(cfg.data, cfg.preprocess.sensor_subdirs)
    split_dir = raw_dir / cfg.data.train_split
    cache_path = features_cache_path(
        resolve_path(cfg.data.processed_dir), split_dir, cfg.preprocess
    )
    features, _ = load_or_build_features(split_dir, cache_path, cfg.preprocess)
    LOGGER.info("Features %s cached in %s", features.shape, cache_path)


def train(*overrides: str) -> None:
    """Download data if needed, preprocess it and train the detector."""
    cfg = load_config(overrides)
    run_training(cfg)


def infer(*overrides: str) -> None:
    """Predict vehicle probabilities for every query of `infer.data_dir`."""
    cfg = load_config(overrides)
    run_inference(cfg)


def export_onnx_model(*overrides: str) -> None:
    """Convert the trained checkpoint to ONNX."""
    cfg = load_config(overrides)
    checkpoint_path = ensure_checkpoint(
        resolve_path(cfg.export.checkpoint_path), cfg.export.models_dvc_remote
    )
    export_onnx(
        checkpoint_path, resolve_path(cfg.export.onnx_path), cfg.export, cfg.preprocess
    )


def export_tensorrt(*overrides: str) -> None:
    """Build a TensorRT engine from the ONNX model (needs an NVIDIA GPU)."""
    cfg = load_config(overrides)
    build_tensorrt_engine(
        resolve_path(cfg.export.onnx_path),
        resolve_path(cfg.export.tensorrt_path),
        cfg.export,
    )


def prepare_triton(*overrides: str) -> None:
    """Put the ONNX model and its config into the Triton model repository."""
    cfg = load_config(overrides)
    checkpoint_path = ensure_checkpoint(
        resolve_path(cfg.export.checkpoint_path), cfg.export.models_dvc_remote
    )
    module = load_detector(checkpoint_path, torch.device("cpu"))
    prepare_model_repository(
        resolve_path(cfg.export.onnx_path),
        resolve_path(cfg.export.triton_repository),
        model_input_shape(module, cfg.preprocess),
        cfg.export,
    )


def triton_infer(*overrides: str) -> None:
    """Send a few windows to a running Triton server and compare with PyTorch."""
    cfg = load_config(overrides)
    data_dir = ensure_input_dir(
        resolve_path(cfg.infer.data_dir), cfg.data, cfg.preprocess.sensor_subdirs
    )
    checkpoint_path = ensure_checkpoint(
        resolve_path(cfg.export.checkpoint_path), cfg.export.models_dvc_remote
    )
    module = load_detector(checkpoint_path, torch.device("cpu"))
    query_ids, dataset = build_inference_dataset(cfg, data_dir, module)
    example_count = min(cfg.export.triton_example_count, len(dataset))
    windows = np.stack([dataset[index].numpy() for index in range(example_count)])
    triton_probabilities = query_triton(windows, cfg.export)
    torch_probabilities = predict(module, dataset, cfg.infer.batch_size)[:example_count]
    for query_id, served, local in zip(
        query_ids, triton_probabilities, torch_probabilities, strict=False
    ):
        LOGGER.info("%s triton=%.5f torch=%.5f", query_id, served, local)
    max_difference = float(np.abs(triton_probabilities - torch_probabilities).max())
    LOGGER.info("Max |triton - torch| = %.2e", max_difference)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    fire.Fire(
        {
            "download_data": download_data,
            "preprocess": preprocess,
            "train": train,
            "infer": infer,
            "export_onnx": export_onnx_model,
            "export_tensorrt": export_tensorrt,
            "prepare_triton": prepare_triton,
            "triton_infer": triton_infer,
        }
    )


if __name__ == "__main__":
    main()
