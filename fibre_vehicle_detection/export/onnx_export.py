"""Export of the trained detector to ONNX."""

import logging
from pathlib import Path

import torch
from omegaconf import DictConfig

from fibre_vehicle_detection.data.windows import window_column_count
from fibre_vehicle_detection.models.cnn import ProbabilityModel
from fibre_vehicle_detection.models.lightning_module import VehicleDetectorModule

LOGGER = logging.getLogger(__name__)

BATCH_AXIS_NAME = "batch"


def model_input_shape(module: VehicleDetectorModule, preprocess_cfg: DictConfig) -> tuple:
    """Shape of one input window: (channels, rows, time bins)."""
    channels, rows, _ = module.detector.channel_mean.shape
    return channels, rows, window_column_count(preprocess_cfg)


def export_onnx(
    checkpoint_path: Path,
    onnx_path: Path,
    export_cfg: DictConfig,
    preprocess_cfg: DictConfig,
) -> Path:
    """Write the detector, including feature normalisation and sigmoid, to ONNX."""
    module = VehicleDetectorModule.load_from_checkpoint(
        checkpoint_path, map_location="cpu"
    )
    model = ProbabilityModel(module.detector).eval()
    example = torch.zeros((1, *model_input_shape(module, preprocess_cfg)))
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (example,),
        str(onnx_path),
        input_names=[export_cfg.input_name],
        output_names=[export_cfg.output_name],
        dynamic_axes={
            export_cfg.input_name: {0: BATCH_AXIS_NAME},
            export_cfg.output_name: {0: BATCH_AXIS_NAME},
        },
        opset_version=export_cfg.opset_version,
        dynamo=False,
    )
    LOGGER.info("ONNX model written to %s", onnx_path)
    return onnx_path
