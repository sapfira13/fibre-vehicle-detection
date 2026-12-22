"""Triton Inference Server: model repository preparation and a test client.

The HTTP client is an optional dependency (`uv sync --extra serving`), so it is
loaded only when the client command runs.
"""

import importlib
import logging
import shutil
from pathlib import Path

import numpy as np
from omegaconf import DictConfig

logger = logging.getLogger(__name__)

MODEL_VERSION = "1"
ONNX_MODEL_FILE = "model.onnx"
CONFIG_FILE = "config.pbtxt"
TRITON_FLOAT_TYPE = "FP32"

CONFIG_TEMPLATE = """name: "{name}"
platform: "onnxruntime_onnx"
max_batch_size: {max_batch_size}
input [
  {{
    name: "{input_name}"
    data_type: TYPE_FP32
    dims: [ {input_dims} ]
  }}
]
output [
  {{
    name: "{output_name}"
    data_type: TYPE_FP32
    dims: [ 1 ]
  }}
]
dynamic_batching {{ }}
"""


def prepare_model_repository(
    onnx_path: Path, repository_dir: Path, input_shape: tuple, export_cfg: DictConfig
) -> Path:
    """Copy the ONNX model into a Triton repository and write its config."""
    model_dir = repository_dir / export_cfg.triton_model_name
    version_dir = model_dir / MODEL_VERSION
    version_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_path, version_dir / ONNX_MODEL_FILE)
    config_text = CONFIG_TEMPLATE.format(
        name=export_cfg.triton_model_name,
        max_batch_size=export_cfg.max_batch_size,
        input_name=export_cfg.input_name,
        input_dims=", ".join(str(size) for size in input_shape),
        output_name=export_cfg.output_name,
    )
    (model_dir / CONFIG_FILE).write_text(config_text)
    logger.info("Triton model repository ready in %s", repository_dir)
    return model_dir


def query_triton(windows: np.ndarray, export_cfg: DictConfig) -> np.ndarray:
    """Send a batch of windows to Triton over HTTP and return probabilities."""
    triton_http = importlib.import_module("tritonclient.http")
    client = triton_http.InferenceServerClient(url=export_cfg.triton_url)
    request_input = triton_http.InferInput(
        export_cfg.input_name, list(windows.shape), TRITON_FLOAT_TYPE
    )
    request_input.set_data_from_numpy(windows.astype(np.float32))
    response = client.infer(
        export_cfg.triton_model_name,
        inputs=[request_input],
        outputs=[triton_http.InferRequestedOutput(export_cfg.output_name)],
    )
    return response.as_numpy(export_cfg.output_name).reshape(-1)
