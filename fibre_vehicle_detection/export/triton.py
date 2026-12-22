"""Triton Inference Server: model repository preparation and a test client.

The client talks to Triton through its standard HTTP/REST inference protocol
(KServe v2) with the standard library, so no extra client package is needed.
"""

import json
import logging
import shutil
import urllib.request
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
    model_path = f"/v2/models/{export_cfg.triton_model_name}/infer"
    url = f"http://{export_cfg.triton_url}{model_path}"
    request_body = {
        "inputs": [
            {
                "name": export_cfg.input_name,
                "shape": list(windows.shape),
                "datatype": TRITON_FLOAT_TYPE,
                "data": windows.astype(np.float32).ravel().tolist(),
            }
        ],
        "outputs": [{"name": export_cfg.output_name}],
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(
        request, timeout=export_cfg.triton_timeout_seconds
    ) as reply:
        response_body = json.loads(reply.read())
    outputs = {item["name"]: item for item in response_body["outputs"]}
    return np.asarray(outputs[export_cfg.output_name]["data"], dtype=np.float32)
