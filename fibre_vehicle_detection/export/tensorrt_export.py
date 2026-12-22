"""Building a TensorRT engine from the exported ONNX model.

TensorRT is an optional dependency (`uv sync --extra tensorrt`) and needs an
NVIDIA GPU, so it is loaded only when this command runs.
"""

import importlib
import logging
from pathlib import Path

from omegaconf import DictConfig

LOGGER = logging.getLogger(__name__)

BYTES_PER_MEGABYTE = 1 << 20


def build_tensorrt_engine(
    onnx_path: Path, engine_path: Path, export_cfg: DictConfig
) -> Path:
    """Parse the ONNX graph and serialise a TensorRT engine with a dynamic batch."""
    trt = importlib.import_module("tensorrt")
    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, trt_logger)
    if not parser.parse(onnx_path.read_bytes()):
        errors = [str(parser.get_error(index)) for index in range(parser.num_errors)]
        raise RuntimeError("ONNX parsing failed: " + "; ".join(errors))

    builder_config = builder.create_builder_config()
    builder_config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE,
        export_cfg.tensorrt_workspace_mb * BYTES_PER_MEGABYTE,
    )
    fp16_flag = getattr(trt.BuilderFlag, "FP16", None)
    if export_cfg.tensorrt_fp16 and fp16_flag is not None:
        builder_config.set_flag(fp16_flag)
    elif export_cfg.tensorrt_fp16:
        # TensorRT 11 builds strongly typed networks only: the precision comes
        # from the ONNX graph (FP32 here), and the FP16 builder flag is gone.
        LOGGER.warning("TensorRT %s has no FP16 flag, building in FP32", trt.__version__)

    input_tensor = network.get_input(0)
    window_shape = tuple(input_tensor.shape)[1:]
    profile = builder.create_optimization_profile()
    profile.set_shape(
        input_tensor.name,
        (1, *window_shape),
        (export_cfg.optimal_batch_size, *window_shape),
        (export_cfg.max_batch_size, *window_shape),
    )
    builder_config.add_optimization_profile(profile)

    serialized_engine = builder.build_serialized_network(network, builder_config)
    if serialized_engine is None:
        raise RuntimeError("TensorRT engine build failed")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized_engine))
    LOGGER.info("TensorRT engine written to %s", engine_path)
    return engine_path
