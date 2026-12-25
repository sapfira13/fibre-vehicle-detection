"""Model training with PyTorch Lightning and MLflow logging."""

import logging
import subprocess
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import DictConfig, OmegaConf

from fibre_vehicle_detection.constants import PROJECT_ROOT
from fibre_vehicle_detection.data.datamodule import WindowDataModule
from fibre_vehicle_detection.models.lightning_module import VehicleDetectorModule
from fibre_vehicle_detection.paths import resolve_path
from fibre_vehicle_detection.training.plots import save_metric_plots

LOGGER = logging.getLogger(__name__)

UNKNOWN_COMMIT = "unknown"


def git_commit_id() -> str:
    """Return the current Git commit hash of the project, if available."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return UNKNOWN_COMMIT
    return result.stdout.strip()


def build_module(cfg: DictConfig, datamodule: WindowDataModule) -> VehicleDetectorModule:
    """Create the LightningModule using statistics fitted on the training part."""
    return VehicleDetectorModule(
        channel_mean=datamodule.channel_mean.tolist(),
        channel_std=datamodule.channel_std.tolist(),
        conv_channels=list(cfg.model.conv_channels),
        kernel_size=cfg.model.kernel_size,
        dropout=cfg.model.dropout,
        learning_rate=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
        pos_weight=datamodule.pos_weight,
    )


def build_logger(cfg: DictConfig, commit_id: str) -> MLFlowLogger:
    """MLflow logger with the full config and the Git commit recorded."""
    mlflow_logger = MLFlowLogger(
        experiment_name=cfg.logging.experiment_name,
        run_name=cfg.logging.run_name,
        tracking_uri=cfg.logging.tracking_uri,
        tags={"git_commit": commit_id},
    )
    hyperparameters = OmegaConf.to_container(cfg, resolve=True)
    hyperparameters["git_commit"] = commit_id
    mlflow_logger.log_hyperparams(hyperparameters)
    return mlflow_logger


def run_training(cfg: DictConfig) -> Path:
    """Train the detector and return the path of the best checkpoint."""
    pl.seed_everything(cfg.seed, workers=True)
    datamodule = WindowDataModule(cfg.data, cfg.preprocess, cfg.train)
    datamodule.prepare_data()
    datamodule.setup("fit")
    module = build_module(cfg, datamodule)

    mlflow_logger = build_logger(cfg, git_commit_id())
    checkpoint_dir = resolve_path(cfg.train.checkpoint_dir)
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename=cfg.train.checkpoint_name,
        monitor=cfg.train.monitor_metric,
        mode="max",
        save_top_k=1,
        enable_version_counter=False,
    )
    trainer = pl.Trainer(
        max_epochs=cfg.train.max_epochs,
        accelerator=cfg.train.accelerator,
        devices=cfg.train.devices,
        logger=mlflow_logger,
        log_every_n_steps=cfg.train.log_every_n_steps,
        num_sanity_val_steps=cfg.train.num_sanity_val_steps,
        callbacks=[
            checkpoint_callback,
            EarlyStopping(
                monitor=cfg.train.monitor_metric,
                mode="max",
                patience=cfg.train.early_stopping_patience,
            ),
        ],
    )
    trainer.fit(module, datamodule=datamodule)

    plot_paths = save_metric_plots(
        mlflow_logger.experiment,
        mlflow_logger.run_id,
        resolve_path(cfg.train.plots_dir),
        cfg.train.plot,
    )
    for plot_path in plot_paths:
        mlflow_logger.experiment.log_artifact(
            mlflow_logger.run_id, str(plot_path), artifact_path="plots"
        )
    best_path = Path(checkpoint_callback.best_model_path)
    best_score = float(checkpoint_callback.best_model_score)
    mlflow_logger.experiment.log_metric(
        mlflow_logger.run_id, f"best_{cfg.train.monitor_metric}", best_score
    )
    LOGGER.info(
        "Best %s %.4f, checkpoint: %s", cfg.train.monitor_metric, best_score, best_path
    )
    return best_path
