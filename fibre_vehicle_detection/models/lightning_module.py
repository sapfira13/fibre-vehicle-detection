"""LightningModule: loss, optimiser and metrics of the vehicle detector."""

import lightning.pytorch as pl
import torch
from torch import nn
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryF1Score,
)

from fibre_vehicle_detection.models.cnn import WindowDetector


class VehicleDetectorModule(pl.LightningModule):
    """Binary vehicle-passage classifier trained with weighted BCE."""

    def __init__(
        self,
        channel_mean: list,
        channel_std: list,
        conv_channels: list[int],
        kernel_size: int,
        dropout: float,
        learning_rate: float,
        weight_decay: float,
        pos_weight: float,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.detector = WindowDetector(
            torch.tensor(channel_mean, dtype=torch.float32),
            torch.tensor(channel_std, dtype=torch.float32),
            conv_channels,
            kernel_size,
            dropout,
        )
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
        self.val_metrics = MetricCollection(
            {
                "ap": BinaryAveragePrecision(),
                "auroc": BinaryAUROC(),
                "f1": BinaryF1Score(),
            },
            prefix="val_",
        )

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        return self.detector(windows)

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        windows, labels = batch
        loss = self.loss_fn(self(windows), labels)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx: int) -> None:
        windows, labels = batch
        logits = self(windows)
        self.log("val_loss", self.loss_fn(logits, labels), on_epoch=True, prog_bar=True)
        self.val_metrics.update(torch.sigmoid(logits), labels.int())

    def on_validation_epoch_end(self) -> None:
        self.log_dict(self.val_metrics.compute(), prog_bar=True)
        self.val_metrics.reset()

    def predict_step(self, batch, batch_idx: int) -> torch.Tensor:
        windows = batch[0] if isinstance(batch, list | tuple) else batch
        return torch.sigmoid(self(windows))

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
