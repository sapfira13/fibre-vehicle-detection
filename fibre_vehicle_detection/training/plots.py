"""Collects epoch metrics during training and saves them as plots."""

from collections import defaultdict
from pathlib import Path

import lightning as L
from matplotlib.figure import Figure

PLOT_GROUPS = {
    "loss": ("train_loss", "val_loss"),
    "average_precision": ("val_ap",),
    "roc_auc": ("val_auroc",),
    "f1": ("val_f1",),
}


class MetricPlotCallback(L.Callback):
    """Stores epoch-level metrics and writes one PNG per metric group at the end."""

    def __init__(self, plots_dir: Path) -> None:
        super().__init__()
        self.plots_dir = plots_dir
        self.history: dict[str, list[tuple[int, float]]] = defaultdict(list)

    def _record(self, trainer: L.Trainer, names: tuple[str, ...]) -> None:
        for name in names:
            value = trainer.callback_metrics.get(name)
            if value is not None:
                self.history[name].append((trainer.current_epoch, float(value)))

    def on_train_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        self._record(trainer, ("train_loss",))

    def on_validation_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        if trainer.sanity_checking:
            return
        self._record(trainer, ("val_loss", "val_ap", "val_auroc", "val_f1"))

    def save_plots(self) -> list[Path]:
        """Draw every metric group and return the written files."""
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        written = []
        for group_name, metric_names in PLOT_GROUPS.items():
            figure = Figure(figsize=(6, 4))
            axis = figure.add_subplot()
            for metric_name in metric_names:
                points = self.history.get(metric_name, [])
                if points:
                    epochs, values = zip(*points, strict=True)
                    axis.plot(epochs, values, marker="o", label=metric_name)
            axis.set_xlabel("epoch")
            axis.set_title(group_name.replace("_", " "))
            axis.grid(alpha=0.3)
            axis.legend()
            output_path = self.plots_dir / f"{group_name}.png"
            figure.tight_layout()
            figure.savefig(output_path)
            written.append(output_path)
        return written
