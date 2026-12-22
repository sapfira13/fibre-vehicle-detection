"""Training plots built from the metric history stored in MLflow."""

from pathlib import Path

from matplotlib.figure import Figure
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig

PLOT_GROUPS = {
    "loss": ("train_loss", "val_loss"),
    "average_precision": ("val_ap",),
    "roc_auc": ("val_auroc",),
    "f1": ("val_f1",),
}


def metric_values(client: MlflowClient, run_id: str, name: str) -> list[float]:
    """Epoch-level values of one metric, in the order they were logged."""
    history = sorted(client.get_metric_history(run_id, name), key=lambda item: item.step)
    return [item.value for item in history]


def save_metric_plots(
    client: MlflowClient, run_id: str, plots_dir: Path, plot_cfg: DictConfig
) -> list[Path]:
    """Draw one PNG per metric group (x axis: epoch) and return the written files."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for group_name, metric_names in PLOT_GROUPS.items():
        figure = Figure(figsize=tuple(plot_cfg.figure_size))
        axis = figure.add_subplot()
        for metric_name in metric_names:
            values = metric_values(client, run_id, metric_name)
            if values:
                axis.plot(
                    range(len(values)), values, marker=plot_cfg.marker, label=metric_name
                )
        axis.set_xlabel("epoch")
        axis.set_title(group_name.replace("_", " "))
        axis.grid(alpha=plot_cfg.grid_alpha)
        axis.legend()
        output_path = plots_dir / f"{group_name}.png"
        figure.tight_layout()
        figure.savefig(output_path)
        written.append(output_path)
    return written
