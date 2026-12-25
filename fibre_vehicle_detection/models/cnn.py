"""Small 2D CNN over sensor windows [channel, row, time].

For DAS the rows are fibre locations. The optical streams have a single row,
so for them the network works as a 1D CNN along time: kernels and pooling only
span the row axis while there is more than one row left.
"""

import torch
from torch import nn

POOL_SIZE = 2


def conv_block(
    in_channels: int, out_channels: int, kernel_size: int, row_count: int
) -> nn.Sequential:
    """Conv -> BatchNorm -> ReLU -> max pooling (over rows only if there are several)."""
    row_kernel = kernel_size if row_count > 1 else 1
    row_pool = POOL_SIZE if row_count >= POOL_SIZE else 1
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, (row_kernel, kernel_size), padding="same"),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d((row_pool, POOL_SIZE)),
    )


class WindowDetector(nn.Module):
    """Normalises raw window features and returns one vehicle logit per window.

    Normalisation statistics are stored as buffers, so they travel with the
    checkpoint and with the exported ONNX graph.
    """

    def __init__(
        self,
        channel_mean: torch.Tensor,
        channel_std: torch.Tensor,
        conv_channels: list[int],
        kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.register_buffer("channel_mean", channel_mean.unsqueeze(-1))
        self.register_buffer("channel_std", channel_std.unsqueeze(-1))
        in_channels, row_count = channel_mean.shape
        blocks = []
        for out_channels in conv_channels:
            blocks.append(conv_block(in_channels, out_channels, kernel_size, row_count))
            in_channels = out_channels
            row_count = max(row_count // POOL_SIZE, 1)
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_channels, 1),
        )

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        normalized = (windows - self.channel_mean) / self.channel_std
        return self.head(self.features(normalized)).squeeze(-1)


class ProbabilityModel(nn.Module):
    """Wraps a detector so that it outputs probabilities, used for export."""

    def __init__(self, detector: WindowDetector) -> None:
        super().__init__()
        self.detector = detector

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.detector(windows)).unsqueeze(-1)
