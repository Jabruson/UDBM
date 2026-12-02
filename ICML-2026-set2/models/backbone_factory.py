from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

import torch
from torch import nn

from external_paths import add_external_paths


add_external_paths()


@dataclass
class BackboneConfig:
    name: str = "restormer"
    input_channels: int = 6
    output_channels: int = 3
    dim: int = 36
    residual_mode: str = "input"
    time_mode: str = "first"
    use_time: bool = True
    kwargs: Dict[str, Any] = field(default_factory=dict)


class BackboneAdapter(nn.Module):
    def __init__(
        self,
        net: nn.Module,
        *,
        residual_mode: str = "none",
        internal_residual: bool = False,
        accepts_time: bool = True,
        output_channels: int = 3,
        time_mode: str = "first",
    ):
        super().__init__()
        self.net = net
        self.residual_mode = residual_mode
        self.internal_residual = internal_residual
        self.accepts_time = accepts_time
        self.output_channels = output_channels
        self.time_mode = time_mode

    def _select_time(self, time):
        if isinstance(time, (list, tuple)):
            if self.time_mode == "second":
                return time[1]
            return time[0]
        return time

    def _unwrap_output(self, output):
        if isinstance(output, (list, tuple)):
            return output[-1]
        return output

    def forward(self, x: torch.Tensor, time=None) -> torch.Tensor:
        selected_time = self._select_time(time)
        output = self.net(x, selected_time) if self.accepts_time else self.net(x)
        output = self._unwrap_output(output)

        base = x[:, : self.output_channels, :, :]
        if self.internal_residual and self.residual_mode == "none":
            output = output - base
        elif (not self.internal_residual) and self.residual_mode == "input":
            output = output + base
        return output


def build_backbone(config: BackboneConfig) -> nn.Module:
    name = config.name.lower()
    kwargs = dict(config.kwargs)

    if name == "restormer":
        from models.restormer import Restormer

        net = Restormer(
            inp_channels=config.input_channels,
            out_channels=config.output_channels,
            dim=config.dim,
            **kwargs,
        )
        return BackboneAdapter(
            net,
            residual_mode=config.residual_mode,
            internal_residual=True,
            accepts_time=True,
            output_channels=config.output_channels,
            time_mode=config.time_mode,
        )

    raise ValueError(
        f"Unsupported backbone: {config.name}. This release provides Restormer only."
    )
