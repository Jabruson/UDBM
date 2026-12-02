"""UDBM Stage-2 model for the AIO Set2 Lightning training flow."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
import lightning.pytorch as pl
from ema_pytorch import EMA

from lightning_models import (
    FFTLoss,
    Stage1RestorationModel,
    load_stage1_model,
)
from models.backbone_factory import BackboneConfig, build_backbone
from utils.schedulers import LinearWarmupCosineAnnealingLR


class UDBMV1Set2Model(pl.LightningModule):
    """Single-bridge UDBM Stage-2 training.

    The schedule follows diffuir_adair/train_s2_res.py. The surrounding
    optimizer, EMA, loss, and Lightning loop follow the local AIO Set2 flow.
    """

    def __init__(
        self,
        stage1_ckpt: Optional[str] = None,
        backbone_name: str = "restormer",
        backbone_dim: int = 36,
        backbone_kwargs: Optional[Dict] = None,
        stage1_backbone_name: str = "restormer",
        stage1_backbone_dim: int = 36,
        stage1_backbone_kwargs: Optional[Dict] = None,
        stage1_use_time: bool = False,
        stage2_residual_mode: str = "input",
        lr: float = 2e-4,
        warmup_epochs: int = 15,
        max_epochs: int = 180,
        num_timesteps: int = 1000,
        use_ema: bool = True,
        ema_beta: float = 0.999,
        loss_type: str = "fft",
        fft_loss_weight: float = 0.1,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.net = build_backbone(
            BackboneConfig(
                name=backbone_name,
                input_channels=6,
                output_channels=3,
                dim=backbone_dim,
                residual_mode=stage2_residual_mode,
                time_mode="first",
                use_time=True,
                kwargs={} if backbone_kwargs is None else dict(backbone_kwargs),
            )
        )
        if stage1_ckpt and str(stage1_ckpt).lower() not in {"none", "null", "false"}:
            self.model_s1 = load_stage1_model(
                stage1_ckpt,
                backbone_name=stage1_backbone_name,
                backbone_dim=stage1_backbone_dim,
                backbone_kwargs=stage1_backbone_kwargs,
                use_time=stage1_use_time,
            )
        else:
            self.model_s1 = Stage1RestorationModel(
                backbone_name=stage1_backbone_name,
                backbone_dim=stage1_backbone_dim,
                backbone_kwargs=stage1_backbone_kwargs,
                use_time=stage1_use_time,
                loss_type="l1",
            )
        for parameter in self.model_s1.parameters():
            parameter.requires_grad = False
        self.model_s1.eval()

        self.lr = lr
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.num_timesteps = num_timesteps
        self.loss_type = loss_type.lower()
        if self.loss_type not in {"l1", "fft"}:
            raise ValueError(f"Unsupported loss_type: {loss_type}")
        self.loss_fn = nn.L1Loss()
        self.fft_loss_fn = FFTLoss(loss_weight=fft_loss_weight) if self.loss_type == "fft" else None
        self.register_buffer("t_sche", self._build_t_schedule())
        if use_ema:
            self.ema = EMA(self.net, beta=ema_beta, update_every=1)

    def _build_t_schedule(self) -> torch.Tensor:
        t = torch.arange(self.num_timesteps, dtype=torch.float32)
        t_norm = t / (self.num_timesteps - 1)
        p = torch.full_like(t_norm, 0.75)
        numerator = t_norm.pow(p)
        denominator = numerator + (1.0 - t_norm).pow(p) + 1e-9
        return 1.0 - numerator / denominator

    @torch.no_grad()
    def _stage1_restoration(self, degrad_patch: torch.Tensor) -> torch.Tensor:
        self.model_s1.eval()
        return self.model_s1.restore(degrad_patch).clamp(0.0, 1.0)

    def _calculate_schedule(self, t: torch.Tensor, uncertainty: torch.Tensor):
        p = 0.5 + (1.0 - uncertainty) * 0.5
        t_norm = t.float() / (self.num_timesteps - 1)
        t_reshaped = t_norm.view(-1, 1, 1, 1)
        numerator = t_reshaped.pow(p)
        denominator = numerator + (1.0 - t_reshaped).pow(p) + 1e-9
        lq_coeff = numerator / denominator
        hq_coeff = 1.0 - lq_coeff

        peak_magnitude = (1.0 + uncertainty) * 5.0
        endpoint_magnitude = (1.0 + uncertainty) * 5.0 * 0.2
        hump_curve = 4.0 * t_reshaped * (1.0 - t_reshaped)
        ramp_curve = t_reshaped.pow(2)
        noise_variance = peak_magnitude * hump_curve + endpoint_magnitude * ramp_curve
        return hq_coeff, lq_coeff, noise_variance

    def _model_time(self, t: torch.Tensor) -> torch.Tensor:
        return self.t_sche[t] * self.num_timesteps

    @torch.no_grad()
    def restore(self, degrad_patch: torch.Tensor, sampling_t: Optional[int] = None) -> torch.Tensor:
        """Restore a test image with the single-bridge inference schedule."""
        self.model_s1.eval()
        x_input = degrad_patch * 2.0 - 1.0
        stage1_restored = self._stage1_restoration(degrad_patch)
        uncertainty = torch.abs(degrad_patch - stage1_restored).clamp(0.0, 1.0)
        t_value = self.num_timesteps - 1 if sampling_t is None else int(sampling_t)
        t = torch.full(
            (degrad_patch.shape[0],), t_value,
            device=degrad_patch.device,
            dtype=torch.long,
        )
        _, lq_coeff, noise_variance = self._calculate_schedule(t, uncertainty)
        xt = lq_coeff * x_input + noise_variance * torch.randn_like(x_input)
        predicted = self.net(torch.cat((x_input, xt), dim=1), self._model_time(t))
        return ((predicted + 1.0) * 0.5).clamp(0.0, 1.0)

    def training_step(self, batch, batch_idx):
        _, degrad_patch, clean_patch = batch
        batch_size = degrad_patch.shape[0]
        x_input = degrad_patch * 2.0 - 1.0
        x_start = clean_patch * 2.0 - 1.0

        with torch.no_grad():
            stage1_restored = self._stage1_restoration(degrad_patch)
            uncertainty = torch.abs(degrad_patch - stage1_restored).clamp(0.0, 1.0)

        t = torch.randint(0, self.num_timesteps, (batch_size,), device=degrad_patch.device).long()
        hq_coeff, lq_coeff, noise_variance = self._calculate_schedule(t, uncertainty)
        xt = hq_coeff * x_start + lq_coeff * x_input + noise_variance * torch.randn_like(x_input)

        predicted = self.net(torch.cat((x_input, xt), dim=1), self._model_time(t))
        restored = ((predicted + 1.0) * 0.5).clamp(0.0, 1.0)
        l1_loss = self.loss_fn(restored, clean_patch)
        if self.fft_loss_fn is not None:
            fft_loss = self.fft_loss_fn(restored, clean_patch)
            loss = l1_loss + fft_loss
            self.log("train_l1_loss", l1_loss, on_step=True, on_epoch=True)
            self.log("train_fft_loss", fft_loss, on_step=True, on_epoch=True)
        else:
            loss = l1_loss
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def lr_scheduler_step(self, scheduler, metric):
        scheduler.step(self.current_epoch)

    def configure_optimizers(self):
        optimizer = optim.AdamW(
            (parameter for parameter in self.parameters() if parameter.requires_grad),
            lr=self.lr,
        )
        scheduler = LinearWarmupCosineAnnealingLR(
            optimizer=optimizer,
            warmup_epochs=self.warmup_epochs,
            max_epochs=self.max_epochs,
        )
        return [optimizer], [scheduler]
