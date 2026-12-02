from __future__ import annotations

from copy import deepcopy
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.utilities.rank_zero import rank_zero_info
from ema_pytorch import EMA

from external_paths import add_external_paths
from schedules import get_betas_cumsum, get_t_sche, q_sample_xd, q_sample_xs, schedule_xd, schedule_xs
from models.backbone_factory import BackboneConfig, build_backbone


add_external_paths()
from utils.schedulers import LinearWarmupCosineAnnealingLR  # noqa: E402


class FFTLoss(nn.Module):
    def __init__(self, loss_weight=1.0, reduction="mean"):
        super(FFTLoss, self).__init__()
        self.loss_weight = loss_weight
        self.criterion = torch.nn.L1Loss(reduction=reduction)

    def forward(self, pred, target):
        pred_fft = torch.fft.rfft2(pred)
        target_fft = torch.fft.rfft2(target)

        pred_fft = torch.stack([pred_fft.real, pred_fft.imag], dim=-1)
        target_fft = torch.stack([target_fft.real, target_fft.imag], dim=-1)

        return self.loss_weight * self.criterion(pred_fft, target_fft)


class EmaPytorchCallback(Callback):
    def __init__(self, save_ema_weights_in_ckpt: bool = True):
        self.save_ema_to_net = save_ema_weights_in_ckpt
        self.original_state_dict = {}

    def on_before_zero_grad(self, trainer, pl_module, optimizer):
        if hasattr(pl_module, "ema"):
            pl_module.ema.update()

    def on_validation_start(self, trainer, pl_module):
        if hasattr(pl_module, "ema"):
            self.original_state_dict = deepcopy(pl_module.net.state_dict())
            pl_module.net.load_state_dict(pl_module.ema.ema_model.state_dict())

    def on_validation_end(self, trainer, pl_module):
        if hasattr(pl_module, "ema") and self.original_state_dict:
            pl_module.net.load_state_dict(self.original_state_dict)
            self.original_state_dict = {}

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        if not self.save_ema_to_net or not hasattr(pl_module, "ema"):
            return
        temp_backup = None
        if not self.original_state_dict:
            temp_backup = deepcopy(pl_module.net.state_dict())
        pl_module.net.load_state_dict(pl_module.ema.ema_model.state_dict())
        checkpoint["state_dict"] = pl_module.state_dict()
        if temp_backup:
            pl_module.net.load_state_dict(temp_backup)


class BatchConfigCallback(Callback):
    def __init__(self, per_gpu_batch_size: int, accumulate_grad_batches: int):
        self.per_gpu_batch_size = per_gpu_batch_size
        self.accumulate_grad_batches = accumulate_grad_batches

    def on_train_start(self, trainer, pl_module):
        num_devices = trainer.world_size
        effective_batch_size = self.per_gpu_batch_size * num_devices * self.accumulate_grad_batches
        micro_batches_per_epoch = trainer.num_training_batches
        if isinstance(micro_batches_per_epoch, int):
            optimizer_steps_per_epoch = math.ceil(micro_batches_per_epoch / self.accumulate_grad_batches)
        else:
            optimizer_steps_per_epoch = micro_batches_per_epoch
        rank_zero_info(
            "Batch config: "
            f"per_gpu_batch_size={self.per_gpu_batch_size}, "
            f"num_devices={num_devices}, "
            f"accumulate_grad_batches={self.accumulate_grad_batches}, "
            f"effective_batch_size={effective_batch_size}, "
            f"dataloader_iters_per_epoch={micro_batches_per_epoch}, "
            f"optimizer_steps_per_epoch={optimizer_steps_per_epoch}"
        )


def _backbone_kwargs(kwargs: Optional[Dict]) -> Dict:
    return {} if kwargs is None else dict(kwargs)


def load_stage1_model(
    ckpt_path: str,
    *,
    backbone_name: str = "restormer",
    backbone_dim: int = 16,
    backbone_kwargs: Optional[Dict] = None,
    use_time: bool = False,
) -> "Stage1RestorationModel":
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)

    model = Stage1RestorationModel(
        backbone_name=backbone_name,
        backbone_dim=backbone_dim,
        backbone_kwargs=backbone_kwargs,
        use_time=use_time,
    )

    mapped_state = {}
    for key, value in state_dict.items():
        if key.startswith("net.unet0."):
            mapped_state["net.net." + key[len("net.unet0."):]] = value
        else:
            mapped_state[key] = value

    missing, unexpected = model.load_state_dict(mapped_state, strict=False)
    allowed_missing = [key for key in missing if key.startswith(("loss_fn.", "fft_loss_fn."))]
    real_missing = [key for key in missing if key not in allowed_missing]
    if real_missing or unexpected:
        raise RuntimeError(
            "Failed to load stage-1 checkpoint.\n"
            f"Missing keys: {real_missing[:20]}\n"
            f"Unexpected keys: {unexpected[:20]}"
        )
    return model


class Stage1RestorationModel(pl.LightningModule):
    def __init__(
        self,
        backbone_name: str = "restormer",
        backbone_dim: int = 36,
        backbone_kwargs: Optional[Dict] = None,
        lr: float = 2e-4,
        warmup_epochs: int = 15,
        max_epochs: int = 180,
        num_timesteps: int = 1000,
        use_time: bool = False,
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
                residual_mode="input",
                time_mode="first",
                use_time=use_time,
                kwargs=_backbone_kwargs(backbone_kwargs),
            )
        )
        self.loss_type = loss_type.lower()
        if self.loss_type not in {"l1", "fft"}:
            raise ValueError(f"Unsupported loss_type: {loss_type}")
        self.loss_fn = nn.L1Loss()
        self.fft_loss_fn = FFTLoss(loss_weight=fft_loss_weight) if self.loss_type == "fft" else None
        self.lr = lr
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.num_timesteps = num_timesteps
        self.use_time = use_time or backbone_name.lower() == "restormer"

    def forward(self, x, time):
        return self.net(x, time if self.use_time else None)

    def restore(self, degrad_patch: torch.Tensor) -> torch.Tensor:
        b = degrad_patch.shape[0]
        t = torch.full((b,), self.num_timesteps, device=degrad_patch.device, dtype=degrad_patch.dtype)
        restored = self.net(torch.cat([degrad_patch, degrad_patch], dim=1), t if self.use_time else None)
        return restored.clamp(0.0, 1.0)

    def training_step(self, batch, batch_idx):
        (_, degrad_patch, clean_patch) = batch
        b = degrad_patch.shape[0]
        t = torch.full((b,), self.num_timesteps, device=degrad_patch.device, dtype=degrad_patch.dtype)
        restored = self.net(torch.cat([degrad_patch, degrad_patch], dim=1), t if self.use_time else None)
        l1_loss = self.loss_fn(restored, clean_patch)
        if self.fft_loss_fn is not None:
            fft_loss = self.fft_loss_fn(restored, clean_patch)
            loss = l1_loss + fft_loss
            self.log("train_l1_loss", l1_loss, prog_bar=False, on_step=True, on_epoch=True, logger=True)
            self.log("train_fft_loss", fft_loss, prog_bar=False, on_step=True, on_epoch=True, logger=True)
        else:
            loss = l1_loss
        self.log("loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def lr_scheduler_step(self, scheduler, metric):
        scheduler.step(self.current_epoch)

    def configure_optimizers(self):
        optimizer = optim.AdamW((p for p in self.parameters() if p.requires_grad), lr=self.lr)
        scheduler = LinearWarmupCosineAnnealingLR(
            optimizer=optimizer,
            warmup_epochs=self.warmup_epochs,
            max_epochs=self.max_epochs,
        )
        return [optimizer], [scheduler]


class UDBMV2Set2Model(pl.LightningModule):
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
        stage2_residual_mode: str = "none",
        lr: float = 2e-4,
        warmup_epochs: int = 15,
        max_epochs: int = 180,
        num_timesteps: int = 1000,
        use_ema: bool = True,
        ema_beta: float = 0.999,
        loss_type: str = "l1",
        fft_loss_weight: float = 0.1,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.net = build_backbone(
            BackboneConfig(
                name=backbone_name,
                input_channels=9,
                output_channels=3,
                dim=backbone_dim,
                residual_mode=stage2_residual_mode,
                time_mode="first",
                kwargs=_backbone_kwargs(backbone_kwargs),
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
            rank_zero_info("Stage-1 checkpoint is not set. Stage2 will use a randomly initialized frozen stage-1 auxiliary model.")
            self.model_s1 = Stage1RestorationModel(
                backbone_name=stage1_backbone_name,
                backbone_dim=stage1_backbone_dim,
                backbone_kwargs=stage1_backbone_kwargs,
                use_time=stage1_use_time,
                loss_type="l1",
            )
        for param in self.model_s1.parameters():
            param.requires_grad = False
        self.model_s1.eval()

        self.loss_type = loss_type.lower()
        if self.loss_type not in {"l1", "fft"}:
            raise ValueError(f"Unsupported loss_type: {loss_type}")
        self.loss_fn = nn.L1Loss()
        self.fft_loss_fn = FFTLoss(loss_weight=fft_loss_weight) if self.loss_type == "fft" else None
        self.lr = lr
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.num_timesteps = num_timesteps
        self.register_buffer("t_sche", get_t_sche(num_timesteps))
        self.register_buffer("betas_cumsum", get_betas_cumsum(num_timesteps))
        if use_ema:
            self.ema = EMA(self.net, beta=ema_beta, update_every=1)

    def forward(self, x, time):
        return self.net(x, time)

    @torch.no_grad()
    def _stage1_hq(self, degrad_patch: torch.Tensor) -> torch.Tensor:
        self.model_s1.eval()
        stage1_clean = self.model_s1.restore(degrad_patch)
        return (stage1_clean * 2 - 1).clamp(-1.0, 1.0)

    def _model_time(self, t: torch.Tensor):
        return [self.t_sche[t] * self.num_timesteps, self.betas_cumsum[t] * self.num_timesteps]

    def training_step(self, batch, batch_idx):
        (_, degrad_patch, clean_patch) = batch
        b = degrad_patch.shape[0]
        x_input = degrad_patch * 2 - 1
        x_start = clean_patch * 2 - 1
        x_res = x_input - x_start

        with torch.no_grad():
            x_hq_s1 = self._stage1_hq(degrad_patch)
            uncertain_xd = torch.abs(x_input - x_hq_s1) * 0.5
            uncertain_xs = torch.abs(x_hq_s1 - x_start) * 0.5

        t = torch.randint(0, self.num_timesteps, (b,), device=degrad_patch.device).long()
        xs = q_sample_xs(x_gt=x_start, x_lq=x_hq_s1, t=t, uncertain=uncertain_xs, num_timesteps=self.num_timesteps)
        xd = q_sample_xd(x_gt=x_hq_s1, x_lq=x_input, t=t, uncertain=uncertain_xd, num_timesteps=self.num_timesteps)
        model_in = torch.cat([xd, xs, x_input], dim=1)
        pred_res = self.net(model_in, self._model_time(t))
        l1_loss = self.loss_fn(pred_res, x_res)
        if self.fft_loss_fn is not None:
            fft_loss = self.fft_loss_fn(pred_res, x_res)
            loss = l1_loss + fft_loss
            self.log("train_l1_loss", l1_loss, prog_bar=False, on_step=True, on_epoch=True, logger=True)
            self.log("train_fft_loss", fft_loss, prog_bar=False, on_step=True, on_epoch=True, logger=True)
        else:
            loss = l1_loss
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, logger=True)
        return loss

    @torch.no_grad()
    def restore(self, degrad_patch: torch.Tensor, sampling_t: Optional[int] = None) -> torch.Tensor:
        b = degrad_patch.shape[0]
        x_input = degrad_patch * 2 - 1
        x_hq_s1 = self._stage1_hq(degrad_patch)
        uncertain_xd = torch.abs(x_input - x_hq_s1) * 0.5
        uncertain_xs = torch.ones_like(x_input)

        t_value = self.num_timesteps - 1 if sampling_t is None else int(sampling_t)
        t = torch.full((b,), t_value, device=degrad_patch.device, dtype=torch.long)
        _, tlq_xs, tn_xs = schedule_xs(t, uncertain_xs, self.num_timesteps)
        _, tlq_xd, tn_xd = schedule_xd(t, uncertain_xd, self.num_timesteps)
        xs = tlq_xs * x_hq_s1 + tn_xs * torch.randn_like(x_input)
        xd = tlq_xd * (x_input - x_hq_s1) + tn_xd * torch.randn_like(x_input)
        pred_res = self.net(torch.cat([xd, xs, x_input], dim=1), self._model_time(t))
        x_start = (x_input - pred_res).clamp(-1.0, 1.0)
        return ((x_start + 1) * 0.5).clamp(0.0, 1.0)

    def lr_scheduler_step(self, scheduler, metric):
        scheduler.step(self.current_epoch)

    def configure_optimizers(self):
        optimizer = optim.AdamW((p for p in self.parameters() if p.requires_grad), lr=self.lr)
        scheduler = LinearWarmupCosineAnnealingLR(
            optimizer=optimizer,
            warmup_epochs=self.warmup_epochs,
            max_epochs=self.max_epochs,
        )
        return [optimizer], [scheduler]
