import argparse
import os

import torch
from torch.utils.data import DataLoader
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger

from external_paths import DEFAULT_DATA_ROOT, ROOT, add_external_paths
from lightning_models import BatchConfigCallback, EmaPytorchCallback
from udbm_v1_models import UDBMV1Set2Model

add_external_paths()
from utils.dataset_utils import AdaIRTrainDataset  # noqa: E402


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args(set3=False):
    parser = argparse.ArgumentParser(description="UDBM AIO Set2 Stage-2 training")
    parser.add_argument("--cuda_visible_devices", type=str, default="4,5,6,7")
    parser.add_argument("--master_port", type=str, default="29517")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument(
        "--de_type", nargs="+",
        default=["denoise_15", "denoise_25", "denoise_50", "derain", "dehaze"]
        if set3 else ["denoise_15", "denoise_25", "denoise_50", "derain", "dehaze", "deblur", "enhance"],
    )
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--data_file_dir", type=str, default=os.path.join(SCRIPT_DIR, "data_dir", ""))
    train_root = os.path.join(DEFAULT_DATA_ROOT, "Train")
    parser.add_argument("--denoise_dir", type=str, default=os.path.join(train_root, "Denoise"))
    parser.add_argument("--gopro_dir", type=str, default=os.path.join(train_root, "Deblur"))
    parser.add_argument("--enhance_dir", type=str, default=os.path.join(train_root, "Enhance"))
    parser.add_argument("--derain_dir", type=str, default=os.path.join(train_root, "Derain"))
    parser.add_argument("--dehaze_dir", type=str, default=os.path.join(train_root, "Dehaze"))
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--ckpt_path", type=str, default=None)
    parser.add_argument("--wblogger", type=str, default=None)
    parser.add_argument("--ckpt_dir", type=str, default=(
        os.path.join(ROOT, "checkpoints", "set3" if set3 else "set5")
    ))
    parser.add_argument("--num_gpus", type=int, default=4)
    parser.add_argument("--devices", type=str, default="4")
    parser.add_argument("--strategy", type=str, default="auto")
    parser.add_argument("--sync_batchnorm", action="store_true")
    parser.add_argument(
        "--stage1_ckpt", type=str,
        default=(
            os.path.join(ROOT, "weights", "set3", "stage1_final.ckpt")
            if set3 else os.path.join(ROOT, "weights", "set5", "stage1_final.ckpt")
        ),
    )
    parser.add_argument("--stage1_backbone", type=str, default="restormer")
    parser.add_argument("--stage1_backbone_dim", type=int, default=16)
    parser.add_argument("--stage1_use_time", action="store_true")
    parser.add_argument("--backbone", type=str, default="restormer")
    parser.add_argument("--backbone_dim", "--v", dest="backbone_dim", type=int, default=36)
    parser.add_argument("--num_blocks", nargs="+", type=int, default=None)
    parser.add_argument("--stage1_num_blocks", nargs="+", type=int, default=None)
    parser.add_argument("--stage2_residual_mode", type=str, default="input", choices=["none", "input"])
    parser.add_argument("--loss_type", type=str, default="fft", choices=["l1", "fft"])
    parser.add_argument("--fft_loss_weight", type=float, default=0.1)
    parser.add_argument("--accumulate_grad_batches", type=int, default=1)
    parser.add_argument("--no_ema", action="store_true")
    return parser.parse_args()


def resolve_devices(args):
    if "," in args.devices:
        return [int(item) for item in args.devices.split(",") if item.strip()]
    return int(args.devices)


def resolve_strategy(args, devices):
    if args.strategy != "auto":
        return args.strategy
    if isinstance(devices, int):
        return "ddp_find_unused_parameters_true" if devices > 1 else "auto"
    return "ddp_find_unused_parameters_true" if len(devices) > 1 else "auto"


def main(set3=False):
    args = parse_args(set3=set3)
    args.output_path = args.output_path or os.path.join(
        ROOT, "results", "set3" if set3 else "set5"
    )
    args.ckpt_path = args.ckpt_path or os.path.join(
        ROOT, "checkpoints", "set3" if set3 else "set5"
    )
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    devices = resolve_devices(args)
    strategy = resolve_strategy(args, devices)
    logger = WandbLogger(project=args.wblogger, name="UDBM-Set2-Stage2") if args.wblogger else TensorBoardLogger(save_dir=os.path.join(str(ROOT), "logs"))
    trainset = AdaIRTrainDataset(args)
    trainloader = DataLoader(
        trainset,
        batch_size=args.batch_size,
        pin_memory=True,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
    )
    model = UDBMV1Set2Model(
        stage1_ckpt=args.stage1_ckpt,
        backbone_name=args.backbone,
        backbone_dim=args.backbone_dim,
        backbone_kwargs={"num_blocks": tuple(args.num_blocks)} if args.num_blocks is not None else None,
        stage1_backbone_name=args.stage1_backbone,
        stage1_backbone_dim=args.stage1_backbone_dim,
        stage1_backbone_kwargs={"num_blocks": tuple(args.stage1_num_blocks)} if args.stage1_num_blocks is not None else None,
        stage1_use_time=args.stage1_use_time,
        stage2_residual_mode=args.stage2_residual_mode,
        lr=args.lr,
        max_epochs=180,
        use_ema=not args.no_ema,
        loss_type=args.loss_type,
        fft_loss_weight=args.fft_loss_weight,
    )
    callbacks = [
        ModelCheckpoint(dirpath=args.ckpt_dir, every_n_epochs=1, save_top_k=-1, save_last=True),
        BatchConfigCallback(args.batch_size, args.accumulate_grad_batches),
    ]
    if not args.no_ema:
        callbacks.append(EmaPytorchCallback(save_ema_weights_in_ckpt=True))
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="gpu",
        devices=devices,
        strategy=strategy,
        sync_batchnorm=args.sync_batchnorm,
        logger=logger,
        callbacks=callbacks,
        accumulate_grad_batches=args.accumulate_grad_batches,
    )
    trainer.fit(model=model, train_dataloaders=trainloader)
