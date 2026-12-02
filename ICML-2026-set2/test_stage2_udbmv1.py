"""Test UDBM AIO Set2 checkpoints with the original metric protocol."""

import argparse
import json
import os

import numpy as np
import torch

from external_paths import DEFAULT_DATA_ROOT, ROOT
from udbm_v1_models import UDBMV1Set2Model
from eval_set2 import print_eval_summary, run_set2_eval


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args(set3=False):
    if set3:
        default_ckpt = os.path.join(ROOT, "weights", "set3", "stage2_final.ckpt")
        default_stage1 = os.path.join(ROOT, "weights", "set3", "stage1_final.ckpt")
        default_output = os.path.join(ROOT, "results", "set3")
        default_mode = 5
    else:
        default_ckpt = os.path.join(ROOT, "weights", "set5", "stage2_final.ckpt")
        default_stage1 = os.path.join(ROOT, "weights", "set5", "stage1_final.ckpt")
        default_output = os.path.join(ROOT, "results", "set5")
        default_mode = 6

    parser = argparse.ArgumentParser(description="Test UDBM AIO Set2 Stage-2 checkpoints.")
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--mode", type=int, default=default_mode,
                        help="0=denoise, 1=derain, 2=dehaze, 3=deblur, 4=enhance, 5=selected, 6=all")
    parser.add_argument("--denoise_sigmas", type=int, nargs="+", default=[15, 25, 50])
    test_root = os.path.join(DEFAULT_DATA_ROOT, "Test")
    parser.add_argument("--gopro_path", type=str, default=os.path.join(test_root, "deblur"))
    parser.add_argument("--enhance_path", type=str, default=os.path.join(test_root, "enhance"))
    parser.add_argument("--denoise_path", type=str, default=os.path.join(test_root, "denoise"))
    parser.add_argument("--derain_path", type=str, default=os.path.join(test_root, "derain"))
    parser.add_argument("--dehaze_path", type=str, default=os.path.join(test_root, "dehaze"))
    parser.add_argument("--derain_splits", type=str, nargs="+", default=["Rain100L"])
    parser.add_argument("--enhance_split", type=str, default="lol/")
    parser.add_argument(
        "--dense_haze_path",
        type=str,
        default=os.path.join(str(ROOT), "data_dir", "dense_haze"),
    )
    parser.add_argument("--dense_haze_limit", type=int, default=0)
    parser.add_argument("--output_path", type=str, default=default_output)
    parser.add_argument("--ckpt_path", type=str, default=default_ckpt)
    parser.add_argument("--stage1_ckpt", type=str, default=default_stage1)
    parser.add_argument("--backbone", type=str, default="restormer")
    parser.add_argument("--backbone_dim", type=int, default=36)
    parser.add_argument("--stage1_backbone", type=str, default="restormer")
    parser.add_argument("--stage1_backbone_dim", type=int, default=16)
    parser.add_argument("--stage1_use_time", action="store_true")
    parser.add_argument("--no_ema_weights", action="store_true",
                        help="Use checkpoint network weights instead of EMA weights.")
    parser.add_argument("--no_save_results", action="store_true",
                        help="Compute metrics without saving restored images.")
    return parser.parse_args()


def main(set3=False):
    args = parse_args(set3=set3)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_device(args.cuda)
    print("CKPT name : {}".format(args.ckpt_path))
    net = UDBMV1Set2Model.load_from_checkpoint(
        args.ckpt_path,
        stage1_ckpt=args.stage1_ckpt,
        backbone_name=args.backbone,
        backbone_dim=args.backbone_dim,
        stage1_backbone_name=args.stage1_backbone,
        stage1_backbone_dim=args.stage1_backbone_dim,
        stage1_use_time=args.stage1_use_time,
    ).cuda()
    if not args.no_ema_weights and hasattr(net, "ema"):
        print("Loading EMA weights into main stage-2 model for testing.")
        net.net.load_state_dict(net.ema.ema_model.state_dict())
    net.eval()
    args.save_results = not args.no_save_results
    if args.save_results:
        os.makedirs(args.output_path, exist_ok=True)
    results = run_set2_eval(net, args)
    print_eval_summary(results)
    os.makedirs(args.output_path, exist_ok=True)
    with open(os.path.join(args.output_path, "metrics.json"), "w") as handle:
        json.dump({"method": "UDBM", "results": results, "checkpoint": args.ckpt_path}, handle, indent=2)


if __name__ == "__main__":
    main(set3=False)
