import argparse
import os

_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument(
    "--cuda_visible_devices",
    type=str,
    default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3"),
)
_pre_parser.add_argument("--master_port", type=str, default="29517")
_pre_args, _ = _pre_parser.parse_known_args()
if _pre_args.cuda_visible_devices:
    os.environ["CUDA_VISIBLE_DEVICES"] = _pre_args.cuda_visible_devices
if _pre_args.master_port:
    os.environ["MASTER_PORT"] = _pre_args.master_port

from udbm_v1_train_common import main


if __name__ == "__main__":
    main(set3=False)
