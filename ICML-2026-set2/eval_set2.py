import os
import subprocess

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor
from tqdm import tqdm

from external_paths import add_external_paths


add_external_paths()
from utils.dataset_utils import DenoiseTestDataset, DerainDehazeDataset  # noqa: E402
from utils.image_io import save_image_tensor  # noqa: E402
from utils.val_utils import AverageMeter, compute_psnr_ssim  # noqa: E402


class DenseHazeTestDataset(torch.utils.data.Dataset):
    """Load paired Dense-Haze images from ``hazy`` and ``GT`` directories."""

    def __init__(self, data_root, limit=0):
        self.root = os.path.abspath(data_root)
        self.hazy_root = os.path.join(self.root, "hazy")
        self.gt_root = os.path.join(self.root, "GT")
        self.to_tensor = ToTensor()
        self.input_names = sorted(
            name
            for name in os.listdir(self.hazy_root)
            if name.lower().endswith(
                (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
            )
        )
        self.pairs = []
        for input_name in self.input_names:
            stem, _ = os.path.splitext(input_name)
            sample_id = stem[:-5] if stem.endswith("_hazy") else stem
            target_path = os.path.join(self.gt_root, sample_id + "_GT.png")
            if os.path.isfile(target_path):
                self.pairs.append((input_name, target_path))
        if limit > 0:
            self.pairs = self.pairs[:limit]
        if not self.pairs:
            raise FileNotFoundError(
                "No Dense-Haze pairs found under %s" % self.root
            )

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        input_name, target_path = self.pairs[index]
        input_path = os.path.join(self.hazy_root, input_name)
        degraded = self.to_tensor(Image.open(input_path).convert("RGB"))
        clean = self.to_tensor(Image.open(target_path).convert("RGB"))
        if degraded.shape != clean.shape:
            raise RuntimeError(
                "Dense-Haze shape mismatch for %s and %s: %s vs %s"
                % (input_path, target_path, tuple(degraded.shape), tuple(clean.shape))
            )
        return [os.path.splitext(input_name)[0]], degraded, clean


def test_denoise(net, testopt, dataset, sigma=15):
    save_results = getattr(testopt, "save_results", True)
    output_path = os.path.join(testopt.output_path, "denoise", str(sigma), "")
    if save_results:
        subprocess.check_output(["mkdir", "-p", output_path])
    dataset.set_sigma(sigma)
    testloader = DataLoader(dataset, batch_size=1, pin_memory=True, shuffle=False, num_workers=0)
    psnr = AverageMeter()
    ssim = AverageMeter()
    with torch.no_grad():
        for [clean_name], degrad_patch, clean_patch in tqdm(testloader):
            degrad_patch, clean_patch = degrad_patch.cuda(), clean_patch.cuda()
            restored = net.restore(degrad_patch)
            temp_psnr, temp_ssim, n = compute_psnr_ssim(restored, clean_patch)
            psnr.update(temp_psnr, n)
            ssim.update(temp_ssim, n)
            if save_results:
                save_image_tensor(restored, output_path + clean_name[0] + ".png")
    print("Denoise sigma=%d: psnr: %.2f, ssim: %.4f" % (sigma, psnr.avg, ssim.avg))
    return {"task": "denoise", "name": "denoise_%d" % sigma, "psnr": psnr.avg, "ssim": ssim.avg}


def test_task(net, testopt, dataset, task="derain", output_subdir=None):
    output_subdir = output_subdir or task
    output_path = os.path.join(testopt.output_path, output_subdir, "")
    save_results = getattr(testopt, "save_results", True)
    if save_results:
        subprocess.check_output(["mkdir", "-p", output_path])
    if hasattr(dataset, "set_dataset"):
        dataset.set_dataset(task)
    testloader = DataLoader(dataset, batch_size=1, pin_memory=True, shuffle=False, num_workers=0)
    psnr = AverageMeter()
    ssim = AverageMeter()
    with torch.no_grad():
        for [degraded_name], degrad_patch, clean_patch in tqdm(testloader):
            degrad_patch, clean_patch = degrad_patch.cuda(), clean_patch.cuda()
            restored = net.restore(degrad_patch)
            temp_psnr, temp_ssim, n = compute_psnr_ssim(restored, clean_patch)
            psnr.update(temp_psnr, n)
            ssim.update(temp_ssim, n)
            if save_results:
                save_image_tensor(restored, output_path + degraded_name[0] + ".png")
    print("%s: PSNR: %.2f, SSIM: %.4f" % (task, psnr.avg, ssim.avg))
    return {"task": task, "name": task, "psnr": psnr.avg, "ssim": ssim.avg}


def test_dense_haze(net, testopt, dataset):
    save_results = getattr(testopt, "save_results", True)
    output_path = os.path.join(testopt.output_path, "dense_haze", "")
    if save_results:
        subprocess.check_output(["mkdir", "-p", output_path])
    testloader = DataLoader(
        dataset, batch_size=1, pin_memory=True, shuffle=False, num_workers=0
    )
    psnr = AverageMeter()
    ssim = AverageMeter()
    with torch.no_grad():
        for [degraded_name], degrad_patch, clean_patch in tqdm(testloader):
            degrad_patch, clean_patch = degrad_patch.cuda(), clean_patch.cuda()
            _, _, height, width = degrad_patch.shape
            pad_height = (16 - height % 16) % 16
            pad_width = (16 - width % 16) % 16
            padded = F.pad(
                degrad_patch,
                (0, pad_width, 0, pad_height),
                mode="reflect",
            )
            restored = net.restore(padded)[..., :height, :width]
            temp_psnr, temp_ssim, n = compute_psnr_ssim(restored, clean_patch)
            psnr.update(temp_psnr, n)
            ssim.update(temp_ssim, n)
            if save_results:
                save_image_tensor(restored, output_path + degraded_name[0] + ".png")
    print("dense_haze: PSNR: %.2f, SSIM: %.4f" % (psnr.avg, ssim.avg))
    return {
        "task": "dense_haze",
        "name": "dense_haze",
        "count": psnr.count,
        "psnr": psnr.avg,
        "ssim": ssim.avg,
    }


def print_eval_summary(results):
    if not results:
        print("No evaluation results collected.")
        return

    print("\n" + "#" * 30)
    print("FINAL SUMMARY REPORT")
    print("#" * 30)
    for item in results:
        print("%s: PSNR: %.2f, SSIM: %.4f" % (item["name"], item["psnr"], item["ssim"]))

    psnr_values = [item["psnr"] for item in results]
    ssim_values = [item["ssim"] for item in results]
    print("-" * 30)
    print("Average: PSNR: %.2f, SSIM: %.4f" % (float(np.mean(psnr_values)), float(np.mean(ssim_values))))
    rounded_psnr_values = [round(float(item["psnr"]), 2) for item in results]
    rounded_ssim_values = [round(float(item["ssim"]), 3) for item in results]
    print(
        "Average after rounding: PSNR: %.2f, SSIM: %.3f"
        % (float(np.mean(rounded_psnr_values)), float(np.mean(rounded_ssim_values)))
    )

    filtered_results = [item for item in results if item["name"] not in {"denoise_15", "denoise_50"}]
    if filtered_results:
        filtered_psnr = [item["psnr"] for item in filtered_results]
        filtered_ssim = [item["ssim"] for item in filtered_results]
        print(
            "Average excl. denoise_15/50: PSNR: %.2f, SSIM: %.4f"
            % (float(np.mean(filtered_psnr)), float(np.mean(filtered_ssim)))
        )
        rounded_filtered_psnr = [round(float(item["psnr"]), 2) for item in filtered_results]
        rounded_filtered_ssim = [round(float(item["ssim"]), 3) for item in filtered_results]
        print(
            "Average excl. denoise_15/50 after rounding: PSNR: %.2f, SSIM: %.3f"
            % (float(np.mean(rounded_filtered_psnr)), float(np.mean(rounded_filtered_ssim)))
        )


def run_set2_eval(net, testopt):
    results = []
    if testopt.mode == 7:
        print("Start testing Dense-Haze...")
        dense_haze_set = DenseHazeTestDataset(
            testopt.dense_haze_path,
            limit=getattr(testopt, "dense_haze_limit", 0),
        )
        results.append(test_dense_haze(net, testopt, dense_haze_set))
        return results

    denoise_splits = ["bsd68/"]
    derain_splits = [
        split if split.endswith("/") else split + "/"
        for split in getattr(testopt, "derain_splits", ["Rain100L"])
    ]
    deblur_splits = ["gopro/"]
    enhance_splits = [getattr(testopt, "enhance_split", "lol/")]

    denoise_tests = []
    denoise_base_path = testopt.denoise_path
    for split in denoise_splits:
        testopt.denoise_path = os.path.join(denoise_base_path, split)
        denoise_tests.append(DenoiseTestDataset(testopt))

    if testopt.mode in (0, 5, 6):
        for testset, name in zip(denoise_tests, denoise_splits):
            print("Start {} denoise testing...".format(name))
            for sigma in getattr(testopt, "denoise_sigmas", (15, 25, 50)):
                results.append(test_denoise(net, testopt, testset, sigma=sigma))

    if testopt.mode in (1, 5, 6):
        derain_base_path = testopt.derain_path
        for name in derain_splits:
            split_name = name.strip("/")
            print("Start testing {} rain streak removal...".format(split_name))
            testopt.derain_path = os.path.join(derain_base_path, name)
            derain_set = DerainDehazeDataset(testopt, addnoise=False, sigma=55, task="derain")
            output_subdir = "derain" if len(derain_splits) == 1 else "derain_%s" % split_name
            result = test_task(
                net,
                testopt,
                derain_set,
                task="derain",
                output_subdir=output_subdir,
            )
            result["name"] = "derain/%s" % split_name
            results.append(result)

    if testopt.mode in (2, 5, 6):
        print("Start testing SOTS...")
        dehaze_base_path = testopt.dehaze_path
        testopt.dehaze_path = os.path.join(dehaze_base_path, "")
        dehaze_set = DerainDehazeDataset(testopt, addnoise=False, sigma=15, task="dehaze")
        results.append(test_task(net, testopt, dehaze_set, task="dehaze"))

    if testopt.mode in (3, 6):
        deblur_base_path = testopt.gopro_path
        for name in deblur_splits:
            print("Start testing GOPRO...")
            testopt.gopro_path = os.path.join(deblur_base_path, name)
            deblur_set = DerainDehazeDataset(testopt, addnoise=False, sigma=55, task="deblur")
            result = test_task(net, testopt, deblur_set, task="deblur")
            result["name"] = "deblur/%s" % name.strip("/")
            results.append(result)

    if testopt.mode in (4, 6):
        enhance_base_path = testopt.enhance_path
        for name in enhance_splits:
            print("Start testing LOL...")
            testopt.enhance_path = os.path.join(enhance_base_path, name)
            enhance_set = DerainDehazeDataset(testopt, addnoise=False, sigma=55, task="enhance")
            result = test_task(net, testopt, enhance_set, task="enhance")
            result["name"] = "enhance/%s" % name.strip("/")
            results.append(result)

    return results
