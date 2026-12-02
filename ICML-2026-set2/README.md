# AIO Set2 UDBM

This directory is a standalone release of the UDBM Stage-2 restoration
method. It contains the training and testing entrypoints and the local model
and dataset dependencies. The large pretrained checkpoints are distributed
separately; see the root repository README for the download links and expected
`weights/` layout.

## Task Settings

| Name | Degradation families | Stage-2 checkpoint |
|---|---|---|
| Set5 | Denoise, derain, dehaze, deblur, enhancement | `weights/set5/stage2_final.ckpt` |
| Set3 | Denoise, derain, dehaze | `weights/set3/stage2_final.ckpt` |

Each setting requires a matching frozen Stage-1 checkpoint under
`weights/<setting>/stage1_final.ckpt` after the external weight archive is
extracted.

## Method

UDBM uses a single bridge between the degraded image and the clean target.
The Stage-2 input is the six-channel tensor `[x_input, x_t]`, where `x_t` is
sampled with the uncertainty-aware bridge schedule. The implementation keeps
the original AIO training protocol:

- Restormer Stage-2 backbone, dimension 36.
- Restormer Stage-1 backbone, dimension 16.
- AdamW with learning rate `2e-4`.
- Linear warmup plus cosine annealing scheduler.
- EMA with decay `0.999`.
- Combined L1 and FFT loss, with FFT loss weight `0.1`.
- Stage-2 timestep range `0,...,999`.

The Stage-1 model is frozen during Stage-2 training. The final checkpoints
store EMA weights and are loaded by the test scripts by default.

## Installation

Use a Python environment with PyTorch and the packages listed in
`requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

The original experiments were run with the `fcl` environment and CUDA. The
checkpoint files are large; use Git LFS when publishing them to GitHub:

```bash
git lfs install
git lfs track "weights/**/*.ckpt"
git add .gitattributes weights
```

## Dataset Layout

Set the dataset root with `UDBM_V1_DATA_ROOT`. The expected layout is:

```text
<data_root>/
  Train/
    Denoise/
    Derain/
    Dehaze/
    Deblur/blur/
    Deblur/sharp/
    Enhance/low/
    Enhance/gt/
  Test/
    denoise/bsd68/
    derain/Rain100L/
    dehaze/
    deblur/gopro/
    enhance/lol/
```

The release includes the filename lists required by the AIO training loader
under `data_dir/`. If the dataset is stored elsewhere, set for example:

```bash
export UDBM_V1_DATA_ROOT=./datasets/all_in_one_set2
```

## Training

Training is Stage-2 training initialized from the included Stage-1 checkpoint.
The default output is written to `checkpoints/set5/` or `checkpoints/set3/`.

### Set5

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python train_stage2_udbmv1.py \
  --cuda_visible_devices 0,1,2,3 \
  --master_port 29517 \
  --devices 4 \
  --epochs 150
```

### Set3

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python train_stage2_udbmv1_set3.py \
  --cuda_visible_devices 0,1,2,3 \
  --master_port 29518 \
  --devices 4 \
  --epochs 150
```

Useful overrides include:

```text
--batch_size 8 --accumulate_grad_batches 1 --num_workers 8
--backbone restormer --backbone_dim 36
--loss_type fft --fft_loss_weight 0.1
--ckpt_dir ./checkpoints
```

For a one-GPU smoke test, use `--devices 1 --strategy auto` and a small
`--epochs` value. Training uses the same model and schedule as the released
checkpoints; changing the backbone or loss settings makes a new experiment.

## Testing

Testing follows the original Set2 evaluation protocol and writes per-task
PSNR/SSIM plus the aggregate report to `metrics.json`. By default, restored
images are saved. Add `--no_save_results` to compute metrics only.

### Set5

```bash
CUDA_VISIBLE_DEVICES=0 python test_stage2_udbmv1.py \
  --cuda 0 \
  --no_save_results
```

The default Set5 test mode evaluates all included task families. To evaluate
only selected task groups, use `--mode`:

```text
0 = denoise, 1 = derain, 2 = dehaze, 3 = deblur,
4 = enhancement, 5 = denoise+derain+dehaze, 6 = all
```

### Set3

```bash
CUDA_VISIBLE_DEVICES=0 python test_stage2_udbmv1_set3.py \
  --cuda 0 \
  --no_save_results
```

The Set3 entrypoint defaults to mode `5`, which evaluates denoising, deraining,
and dehazing. To use custom checkpoints:

```bash
python test_stage2_udbmv1.py \
  --ckpt_path ./weights/set5/stage2_final.ckpt \
  --stage1_ckpt ./weights/set5/stage1_final.ckpt \
  --output_path ./results \
  --no_save_results
```

EMA weights are used by default. Add `--no_ema_weights` only when evaluating a
checkpoint's online Stage-2 network instead of its saved EMA network.

## Repository Structure

```text
set2/
  train_stage2_udbmv1.py
  train_stage2_udbmv1_set3.py
  test_stage2_udbmv1.py
  test_stage2_udbmv1_set3.py
  udbm_v1_models.py
  udbm_v1_train_common.py
  lightning_models.py
  eval_set2.py
  schedules.py
  models/
  utils/
  data_dir/
  weights/set5/
  weights/set3/
```

## Reproducibility Notes

The test entrypoints seed NumPy and PyTorch with `0`. The reported results are
computed image-by-image and then averaged over each selected task split. The
release does not include training images or generated test images.

## License and Citation

Add the project license and the final paper citation before publishing this
directory as a public GitHub repository.
