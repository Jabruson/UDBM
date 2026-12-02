# Set2 Weight Manifest

The four files below are packaged in the external `set2_weights.zip` archive;
they are intentionally excluded from the GitHub repository because of their
size. Extract the archive into this `set2/` directory before testing.

| Release path | Source path | Role |
|---|---|---|
| `weights/set5/stage1_final.ckpt` | `udbm_set2_restormer_s1_dim16_fft/last.ckpt` | Frozen Stage-1 model for Set5 |
| `weights/set5/stage2_final.ckpt` | `udbm_set2_restormer_v1_s2_fft_s1_16/last.ckpt` | UDBM Stage-2 model for Set5 |
| `weights/set3/stage1_final.ckpt` | `udbm_set2_restormer_s1_dim16_fft_set3/last.ckpt` | Frozen Stage-1 model for Set3 |
| `weights/set3/stage2_final.ckpt` | `udbm_set2_restormer_v1_s2_fft_s1_16_set3/last.ckpt` | UDBM Stage-2 model for Set3 |

The Set5 Stage-2 checkpoint was saved at epoch `149`, global step `745500`.
The Set3 Stage-2 checkpoint was saved at epoch `119`, global step `520560`.
Both Stage-2 checkpoints contain the EMA network used by the default test
entrypoints.
