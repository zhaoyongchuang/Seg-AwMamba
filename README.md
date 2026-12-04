# Seg-AwMamba

Training and sliding-window ensemble evaluation for semi-supervised binary 3D medical image segmentation. The training and evaluation scripts read HDF5 volumes directly.

| Path | Purpose |
| --- | --- |
| `dual_fuzzy_semi.py` | Train both segmentation branches and their image-conditioned fuzzy critics. |
| `eval_3d_ensemble_fuzzy.py` | Load the two selected segmentation checkpoints, average their foreground probabilities, apply a 0.5 cutoff and keep the largest connected component. |
| `dataloader/` | Dataset readers, volume transforms and labeled/unlabeled batch sampler. |
| `networks/` | V-Net, the MambaSeg branches, model factory and DFCN. |
| `utils/` | Losses, schedules, segmentation metrics and sliding-window inference. |

## Data and training

The CUDA environment used for the example includes PyTorch, torchvision, MONAI, mamba-ssm (with Mamba and Mamba2), dynamic-network-architectures, tensorboardX, h5py, NumPy, SciPy, scikit-image, MedPy, nibabel and tqdm. The optional LA preprocessing script also uses pynrrd.

Set `SEG_AWMAMBA_DATA` to the parent of your dataset folders (default `../data`). For Hippocampus, provide `Hippocampus/train.txt`, `Hippocampus/test.txt` and `Hippocampus/Hippocampus_h5/hippocampus_<ID>.h5`. Preserve the IDs, including leading zeros. Each HDF5 contains an `image` volume and its binary foreground `label`. The first 11 of 110 training-list entries are labeled at 10%; the first 22 are labeled at 20%.

```sh
export SEG_AWMAMBA_DATA=/path/to/data
python dual_fuzzy_semi.py --dataset_name Hippocampus --percent 10 \
  --model1 vnet --model2 MambaSegV2 --gpu 0 --root_path ./runs
python eval_3d_ensemble_fuzzy.py --dataset_name Hippocampus --percent 10 \
  --model1 vnet --model2 MambaSegV2 --gpu 0 --root_path ./runs
```

Use the same branch arguments and output root for both commands. The evaluator reads `best_model_1_<model1>.pth` and `best_model_2_<model2>.pth` from `runs/seg_awmamba/Hippocampus_<model1>_<model2>_labelednum_10percent/`. These are saved separately when the corresponding branch improves at validation. The evaluator writes per-case volumes and reports Dice, Jaccard, HD95 and ASD.

## Network names and training variant

The default branch pair is V-Net and MambaSegV2 (`networks/mambaseg_v2.py`, formerly `mamba2seg.py`). The single-sequence MambaSeg branch with TAMC is in `networks/mambaseg.py` (formerly `segmambav2.py`). The factory also accepts the checkpoint names `Mamba2Seg` and `SegMambaV2`, respectively.

The training entry uses the image-conditioned DFCN in `networks/dfcn.py` (formerly `fuzzy_critic_light.py`). Each branch receives its peer's detached foreground probability as the target. Its own critic computes voxel memberships for four clusters. The pseudo-supervision term weights voxel-wise BCE by `exp(-5 * membership_entropy)` and averages over the patch. When the caller omits a disagreement map, the additive logit correction uses a unit multiplier. The training script uses continuous weights in this configuration. Checkpoints and patient data are supplied by the user.


| Manuscript term | Implementation |
|---|---|
| MambaSeg and 3D Aware Mamba Core (TAMC), Section III-B | `networks/mambaseg.py` uses `networks/tamc.py` in the deepest two encoder stages. Each TAMC scans one flattened volume in tensor order. The separate `MambaSegV2` branch uses a bidirectional Mamba2 block. |
| Deep Fuzzy-aware Critic Network (DFCN) | `networks/dfcn.py` contains the image-conditioned DFCN with voxel-wise fuzzy c-means memberships. |
| Thresholded Mask Loss (TML), Eq. (13) | The [voxel-wise TML example](https://github.com/zhaoyongchuang/Seg-AwMamba/blob/aed1f8b507415bb4fbfbfdeaaf776b30cec65f2f/utils/losses.py) applies the peer response threshold before reduction. The current training entry uses `entropy_weighted_peer_loss` with a continuous receiving-branch weight. The legacy `utils.losses.loss_mask` applies its mask after BCE reduction. |
