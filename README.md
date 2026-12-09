# Seg-AwMamba

Seg-AwMamba pairs V-Net and MambaSeg for semi-supervised binary 3D medical image segmentation. Two image-conditioned critics guide training on unlabeled volumes.

## Method

| Module | Role |
| --- | --- |
| **V-Net** | The convolutional branch extracts local volumetric features. |
| **MambaSeg** | The state-space branch uses the **3D Aware Mamba Core (TAMC)** in the two deepest encoder stages. Each TAMC scans a flattened 3D feature map once in tensor order to model long-range spatial relationships. |
| **Deep Fuzzy-aware Critic Network (DFCN)** | Each critic uses the input image and its branch's prediction to estimate voxel-wise memberships over four learnable cluster centers. It combines spatial features with detached memberships to produce an additive logit correction. Membership entropy supplies weights for unlabeled supervision. |
| **Weighted peer supervision** | Each segmenter learns from the other branch's detached foreground probabilities. The released training entry weights voxel-wise BCE by `exp(-5 * H)` and averages over the patch. Here `H` is the receiving branch critic's detached membership entropy. |

The weighted peer-supervision objective in Eq. (13) also covers Thresholded Mask Loss (TML), which selects voxels using the peer critic response. See the [voxel-wise TML example](https://github.com/zhaoyongchuang/Seg-AwMamba/blob/aed1f8b507415bb4fbfbfdeaaf776b30cec65f2f/utils/losses.py#L39-L44).

## Repository layout

| Path | Contents |
| --- | --- |
| `dataloader/` | HDF5 datasets, transforms and labeled/unlabeled sampling |
| `networks/` | V-Net, MambaSeg, TAMC and DFCN |
| `utils/` | Losses, schedules, metrics and sliding-window inference |
| `dual_fuzzy_semi.py` | Training |
| `eval_3d_ensemble_fuzzy.py` | Ensemble evaluation |

## Data and usage

The CUDA environment used for the example includes PyTorch, torchvision, MONAI, mamba-ssm (with Mamba and Mamba2), dynamic-network-architectures, tensorboardX, h5py, NumPy, SciPy, scikit-image, MedPy, nibabel and tqdm. The optional LA preprocessing script also uses pynrrd.

Set `SEG_AWMAMBA_DATA` to the parent of your dataset folders (default `../data`). For Hippocampus, provide `Hippocampus/train.txt`, `Hippocampus/test.txt` and `Hippocampus/Hippocampus_h5/hippocampus_<ID>.h5`. Preserve the IDs, including leading zeros. Each HDF5 file contains an `image` volume and its binary foreground `label`. The first 11 of 110 training-list entries are labeled at 10%. The first 22 are labeled at 20%.

```sh
export SEG_AWMAMBA_DATA=/path/to/data
python dual_fuzzy_semi.py --dataset_name Hippocampus --percent 10 \
  --model1 vnet --model2 MambaSeg --gpu 0 --root_path ./runs
python eval_3d_ensemble_fuzzy.py --dataset_name Hippocampus --percent 10 \
  --model1 vnet --model2 MambaSeg --gpu 0 --root_path ./runs
```

Use the same branch arguments and output root for training and evaluation. For existing checkpoints, use the branch arguments from the original training run. The example reads `best_model_1_vnet.pth` and `best_model_2_MambaSeg.pth` from `runs/seg_awmamba/Hippocampus_vnet_MambaSeg_labelednum_10percent/`.

Evaluation averages the two sliding-window foreground probability maps, thresholds the result at 0.5 and retains the largest connected component. It writes per-case volumes and reports Dice, Jaccard, HD95 and ASD.
