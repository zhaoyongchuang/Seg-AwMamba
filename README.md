# Seg-AwMamba

Seg-AwMamba is a semi-supervised framework for binary 3D medical image segmentation. Its MambaSeg and V-Net branches exchange soft foreground targets on unlabeled patches. During training, a Deep Fuzzy-aware Critic Network (DFCN) scores each branch's prediction. At inference, the model averages the two foreground probability maps.

## Project layout

| Path | Role |
| --- | --- |
| `dataloader/` | Load labeled and unlabeled preprocessed 3D patches. |
| `networks/` | Seg-AwMamba model, MambaSeg (including TAMC), V-Net, and the prediction-input DFCN. |
| `utils/` | Paper objectives, alternating optimization, and checkpoint utilities. |
| `train_seg_awmamba.py` | Train both branches and their critics. Save the segmentation weights for inference. |
| `predict_seg_awmamba.py` | Load the trained segmentation branches and average their foreground probabilities. |

## CPU example

With Python 3.9+ and PyTorch 2.0+ installed, run from the repository root.

```sh
python -m pip install -e .
python -m examples.smoke
python -m unittest discover -s tests
```

The example uses small convolutional modules and synthetic labeled and unlabeled patches. It exercises both entry points, including writing a checkpoint and loading it for prediction.

## Train and predict

Prepare two CSV files. The labeled CSV has `image,mask` columns. The unlabeled CSV has an `image` column. Paths can be absolute or relative to the CSV. Each image is a preprocessed PyTorch tensor saved with `torch.save`, shaped `[C,D,H,W]`. Each mask is a binary tensor shaped `[1,D,H,W]`. The two training streams use the same channel count and patch dimensions.

```sh
python train_seg_awmamba.py --labeled labeled.csv --unlabeled unlabeled.csv \
  --components networks.example_components --steps 2 --checkpoint seg_awmamba.pt

python predict_seg_awmamba.py --image case.pt --checkpoint seg_awmamba.pt \
  --components networks.example_components --output case_probability.pt
```

Prediction saves a foreground probability tensor shaped `[1,D,H,W]`. Select a custom component module with `--components` and use the same module for training and prediction. Both commands accept `--device` and `--help`.

## Paper components on CUDA

Use `networks.paper_components` to train or predict with the archived MambaSeg and V-Net branches and the two-cluster prediction-input DFCN. The public training entry uses the voxel-wise masked objective described below. The critic broadcasts a hard cluster assignment per sample and uses the default `--lambda-f 0`. The component names correspond to the paper and preserve the parameter keys of these archived networks.

The checked environment uses PyTorch 2.2.0, MONAI 1.4.0, mamba-ssm 2.2.4 and dynamic-network-architectures 0.4.2. Install the CUDA build of mamba-ssm for your PyTorch environment. Preprocess patches to spatial dimensions divisible by 16 with more than one spatial site in the deepest feature map. For example, use `64 × 64 × 64` patches.

```sh
python train_seg_awmamba.py --components networks.paper_components --device cuda \
  --labeled labeled.csv --unlabeled unlabeled.csv --steps 15000 --batch-size 2 --checkpoint model.pt
python predict_seg_awmamba.py --components networks.paper_components --device cuda \
  --image case.pt --checkpoint model.pt --output probability.pt
```

## Objectives

| Paper notation | Python function | Definition |
| --- | --- | --- |
| $L_{ce}$, $L_{dice}$, $L_{sup}$ | `l_ce`, `l_dice`, `l_sup` | Binary cross-entropy plus foreground soft Dice on labeled volumes. |
| $L_u$ | `l_u` | Cross-entropy to the detached soft prediction of the peer branch. Each branch acts as receiver once. |
| $L_m$ (TML) | `l_m` | Multiply voxel-wise BCE by the peer gate and average over the full patch. |
| $L_{\mathrm{adv},G}$ | `l_adv_g` | Encourage the critic to classify the segmentation prediction as a reference mask. |
| $L_{\mathrm{seg}}$ | `l_seg` | Combine the supervised, consistency, masked and adversarial generator terms. |
| $L_{\mathrm{adv\_sup}}$, $L_{\mathrm{adv\_unsup}}$ | `l_adv_sup`, `l_adv_unsup` | Critic discrimination losses on reference masks and detached labeled/unlabeled predictions. |
| $L_{\mathrm{fuzzy},c}$ | `l_fuzzy_c` | Entropy of continuous prototype memberships, averaged over voxels and samples. |
| $L_c$ | `l_c` | Sum the two critic discrimination terms and the weighted membership entropy. |

For TML, the peer provides two separate tensors. Its segmentation probability provides the soft BCE target. Its post-sigmoid critic response determines which voxels pass the strict threshold $Z>T_m$ (default 0.2). At zero retention, TML and its gradient are zero. The adversarial terms sum over spatial sites and average over samples. The example reports the sum of the weighted terms for each branch.

## Component interface

A component module provides three PyTorch builders.

- `build_mambaseg(in_channels)` returns the MambaSeg branch with its 3D Aware Mamba Core (TAMC).
- `build_vnet(in_channels)` returns the V-Net branch. Both branches map `[B,C,D,H,W]` images to `[B,1,D,H,W]` foreground logits.
- `build_dfcn()` returns a Deep Fuzzy-aware Critic Network (DFCN). Each call creates a separate module that scores a single-channel mask or foreground probability map. Return voxel logits or `DFCNOutput(logits, memberships)` from `networks.seg_awmamba`. The optional entropy loss accepts differentiable memberships shaped `[B,K,D,H,W]`.

The segmentation update holds the critics fixed while the generator loss differentiates through their inputs. The critic update uses detached segmentation predictions. Inference loads only the two segmentation branches.
