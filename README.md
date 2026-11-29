# Seg-AwMamba

Seg-AwMamba is a semi-supervised framework for binary 3D medical image segmentation. Its MambaSeg and V-Net branches exchange soft foreground targets on unlabeled patches. During training, a Deep Fuzzy-aware Critic Network (DFCN) scores each branch's prediction. At inference, the model averages the two foreground probability maps.

This PyTorch package implements the segmentation and critic objectives, their alternating update, and two-branch inference. Pass the MambaSeg branch with its 3D Aware Mamba Core (TAMC), the V-Net branch, and their associated critics to the training interface.

## Run a CPU example

With Python 3.9+ and PyTorch 2.0+ installed, run from the repository root:

```sh
python -m pip install -e .
python -m examples.smoke
python -m unittest discover -s tests
```

The example runs one optimizer step on labeled and unlabeled synthetic volumes using small convolutional modules, prints each branch's losses, and computes an ensemble prediction.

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

## Connect model components

```python
from seg_awmamba import ObjectiveWeights, SegAwMamba, consistency_ramp, training_step

model = SegAwMamba(mambaseg, vnet)
critics = (dfcn_mambaseg, dfcn_vnet)
# seg_optimizer owns both branches; critic_optimizer owns both critics.
weights = ObjectiveWeights(lambda_u=consistency_ramp(epoch, ramp_epochs))
terms = training_step(model, critics, seg_optimizer, critic_optimizer,
                      images_l, labels_l, images_u, weights)
```

- Both branches accept images shaped `[B,C,D,H,W]` and return one foreground logit per voxel. Labeled masks use `[B,1,D,H,W]` with values 0 and 1. The labeled and unlabeled batches may have different batch sizes and must share the same patch dimensions.
- A prediction-input DFCN accepts a single-channel mask or foreground probability map. It returns voxel logits, optionally wrapped in `DFCNOutput(logits, memberships)`. Set a nonzero `lambda_f` only for a critic that exposes differentiable memberships shaped `[B,K,D,H,W]`.
- In the segmentation update the critic parameters and running statistics are fixed while the generator loss differentiates through the critic input. In the critic update both segmentation predictions are detached.
- Call `model.eval()` and run `model(images)` under `torch.inference_mode()` to obtain the ensemble foreground probability map. The inference model stores only the segmentation branches.
