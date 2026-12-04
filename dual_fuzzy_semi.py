#!/usr/bin/env python3
# train_fuzzy.py
# Integrated training script: original train.txt + fuzzy critic + fuzzy losses
# Save as train_fuzzy.py and run similarly to original.

from utils.paths import data_path
import argparse
import gc
import logging
import os
import sys
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
from dataloader.dataset import *
# from networks.critic import Discriminator, FuzzyClusteringEncoder
from networks.net_factory import net_factory
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from utils import ramps, losses, test_patch
from utils.losses import loss_diff1, loss_mask, loss_diff2, disc_loss, gen_loss

def get_current_consistency_weight(epoch):
    return args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)

parser = argparse.ArgumentParser()
parser.add_argument('--dataset_name', type=str, default='Hippocampus', help='dataset_name')
parser.add_argument('--root_path', type=str, default='./', help='Name of Dataset')
parser.add_argument('--exp', type=str, default='dualfuzzy', help='exp_name')
parser.add_argument('--model1', type=str, default='vnet', help='model1_name')
parser.add_argument('--model2', type=str, default='MambaSegV2', help='model2_name')
parser.add_argument('--max_iteration', type=int, default=15000, help='maximum iteration to train')
parser.add_argument('--labeled_bs', type=int, default=2, help='batch_size of labeled data per gpu')
parser.add_argument('--batch_size', type=int, default=4, help='batch_size of  data per gpu')
parser.add_argument('--base_lr', type=float, default=0.01, help='maximum epoch number to train')
parser.add_argument('--deterministic', type=int, default=1, help='whether use training')
parser.add_argument('--percent', type=str, default='10', help='trained samples percent')
parser.add_argument('--seed', type=int, default='1337', help='random seed')
parser.add_argument('--consistency', type=float, default=1.0, help='consistency_weight')
parser.add_argument('--consistency_rampup', type=float, default=40.0, help='consistency_rampup')
parser.add_argument('--lamda', type=float, default=1.0, help='weight to balance all losses')
parser.add_argument('--mu', type=float, default=0.01, help='weight to balance generator adversarial loss')
parser.add_argument('--t_m', type=float, default=0.2, help='mask threashold')
parser.add_argument('--gpu', type=str, default='1', help='GPU to use')
parser.add_argument('--critic', type=str, default='fuzzy-light', choices=['fuzzy-light'], help='image-conditioned DFCN')
parser.add_argument('--critic_warmup_iters', type=int, default=20,
    help='iterations to warm up critics using only labeled data'
)
args = parser.parse_args()

# Snapshot path
snapshot_path = os.path.join(args.root_path, "seg_awmamba") + "/{}_{}_{}_labelednum_{}percent/".format(
    args.dataset_name, args.model1, args.model2, args.percent)

# ---------------------------
# Dataset-specific settings
# ---------------------------
num_classes = 2
if args.dataset_name == "LA":
    patch_size = (80,112,112)
    args.root_path = data_path('LA')
    max_samples = 80
    labelnum = 8 if args.percent == '10' else 16
elif args.dataset_name == "Pancreas_CT":
    patch_size = (96,96,96)
    args.root_path = data_path('Pancreas')
    max_samples = 62
    labelnum = 6 if args.percent == '10' else 12
elif args.dataset_name == "Knee":
    patch_size = (96,96,96)
    args.root_path = data_path('Knee/cropped_h5/')
    max_samples = 40
    labelnum = 4 if args.percent == '10' else 8
elif args.dataset_name == "BraTS2019":
    patch_size = (96,96,96)
    args.root_path = data_path('BraTS2019')
    max_samples = 250
    labelnum = 25 if args.percent == '10' else 50
elif args.dataset_name == "Hippocampus":
    patch_size = (64,64,64)
    args.root_path = data_path('Hippocampus/Hippocampus_h5')
    max_samples = 110

    if args.percent == '10' :
        labelnum = 11
    else:
        labelnum = 22


train_data_path = args.root_path
labeled_bs = args.labeled_bs
max_iterations = args.max_iteration
base_lr = args.base_lr
base_factor = 8
args.critic_warmup_iters = int(base_factor * (max_samples / labelnum))
args.critic_warmup_iters = min(args.critic_warmup_iters, 120)  # 一个上限



# GPU
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

# Deterministic
if args.deterministic:
    cudnn.benchmark = False
    cudnn.deterministic = True
    torch.manual_seed(int(args.seed))
    torch.cuda.manual_seed(int(args.seed))
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))

# ---------------------------
# Fuzzy loss utilities (inserted)
# ---------------------------
import torch.nn.functional as F

def compute_fuzzy_entropy_loss(H_vox):
    return torch.mean(H_vox)

# def compute_soft_mask_from_H(H_vox):
#     flat = H_vox.view(H_vox.size(0), -1)
#     minv = flat.min(dim=1, keepdim=True)[0].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
#     maxv = flat.max(dim=1, keepdim=True)[0].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
#     H_norm = (H_vox - minv) / (maxv - minv + 1e-12)
#     w = 1.0 - H_norm
#     return w
# def compute_soft_mask_from_H(H_vox, alpha=2.0):

#     w = torch.sigmoid(-alpha * (H_vox - H_vox.mean()))
#     return w
# def compute_soft_mask_from_H(H_vox, alpha=1.0):
#     # high entropy → low weight
#     w = torch.exp(-alpha * H_vox)
#     return w

# def compute_soft_mask_from_H(H, alpha=3.0):
#     return 1 / (1 + H * alpha)
def compute_soft_mask_from_H(H_vox, alpha=5.0):
    # H_vox 范围通常在 0 ~ ln(K) 之间 (K=4时 max~1.38)
    # alpha=5.0 可以让高熵区域权重迅速衰减
    return torch.exp(-alpha * H_vox)

def fuzzy_pseudo_supervision_loss(pred_prob, pseudo_label, weight_map):
    bce = F.binary_cross_entropy(pred_prob, pseudo_label, reduction='none')
    weighted = bce * weight_map
    return weighted.mean()

def adversarial_fuzzy_loss(soft_map, pred_prob, weight_map=None):
    mse = (soft_map - pred_prob) ** 2
    if weight_map is not None:
        mse = mse * weight_map
    return mse.mean()

def similarity_fuzziness_regularization(features, sample_size=1024):
    B, C, D, H, W = features.shape
    Nvox_total = B * D * H * W
    feats_flat = features.permute(0,2,3,4,1).contiguous().view(Nvox_total, C)
    if Nvox_total <= sample_size:
        sampled = feats_flat
    else:
        idx = torch.randperm(Nvox_total, device=features.device)[:sample_size]
        sampled = feats_flat[idx]
    sampled = F.normalize(sampled, p=2, dim=1)
    sim_mat = torch.matmul(sampled, sampled.t())
    S = sim_mat.shape[0]
    if S <= 1:
        return torch.tensor(0.0, device=features.device)
    mask = ~torch.eye(S, dtype=torch.bool, device=features.device)
    sim_vals = sim_mat[mask].view(S, S-1)
    term = sim_vals * (1.0 - sim_vals)
    return term.mean()

import math

def rampup_weight(epoch, max_epoch=100, max_val=1.0, smooth=False):
    """Return a scalar in [0,max_val] that grows from 0->max_val over max_epoch.
       If smooth True uses cubic smooth polynomial ramp; else exponential ramp."""
    if epoch < 0:
        return 0.0
    if epoch >= max_epoch:
        return float(max_val)
    x = float(epoch) / float(max_epoch)
    if smooth:
        return float(max_val) * (3 * x * x - 2 * x * x * x)
    else:
        return float(max_val) * math.exp(-5.0 * (1.0 - x) * (1.0 - x))

unsup_rampup_epoch = 100
lambda_unsup_final = 1.0
lambda_adv_final = 0.5

def compute_fuzzy_rank_weight(H_vox, keep_ratio=0.5, r1=0.3, r2=0.7, eps=1e-12):
    """
    H_vox: (B,1,D,H,W) fuzzy entropy per voxel (higher = more uncertain)
    keep_ratio: fraction of voxels to mark as top confident (soft used in combination)
    Returns: weight_map (B,1,D,H,W) float in (0,1]
    Implementation: three-level soft weighting with small smoothing.
    """
    B, C, D, H, W = H_vox.shape
    flat = H_vox.view(B, -1)  # (B, N)
    N = flat.shape[1]

    sorted_vals, indices = torch.sort(flat, dim=1)  # ascending: low entropy (confident) first
    weight_flat = torch.zeros_like(flat)

    # three-tier assignment: confident / moderate / uncertain
    for b in range(B):
        idx = indices[b]
        k1 = int(N * r1)
        k2 = int(N * r2)
        # avoid empty bins
        k1 = max(1, k1)
        k2 = max(k1+1, k2)
        weight_flat[b, idx[:k1]] = 1.0      # most confident
        weight_flat[b, idx[k1:k2]] = 0.5    # moderate
        weight_flat[b, idx[k2:]] = 0.15     # uncertain

    weight_map = weight_flat.view(B, 1, D, H, W)

    # blend with keep_ratio to allow controlling strictness:
    # keep_ratio will increase the top-k region effective size (soft)
    if keep_ratio != 0.5:
        k_keep = int(N * keep_ratio)
        # produce binary top-k mask
        topk_mask = torch.zeros_like(flat)
        for b in range(B):
            topk_idx = indices[b, :k_keep]
            topk_mask[b, topk_idx] = 1.0
        topk_mask = topk_mask.view(B,1,D,H,W)
        weight_map = 0.8 * weight_map + 0.2 * topk_mask

    # small floor to avoid zero gradients and extremely weak supervision
    weight_map = weight_map.clamp(min=0.05, max=1.0)

    return weight_map

# Hyperparameters for fuzzy losses
lambda_fe = 0.02
lambda_advf = 0.01
lambda_sim = 0.01
sample_size_sim = 1024

# ---------------------------
# Prepare dataset and dataloader
# ---------------------------
if not os.path.exists(snapshot_path):
    os.makedirs(snapshot_path)

logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                    format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
logging.info(str(args))

# Instantiate models
model_1 = net_factory(args.model1, in_chns=1, class_num=num_classes - 1, mode="train")
model_2 = net_factory(args.model2, in_chns=1, class_num=num_classes - 1, mode="train")

model_1 = model_1.cuda()
model_2 = model_2.cuda()


if args.critic == 'fuzzy-light':
    # If you implemented FuzzyCritic in networks/fuzzy_critic.py, uncomment and use it.
    from networks.dfcn import DFCN
    critic_1 = DFCN(in_channels=2, feat_channels=32, num_clusters=4).cuda()
    critic_2 = DFCN(in_channels=2, feat_channels=32, num_clusters=4).cuda()


if args.dataset_name == "LA":
    db_train = LAHeart(base_dir=train_data_path, split='train', transform=transforms.Compose([RandomRotFlip(), RandomCrop(patch_size), ToTensor()]))
elif args.dataset_name == "Pancreas_CT":
    db_train = Pancreas(base_dir=train_data_path, split='train', transform=transforms.Compose([RandomRotFlip(), RandomCrop(patch_size),ToTensor()]))
elif args.dataset_name == "Knee":
    db_train = Knee(base_dir=train_data_path, split='train', transform=transforms.Compose([RandomRotFlip(), RandomCrop(patch_size), RandomPerturbation(mu=0, sigma=0.1), ToTensor()]))
elif args.dataset_name == "BraTS2019":
    db_train = BraTS(base_dir=train_data_path, split='train', transform=transforms.Compose([RandomRotFlip(), RandomCrop(patch_size), RandomPerturbation(mu=0, sigma=0.1), ToTensor()]))
elif args.dataset_name == "Hippocampus":
    db_train = Hippocampus(base_dir=train_data_path, split='train', transform=transforms.Compose([RandomRotFlip(), RandomCrop(patch_size), ToTensor()]))

labeled_idxs = list(range(labelnum))
unlabeled_idxs = list(range(labelnum, max_samples))
batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, args.batch_size, args.batch_size - labeled_bs)

def worker_init_fn(worker_id):
    random.seed(int(args.seed) + worker_id)

trainloader = DataLoader(db_train, batch_sampler=batch_sampler, num_workers=16, pin_memory=True, worker_init_fn=worker_init_fn)

# Optimizers
optimizer_1 = optim.SGD(model_1.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
optimizer_2 = optim.SGD(model_2.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
dis_optimizer_1 = torch.optim.AdamW(critic_1.parameters(), lr=1e-4)
dis_optimizer_2 = torch.optim.AdamW(critic_2.parameters(), lr=1e-4)

writer = SummaryWriter(snapshot_path + '/log')
logging.info("{} itertations per epoch".format(len(trainloader)))
dice_loss = losses.dice_loss
iter_num = 0
best_dice_1 = 0
best_dice_2 = 0
max_epoch = max_iterations // len(trainloader) + 1
lr_ = base_lr

CE = torch.nn.BCELoss()
iterator = tqdm(range(max_epoch), ncols=50)

scheduler_1 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_1, T_max=max_epoch)
scheduler_2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_2, T_max=max_epoch)
c_scheduler_1 = torch.optim.lr_scheduler.CosineAnnealingLR(dis_optimizer_1, T_max=max_epoch)
c_scheduler_2 = torch.optim.lr_scheduler.CosineAnnealingLR(dis_optimizer_2, T_max=max_epoch)


# ---------------------------
# Training loop (Fixed & Enhanced)
# ---------------------------
for epoch_num in iterator:
    for i_batch, sampled_batch in enumerate(trainloader):
        model_1.train()
        model_2.train()

        volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
        volume_batch = volume_batch.cuda()
        label_batch = label_batch.cuda()

        # split labeled / unlabeled
        labeled_gt_set = label_batch[:labeled_bs, ...]
        labeled_set = volume_batch[:labeled_bs, ...]
        unlabeled_set = volume_batch[labeled_bs:, ...]

        # 2. Forward Pass (Segmentation Models)
        # outputs: logits (not yet sigmoid)
        l_outputs_np_1 = model_1(labeled_set)
        u_outputs_np_1 = model_1(unlabeled_set)
        l_outputs_np_2 = model_2(labeled_set)
        u_outputs_np_2 = model_2(unlabeled_set)

        # Full-batch predictions for critic / losses
        y_all_logits_1 = model_1(volume_batch)
        y_all_logits_2 = model_2(volume_batch)

        # Convert to probabilities
        y_prob_1 = torch.sigmoid(l_outputs_np_1)
        y_prob_2 = torch.sigmoid(l_outputs_np_2)

        y_sig_1_u = torch.sigmoid(u_outputs_np_1)
        y_sig_2_u = torch.sigmoid(u_outputs_np_2)

        y_all_1 = torch.sigmoid(y_all_logits_1)
        y_all_2 = torch.sigmoid(y_all_logits_2)

        # 3. Supervised Losses
        loss_seg_1 = CE(y_prob_1.squeeze(1), labeled_gt_set.float())
        loss_seg_dice_1 = dice_loss(y_prob_1[:, 0, :, :, :], labeled_gt_set == 1)
        loss_sup_1 = args.lamda * (loss_seg_dice_1 + loss_seg_1)

        loss_seg_2 = CE(y_prob_2.squeeze(1), labeled_gt_set.float())
        loss_seg_dice_2 = dice_loss(y_prob_2[:, 0, :, :, :], labeled_gt_set == 1)
        loss_sup_2 = args.lamda * (loss_seg_dice_2 + loss_seg_2)

        # Global Iteration Update
        iter_num += 1
        consistency_weight = get_current_consistency_weight(iter_num)

        # 4. Consistency Losses
        loss_dif_1 = loss_diff1(y_sig_1_u, y_sig_2_u)
        loss_dif_2 = loss_diff2(y_sig_1_u, y_sig_2_u)

        # ============ CRITIC INFERENCE (No Grad) ============
        # We need critic outputs to guide the segmentation models.
        # Inputs: Original Image + Prediction Probability
        with torch.no_grad():
            # !!! 关键修复：critic 的第二个输入必须是 logits，而不是概率
            soft_map_all_1, U_3d_all_1, H_vox_all_1, feats_all_1 = critic_1(volume_batch, y_all_logits_1)
            soft_map_all_2, U_3d_all_2, H_vox_all_2, feats_all_2 = critic_2(volume_batch, y_all_logits_2)

            # Build pseudo labels for unlabeled portion (Cross-Supervision)
            pseudo_unlabeled_for_1 = u_outputs_np_2.detach().sigmoid()
            pseudo_unlabeled_for_2 = u_outputs_np_1.detach().sigmoid()

            # Compute fuzzy entropy loss terms (detached)
            loss_fuzzy_entropy_1 = compute_fuzzy_entropy_loss(H_vox_all_1.detach())
            loss_fuzzy_entropy_2 = compute_fuzzy_entropy_loss(H_vox_all_2.detach())

            # Generate Weight Maps (using Soft Mask strategy for stability)
            # Alpha=5.0 forces sharp drop-off for high entropy areas
            weight_map_1 = compute_soft_mask_from_H(H_vox_all_1.detach(), alpha=5.0)
            weight_map_2 = compute_soft_mask_from_H(H_vox_all_2.detach(), alpha=5.0)

            # --- DEBUG LOGGING (Very Important for Diagnosis) ---
            try:
                # Monitor if soft_map is collapsing (std dev should not be 0)
                writer.add_scalar('debug_critic/soft_map1_mean', soft_map_all_1.mean().item(), iter_num)
                writer.add_scalar('debug_critic/soft_map1_std', soft_map_all_1.std().item(), iter_num)
                # Monitor entropy (should go down over time)
                writer.add_scalar('debug_critic/H_vox1_mean', H_vox_all_1.mean().item(), iter_num)
                # Monitor weight map (should not be all 0 or all 1)
                writer.add_scalar('debug_critic/weight_map1_mean', weight_map_1.mean().item(), iter_num)
            except Exception:
                pass

        # Align weight maps to unlabeled portion
        weight_unlabeled_1 = weight_map_1[labeled_bs:] if weight_map_1.shape[0] >= labeled_bs else weight_map_1
        weight_unlabeled_2 = weight_map_2[labeled_bs:] if weight_map_2.shape[0] >= labeled_bs else weight_map_2

        # 5. Unsupervised / Fuzzy Losses

        # A. Fuzzy Pseudo Supervision (Weighted BCE)
        loss_pseudo_1 = fuzzy_pseudo_supervision_loss(y_sig_1_u, pseudo_unlabeled_for_1, weight_unlabeled_1)
        loss_pseudo_2 = fuzzy_pseudo_supervision_loss(y_sig_2_u, pseudo_unlabeled_for_2, weight_unlabeled_2)

        # B. Adversarial Fuzzy Loss
        loss_adv_fuzzy_gen_1 = adversarial_fuzzy_loss(soft_map_all_1.detach(), y_all_1, weight_map_1.detach())
        loss_adv_fuzzy_gen_2 = adversarial_fuzzy_loss(soft_map_all_2.detach(), y_all_2, weight_map_2.detach())

        # C. Similarity Regularization
        loss_sim_fuzzy_1 = similarity_fuzziness_regularization(feats_all_1.detach(), sample_size=sample_size_sim)
        loss_sim_fuzzy_2 = similarity_fuzziness_regularization(feats_all_2.detach(), sample_size=sample_size_sim)

        # Ramp-up weights
        lambda_u = rampup_weight(epoch_num, max_epoch=unsup_rampup_epoch, max_val=lambda_unsup_final, smooth=False)
        lambda_adv = rampup_weight(epoch_num, max_epoch=unsup_rampup_epoch, max_val=lambda_adv_final, smooth=False)

        # Total Unsupervised Loss
        loss_unsup_1 = (
            lambda_u * (loss_dif_1 + loss_pseudo_1)             # Consistency
            + lambda_adv * (args.mu * loss_adv_fuzzy_gen_1)     # Adversarial Alignment
            + lambda_fe * loss_fuzzy_entropy_1                  # Entropy Reg
            + lambda_sim * loss_sim_fuzzy_1                     # Similarity Reg
        )

        loss_unsup_2 = (
            lambda_u * (loss_dif_2 + loss_pseudo_2)
            + lambda_adv * (args.mu * loss_adv_fuzzy_gen_2)
            + lambda_fe * loss_fuzzy_entropy_2
            + lambda_sim * loss_sim_fuzzy_2
        )

        # 6. Backward Pass (Segmentation Models)
        loss_1 = loss_sup_1 + consistency_weight * loss_unsup_1
        loss_2 = loss_sup_2 + consistency_weight * loss_unsup_2

        optimizer_1.zero_grad()
        loss_1.backward()
        optimizer_1.step()

        optimizer_2.zero_grad()
        loss_2.backward()
        optimizer_2.step()

        # Log Gradient Norms
        def compute_grad_norm(params):
            total = 0.0
            for p in params:
                if p.grad is not None:
                    total += (p.grad.detach() ** 2).sum().item()
            return (total ** 0.5) if total > 0 else 0.0

        try:
            writer.add_scalar('grad/norm_model1', compute_grad_norm(model_1.parameters()), iter_num)
            writer.add_scalar('grad/norm_model2', compute_grad_norm(model_2.parameters()), iter_num)
        except Exception:
            pass

        logging.info('M1 iter %d : loss: %.3f, sup: %.3f, unsup: %.3f' % (iter_num, loss_1.item(), loss_sup_1.item(), loss_unsup_1.item()))
        logging.info('M2 iter %d : loss: %.3f, sup: %.3f, unsup: %.3f' % (iter_num, loss_2.item(), loss_sup_2.item(), loss_unsup_2.item()))

        # ---------------------------
        # Train Critics (Discriminators)
        # ---------------------------
        # Detach inputs to stop gradient flow back to segmentation models
        y_all_1_detached = y_all_1.detach()
        y_all_2_detached = y_all_2.detach()
        volume_detached = volume_batch.detach()

        # --- Critic 1 Training ---
        dis_optimizer_1.zero_grad()
        if epoch_num < args.critic_warmup_iters:

            # --- WARM-UP PHASE ---
            labeled_img_in = volume_detached[:labeled_bs]
            # !!! 修复：warmup 阶段也必须传 logits 给 critic
            # labeled_pred_in = l_outputs_np_1[:labeled_bs].detach()
            labeled_pred_in = l_outputs_np_1[:labeled_bs].detach()
            target_soft_labeled = labeled_gt_set.unsqueeze(1).float()

            # --- Critic forward ---
            soft_c1, U_c1, H_c1, feats_c1 = critic_1(
                labeled_img_in,
                labeled_pred_in,
                warmup=True          # ★ Freeze FCM centers
            )

            # --- Fuzzy confidence mask: higher entropy → lower weight ---
            conf_mask = torch.exp(-H_c1.detach())
            conf_mask = (conf_mask - conf_mask.min()) / (conf_mask.max() - conf_mask.min() + 1e-8)

            # --- Loss ---
            # Critic does not learn to "predict GT", but "learn boundary smoothing"
            loss_rec = F.mse_loss(soft_c1 * conf_mask, target_soft_labeled * conf_mask)

            loss_reg = 0.1 * compute_fuzzy_entropy_loss(H_c1)

            loss_critic_1 = loss_rec + loss_reg
        else:
            soft_c1, U_c1, H_c1, feats_c1 = critic_1(
                volume_detached,
                # !!! 修复：传 logits（而不是概率）
                y_all_logits_1.detach(),
                warmup=False
            )

            # Full target map
            target_soft_map_1 = torch.zeros_like(soft_c1)

            # --- Labeled region supervised directly ---
            target_soft_map_1[:labeled_bs] = labeled_gt_set.unsqueeze(1).float()

            # --- Unlabeled region supervised by model2 pseudo labels ---
            target_soft_map_1[labeled_bs:] = pseudo_unlabeled_for_1.detach()


            # --- Fuzzy confidence mask (entropy → reliability) ---
            conf_mask = torch.exp(-H_c1.detach())
            conf_mask = (conf_mask - conf_mask.min()) / (conf_mask.max() - conf_mask.min() + 1e-8)

            # --- Main critic loss ---
            # NOTE: critic learns “correction”, not full reconstruction
            loss_rec = F.mse_loss(soft_c1 * conf_mask, target_soft_map_1 * conf_mask)

            # --- Regularization ---
            loss_reg = 0.1 * compute_fuzzy_entropy_loss(H_c1)

            loss_critic_1 = loss_rec + loss_reg

        loss_critic_1.backward()
        dis_optimizer_1.step()

        # --- Critic 2 Training ---
        dis_optimizer_2.zero_grad()
        if epoch_num < args.critic_warmup_iters:
            # === Warm-up Phase for Critic 2 ===
            labeled_img_in = volume_detached[:labeled_bs]
            # !!! 修复：传 logits
            labeled_pred_in = l_outputs_np_2[:labeled_bs].detach()
            target_soft_labeled = labeled_gt_set.unsqueeze(1).float()

            # Forward critic (freeze cluster center)
            soft_c2, U_c2, H_c2, feats_c2 = critic_2(
                labeled_img_in,
                labeled_pred_in,
                warmup=True
            )

            # --- Fuzzy confidence mask ---
            conf_mask = torch.exp(-H_c2.detach())
            conf_mask = (conf_mask - conf_mask.min()) / (conf_mask.max() - conf_mask.min() + 1e-8)

            # --- Loss: focus on correct boundaries ---
            loss_rec = F.mse_loss(soft_c2 * conf_mask, target_soft_labeled * conf_mask)
            loss_reg = 0.1 * compute_fuzzy_entropy_loss(H_c2)

            loss_critic_2 = loss_rec + loss_reg
        else:
            # === Normal Phase for Critic 2 ===
            soft_c2, U_c2, H_c2, feats_c2 = critic_2(
                volume_detached,
                # !!! 修复：传 logits
                y_all_logits_2.detach(),
                warmup=False
            )

            # --- Create target map for Critic 2 ---
            target_soft_map_2 = torch.zeros_like(soft_c2)

            # supervised region
            target_soft_map_2[:labeled_bs] = labeled_gt_set.unsqueeze(1).float()

            # pseudo supervised region (from model1)
            target_soft_map_2[labeled_bs:] = pseudo_unlabeled_for_2.detach()

            # --- Fuzzy confidence mask ---
            conf_mask = torch.exp(-H_c2.detach())
            conf_mask = (conf_mask - conf_mask.min()) / (conf_mask.max() - conf_mask.min() + 1e-8)

            # --- Critic Loss ---
            loss_rec = F.mse_loss(soft_c2 * conf_mask, target_soft_map_2 * conf_mask)
            loss_reg = 0.1 * compute_fuzzy_entropy_loss(H_c2)

            loss_critic_2 = loss_rec + loss_reg
        loss_critic_2.backward()
        dis_optimizer_2.step()

        # Log Critic Losses
        writer.add_scalar('loss/loss_critic1', loss_critic_1.item(), iter_num)
        writer.add_scalar('loss/loss_critic2', loss_critic_2.item(), iter_num)

        # Housekeeping
        del loss_1, loss_2, loss_sup_1, loss_sup_2, loss_unsup_1, loss_unsup_2
        del loss_dif_1, loss_dif_2, loss_seg_1, loss_seg_2
        gc.collect()

        # ---------------------------
        # Evaluation & Checkpointing
        # ---------------------------
        if iter_num >= 500 and iter_num % 100 == 0:
            # Model 1 Evaluation
            model_1.eval()
            if args.dataset_name == "LA":
                dice_sample_1 = test_patch.var_all_case(model_1, num_classes=num_classes, patch_size=patch_size, stride_xy=18, stride_z=4, dataset_name='LA')
            elif args.dataset_name == "Pancreas_CT":
                dice_sample_1 = test_patch.var_all_case(model_1, num_classes=num_classes, patch_size=patch_size, stride_xy=16, stride_z=16, dataset_name='Pancreas_CT')
            elif args.dataset_name == "Knee":
                dice_sample_1 = test_patch.var_all_case(model_1, num_classes=num_classes, patch_size=patch_size, stride_xy=18, stride_z=4, dataset_name='Knee')
            elif args.dataset_name == "BraTS2019":
                dice_sample_1 = test_patch.var_all_case(model_1, num_classes=num_classes, patch_size=patch_size, stride_xy=16, stride_z=16, dataset_name='BraTS2019')
            elif args.dataset_name == "Hippocampus":
                dice_sample_1 = test_patch.var_all_case(model_1, num_classes=num_classes, patch_size=patch_size, stride_xy=16, stride_z=16, dataset_name='Hippocampus')

            if dice_sample_1 > best_dice_1:
                best_dice_1 = dice_sample_1
                save_best_path = os.path.join(snapshot_path, 'best_model_1_{}.pth'.format(args.model1))
                torch.save(model_1.state_dict(), save_best_path)

            writer.add_scalar('Var_dice1/Dice', dice_sample_1, iter_num)
            writer.add_scalar('Var_dice1/Best_dice', best_dice_1, iter_num)
            model_1.train()

            # Model 2 Evaluation
            model_2.eval()
            if args.dataset_name == "LA":
                dice_sample_2 = test_patch.var_all_case(model_2, num_classes=num_classes, patch_size=patch_size, stride_xy=18, stride_z=4, dataset_name='LA')
            elif args.dataset_name == "Pancreas_CT":
                dice_sample_2 = test_patch.var_all_case(model_2, num_classes=num_classes, patch_size=patch_size, stride_xy=16, stride_z=16, dataset_name='Pancreas_CT')
            elif args.dataset_name == "Knee":
                dice_sample_2 = test_patch.var_all_case(model_2, num_classes=num_classes, patch_size=patch_size, stride_xy=18, stride_z=4, dataset_name='Knee')
            elif args.dataset_name == "BraTS2019":
                dice_sample_2 = test_patch.var_all_case(model_2, num_classes=num_classes, patch_size=patch_size, stride_xy=16, stride_z=16, dataset_name='BraTS2019')
            elif args.dataset_name == "Hippocampus":
                dice_sample_2 = test_patch.var_all_case(model_2, num_classes=num_classes, patch_size=patch_size, stride_xy=16, stride_z=16, dataset_name='Hippocampus')

            if dice_sample_2 > best_dice_2:
                best_dice_2 = dice_sample_2
                save_best_path = os.path.join(snapshot_path, 'best_model_2_{}.pth'.format(args.model2))
                torch.save(model_2.state_dict(), save_best_path)

            writer.add_scalar('Var_dice2/Dice', dice_sample_2, iter_num)
            writer.add_scalar('Var_dice2/Best_dice', best_dice_2, iter_num)
            model_2.train()

        # Termination Check
        if iter_num >= max_iterations:
            save_mode_path_1 = os.path.join(snapshot_path, 'm1_iter_' + str(iter_num) + '.pth')
            torch.save(model_1.state_dict(), save_mode_path_1)
            logging.info("save model 1 to {}".format(save_mode_path_1))

            save_mode_path_2 = os.path.join(snapshot_path, 'm2_iter_' + str(iter_num) + '.pth')
            torch.save(model_2.state_dict(), save_mode_path_2)
            logging.info("save model 2 to {}".format(save_mode_path_2))
            break

    # Scheduler Step
    if scheduler_1 is not None: scheduler_1.step()
    if scheduler_2 is not None: scheduler_2.step()
    if c_scheduler_1 is not None: c_scheduler_1.step()
    if c_scheduler_2 is not None: c_scheduler_2.step()

    if iter_num >= max_iterations:
        iterator.close()
        break
writer.close()
