"""Binary foreground objectives for Seg-AwMamba. Segmentation and critic inputs are logits."""

import torch
from torch.nn import functional as F


def _voxel_bce(logits, target):
    return F.binary_cross_entropy_with_logits(logits, target.to(logits), reduction="none")


def l_ce(logits, target):
    """Voxel-wise binary cross-entropy on the labeled patch."""
    return _voxel_bce(logits, target).mean()


def _accumulation_tensor(tensor):
    if tensor.dtype in (torch.float16, torch.bfloat16):
        return tensor.float()
    return tensor


def l_dice(logits, target):
    """Mean foreground soft Dice loss, with one Dice value per volume."""
    p = _accumulation_tensor(logits).sigmoid().flatten(1)
    y = target.to(p).flatten(1)
    intersection = (p * y).sum(1)
    return (1 - (2 * intersection + 1e-6) / (p.sum(1) + y.sum(1) + 1e-6)).mean()


def l_sup(logits, target):
    return l_ce(logits, target) + l_dice(logits, target)


def l_u(logits, peer_probability):
    """Cross-model consistency, evaluated for the receiving branch."""
    return _voxel_bce(logits, peer_probability.detach()).mean()


def l_m(logits, peer_probability, peer_response, t_m=0.2):
    """TML. Gate voxel-wise BCE and average over all voxels in the patch."""
    if peer_response.shape != logits.shape or not 0 <= t_m <= 1:
        raise ValueError("The response must match the receiving logits and t_m must be in [0, 1].")
    gate = peer_response.detach() > t_m
    return (_voxel_bce(logits, peer_probability.detach()) * gate).mean()


def l_seg(supervised, consistency, masked, adversarial, *, lambda_s, lambda_u, lambda_adv):
    return lambda_s * supervised + lambda_u * (consistency + masked) + lambda_adv * adversarial


def _spatial_sum(loss):
    # The adversarial expressions sum over spatial sites and average over samples.
    return _accumulation_tensor(loss).flatten(1).sum(1).mean()


def l_adv_g(unlabeled_logits):
    return _spatial_sum(F.softplus(-unlabeled_logits))


def l_adv_sup(reference_logits, labeled_prediction_logits):
    return _spatial_sum(F.softplus(-reference_logits)) + _spatial_sum(F.softplus(labeled_prediction_logits))


def l_adv_unsup(unlabeled_prediction_logits):
    return _spatial_sum(F.softplus(unlabeled_prediction_logits))


def l_fuzzy_c(memberships):
    """Entropy averaged over volumes and voxels. Prototype index is dimension 1."""
    if memberships.ndim != 5 or memberships.shape[1] < 2:
        raise ValueError("Expected memberships with shape [B, K, D, H, W] and K >= 2.")
    # Promote low precision to keep the stabilized log finite at zero membership.
    u = memberships if memberships.dtype == torch.float64 else memberships.float()
    return -(u * u.clamp_min(1e-8).log()).sum(1).mean()


def l_c(adversarial_sup, adversarial_unsup, memberships=None, *, lambda_f=0.0):
    total = adversarial_sup + adversarial_unsup
    if lambda_f == 0:
        return total
    if memberships is None or not memberships.requires_grad:
        raise ValueError("A nonzero lambda_f requires differentiable voxel-wise memberships.")
    return total + lambda_f * l_fuzzy_c(memberships)
