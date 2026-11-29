"""One alternating update with the two segmentation branches and their DFCNs."""

from contextlib import contextmanager
from dataclasses import dataclass
from math import exp

import torch

from . import losses
from networks.seg_awmamba import DFCNOutput


@dataclass(frozen=True)
class ObjectiveWeights:
    lambda_s: float = 1.0
    lambda_u: float = 1.0
    lambda_adv: float = 0.01
    lambda_f: float = 0.0
    t_m: float = 0.2


def consistency_ramp(position, length):
    """Multiplier for lambda_u. Supply position and length in the same units."""
    if length < 0 or position < 0:
        raise ValueError("Ramp length and position must be nonnegative.")
    if length == 0:
        return 1.0
    return exp(-5 * (1 - min(position / length, 1.0)) ** 2)


@contextmanager
def _fixed_critics(critics):
    parameters = [p for critic in critics for p in critic.parameters()]
    gradients = [p.requires_grad for p in parameters]
    modes = [(module, module.training) for critic in critics for module in critic.modules()]
    try:
        for critic in critics:
            critic.eval().requires_grad_(False)
        yield
    finally:
        for parameter, flag in zip(parameters, gradients):
            parameter.requires_grad_(flag)
        for module, mode in modes:
            module.training = mode


def _score(critic, mask):
    output = critic(mask)
    if isinstance(output, torch.Tensor):
        output = DFCNOutput(output)
    if not isinstance(output, DFCNOutput) or output.logits.shape != mask.shape:
        raise ValueError("A DFCN must return one critic logit per input voxel.")
    return output


def training_step(model, critics, seg_optimizer, critic_optimizer, images_l, labels_l,
                  images_u, weights=ObjectiveWeights()):
    """Update the segmentors, then update both critics on detached predictions.

    Set model and critics to training mode before calling. lambda_u is the
    effective weight at this step. Both optimizers must own disjoint parameters.
    """
    if len(critics) != 2 or critics[0] is critics[1]:
        raise ValueError("Supply two independent DFCNs in branch order.")
    if images_l.size(0) == 0 or images_u.size(0) == 0:
        raise ValueError("Each update needs labeled and unlabeled samples.")
    n = images_l.size(0)
    logits = model.branch_logits(torch.cat((images_l, images_u)))
    labeled = [v[:n] for v in logits]
    unlabeled = [v[n:] for v in logits]
    target = labels_l.to(labeled[0])
    if target.shape != labeled[0].shape:
        raise ValueError("Labeled masks must have shape [B,1,D,H,W].")
    probs = [v.sigmoid() for v in unlabeled]
    seg_optimizer.zero_grad(set_to_none=True)
    critic_optimizer.zero_grad(set_to_none=True)
    terms = []

    with _fixed_critics(critics):
        scores = [_score(c, p).logits for c, p in zip(critics, probs)]
        for i, peer in [(0, 1), (1, 0)]:
            sup = losses.l_sup(labeled[i], target)
            u = losses.l_u(unlabeled[i], probs[peer])
            m = losses.l_m(unlabeled[i], probs[peer], scores[peer].sigmoid(), weights.t_m)
            g = losses.l_adv_g(scores[i])
            seg = losses.l_seg(sup, u, m, g, lambda_s=weights.lambda_s,
                               lambda_u=weights.lambda_u, lambda_adv=weights.lambda_adv)
            terms.append(dict(l_sup=sup, l_u=u, l_m=m, l_adv_g=g, l_seg=seg))
        sum(t["l_seg"] for t in terms).backward()

    for i, critic in enumerate(critics):
        reference = _score(critic, target)
        predicted_l = _score(critic, labeled[i].detach().sigmoid())
        predicted_u = _score(critic, probs[i].detach())
        adv_sup = losses.l_adv_sup(reference.logits, predicted_l.logits)
        adv_unsup = losses.l_adv_unsup(predicted_u.logits)
        c = losses.l_c(adv_sup, adv_unsup, predicted_u.memberships, lambda_f=weights.lambda_f)
        terms[i].update(l_adv_sup=adv_sup, l_adv_unsup=adv_unsup, l_c=c)
    sum(t["l_c"] for t in terms).backward()
    seg_optimizer.step()
    critic_optimizer.step()
    return [{k: v.detach().item() for k, v in term.items()} for term in terms]
