"""Compatibility imports for the Seg-AwMamba objectives."""

from utils.losses import (
    l_adv_g,
    l_adv_sup,
    l_adv_unsup,
    l_c,
    l_ce,
    l_dice,
    l_fuzzy_c,
    l_m,
    l_seg,
    l_sup,
    l_u,
)

__all__ = [
    "l_adv_g", "l_adv_sup", "l_adv_unsup", "l_c", "l_ce", "l_dice",
    "l_fuzzy_c", "l_m", "l_seg", "l_sup", "l_u",
]
