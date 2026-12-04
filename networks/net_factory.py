"""Construct the segmentation branches used by the training and evaluation entries."""
from .mambaseg import MambaSeg
from .mambaseg_v2 import MambaSegV2
from .vnet import VNet


def net_factory(net_type, in_chns=1, class_num=1, mode="train"):
    if net_type in ("vnet", "VNet"):
        model = VNet(n_channels=in_chns, n_classes=class_num, normalization="batchnorm", has_dropout=(mode=="train"))
    elif net_type in ("MambaSegV2", "Mamba2Seg"):
        model = MambaSegV2(in_chans=in_chns, out_chans=class_num)
    elif net_type in ("MambaSeg", "SegMambaV2"):
        model = MambaSeg(in_chans=in_chns, out_chans=class_num)
    else:
        raise ValueError(f"Unsupported segmentation branch: {net_type}")
    return model.cuda()
