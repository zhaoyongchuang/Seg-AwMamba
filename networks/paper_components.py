"""Build the two segmentation branches and the prediction-input critic."""

from .dfcn import DFCN
from .mambaseg import MambaSeg
from .vnet import VNet


def build_mambaseg(in_channels):
    return MambaSeg(in_chans=in_channels, out_chans=1)


def build_vnet(in_channels):
    return VNet(n_channels=in_channels, n_classes=1, normalization="batchnorm", has_dropout=True)


def build_dfcn():
    return DFCN(num_clusters=2)
