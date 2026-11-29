"""Small convolutional modules for exercising the command-line interfaces."""

from torch import nn


def _conv(in_channels, width):
    return nn.Sequential(nn.Conv3d(in_channels, width, 3, padding=1), nn.ReLU(),
                         nn.Conv3d(width, 1, 1))


def build_mambaseg(in_channels):
    return _conv(in_channels, 4)


def build_vnet(in_channels):
    return _conv(in_channels, 6)


def build_dfcn():
    return _conv(1, 3)
