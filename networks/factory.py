"""Instantiate Seg-AwMamba components from a Python module selected by the caller."""

from importlib import import_module

from torch import nn

from .seg_awmamba import SegAwMamba


def _build(module, name, **kwargs):
    builder = getattr(module, name, None)
    if not callable(builder):
        raise ValueError(f"{module.__name__} must define {name}().")
    component = builder(**kwargs)
    if not isinstance(component, nn.Module):
        raise TypeError(f"{module.__name__}.{name}() must return a PyTorch module.")
    return component


def build_seg_awmamba(components, in_channels):
    module = import_module(components)
    return SegAwMamba(
        mambaseg=_build(module, "build_mambaseg", in_channels=in_channels),
        vnet=_build(module, "build_vnet", in_channels=in_channels),
    )


def build_dfcn_pair(components):
    module = import_module(components)
    return nn.ModuleList([_build(module, "build_dfcn") for _ in range(2)])
