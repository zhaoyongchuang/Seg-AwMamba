"""Safely publish one finished PyTorch artifact to a new path."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def save_new(payload, path):
    path = Path(path)
    with TemporaryDirectory(prefix=".seg-awmamba-", dir=path.parent) as directory:
        temporary = Path(directory) / "artifact.pt"
        torch.save(payload, temporary)
        os.link(temporary, path)
