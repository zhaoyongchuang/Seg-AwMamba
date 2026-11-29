"""Load preprocessed 3D tensors and manifests."""

import csv
from pathlib import Path

import torch
from torch.utils.data import Dataset


def load_image(path):
    image = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(image, torch.Tensor) or image.ndim != 4
            or image.numel() == 0 or image.is_complex()):
        raise ValueError(f"{path} must contain an image tensor shaped [C,D,H,W].")
    image = image.float()
    if not torch.isfinite(image).all():
        raise ValueError(f"Non-finite voxel values in {path}.")
    return image


class VolumeDataset(Dataset):
    """Read an image column and, for labeled data, a mask column from a CSV."""

    def __init__(self, manifest, *, labeled):
        manifest = Path(manifest)
        fields = ("image", "mask") if labeled else ("image",)
        with manifest.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not set(fields).issubset(reader.fieldnames or ()):
                raise ValueError(f"{manifest} requires CSV columns {', '.join(fields)}.")
            self.paths = []
            for row in reader:
                values = [(row[field] or "").strip() for field in fields]
                if not all(values):
                    raise ValueError(f"Missing path in {manifest} at line {reader.line_num}.")
                self.paths.append(tuple(manifest.parent / value for value in values))
        if not self.paths:
            raise ValueError(f"{manifest} contains no samples.")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image_path, *mask_paths = self.paths[index]
        image = load_image(image_path)
        sample = {"image": image}
        if mask_paths:
            mask = torch.load(mask_paths[0], map_location="cpu", weights_only=True)
            if (not isinstance(mask, torch.Tensor)
                    or mask.shape != (1, *image.shape[1:])
                    or mask.is_complex() or not ((mask == 0) | (mask == 1)).all()):
                raise ValueError(f"{mask_paths[0]} must contain a binary mask shaped [1,D,H,W].")
            sample["mask"] = mask.float()
        return sample
