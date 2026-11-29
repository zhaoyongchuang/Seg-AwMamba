"""Predict a foreground probability map with a Seg-AwMamba checkpoint."""

import argparse
from pathlib import Path

import torch

from dataloader import load_image
from networks.factory import build_seg_awmamba
from utils.checkpoint import save_new


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Input [C,D,H,W] tensor")
    parser.add_argument("--components", required=True, help="Importable component factory module")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output [1,D,H,W] tensor path")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("output must be a new path in an existing directory")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1
            or checkpoint.get("architecture") != "Seg-AwMamba"):
        parser.error("expected a version 1 Seg-AwMamba checkpoint")
    if args.components != checkpoint["components"]:
        parser.error("components must match the module selected for training")
    image = load_image(args.image)
    if image.shape[0] != checkpoint["in_channels"]:
        parser.error("image channel count must match the training checkpoint")

    model = build_seg_awmamba(args.components, checkpoint["in_channels"])
    model.load_state_dict(checkpoint["segmentation"], strict=True)
    model.to(args.device).eval()
    with torch.inference_mode():
        probability = model(image.unsqueeze(0).to(args.device))[0].cpu()
    save_new(probability, args.output)
    print(f"Saved foreground probabilities {tuple(probability.shape)} to {args.output}")


if __name__ == "__main__":
    main()
