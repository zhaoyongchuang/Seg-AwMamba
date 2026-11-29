"""Train Seg-AwMamba on labeled and unlabeled preprocessed 3D patches."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataloader import VolumeDataset
from networks.factory import build_dfcn_pair, build_seg_awmamba
from utils.checkpoint import save_new
from utils.training import ObjectiveWeights, consistency_ramp, training_step


def _batches(loader):
    while True:
        yield from loader


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled", type=Path, required=True, help="CSV with image and mask columns")
    parser.add_argument("--unlabeled", type=Path, required=True, help="CSV with an image column")
    parser.add_argument("--components", required=True, help="Importable component factory module")
    parser.add_argument("--checkpoint", type=Path, required=True, help="New output checkpoint path")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--seg-lr", type=float, default=0.01)
    parser.add_argument("--critic-lr", type=float, default=0.0001)
    parser.add_argument("--lambda-s", type=float, default=1.0)
    parser.add_argument("--lambda-u", type=float, default=1.0)
    parser.add_argument("--lambda-adv", type=float, default=0.01)
    parser.add_argument("--lambda-f", type=float, default=0.0)
    parser.add_argument("--t-m", type=float, default=0.2)
    parser.add_argument("--ramp-steps", type=int, default=0)
    args = parser.parse_args(argv)
    if min(args.steps, args.batch_size) < 1 or args.ramp_steps < 0:
        parser.error("steps and batch size must be positive and ramp steps must be nonnegative")
    if not 0 <= args.t_m <= 1:
        parser.error("t-m must be in [0,1]")
    if args.checkpoint.exists() or not args.checkpoint.parent.is_dir():
        parser.error("checkpoint must be a new path in an existing directory")

    torch.manual_seed(args.seed)
    labeled = VolumeDataset(args.labeled, labeled=True)
    unlabeled = VolumeDataset(args.unlabeled, labeled=False)
    in_channels = labeled[0]["image"].shape[0]
    model = build_seg_awmamba(args.components, in_channels).to(args.device).train()
    critics = build_dfcn_pair(args.components).to(args.device).train()
    seg_optimizer = torch.optim.SGD(model.parameters(), lr=args.seg_lr)
    critic_optimizer = torch.optim.AdamW(critics.parameters(), lr=args.critic_lr)
    weights = ObjectiveWeights(args.lambda_s, args.lambda_u, args.lambda_adv, args.lambda_f, args.t_m)
    labeled_batches = _batches(DataLoader(labeled, batch_size=args.batch_size, shuffle=True))
    unlabeled_batches = _batches(DataLoader(unlabeled, batch_size=args.batch_size, shuffle=True))

    for step in range(1, args.steps + 1):
        batch_l = next(labeled_batches)
        batch_u = next(unlabeled_batches)
        terms = training_step(
            model, critics, seg_optimizer, critic_optimizer,
            batch_l["image"].to(args.device), batch_l["mask"].to(args.device),
            batch_u["image"].to(args.device),
            replace(weights, lambda_u=args.lambda_u * consistency_ramp(step, args.ramp_steps)),
        )
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(json.dumps({"step": step, "mambaseg": terms[0], "vnet": terms[1]}), flush=True)

    save_new({
        "format_version": 1,
        "architecture": "Seg-AwMamba",
        "components": args.components,
        "in_channels": in_channels,
        "segmentation": model.state_dict(),
        "steps": args.steps,
    }, args.checkpoint)


if __name__ == "__main__":
    main()
