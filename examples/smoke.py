"""Run both Seg-AwMamba entry points on synthetic 3D patches."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from predict_seg_awmamba import main as predict
from train_seg_awmamba import main as train


def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    with TemporaryDirectory(prefix="seg-awmamba-example-") as directory:
        root = Path(directory)
        labeled, unlabeled = torch.randn(1, 8, 8, 8), torch.randn(1, 8, 8, 8)
        torch.save(labeled, root / "labeled.pt")
        torch.save(labeled > 0, root / "mask.pt")
        torch.save(unlabeled, root / "unlabeled.pt")
        (root / "labeled.csv").write_text("image,mask\nlabeled.pt,mask.pt\n")
        (root / "unlabeled.csv").write_text("image\nunlabeled.pt\n")
        common = ["--components", "networks.example_components",
                  "--checkpoint", str(root / "checkpoint.pt")]
        train(common + ["--labeled", str(root / "labeled.csv"),
                        "--unlabeled", str(root / "unlabeled.csv"),
                        "--steps", "2", "--ramp-steps", "10"])
        predict(common + ["--image", str(root / "unlabeled.pt"),
                          "--output", str(root / "probability.pt")])
        probabilities = torch.load(root / "probability.pt", weights_only=True)
        if probabilities.shape != (1, 8, 8, 8) or not ((0 <= probabilities) & (probabilities <= 1)).all():
            raise ValueError("Invalid foreground probability map.")


if __name__ == "__main__":
    main()
