"""Exercise the objective on synthetic 3D patches with small convolutional modules."""
import torch
from torch import nn

from seg_awmamba import ObjectiveWeights, SegAwMamba, consistency_ramp, training_step


def conv_module(width):
    return nn.Sequential(nn.Conv3d(1, width, 3, padding=1), nn.ReLU(), nn.Conv3d(width, 1, 1))


def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    model = SegAwMamba(conv_module(4), conv_module(6))
    critics = nn.ModuleList([conv_module(3), conv_module(3)])
    seg_optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    critic_optimizer = torch.optim.AdamW(critics.parameters(), lr=0.0001)
    labeled, unlabeled = torch.randn(2, 1, 8, 8, 8), torch.randn(2, 1, 8, 8, 8)
    masks = (labeled > 0).float()
    terms = training_step(model, critics, seg_optimizer, critic_optimizer, labeled, masks,
                          unlabeled, ObjectiveWeights(lambda_u=consistency_ramp(1, 10)))
    for index, values in enumerate(terms, 1):
        print(f"Branch {index}: L_seg={values['l_seg']:.4f}, L_c={values['l_c']:.4f}")
    with torch.inference_mode():
        probability = model.eval()(unlabeled)
    print(f"Ensemble foreground probabilities: shape={tuple(probability.shape)}")


if __name__ == "__main__":
    main()
