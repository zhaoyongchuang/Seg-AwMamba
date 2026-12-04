import torch
import torch.nn as nn
import torch.nn.functional as F


class FuzzyCMeans(nn.Module):
    """Estimate continuous voxel memberships relative to learnable cluster centers."""
    def __init__(self, feat_dim, num_clusters=4, m=2.0, eps=1e-8):
        super().__init__()
        self.num_clusters = num_clusters
        self.m = m
        self.eps = eps


        centers = torch.randn(num_clusters, feat_dim)
        self.centers = nn.Parameter(F.normalize(centers, p=2, dim=1))

    def forward(self, feats, detach_center=False):
        """Return voxel memberships and their entropy. Warm-up fixes the centers."""

        B, C, D, H, W = feats.shape


        feats_flat = feats.permute(0,2,3,4,1).contiguous().view(-1, C)
        feats_flat = F.normalize(feats_flat, p=2, dim=1)


        if detach_center:
            centers = self.centers.detach()
        else:
            centers = self.centers

        centers_norm = F.normalize(centers, p=2, dim=1)


        dist = torch.cdist(feats_flat, centers_norm, p=2) + self.eps


        power = 2.0 / (self.m - 1)
        inv = (1.0 / dist) ** power
        U = inv / (inv.sum(dim=1, keepdim=True) + self.eps)

        U_3d = U.view(B, D, H, W, self.num_clusters).permute(0,4,1,2,3)


        U_safe = U_3d + 1e-6
        H = -torch.sum(U_safe * torch.log(U_safe), dim=1, keepdim=True)

        return U_3d, H


class DFCN(nn.Module):
    """Deep Fuzzy-aware Critic Network (DFCN), image-conditioned variant."""

    def __init__(self, in_channels=2, feat_channels=32, num_clusters=4):
        super().__init__()


        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, feat_channels, 3, padding=1),
            nn.InstanceNorm3d(feat_channels),
            nn.LeakyReLU(0.1, inplace=True),

            nn.Conv3d(feat_channels, feat_channels, 3, padding=1),
            nn.InstanceNorm3d(feat_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )


        self.clusterer = FuzzyCMeans(feat_dim=feat_channels,
                                          num_clusters=num_clusters,
                                          m=2.0)


        self.fuse = nn.Sequential(
            nn.Conv3d(feat_channels + num_clusters, 32, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(32, 1, 1)
        )

    def forward(self, image, pred_logits, warmup=False, disagree=1.0):
        """Fuse image and foreground logits to return a corrected probability, memberships, entropy and features."""

        B = image.size(0)


        x = torch.cat([image, pred_logits], dim=1)

        feats = self.conv(x)


        U_3d, H_vox = self.clusterer(feats, detach_center=warmup)


        fused = torch.cat([feats, U_3d.detach()], dim=1)

        delta = self.fuse(fused)


        soft_map = torch.sigmoid(pred_logits + delta * disagree)

        return soft_map, U_3d, H_vox, feats


DiffFCMClusterer = FuzzyCMeans
