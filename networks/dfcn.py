import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------------------------------------
# ① DiffFCMClusterer（修复梯度震荡 + 冻结机制 + entropy稳定）
# -------------------------------------------------------
class DiffFCMClusterer(nn.Module):
    def __init__(self, feat_dim, num_clusters=4, m=2.0, eps=1e-8):
        super().__init__()
        self.num_clusters = num_clusters
        self.m = m
        self.eps = eps

        # 初始化中心（归一化），避免 collapse
        centers = torch.randn(num_clusters, feat_dim)
        self.centers = nn.Parameter(F.normalize(centers, p=2, dim=1))

    def forward(self, feats, detach_center=False):
        """
        detach_center=True: 不更新聚类中心（warmup阶段）
        feats: (B, Cfeat, D, H, W)
        """

        B, C, D, H, W = feats.shape

        # (BN, C)
        feats_flat = feats.permute(0,2,3,4,1).contiguous().view(-1, C)
        feats_flat = F.normalize(feats_flat, p=2, dim=1)

        # 是否冻结 cluster center
        if detach_center:
            centers = self.centers.detach()
        else:
            centers = self.centers

        centers_norm = F.normalize(centers, p=2, dim=1)

        # 欧氏距离
        dist = torch.cdist(feats_flat, centers_norm, p=2) + self.eps

        # fuzzy membership
        power = 2.0 / (self.m - 1)
        inv = (1.0 / dist) ** power
        U = inv / (inv.sum(dim=1, keepdim=True) + self.eps)

        U_3d = U.view(B, D, H, W, self.num_clusters).permute(0,4,1,2,3)

        # 计算 entropy（加平滑避免 NaN）
        U_safe = U_3d + 1e-6
        H = -torch.sum(U_safe * torch.log(U_safe), dim=1, keepdim=True)  # (B,1,D,H,W)

        return U_3d, H


# -------------------------------------------------------
# ② 稳定版 Fuzzy Clustering Critic
# -------------------------------------------------------
class DFCN(nn.Module):

    def __init__(self, in_channels=2, feat_channels=32, num_clusters=4):
        super().__init__()

        # (Image + pred_logits)
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, feat_channels, 3, padding=1),
            nn.InstanceNorm3d(feat_channels),
            nn.LeakyReLU(0.1, inplace=True),

            nn.Conv3d(feat_channels, feat_channels, 3, padding=1),
            nn.InstanceNorm3d(feat_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

        # diff-FCM 聚类
        self.clusterer = DiffFCMClusterer(feat_dim=feat_channels,
                                          num_clusters=num_clusters,
                                          m=2.0)

        # cluster + feature 融合
        self.fuse = nn.Sequential(
            nn.Conv3d(feat_channels + num_clusters, 32, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(32, 1, 1)
        )

    def forward(self, image, pred_logits, warmup=False, disagree=1.0):
        """
        image: (B,1,D,H,W)
        pred_logits: (B,1,D,H,W) —— 使用 logits 而非 prob！
        warmup=True → FCM center 不更新
        """

        B = image.size(0)

        # 使用 logits 保留边界特征
        x = torch.cat([image, pred_logits], dim=1)

        feats = self.conv(x)

        # cluster
        U_3d, H_vox = self.clusterer(feats, detach_center=warmup)

        # 融合（ cluster + feats ）
        fused = torch.cat([feats, U_3d.detach()], dim=1)

        delta = self.fuse(fused)  # 学习修正量（不是重建值）

        # ************** 🔥核心：soft_map 是 pred_prob 的“校正版本”**************
        # soft_map = torch.sigmoid(pred_logits + delta)
        soft_map = torch.sigmoid(pred_logits + delta * disagree)

        return soft_map, U_3d, H_vox, feats
