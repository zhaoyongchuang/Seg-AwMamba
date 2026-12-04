"""Prediction-input Deep Fuzzy-aware Critic Network."""

import torch
from torch import nn


class FuzzyClustering:
    def __init__(self, num_clusters=2, max_iter=100, m=2, tol=1e-4):
        self.num_clusters = num_clusters
        self.max_iter = max_iter
        self.m = m
        self.tol = tol

    def fit_predict(self, data_tensor):
        U = torch.rand(data_tensor.size(0), self.num_clusters, device=data_tensor.device)
        U /= torch.sum(U, dim=1, keepdim=True)

        for _ in range(self.max_iter):
            centroids = torch.matmul(U.T, data_tensor)
            centroids /= torch.sum(U.T, dim=1, keepdim=True)

            distances = torch.norm(data_tensor[:, None, :] - centroids[None, :, :], dim=-1)
            U_new = 1 / (1 + (distances / self.tol) ** (2 / (self.m - 1)))

            U = U_new / torch.sum(U_new, dim=1, keepdim=True)

            if torch.allclose(U, U_new, atol=self.tol):
                break

        labels = torch.argmax(U, dim=1)
        return labels

class DFCN(nn.Module):
    def __init__(self, in_channels=1, dim=64, out_conv_channels=1, num_clusters=2):
        super(DFCN, self).__init__()
        conv1_channels = 16
        conv2_channels = 32
        conv3_channels = 64
        self.out_conv_channels = out_conv_channels
        self.num_clusters = num_clusters

        self.conv1 = nn.Sequential(
            nn.Conv3d(
                in_channels=in_channels, out_channels=conv1_channels, kernel_size=1,
                stride=1, padding=0, bias=False
            ),
            nn.BatchNorm3d(conv1_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(
                in_channels=conv1_channels, out_channels=conv2_channels, kernel_size=1,
                stride=1, padding=0, bias=False
            ),
            nn.BatchNorm3d(conv2_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv3d(
                in_channels=conv2_channels, out_channels=conv3_channels, kernel_size=1,
                stride=1, padding=0, bias=False
            ),
            nn.BatchNorm3d(conv3_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.conv4 = nn.Sequential(
            nn.Conv3d(
                in_channels=conv3_channels + num_clusters, out_channels=out_conv_channels, kernel_size=1,
                stride=1, padding=0, bias=False
            ),
            nn.BatchNorm3d(out_conv_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.clusterer = FuzzyClustering(num_clusters=num_clusters, max_iter=5)

    def forward(self, x):
        features = self.conv1(x)
        features = self.conv2(features)
        features = self.conv3(features)

        features_flattened = features.view(features.size(0), -1)

        cluster_labels = self.clusterer.fit_predict(features_flattened)

        cluster_labels_onehot = torch.zeros(features_flattened.size(0), self.num_clusters, device=x.device)
        cluster_labels_onehot.scatter_(1, cluster_labels.unsqueeze(1), 1)

        cluster_labels_onehot = cluster_labels_onehot.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(-1, -1,
                                                                                                       features.size(2),
                                                                                                       features.size(3),
                                                                                                       features.size(4))

        features_with_clusters = torch.cat([features, cluster_labels_onehot], dim=1)

        output = self.conv4(features_with_clusters)
        return output
