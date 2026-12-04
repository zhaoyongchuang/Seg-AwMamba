# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Single-sequence TAMC and its residual channel MLP."""
from torch import nn
from mamba_ssm import Mamba


class TAMC(nn.Module):
    """3D Aware Mamba Core (TAMC) used in the two deepest MambaSeg stages."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.norm = nn.InstanceNorm3d(dim)
        self.mamba = Mamba(
            d_model=dim,
        )

        self.mlp_norm = nn.InstanceNorm3d(dim)
        self.mlp = MlpChannel(dim, 4 * dim)

    def forward(self, x):
        x_skip = x
        x = self.norm(x)
        B, C = x.shape[:2]
        assert C == self.dim
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]
        # Token (d, h, w) occupies index (d * H + h) * W + w.
        x = x.reshape(B, C, n_tokens).transpose(-1, -2)
        x = self.mamba(x)

        x = x.transpose(-1, -2).reshape(B, C, *img_dims)

        x = x + x_skip

        x_skip = x

        x = self.mlp_norm(x)
        x = self.mlp(x)

        return x + x_skip


class MlpChannel(nn.Module):
    def __init__(self, hidden_size, mlp_dim, ):
        super().__init__()
        self.fc1 = nn.Conv3d(hidden_size, mlp_dim, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv3d(mlp_dim, hidden_size, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x
