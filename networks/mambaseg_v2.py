import torch
import torch.nn as nn
from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.blocks.unetr_block import UnetrBasicBlock, UnetrUpBlock
from dynamic_network_architectures.building_blocks.simple_conv_blocks import StackedConvBlocks
from mamba_ssm import Mamba2

class Convs(nn.Module):
    def __init__(self, in_chans, out_chans, kernel_size, stride_size, num_convs=2):
        super().__init__()
        self.conv_layer = StackedConvBlocks(
            num_convs=num_convs,
            conv_op=nn.Conv3d,
            input_channels=in_chans,
            output_channels=out_chans,
            kernel_size=kernel_size,
            initial_stride=stride_size,
            conv_bias=True,
            norm_op=nn.InstanceNorm3d,
            norm_op_kwargs={'eps': 1e-5, 'affine': True},
            dropout_op=None,
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={"inplace": True},
            nonlin_first=False
        )

    def forward(self, x):
        return self.conv_layer(x)


class Mamba2Block(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, n_chunks=1, target_multiple=8):
        super().__init__()
        self.dim = dim
        self.expand = expand
        self.n_chunks = n_chunks
        self.norm = nn.InstanceNorm3d(dim)

        # --- 使用你提供的逻辑调整 headdim ---
        self.headdim = self._adjust_headdim(dim, expand, n_chunks, target_multiple)

        self.mamba = Mamba2(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            headdim=self.headdim,
            ngroups=self.n_chunks
        )
        self.skip_scale = nn.Parameter(torch.ones(1))

    def _adjust_headdim(self, d_model, expand, n_chunks, target_multiple):
        """
        你的原始修复逻辑：确保 headdim 和 d_inner 满足 Mamba2 内核的倍数要求
        """
        # 防止 n_chunks 为 0 的保护
        if n_chunks == 0: n_chunks = 1

        headdim = d_model // n_chunks
        ratio = d_model * expand / headdim
        k = max(1, round(ratio / target_multiple))
        new_headdim = int((d_model * expand) / (k * target_multiple))
        # print(f"[Mamba2] Adjust headdim={headdim} → {new_headdim}")
        return new_headdim

    def forward(self, x):
        x_norm = self.norm(x)
        b, c, d, h, w = x_norm.shape

        # [B, C, D, H, W] -> [B, L, C]
        x_flat = x_norm.flatten(2).transpose(1, 2)

        # *** 关键：即使 headdim 对了，内存也必须连续，否则依然会报 channel last layout 错误 ***
        x_flat = x_flat.contiguous()

        # 双向扫描 (Bidirectional)
        x_fwd = self.mamba(x_flat)
        x_bwd = self.mamba(x_flat.flip(dims=[1])).flip(dims=[1])
        x_mamba = x_fwd + x_bwd

        x_out = x_mamba.transpose(1, 2).view(b, c, d, h, w)
        return x_out * self.skip_scale + x


class MambaEncoder(nn.Module):
    def __init__(self, in_chans=1, depths=[2, 2, 2, 2], dims=[48, 96, 192, 384]):
        super().__init__()
        self.downsample_layers = nn.ModuleList()
        self.stages = nn.ModuleList()

        # Stage 0 Stem
        stem = nn.Sequential(
            nn.Conv3d(in_chans, dims[0], kernel_size=7, stride=2, padding=3),
            nn.InstanceNorm3d(dims[0]),
            nn.LeakyReLU(inplace=True)
        )
        self.downsample_layers.append(stem)
        self.stages.append(Convs(dims[0], dims[0], 3, 1, num_convs=2))

        # Stages 1-3
        for i in range(3):
            down = nn.Sequential(
                nn.InstanceNorm3d(dims[i]),
                nn.Conv3d(dims[i], dims[i + 1], kernel_size=3, stride=2, padding=1),
            )
            self.downsample_layers.append(down)

            if i == 0: # Stage 1: Conv
                stage = Convs(dims[i+1], dims[i+1], 3, 1, num_convs=2)
            else:      # Stage 2 & 3: Mamba
                stage = nn.Sequential(*[
                    Mamba2Block(
                        dim=dims[i+1],
                        expand=2,    # 根据显存情况调整 expand
                        n_chunks=1,  # 这里的 n_chunks 对应 mamba 的 ngroups
                        target_multiple=8 # 传入你的目标倍数
                    ) for _ in range(depths[i+1])
                ])
            self.stages.append(stage)

    def forward(self, x):
        outs = []
        curr = x
        for down, stage in zip(self.downsample_layers, self.stages):
            curr = down(curr)
            curr = stage(curr)
            outs.append(curr)
        return tuple(outs)


class MambaSegV2(nn.Module):
    def __init__(
            self,
            in_chans=1,
            out_chans=13,
            depths=[2, 2, 2, 2],
            feat_size=[48, 96, 192, 384],
            hidden_size=768,
            norm_name="instance",
            res_block=True,
            spatial_dims=3,
    ) -> None:
        super().__init__()

        self.in_chans = in_chans
        self.out_chans = out_chans
        self.feat_size = feat_size

        # Encoder
        self.vit = MambaEncoder(
            in_chans,
            depths=depths,
            dims=feat_size,
        )

        # Decoder (UNETR Style)
        # Layer 3 (Bottleneck Upsample)
        self.decoder3 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=feat_size[3],
            out_channels=feat_size[2],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )

        # Layer 2
        self.decoder2 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=feat_size[2],
            out_channels=feat_size[1],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )

        # Layer 1
        self.decoder1 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=feat_size[1],
            out_channels=feat_size[0],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )

        # Final Upsample (Restoring resolution from Stem stride=2)
        self.final_up = nn.ConvTranspose3d(
            feat_size[0], feat_size[0], kernel_size=2, stride=2
        )

        self.out = UnetOutBlock(
            spatial_dims=spatial_dims,
            in_channels=feat_size[0],
            out_channels=out_chans
        )

    def forward(self, x_in):
        # Encoder
        outs = self.vit(x_in)
        enc0 = outs[0] # 48
        enc1 = outs[1] # 96
        enc2 = outs[2] # 192
        enc3 = outs[3] # 384

        # Decoder
        dec3 = self.decoder3(enc3, enc2)
        dec2 = self.decoder2(dec3, enc1)
        dec1 = self.decoder1(dec2, enc0)

        # Final Output
        final_feature = self.final_up(dec1)
        logits = self.out(final_feature)

        return logits
