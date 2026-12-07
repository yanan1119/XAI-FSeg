"""
TransUNet: 基于标准Transformer Block的U-Net分割网络
参考架构: Swin-Unet (ECCVW 2022) https://github.com/HuCaoFighting/Swin-Unet
采用标准Multi-Head Self-Attention + FFN构建Encoder-Bottleneck-Decoder结构
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    """图像分块嵌入"""
    def __init__(self, img_size=256, patch_size=4, in_chans=3, embed_dim=96):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = img_size // patch_size
        self.num_patches = self.patches_resolution ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)  # [B, embed_dim, H//p, W//p]
        x = x.flatten(2).transpose(1, 2).contiguous()  # [B, num_patches, embed_dim]
        x = self.norm(x)
        return x


def _init_pos_embed(m):
    if isinstance(m, nn.Parameter):
        nn.init.normal_(m, std=0.02)


class TransformerBlock(nn.Module):
    """标准Transformer Block (MSA + FFN)"""
    def __init__(self, dim, num_heads=8, mlp_ratio=4., dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # x: [B, N, C]
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))
        return x


class DownSample(nn.Module):
    """Token下采样: Linear + spatial reshape"""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, H, W):
        # x: [B, N, C]
        x = self.norm(x)
        x = self.linear(x)  # [B, N, C*2]
        # reshape to spatial and downsample
        B = x.size(0)
        x = x.transpose(1, 2).contiguous().view(B, -1, H, W)
        x = F.max_pool2d(x, kernel_size=2, stride=2)  # [B, C*2, H//2, W//2]
        x = x.flatten(2).transpose(1, 2).contiguous()  # [B, N//4, C*2]
        return x, H // 2, W // 2


class UpSampleMerge(nn.Module):
    """上采样并与skip connection合并"""
    def __init__(self, in_dim, skip_dim, out_dim):
        super().__init__()
        self.proj_skip = nn.Linear(skip_dim, out_dim)
        self.proj_up = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.conv = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, 3, padding=1),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x_up, x_skip, H_up, W_up, H_skip, W_skip):
        # x_up: [B, N_up, C_up]
        B = x_up.size(0)
        x_up = self.proj_up(x_up)
        x_up = x_up.transpose(1, 2).contiguous().view(B, -1, H_up, W_up)
        x_up = F.interpolate(x_up, scale_factor=2, mode='bilinear', align_corners=False)

        x_skip = self.proj_skip(x_skip)
        x_skip = x_skip.transpose(1, 2).contiguous().view(B, -1, H_skip, W_skip)

        # align size
        if x_up.shape[-2:] != x_skip.shape[-2:]:
            x_up = F.interpolate(x_up, size=x_skip.shape[-2:], mode='bilinear', align_corners=False)

        x = x_up + x_skip
        x = self.conv(x)
        x = x.flatten(2).transpose(1, 2).contiguous()  # [B, N, C]
        x = self.norm(x)
        return x


class TransUNet(nn.Module):
    """
    轻量级TransUNet (Pure Transformer U-Net)
    参考: Swin-Unet: Unet-Like Pure Transformer for Medical Image Segmentation, ECCVW 2022
    论文链接: https://arxiv.org/abs/2105.05537
    代码参考: https://github.com/HuCaoFighting/Swin-Unet
    """
    def __init__(self, n_channels=3, n_classes=1, img_size=256,
                 embed_dim=96, depths=[2, 2, 2, 2], num_heads=[3, 6, 12, 24],
                 mlp_ratio=4., dropout=0.1):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.img_size = img_size
        self.num_stages = len(depths)

        # Patch Embedding
        self.patch_embed = PatchEmbed(img_size, patch_size=4, in_chans=n_channels, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        nn.init.normal_(self.pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(dropout)

        # Encoder: blocks + downsamples
        self.encoder_blocks = nn.ModuleList()
        self.encoder_downs = nn.ModuleList()
        dims = [embed_dim * (2 ** i) for i in range(self.num_stages)]
        for i in range(self.num_stages):
            blocks = nn.ModuleList([
                TransformerBlock(dims[i], num_heads[i], mlp_ratio, dropout)
                for _ in range(depths[i])
            ])
            self.encoder_blocks.append(blocks)
            if i < self.num_stages - 1:
                self.encoder_downs.append(DownSample(dims[i], dims[i+1]))

        # Bottleneck
        self.bottleneck = nn.ModuleList([
            TransformerBlock(dims[-1], num_heads[-1], mlp_ratio, dropout)
            for _ in range(2)
        ])

        # Decoder
        self.upsample_merge = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        for i in range(self.num_stages - 1, -1, -1):
            if i > 0:
                self.upsample_merge.append(
                    UpSampleMerge(dims[i], dims[i-1], dims[i-1])
                )
            dec_blocks = nn.ModuleList([
                TransformerBlock(dims[i-1] if i > 0 else dims[0],
                                 num_heads[i-1] if i > 0 else num_heads[0],
                                 mlp_ratio, dropout)
                for _ in range(depths[i])
            ])
            self.decoder_blocks.append(dec_blocks)

        # Final expansion
        self.final_up = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False)
        self.final_conv = nn.Sequential(
            nn.Conv2d(dims[0], dims[0] // 2, 3, padding=1),
            nn.BatchNorm2d(dims[0] // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(dims[0] // 2, n_classes, 1),
        )

    def forward(self, x):
        B = x.size(0)
        H0 = W0 = self.img_size // 4

        # Encoder
        x = self.patch_embed(x)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        skips = []
        H, W = H0, W0
        for i in range(self.num_stages):
            for blk in self.encoder_blocks[i]:
                x = blk(x)
            if i < self.num_stages - 1:
                skips.append((x.clone(), H, W))
                x, H, W = self.encoder_downs[i](x, H, W)

        # Bottleneck
        for blk in self.bottleneck:
            x = blk(x)

        # Decoder
        for i in range(len(self.upsample_merge)):
            x_skip, H_skip, W_skip = skips.pop()
            H_up, W_up = H, W
            x = self.upsample_merge[i](x, x_skip, H_up, W_up, H_skip, W_skip)
            H, W = H_skip, W_skip
            for blk in self.decoder_blocks[i]:
                x = blk(x)

        # Final stage (no upsample_merge for the last one)
        for blk in self.decoder_blocks[-1]:
            x = blk(x)

        x = x.transpose(1, 2).contiguous().view(B, -1, H, W)
        x = self.final_up(x)
        x = self.final_conv(x)
        return x
