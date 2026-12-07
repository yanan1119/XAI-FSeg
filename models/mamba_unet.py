"""
Mamba-UNet: U-Net with State Space Model (Mamba) in bottleneck
Simplified standalone implementation.
If mamba_ssm is available, uses the official Mamba layer;
otherwise falls back to a lightweight Conv1D sequence mixer.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# Try to import official Mamba
try:
    from mamba_ssm import Mamba
    _HAS_MAMBA_SSM = True
except Exception:
    _HAS_MAMBA_SSM = False


class LightweightSeqMixer(nn.Module):
    """Lightweight fallback when mamba_ssm is not installed."""
    def __init__(self, dim, d_state=16, expand=2):
        super().__init__()
        self.dim = dim
        inner = int(dim * expand)
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, inner * 2)
        self.conv = nn.Conv1d(inner, inner, kernel_size=3, groups=inner, padding=1)
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(inner, dim)

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        x = x.reshape(B, C, H * W).transpose(1, 2)  # (B, L, C)
        x = self.norm(x)
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        x = x.transpose(1, 2)  # (B, inner, L)
        x = self.conv(x)
        x = self.act(x)
        x = x.transpose(1, 2)  # (B, L, inner)
        x = x * F.silu(z)
        x = self.out_proj(x)
        x = x.transpose(1, 2).reshape(B, C, H, W)
        return x


class MambaBlock(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.dim = dim
        if _HAS_MAMBA_SSM:
            self.norm = nn.LayerNorm(dim)
            self.mamba = Mamba(
                d_model=dim,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
        else:
            self.mixer = LightweightSeqMixer(dim, d_state=d_state, expand=expand)

    def forward(self, x):
        # x: (B, C, H, W)
        if _HAS_MAMBA_SSM:
            if x.dtype == torch.float16:
                x = x.type(torch.float32)
            B, C = x.shape[:2]
            n_tokens = x.shape[2:].numel()
            img_dims = x.shape[2:]
            x_flat = x.reshape(B, C, n_tokens).transpose(-1, -2)
            x_norm = self.norm(x_flat)
            x_mamba = self.mamba(x_norm)
            out = x_mamba.transpose(-1, -2).reshape(B, C, *img_dims)
            return out
        else:
            return self.mixer(x)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class MambaUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base_channels=64,
                 features=[64, 128, 256, 512], bilinear=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear
        self.features = features

        self.enc1 = ConvBlock(in_channels, features[0])
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = ConvBlock(features[0], features[1])
        self.pool2 = nn.MaxPool2d(2, 2)
        self.enc3 = ConvBlock(features[1], features[2])
        self.pool3 = nn.MaxPool2d(2, 2)
        self.enc4 = ConvBlock(features[2], features[3])
        self.pool4 = nn.MaxPool2d(2, 2)

        self.bottleneck = ConvBlock(features[3], features[3] * 2)
        self.mamba = MambaBlock(features[3] * 2, d_state=16, d_conv=4, expand=2)

        factor = 2 if bilinear else 1
        if bilinear:
            self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.dec4 = ConvBlock(features[3] * 2 + features[3], features[3])
        else:
            self.up4 = nn.ConvTranspose2d(features[3] * 2, features[3], kernel_size=2, stride=2)
            self.dec4 = ConvBlock(features[3] + features[3], features[3])

        if bilinear:
            self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.dec3 = ConvBlock(features[3] + features[2], features[2])
        else:
            self.up3 = nn.ConvTranspose2d(features[3], features[2], kernel_size=2, stride=2)
            self.dec3 = ConvBlock(features[2] + features[2], features[2])

        if bilinear:
            self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.dec2 = ConvBlock(features[2] + features[1], features[1])
        else:
            self.up2 = nn.ConvTranspose2d(features[2], features[1], kernel_size=2, stride=2)
            self.dec2 = ConvBlock(features[1] + features[1], features[1])

        if bilinear:
            self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.dec1 = ConvBlock(features[1] + features[0], features[0])
        else:
            self.up1 = nn.ConvTranspose2d(features[1], features[0], kernel_size=2, stride=2)
            self.dec1 = ConvBlock(features[0] + features[0], features[0])

        self.final = nn.Conv2d(features[0], out_channels, kernel_size=1)

        if not _HAS_MAMBA_SSM:
            print("[MambaUNet] Warning: mamba_ssm not available, using lightweight fallback.")

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        bn = self.bottleneck(self.pool4(e4))
        bn = self.mamba(bn)

        if self.bilinear:
            d4 = self.dec4(torch.cat([self.up4(bn), e4], dim=1))
            d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        else:
            d4 = self.dec4(torch.cat([self.up4(bn), e4], dim=1))
            d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.final(d1)
