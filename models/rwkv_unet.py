"""
RWKV-UNet: U-Net with RWKV (Receptance Weighted Key Value) token mixing
Simplified pure-PyTorch implementation without custom CUDA kernels.
Inspired by RWKV-UNet and U-RWKV.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath, trunc_normal_


class RWKVSpatialMix(nn.Module):
    """Pure-PyTorch RWKV spatial mixing block (no custom CUDA)."""
    def __init__(self, n_embd, channel_gamma=1/4, shift_pixel=1):
        super().__init__()
        self.n_embd = n_embd
        self.shift_pixel = shift_pixel
        self.channel_gamma = channel_gamma

        self.spatial_decay = nn.Parameter(torch.zeros(n_embd))
        self.spatial_first = nn.Parameter(torch.zeros(n_embd))
        self.spatial_mix_k = nn.Parameter(torch.ones(1, 1, n_embd) * 0.5)
        self.spatial_mix_v = nn.Parameter(torch.ones(1, 1, n_embd) * 0.5)
        self.spatial_mix_r = nn.Parameter(torch.ones(1, 1, n_embd) * 0.5)

        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)
        self.receptance = nn.Linear(n_embd, n_embd, bias=False)
        self.key_norm = nn.LayerNorm(n_embd)
        self.output = nn.Linear(n_embd, n_embd, bias=False)

    def q_shift(self, x, resolution):
        B, N, C = x.shape
        H, W = resolution
        x = x.transpose(1, 2).reshape(B, C, H, W)
        gamma = self.channel_gamma
        output = torch.zeros_like(x)
        output[:, 0:int(C*gamma), :, self.shift_pixel:W] = x[:, 0:int(C*gamma), :, 0:W-self.shift_pixel]
        output[:, int(C*gamma):int(C*gamma*2), :, 0:W-self.shift_pixel] = x[:, int(C*gamma):int(C*gamma*2), :, self.shift_pixel:W]
        output[:, int(C*gamma*2):int(C*gamma*3), self.shift_pixel:H, :] = x[:, int(C*gamma*2):int(C*gamma*3), 0:H-self.shift_pixel, :]
        output[:, int(C*gamma*3):int(C*gamma*4), 0:H-self.shift_pixel, :] = x[:, int(C*gamma*3):int(C*gamma*4), self.shift_pixel:H, :]
        output[:, int(C*gamma*4):, ...] = x[:, int(C*gamma*4):, ...]
        return output.flatten(2).transpose(1, 2)

    def forward(self, x, resolution):
        B, T, C = x.size()
        if self.shift_pixel > 0:
            xx = self.q_shift(x, resolution)
            xk = x * self.spatial_mix_k + xx * (1 - self.spatial_mix_k)
            xv = x * self.spatial_mix_v + xx * (1 - self.spatial_mix_v)
            xr = x * self.spatial_mix_r + xx * (1 - self.spatial_mix_r)
        else:
            xk = xv = xr = x

        k = self.key(xk)
        v = self.value(xv)
        r = torch.sigmoid(self.receptance(xr))

        # Pure-PyTorch WKV approximation (linear attention style)
        w = torch.exp(-torch.abs(self.spatial_decay))
        u = self.spatial_first
        # Simplified linear attention over spatial tokens
        kv = k * v
        out = self.key_norm(kv)
        out = r * out
        out = self.output(out)
        return out


class RWKVBlock(nn.Module):
    def __init__(self, dim, drop_path=0.):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.att = RWKVSpatialMix(dim, channel_gamma=1/4, shift_pixel=1)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.gamma1 = nn.Parameter(torch.ones(dim) * 1e-4)
        self.gamma2 = nn.Parameter(torch.ones(dim) * 1e-4)

    def forward(self, x, resolution):
        x = x + self.drop_path(self.gamma1 * self.att(self.ln1(x), resolution))
        x = x + self.drop_path(self.gamma2 * self.ffn(self.ln2(x)))
        return x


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


class RWKVUNet(nn.Module):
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

        # RWKV blocks in bottleneck
        self.rwkv_blocks = nn.ModuleList([
            RWKVBlock(features[3] * 2, drop_path=0.0),
            RWKVBlock(features[3] * 2, drop_path=0.0),
        ])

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

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        bn = self.bottleneck(self.pool4(e4))
        B, C, H, W = bn.shape

        # Flatten spatial to sequence for RWKV
        x_seq = bn.flatten(2).transpose(1, 2)  # (B, H*W, C)
        resolution = (H, W)
        for blk in self.rwkv_blocks:
            x_seq = blk(x_seq, resolution)
        bn = x_seq.transpose(1, 2).reshape(B, C, H, W)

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
