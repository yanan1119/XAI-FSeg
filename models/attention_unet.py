"""
Attention U-Net: 在跳跃连接中引入门控注意力
Oktay et al., "Attention U-Net: Learning Where to Look for the Pancreas", MIDL 2018
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .unet import DoubleConv, Down, Up, OutConv


class AttentionGate(nn.Module):
    """注意力门控：对skip connection进行加权"""
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        # g: gating signal from coarser scale
        # x: skip connection feature
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        # 尺寸对齐
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode='bilinear', align_corners=False)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi, psi


class AttentionUNet(nn.Module):
    """Attention U-Net"""
    def __init__(self, n_channels=3, n_classes=1, base_channels=64, bilinear=True):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(base_channels * 8, base_channels * 16 // factor)

        self.up1 = Up(base_channels * 16, base_channels * 8 // factor, bilinear)
        self.up2 = Up(base_channels * 8, base_channels * 4 // factor, bilinear)
        self.up3 = Up(base_channels * 4, base_channels * 2 // factor, bilinear)
        self.up4 = Up(base_channels * 2, base_channels, bilinear)
        self.outc = OutConv(base_channels, n_classes)

        # Attention gates for skip connections
        self.att1 = AttentionGate(base_channels * 8, base_channels * 8, base_channels * 4)
        self.att2 = AttentionGate(base_channels * 4, base_channels * 4, base_channels * 2)
        self.att3 = AttentionGate(base_channels * 2, base_channels * 2, base_channels)
        self.att4 = AttentionGate(base_channels, base_channels, base_channels // 2)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # 上采样 + attention gate + concat + conv
        d4 = self._up_with_attn(self.up1, self.att1, x5, x4)
        d3 = self._up_with_attn(self.up2, self.att2, d4, x3)
        d2 = self._up_with_attn(self.up3, self.att3, d3, x2)
        d1 = self._up_with_attn(self.up4, self.att4, d2, x1)

        logits = self.outc(d1)
        return logits

    def _up_with_attn(self, up_module, attn_gate, x_deep, x_skip):
        """上采样 → attention gate → concat → conv"""
        x_deep = up_module.up(x_deep)
        # 尺寸对齐（复用 Up.forward 的 padding 逻辑）
        if x_deep.shape[2:] != x_skip.shape[2:]:
            diffY = x_skip.size()[2] - x_deep.size()[2]
            diffX = x_skip.size()[3] - x_deep.size()[3]
            x_deep = F.pad(x_deep, [diffX // 2, diffX - diffX // 2,
                                    diffY // 2, diffY - diffY // 2])
        x_skip_att, _ = attn_gate(x_deep, x_skip)
        x = torch.cat([x_skip_att, x_deep], dim=1)
        return up_module.conv(x)


class AttentionUp(nn.Module):
    """带Attention Gate的上采样模块"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2, attn_gate=None):
        x1 = self.up(x1)
        if attn_gate is not None:
            x2 = attn_gate(x1, x2)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)
