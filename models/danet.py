"""
DA-Net: Dual Attention Network
位置注意力 + 通道注意力
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .unet import DoubleConv, Down, Up, OutConv


class PositionAttentionModule(nn.Module):
    """位置注意力：建模空间位置间的长距离依赖"""
    def __init__(self, in_channels):
        super().__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, C, H, W = x.size()
        proj_query = self.query_conv(x).view(B, -1, H * W).permute(0, 2, 1)  # [B, HW, C']
        proj_key = self.key_conv(x).view(B, -1, H * W)  # [B, C', HW]
        attention = self.softmax(torch.bmm(proj_query, proj_key))  # [B, HW, HW]
        proj_value = self.value_conv(x).view(B, -1, H * W)  # [B, C, HW]
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))  # [B, C, HW]
        out = out.view(B, C, H, W)
        return self.gamma * out + x, attention.view(B, H, W, H, W)


class ChannelAttentionModule(nn.Module):
    """通道注意力：建模通道间的依赖关系"""
    def __init__(self, in_channels):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, C, H, W = x.size()
        proj_query = x.view(B, C, -1)  # [B, C, HW]
        proj_key = x.view(B, C, -1).permute(0, 2, 1)  # [B, HW, C]
        attention = self.softmax(torch.bmm(proj_query, proj_key))  # [B, C, C]
        proj_value = x.view(B, C, -1)  # [B, C, HW]
        out = torch.bmm(attention, proj_value)  # [B, C, HW]
        out = out.view(B, C, H, W)
        return self.gamma * out + x, attention


class DANet(nn.Module):
    """DA-Net: 双路注意力U-Net变体"""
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

        # Dual Attention modules
        self.pam = PositionAttentionModule(base_channels * 16 // factor)
        self.cam = ChannelAttentionModule(base_channels * 16 // factor)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Apply dual attention at bottleneck
        pam_out, pam_attn = self.pam(x5)
        cam_out, cam_attn = self.cam(x5)
        x5 = pam_out + cam_out

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits
