"""
CBAM-UNet: 在U-Net各阶段插入CBAM注意力模块
"""
import torch.nn as nn
from .unet import DoubleConv, Down, Up, OutConv
from .components.cbam import CBAM


class CBAMUNet(nn.Module):
    """CBAM-UNet"""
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

        # CBAM modules
        self.cbam1 = CBAM(base_channels)
        self.cbam2 = CBAM(base_channels * 2)
        self.cbam3 = CBAM(base_channels * 4)
        self.cbam4 = CBAM(base_channels * 8)
        self.cbam5 = CBAM(base_channels * 16 // factor)

    def forward(self, x):
        x1 = self.inc(x)
        x1 = self.cbam1(x1)
        x2 = self.down1(x1)
        x2 = self.cbam2(x2)
        x3 = self.down2(x2)
        x3 = self.cbam3(x3)
        x4 = self.down3(x3)
        x4 = self.cbam4(x4)
        x5 = self.down4(x4)
        x5 = self.cbam5(x5)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits
