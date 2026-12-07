"""
FunKAN: Functional Kolmogorov-Arnold Network for Medical Image Segmentation
Reference: FunKAN: Functional Kolmogorov-Arnold Network for Medical Image
           Enhancement and Segmentation, arXiv:2509.13508
           https://arxiv.org/abs/2509.13508
Original repo: https://github.com/MaksimPenkin/MedicalKAN

Key idea: Instead of B-spline KAN (as in UKAN), FunKAN uses
  - Hermite basis functions on an adaptive 2D grid
  - Learnable inner Kolmogorov-Arnold functions (phi)
  - Softmax attention over basis coefficients
  - 1x1 conv for cross-channel composition (theta)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Hermite basis functions (probabilist's variant with Gaussian envelope)
# ---------------------------------------------------------------------------

def hermite_function(n, x):
    """Compute the n-th Hermite function (with Gaussian envelope).
    Uses the stable recurrence:
        psi_0(x) = pi^{-1/4} exp(-x^2/2)
        psi_1(x) = sqrt(2) pi^{-1/4} x exp(-x^2/2)
        psi_n(x) = sqrt(2/n) x psi_{n-1}(x) - sqrt((n-1)/n) psi_{n-2}(x)
    """
    if n == 0:
        return math.pi ** (-0.25) * torch.exp(-(x ** 2) / 2)
    elif n == 1:
        return math.sqrt(2) * math.pi ** (-0.25) * x * torch.exp(-(x ** 2) / 2)
    else:
        return (math.sqrt(2.0 / n) * x * hermite_function(n - 1, x)
                - math.sqrt((n - 1.0) / n) * hermite_function(n - 2, x))


# ---------------------------------------------------------------------------
# Adaptive-grid 2D Hermite basis evaluator
# ---------------------------------------------------------------------------

class Hermite2d(nn.Module):
    """Evaluate 2D separable Hermite basis functions on an adaptive grid.

    A small ResBlock predicts per-pixel (dx, dy) offsets that deform a
    uniform [-1,1]^2 meshgrid.  Hermite functions are then evaluated on
    the deformed grid, giving shape (B, n, r, H, W) where *r* is the
    number of basis functions.
    """

    def __init__(self, in_channels, r=6):
        super().__init__()
        self.r = r
        self.offset = _ResBlock(in_channels, in_channels * 2, bn=True)

    def forward(self, x):
        B, n, H, W = x.shape
        # uniform grid in [-1, 1]
        y_lin = torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype)
        x_lin = torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype)
        x_grid, y_grid = torch.meshgrid(y_lin, x_lin, indexing='ij')  # (H, W)
        x_grid = x_grid.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
        y_grid = y_grid.unsqueeze(0).unsqueeze(0)

        # adaptive offsets
        offset_out = self.offset(x)            # (B, 2n, H, W)
        x_delta, y_delta = torch.split(offset_out, n, dim=1)  # (B, n, H, W)

        x_grid = x_delta + x_grid
        y_grid = y_delta + y_grid

        # separable Hermite evaluation  -> (B, n, r, H, W)
        basis_list = []
        for k in range(self.r):
            hx = hermite_function(k, x_grid)   # (B, n, H, W)
            hy = hermite_function(k, y_grid)   # (B, n, H, W)
            basis_list.append((hx * hy).unsqueeze(2))
        return torch.cat(basis_list, dim=2)     # (B, n, r, H, W)


# ---------------------------------------------------------------------------
# Core FunKAN layer
# ---------------------------------------------------------------------------

class FunKANLayer(nn.Module):
    """Single FunKAN layer: functional Kolmogorov-Arnold composition.

    Given input feature maps x in R^{B x C x H x W}:
      1. Evaluate Hermite basis psi on adaptive grid  -> (B, C, r, H, W)
      2. Dot-product with learnable phi (inner K-A functions) -> cost (B, C, r)
      3. Softmax over r, weighted-sum to reconstruct inner functions
      4. 1x1 conv (theta) for cross-channel composition

    The phi parameter is stored at a fixed spatial size and bilinearly
    interpolated to match the actual feature resolution.
    """

    def __init__(self, in_channels, out_channels, r=6, phi_grid_size=33):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.phi_grid_size = phi_grid_size

        # Learnable inner K-A functions on a phi_grid_size x phi_grid_size grid
        self.phi = nn.Parameter(torch.empty(in_channels, phi_grid_size, phi_grid_size))
        nn.init.orthogonal_(self.phi)

        # Adaptive-grid Hermite basis evaluator
        self.psi = Hermite2d(in_channels, r=r)

        # 1x1 conv for cross-channel reduction (theta in the paper)
        self.theta = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape

        # 1. Hermite basis on adaptive grid -> (B, C, r, H, W)
        psi = self.psi(x)

        # 2. Interpolate phi to actual spatial size if needed
        phi = self.phi  # (C, P, P)
        if H != self.phi_grid_size or W != self.phi_grid_size:
            phi = F.interpolate(
                phi.unsqueeze(0),
                size=(H, W),
                mode='bilinear',
                align_corners=False
            ).squeeze(0)  # (C, H, W)

        # 3. Cost: dot product <psi_k(x_i), phi_i> over spatial dims -> (B, C, r)
        psi_flat = psi.flatten(start_dim=3)   # (B, C, r, H*W)
        phi_flat = phi.flatten(start_dim=1)   # (C, H*W)
        cost = torch.einsum("bikd,id->bik", psi_flat, phi_flat)

        # 4. Softmax over r, weighted reconstruction
        attn = F.softmax(cost, dim=2)         # (B, C, r)
        x_out = torch.einsum("bik,bikd->bid", attn, psi_flat)  # (B, C, H*W)
        x_out = x_out.view(B, self.in_channels, H, W)

        # 5. Cross-channel composition via 1x1 conv
        x_out = self.theta(x_out)
        return x_out


# ---------------------------------------------------------------------------
# Helper building blocks (from MedicalKAN layers.py)
# ---------------------------------------------------------------------------

def _conv3x3(in_ch, out_ch, stride=1):
    return nn.Conv2d(in_ch, out_ch, 3, padding=1, stride=stride)


def _conv1x1(in_ch, out_ch):
    return nn.Conv2d(in_ch, out_ch, 1)


class _ResBlock(nn.Module):
    """Pre-activation residual block (BN -> ReLU -> Conv x2)."""

    def __init__(self, in_ch, out_ch=None, hid_ch=None, bn=False):
        super().__init__()
        if out_ch is None:
            out_ch = in_ch
        if hid_ch is None:
            hid_ch = min(in_ch, out_ch)

        self.block1 = nn.Sequential(
            nn.BatchNorm2d(in_ch) if bn else nn.Identity(),
            nn.ReLU(inplace=True),
            _conv3x3(in_ch, hid_ch),
        )
        self.block2 = nn.Sequential(
            nn.BatchNorm2d(hid_ch) if bn else nn.Identity(),
            nn.ReLU(inplace=True),
            _conv3x3(hid_ch, out_ch),
        )
        if in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.BatchNorm2d(in_ch) if bn else nn.Identity(),
                _conv3x3(in_ch, out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        return self.shortcut(x) + self.block2(self.block1(x))


class _ResidualEncoderBlock(nn.Module):
    """ResBlock + stride-2 conv3x3 for 2x downsampling."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.feat = _ResBlock(in_ch, in_ch)
        self.down = _conv3x3(in_ch, out_ch, stride=2)

    def forward(self, x, return_feature=False):
        feat = self.feat(x)
        out = self.down(feat)
        if return_feature:
            return out, feat
        return out


class _ResidualDecoderBlock(nn.Module):
    """2x bilinear upsample + conv3x3 + optional skip + ResBlock."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            _conv3x3(in_ch, out_ch),
        )
        self.feat = _ResBlock(out_ch, out_ch)

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            # Handle size mismatch due to odd dimensions
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = x + skip
        x = self.feat(x)
        return x


# ---------------------------------------------------------------------------
# FunKAN: U-Net-style architecture with FunKAN bottleneck
# ---------------------------------------------------------------------------

class FunKAN(nn.Module):
    """U-FunKAN: U-Net encoder-decoder with FunKAN bottleneck blocks.

    Architecture (for filters=(16, 32, 64, 128), depth=3):
        Embedding:    3x3 conv -> 16 channels
        Encoder[0]:   ResBlock + stride2, 16 -> 32   (H/2)
        Encoder[1]:   ResBlock + stride2, 32 -> 64   (H/4)
        Encoder[2]:   ResBlock + stride2, 64 -> 128  (H/8)
        Backbone:     3x FunKANLayer(128->128) with residual connections
        Decoder[2]:   upsample + ResBlock, 128 -> 64 (H/4) + skip from enc[1]
        Decoder[1]:   upsample + ResBlock, 64 -> 32  (H/2) + skip from enc[0]
        Decoder[0]:   upsample + ResBlock, 32 -> 16  (H)   + skip from embed
        Restoration:  ReLU + 1x1 conv -> out_channels

    Args:
        in_channels:  Number of input channels (e.g. 3 for RGB).
        out_channels: Number of output channels (e.g. 1 for binary seg).
        filters:      Tuple of channel dimensions for each stage.
        depth:        Number of FunKAN blocks in the bottleneck.
        r:            Number of Hermite basis functions.
        phi_grid_size: Spatial size of the learnable phi parameter grid.
        img_size:     Input image size (unused, kept for API compatibility).
    """

    def __init__(self, in_channels=3, out_channels=1,
                 filters=(16, 32, 64, 128), depth=3, r=6,
                 phi_grid_size=33, img_size=256, **kwargs):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.img_size = img_size

        # Embedding
        self.embedding = _conv3x3(in_channels, filters[0])

        # Encoder (lifting)
        self.encoder = nn.ModuleList([
            _ResidualEncoderBlock(filters[i], filters[i + 1])
            for i in range(len(filters) - 1)
        ])

        # Bottleneck backbone (FunKAN layers with residual)
        self.backbone = nn.ModuleList([
            FunKANLayer(filters[-1], filters[-1], r=r, phi_grid_size=phi_grid_size)
            for _ in range(depth)
        ])

        # Decoder (projection)
        rev_filters = filters[::-1]
        self.decoder = nn.ModuleList([
            _ResidualDecoderBlock(rev_filters[i], rev_filters[i + 1])
            for i in range(len(rev_filters) - 1)
        ])

        # Restoration
        self.restoration = _conv1x1(filters[0], out_channels)

    def forward(self, x):
        # Embedding
        x = self.embedding(x)
        embed_feat = x  # skip from embedding (H, W)

        # Encoder with skip connections
        skips = []
        for i, enc in enumerate(self.encoder):
            x, feat = enc(x, return_feature=True)
            skips.append(feat)

        # Bottleneck: FunKAN layers with residual
        for blk in self.backbone:
            x = x + blk(x)

        # Decoder with skip connections
        # skips = [embed(H), enc0(H/2), enc1(H/4)]
        # decoder[0]: 128->64, skip from enc1(H/4) = skips[-1]
        # decoder[1]: 64->32,  skip from enc0(H/2) = skips[-2]
        # decoder[2]: 32->16,  skip from embed(H)
        for j, dec in enumerate(self.decoder):
            skip_idx = len(skips) - 1 - j
            if skip_idx >= 0:
                skip = skips[skip_idx]
            else:
                skip = None
            # Last decoder stage uses embed_feat as skip
            if skip_idx == 0 and j == len(self.decoder) - 1:
                skip = embed_feat
            x = dec(x, skip)

        # Restoration
        x = self.restoration(F.relu(x))
        return x
