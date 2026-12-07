"""
Swin-UNet: Unet-like Pure Transformer for Medical Image Segmentation.

Simplified implementation following the Swin-UNet paper.
Uses hierarchical Swin Transformer with shifted windows as backbone,
symmetric encoder-decoder structure with skip connections.

Reference: Hu et al., "Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation", 2021.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def window_partition(x, window_size):
    """
    Partition a 4-D feature map into non-overlapping local windows.

    Args:
        x: (B, H, W, C)
        window_size: int, window size (must evenly divide H and W)

    Returns:
        windows: (num_windows * B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    # (B, nH, ws, nW, ws, C) -> (B, nH, nW, ws, ws, C) -> (nH*nW*B, ws, ws, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    windows = windows.view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    """
    Reverse window_partition: merge windows back into a feature map.

    Args:
        windows: (num_windows * B, window_size, window_size, C)
        window_size: int
        H, W: original spatial dimensions

    Returns:
        x: (B, H, W, C)
    """
    nH = H // window_size
    nW = W // window_size
    B = int(windows.shape[0] / (nH * nW))
    x = windows.view(B, nH, nW, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


# ---------------------------------------------------------------------------
# Window Attention
# ---------------------------------------------------------------------------

class WindowAttention(nn.Module):
    """
    Multi-head self-attention within local windows, with learnable relative
    position bias.  Supports both regular and shifted-window attention via an
    external attention mask.

    Args:
        dim:          Number of input channels.
        window_size:  Spatial extent of each attention window (ws x ws).
        num_heads:    Number of attention heads.
        qkv_bias:     If True, add learnable bias to Q/K/V projections.
        attn_drop:    Dropout rate on attention weights.
        proj_drop:    Dropout rate on the output projection.
    """

    def __init__(self, dim, window_size, num_heads,
                 qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # (ws, ws)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # Learnable relative position bias table
        #   relative positions range from -(ws-1) to +(ws-1) in each axis
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # Pre-compute relative position index for each token pair in a window
        coords_h = torch.arange(self.window_size)
        coords_w = torch.arange(self.window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'))  # (2, ws, ws)
        coords_flatten = torch.flatten(coords, 1)  # (2, ws*ws)

        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # (2, N, N)
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # (N, N, 2)
        # Shift so all values are non-negative
        relative_coords[:, :, 0] += self.window_size - 1
        relative_coords[:, :, 1] += self.window_size - 1
        relative_coords[:, :, 0] *= 2 * self.window_size - 1
        relative_position_index = relative_coords.sum(-1)  # (N, N)
        self.register_buffer("relative_position_index", relative_position_index)

        # Q, K, V projection (fused)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """
        Args:
            x:    (num_windows*B, ws*ws, C)
            mask: (num_windows, ws*ws, ws*ws) or None

        Returns:
            (num_windows*B, ws*ws, C)
        """
        B_, N, C = x.shape

        # --- QKV projection & reshape to multi-head ---
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B_, num_heads, N, head_dim)
        q, k, v = qkv.unbind(0)

        # --- Scaled dot-product attention ---
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B_, num_heads, N, N)

        # Add relative position bias
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(N, N, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # (nH, N, N)
        attn = attn + relative_position_bias.unsqueeze(0)

        # Apply attention mask for shifted windows
        if mask is not None:
            nW = mask.shape[0]
            # mask: (nW, N, N) -> (1, nW, 1, N, N) broadcast over B_ and heads
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        # --- Output projection ---
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# ---------------------------------------------------------------------------
# MLP (feed-forward network)
# ---------------------------------------------------------------------------

class Mlp(nn.Module):
    """Two-layer MLP with GELU activation."""

    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        hidden_features = hidden_features or in_features
        out_features = out_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.fc2(x))
        return x


# ---------------------------------------------------------------------------
# Swin Transformer Block
# ---------------------------------------------------------------------------

class SwinTransformerBlock(nn.Module):
    """
    Single Swin Transformer block with (shifted) window multi-head self-attention
    and a feed-forward MLP, both wrapped with residual connections and LayerNorm.

    Args:
        dim:            Number of channels.
        num_heads:      Number of attention heads.
        window_size:    Window size for local attention.
        shift_size:     Shift size for shifted window attention (0 for regular).
        mlp_ratio:      Ratio of MLP hidden dim to block dim.
        drop:           Dropout rate.
    """

    def __init__(self, dim, num_heads, window_size=8, shift_size=0,
                 mlp_ratio=4., drop=0.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        assert 0 <= self.shift_size < self.window_size, \
            "shift_size must be in [0, window_size)"

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(
            dim,
            window_size=self.window_size,
            num_heads=num_heads,
            qkv_bias=True,
            attn_drop=drop,
            proj_drop=drop,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            drop=drop,
        )

        # Attention mask will be computed lazily and cached per spatial size
        self.H = None
        self.W = None
        self.attn_mask = None

    def _compute_attn_mask(self, H, W, device):
        """
        Compute the attention mask for shifted-window attention using cyclic
        shifting.  Returns None when shift_size == 0.
        """
        if self.shift_size == 0:
            return None

        # Only compute when spatial size changes
        if self.H == H and self.W == W and self.attn_mask is not None:
            return self.attn_mask

        img_mask = torch.zeros((1, H, W, 1), device=device)

        # Slice boundaries for cyclic-shift regions
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )

        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        # Partition into windows -> (nW, ws, ws, 1)
        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)

        # Pairwise mask: tokens in the same region -> 0, different -> -100
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0))
        attn_mask = attn_mask.masked_fill(attn_mask == 0, float(0.0))

        self.H = H
        self.W = W
        self.attn_mask = attn_mask
        return attn_mask

    def forward(self, x):
        """
        Args:
            x: (B, H*W, C)
            H, W stored as attributes before calling forward.

        Returns:
            (B, H*W, C)
        """
        H, W = self.H, self.W
        B, L, C = x.shape
        assert L == H * W, "Input token count must match H*W"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # --- Cyclic shift (for shifted-window attention) ---
        if self.shift_size > 0:
            shifted_x = torch.roll(
                x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2)
            )
        else:
            shifted_x = x

        # --- Partition into windows ---
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        # --- Compute attention mask ---
        attn_mask = self._compute_attn_mask(H, W, x.device)

        # --- Window attention ---
        attn_windows = self.attn(x_windows, mask=attn_mask)

        # --- Merge windows back ---
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        # --- Reverse cyclic shift ---
        if self.shift_size > 0:
            x_out = torch.roll(
                shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2)
            )
        else:
            x_out = shifted_x

        x_out = x_out.view(B, H * W, C)

        # --- Residual + MLP ---
        x_out = shortcut + x_out
        x_out = x_out + self.mlp(self.norm2(x_out))
        return x_out


# ---------------------------------------------------------------------------
# Patch Merging (spatial 2x down-sampling, channel 2x up-sampling)
# ---------------------------------------------------------------------------

class PatchMerging(nn.Module):
    """
    Merge groups of 2x2 neighbouring tokens into a single token, doubling the
    channel dimension and halving spatial resolution.

    (B, H, W, C) -> (B, H/2, W/2, 2C)
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x, H, W):
        """
        Args:
            x: (B, H*W, C)
        Returns:
            (B, H/2 * W/2, 2C)
        """
        B, L, C = x.shape
        assert L == H * W
        x = x.view(B, H, W, C)

        # Group 2x2 neighbouring patches
        x = x.view(B, H // 2, 2, W // 2, 2, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()  # (B, H/2, W/2, 2, 2, C)
        x = x.view(B, H // 2, W // 2, 4 * C)

        x = self.norm(x)
        x = self.reduction(x)  # (B, H/2, W/2, 2C)
        x = x.view(B, -1, 2 * C)
        return x


# ---------------------------------------------------------------------------
# Patch Expanding (spatial 2x up-sampling, channel 2x down-sampling)
# ---------------------------------------------------------------------------

class PatchExpanding(nn.Module):
    """
    Expand each token into a 2x2 patch, doubling spatial resolution and
    halving the channel dimension.

    (B, H, W, C) -> (B, 2H, 2W, C/2)
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.expand = nn.Linear(dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(dim // 2)

    def forward(self, x, H, W):
        """
        Args:
            x: (B, H*W, C)
        Returns:
            (B, 2H*2W, C/2)
        """
        B, L, C = x.shape
        assert L == H * W

        x = self.expand(x)  # (B, H*W, 2C)
        x = x.view(B, H, W, 2 * C)

        # Rearrange: split the 2C channels into spatial 2x2 blocks.
        # The 2C channels encode (2 positions along H) x (2 positions along W) x (C/2 features).
        x = x.view(B, H, W, 2, 2, C // 2)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()  # (B, H, 2, W, 2, C/2)
        x = x.view(B, H * 2, W * 2, C // 2)

        x = self.norm(x)
        x = x.view(B, -1, C // 2)
        return x


# ---------------------------------------------------------------------------
# Basic Layer (one encoder / decoder stage)
# ---------------------------------------------------------------------------

class BasicLayer(nn.Module):
    """
    A single encoder or decoder stage consisting of *depth* consecutive
    SwinTransformerBlocks.  In each pair of blocks the first uses regular
    windows and the second uses shifted windows.
    """

    def __init__(self, dim, depth, num_heads, window_size, mlp_ratio=4., drop=0.):
        super().__init__()
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                drop=drop,
            )
            for i in range(depth)
        ])

    def forward(self, x, H, W):
        for blk in self.blocks:
            blk.H = H
            blk.W = W
            x = blk(x)
        return x


# ---------------------------------------------------------------------------
# Swin-UNet
# ---------------------------------------------------------------------------

class SwinUNet(nn.Module):
    """
    Swin-UNet: a pure-Transformer U-shaped architecture for dense prediction.

    Encoder-decoder with skip connections, using Swin Transformer blocks with
    shifted windows.  Patch Embedding tokenises the input; Patch Merging /
    Patch Expanding change spatial resolution.

    Args:
        in_channels:  Number of input image channels (default 3).
        out_channels: Number of output segmentation channels (default 1).
        img_size:     Input image spatial size (assumes square, default 256).
        embed_dim:    Patch embedding dimension (default 96).  Subsequent
                      stages double: 96 -> 192 -> 384 -> 768.
        depths:       Number of Swin blocks in each encoder stage.
        num_heads:    Number of attention heads in each encoder stage.
        window_size:  Window size for local self-attention (default 8).
                      Must evenly divide all intermediate feature-map sizes.
        mlp_ratio:    MLP hidden-dim / block-dim ratio.
    """

    def __init__(
        self,
        in_channels=3,
        out_channels=1,
        img_size=256,
        embed_dim=96,
        depths=(2, 2, 6, 2),
        num_heads=(3, 6, 12, 24),
        window_size=8,
        mlp_ratio=4.,
        **kwargs,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.img_size = img_size
        self.embed_dim = embed_dim
        self.num_stages = len(depths)
        self.window_size = window_size

        # Feature-map spatial size after patch embedding
        self.patch_grid = img_size // 4  # 4x4 patch conv with stride 4

        # ------------------------------------------------------------------
        # Patch Embedding
        # ------------------------------------------------------------------
        self.patch_embed = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=4, stride=4),
        )
        self.patch_norm = nn.LayerNorm(embed_dim)

        # ------------------------------------------------------------------
        # Encoder
        # ------------------------------------------------------------------
        self.encoder_layers = nn.ModuleList()
        self.downsample_layers = nn.ModuleList()

        dims = []  # store channel dim at each encoder stage for skip connections
        cur_dim = embed_dim
        for i in range(self.num_stages):
            dims.append(cur_dim)
            self.encoder_layers.append(
                BasicLayer(
                    dim=cur_dim,
                    depth=depths[i],
                    num_heads=num_heads[i],
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                )
            )
            # Downsample between stages (not after the last one)
            if i < self.num_stages - 1:
                self.downsample_layers.append(PatchMerging(cur_dim))
                cur_dim *= 2
            else:
                self.downsample_layers.append(nn.Identity())

        # ------------------------------------------------------------------
        # Bottleneck
        # ------------------------------------------------------------------
        bottleneck_dim = cur_dim  # same as last encoder stage
        self.bottleneck = BasicLayer(
            dim=bottleneck_dim,
            depth=2,
            num_heads=num_heads[-1],
            window_size=window_size,
            mlp_ratio=mlp_ratio,
        )

        # ------------------------------------------------------------------
        # Decoder
        # ------------------------------------------------------------------
        # After upsampling 2x from the bottleneck (or previous decoder stage),
        # the spatial resolution matches the *previous* encoder stage.
        # So decoder stage k concats with encoder skip at index (num_stages-2-k).
        # We build (num_stages-1) decoder stages with skip connections,
        # plus a final PatchExpanding to go from patch_grid to 2*patch_grid.
        self.upsample_layers = nn.ModuleList()
        self.decoder_concat_layers = nn.ModuleList()
        self.decoder_layers = nn.ModuleList()

        for k in range(self.num_stages - 1):
            skip_idx = self.num_stages - 2 - k  # 2, 1, 0 for 4 stages
            skip_dim = dims[skip_idx]

            # Upsample (expand spatial resolution 2x, halve channels)
            self.upsample_layers.append(PatchExpanding(cur_dim))
            cur_dim = cur_dim // 2

            # After concat with skip connection, project back to skip_dim
            self.decoder_concat_layers.append(
                nn.Sequential(
                    nn.Linear(cur_dim + skip_dim, skip_dim),
                    nn.LayerNorm(skip_dim),
                )
            )

            self.decoder_layers.append(
                BasicLayer(
                    dim=skip_dim,
                    depth=depths[skip_idx],
                    num_heads=num_heads[skip_idx],
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                )
            )
            cur_dim = skip_dim

        # Restore the 4x patch embedding factor in two learned 2x expansions.
        self.final_upsample = PatchExpanding(cur_dim)
        self.final_norm = nn.LayerNorm(cur_dim // 2)
        cur_dim = cur_dim // 2
        self.output_upsample = PatchExpanding(cur_dim)
        self.output_norm = nn.LayerNorm(cur_dim // 2)
        cur_dim = cur_dim // 2

        # ------------------------------------------------------------------
        # Segmentation Head
        # ------------------------------------------------------------------
        self.norm = nn.LayerNorm(cur_dim)
        self.head = nn.Linear(cur_dim, out_channels)

        # Initialize weights
        self.apply(self._init_weights)

    # ------------------------------------------------------------------
    # Weight initialisation helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, x):
        """
        Args:
            x: (B, in_channels, img_size, img_size)

        Returns:
            (B, out_channels, img_size, img_size)
        """
        B = x.shape[0]

        # --- Patch Embedding ---
        x = self.patch_embed(x)  # (B, C, H/4, W/4)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        x = self.patch_norm(x)

        # --- Encoder ---
        skip_features = []
        for i in range(self.num_stages):
            x = self.encoder_layers[i](x, H, W)
            skip_features.append(x)

            if i < self.num_stages - 1:
                x = self.downsample_layers[i](x, H, W)
                H, W = H // 2, W // 2

        # --- Bottleneck ---
        x = self.bottleneck(x, H, W)

        # --- Decoder ---
        for k in range(self.num_stages - 1):
            skip_idx = self.num_stages - 2 - k
            skip = skip_features[skip_idx]

            # Upsample
            x = self.upsample_layers[k](x, H, W)
            H, W = H * 2, W * 2

            # Concatenate skip connection and project
            x = torch.cat([x, skip], dim=-1)
            x = self.decoder_concat_layers[k](x)

            # Decoder Swin blocks
            x = self.decoder_layers[k](x, H, W)

        # Final learned expansions: patch_grid -> 2*patch_grid -> input size
        x = self.final_upsample(x, H, W)
        H, W = H * 2, W * 2
        x = self.final_norm(x)
        x = self.output_upsample(x, H, W)
        H, W = H * 2, W * 2
        x = self.output_norm(x)

        # --- Segmentation Head ---
        x = self.norm(x)
        x = self.head(x)  # (B, H*W, out_channels)

        # The learned expansions already restore input resolution.
        x = x.transpose(1, 2).view(B, self.out_channels, H, W)
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(
                x, size=(self.img_size, self.img_size),
                mode='bilinear', align_corners=False,
            )
        return x


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SwinUNet(
        in_channels=3,
        out_channels=1,
        img_size=256,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=8,
    ).to(device)

    # Print parameter count
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # Forward pass test
    dummy = torch.randn(1, 3, 256, 256, device=device)
    with torch.no_grad():
        out = model(dummy)
    print(f"Input shape:  {dummy.shape}")
    print(f"Output shape: {out.shape}")
    assert out.shape == (1, 1, 256, 256), f"Expected (1,1,256,256), got {out.shape}"
    print("Smoke test PASSED.")
