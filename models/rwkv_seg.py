"""
Pure RWKV Segmentation Model (RWKVSeg)
========================================
U-shaped encoder-decoder using RWKV token-mixing and channel-mixing blocks,
following the macro-structure of Swin-UNet but replacing all attention/MLP
with RWKV v4/v5 primitives.

Architecture overview (default config, img_size=256, embed_dim=64):

    Input  (B, 3, 256, 256)
      |
    PatchEmbed (4x4 conv, stride 4)        -> (B, 64*64, 64)
      |
    Encoder stage 0  [2 RWKVBlocks]        -> (B, 64*64, 64)   [skip 0]
      PatchMerging                          -> (B, 32*32, 128)
    Encoder stage 1  [2 RWKVBlocks]        -> (B, 32*32, 128)  [skip 1]
      PatchMerging                          -> (B, 16*16, 256)
    Encoder stage 2  [6 RWKVBlocks]        -> (B, 16*16, 256)  [skip 2]
      PatchMerging                          -> (B, 8*8,   512)
    Encoder stage 3  [2 RWKVBlocks]        -> (B, 8*8,   512)  (no merge)
      |
    Bottleneck       [2 RWKVBlocks]        -> (B, 8*8,   512)
      |
    Decoder stage 0: PatchExpand -> cat skip2 -> Linear -> [6 RWKVBlocks]
                                            -> (B, 16*16, 256)
    Decoder stage 1: PatchExpand -> cat skip1 -> Linear -> [2 RWKVBlocks]
                                            -> (B, 32*32, 128)
    Decoder stage 2: PatchExpand -> cat skip0 -> Linear -> [2 RWKVBlocks]
                                            -> (B, 64*64, 64)
      |
    Head: LayerNorm -> Linear -> reshape -> bilinear 4x upsample
                                           -> (B, 1, 256, 256)

No custom CUDA kernels -- pure Python / PyTorch only.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Patch Embedding / Merging / Expanding  (Swin-UNet style)
# ---------------------------------------------------------------------------

class PatchEmbed(nn.Module):
    """Image -> patch tokens via non-overlapping 4x4 convolution + LayerNorm."""

    def __init__(self, in_channels=3, embed_dim=64, patch_size=4):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.proj(x)                       # (B, embed_dim, H/P, W/P)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)       # (B, H/P * W/P, embed_dim)
        x = self.norm(x)
        return x, (H, W)


class PatchMerging(nn.Module):
    """Downsample spatial resolution by 2x and double the channel count.

    Groups 2x2 neighbouring tokens, concatenates them (4*C channels),
    applies LayerNorm + Linear to project to 2*C.
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x, H, W):
        # x: (B, H*W, C)
        B, _, C = x.shape
        x = x.view(B, H, W, C)

        x0 = x[:, 0::2, 0::2, :]   # top-left      (B, H/2, W/2, C)
        x1 = x[:, 1::2, 0::2, :]   # bottom-left
        x2 = x[:, 0::2, 1::2, :]   # top-right
        x3 = x[:, 1::2, 1::2, :]   # bottom-right

        x = torch.cat([x0, x1, x2, x3], dim=-1)  # (B, H/2, W/2, 4C)
        x = x.view(B, -1, 4 * C)                  # (B, H/2 * W/2, 4C)

        x = self.norm(x)
        x = self.reduction(x)                      # (B, H/2 * W/2, 2C)
        return x, (H // 2, W // 2)


class PatchExpanding(nn.Module):
    """Upsample spatial resolution by 2x and halve the channel count.

    Linear projects to 2*dim channels, then rearranges into a 2x larger grid.
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.linear = nn.Linear(dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(dim // 2)

    def forward(self, x, H, W):
        # x: (B, H*W, C)
        B, _, C = x.shape
        x = self.linear(x)                         # (B, H*W, 2C)
        x = x.view(B, H, W, 2 * C)

        # Rearrange: interleave rows then columns
        x = x.view(B, H, W * 2, C)                # split channel dim in half -> width
        x = x.view(B, H * 2, W * 2, C // 2)       # split remaining -> height

        x = x.view(B, -1, C // 2)                  # (B, 2H * 2W, C/2)
        x = self.norm(x)
        return x, (H * 2, W * 2)


# ---------------------------------------------------------------------------
# WKV core  (pure Python, no CUDA)
# ---------------------------------------------------------------------------

def wkv_forward(K, V, w, B, T, C):
    """RWKV v4/v5 Weighted Key-Value computation -- pure Python loop.

    For each timestep *t* the running state (aa, bb) accumulates past
    information with exponential decay ``exp(-exp(w))`` and the output
    is the normalised weighted sum::

        out[t] = (aa + exp(K[t]) * V[t]) / (bb + exp(K[t]) + eps)

    Args:
        K: (B, T, C)  keys
        V: (B, T, C)  values
        w: (C,)       learnable log-decay parameter
        B, T, C:      shape dimensions

    Returns:
        out: (B, T, C)
    """
    device = V.device
    dtype = V.dtype

    out = torch.zeros(B, T, C, device=device, dtype=dtype)
    aa = torch.zeros(B, C, device=device, dtype=dtype)
    bb = torch.zeros(B, C, device=device, dtype=dtype)

    # Pre-compute per-channel decay factor  (1, C)
    decay = torch.exp(-torch.exp(w)).unsqueeze(0)   # values in (0, 1)

    for t in range(T):
        kk = K[:, t, :]                               # (B, C)
        vv = V[:, t, :]                               # (B, C)
        ek = torch.exp(kk)                             # (B, C)

        out[:, t, :] = (aa + ek * vv) / (bb + ek + 1e-8)

        aa = aa * decay + ek * vv
        bb = bb * decay + ek

    return out


def bidirectional_wkv(K, V, w, B, T, C):
    """Run WKV in forward and reverse temporal order, then average.

    This gives every spatial token access to context from both raster-scan
    directions, analogous to bidirectional RNNs.
    """
    # Forward pass
    out_fwd = wkv_forward(K, V, w, B, T, C)

    # Reverse pass
    K_rev = torch.flip(K, [1]).contiguous()
    V_rev = torch.flip(V, [1]).contiguous()
    out_bwd = wkv_forward(K_rev, V_rev, w, B, T, C)
    out_bwd = torch.flip(out_bwd, [1]).contiguous()

    return (out_fwd + out_bwd) * 0.5


# ---------------------------------------------------------------------------
# TimeMixing  (simplified RWKV v4/v5 spatial token mixer)
# ---------------------------------------------------------------------------

class TimeMixing(nn.Module):
    """RWKV TimeMixing adapted for 2-D spatial tokens.

    1. Interpolate with shifted input:
       ``x_tm = mu * x + (1 - mu) * shift_1(x)``
       where *mu* is a learnable sigmoid-gated mixing ratio and *shift_1*
       prepends a zero token (causal shift along the flattened spatial axis).
    2. Project to R (receptance, sigmoid), K (key), V (value).
    3. Bidirectional WKV to mix information across all spatial tokens.
    4. Gate: ``output = R * WKV(K, V)`` then linear projection.
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        # Learnable sigmoid-gated mixing weight
        self.time_mix = nn.Parameter(torch.zeros(1, 1, dim))

        # Decay parameter for WKV  (per-channel)
        self.time_decay = nn.Parameter(torch.zeros(dim))

        # Projections
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.receptance = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        """
        Args:
            x: (B, T, C)  spatial token sequence  (T = H * W)
        Returns:
            (B, T, C)
        """
        B, T, C = x.shape

        # --- time-shift: prepend zero along T, drop last -----------------
        # F.pad pads from the last dim backward: (C_left, C_right, T_left, T_right)
        shifted = F.pad(x, (0, 0, 1, 0))[:, :T, :]           # (B, T, C)

        # --- interpolate --------------------------------------------------
        mu = torch.sigmoid(self.time_mix)                     # (1, 1, C)
        x_tm = mu * x + (1.0 - mu) * shifted                 # (B, T, C)

        # --- project to K / V / R ----------------------------------------
        k = self.key(x_tm)                                    # (B, T, C)
        v = self.value(x_tm)                                  # (B, T, C)
        r = torch.sigmoid(self.receptance(x_tm))              # (B, T, C)

        # --- bidirectional WKV -------------------------------------------
        wkv_out = bidirectional_wkv(k, v, self.time_decay, B, T, C)

        # --- gate + output projection ------------------------------------
        out = r * wkv_out                                     # (B, T, C)
        out = self.output(out)                                # (B, T, C)
        return out


# ---------------------------------------------------------------------------
# ChannelMixing  (gated FFN with squared-ReLU)
# ---------------------------------------------------------------------------

class ChannelMixing(nn.Module):
    """RWKV ChannelMixing.

    1. ``x_cm = mu' * x + (1 - mu') * shift_1(x)``
    2. ``R' = sigmoid(Linear(x_cm))``,  ``K' = Linear(x_cm)``
    3. ``output = R' * Linear(ReLU(K')^2)``
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        self.channel_mix = nn.Parameter(torch.zeros(1, 1, dim))

        self.receptance = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        """
        Args:
            x: (B, T, C)
        Returns:
            (B, T, C)
        """
        B, T, C = x.shape

        shifted = F.pad(x, (0, 0, 1, 0))[:, :T, :]           # (B, T, C)

        mu = torch.sigmoid(self.channel_mix)
        x_cm = mu * x + (1.0 - mu) * shifted

        r = torch.sigmoid(self.receptance(x_cm))              # (B, T, C)
        k = self.key(x_cm)                                    # (B, T, C)
        k = F.relu(k) ** 2                                    # squared ReLU
        v = self.value(k)                                     # (B, T, C)

        return r * v                                          # (B, T, C)


# ---------------------------------------------------------------------------
# RWKV Block
# ---------------------------------------------------------------------------

class RWKVBlock(nn.Module):
    """Single RWKV block:
        x = x + DropPath(TimeMixing(LayerNorm(x)))
        x = x + DropPath(ChannelMixing(LayerNorm(x)))
    """

    def __init__(self, dim, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.time_mixing = TimeMixing(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.channel_mixing = ChannelMixing(dim)

        if drop_path > 0.0:
            from timm.layers import DropPath
            self.drop_path1 = DropPath(drop_path)
            self.drop_path2 = DropPath(drop_path)
        else:
            self.drop_path1 = nn.Identity()
            self.drop_path2 = nn.Identity()

    def forward(self, x):
        """
        Args:
            x: (B, T, C)  token sequence
        Returns:
            (B, T, C)
        """
        x = x + self.drop_path1(self.time_mixing(self.norm1(x)))
        x = x + self.drop_path2(self.channel_mixing(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# RWKVSeg  --  full model
# ---------------------------------------------------------------------------

class RWKVSeg(nn.Module):
    """Pure RWKV segmentation model with a Swin-UNet-style U-shape.

    Encoder -- 4 stages of N RWKVBlocks; first 3 stages followed by PatchMerging
    Bottleneck -- 2 RWKVBlocks (same resolution as last encoder stage)
    Decoder -- 3 stages of PatchExpanding + skip-concat + Linear + N RWKVBlocks
    Head -- LayerNorm + per-token Linear + reshape + bilinear upsample

    The architecture follows the same macro-structure as Swin-UNet:
      * ``len(depths)`` encoder stages with PatchMerging after all but the last
      * ``len(depths) - 1`` decoder stages, each upsampling once and fusing
        with the corresponding encoder skip connection

    Args:
        in_channels  (int): Number of input image channels.     Default: 3
        out_channels (int): Number of output mask channels.     Default: 1
        img_size     (int): Spatial size of the input image.    Default: 256
        embed_dim    (int): Base embedding dimension (C).       Default: 64
        depths      (list): Number of RWKVBlocks per encoder stage.
                            Decoder depths mirror the first N-1 encoder
                            stages in reverse.  Default: [2, 2, 6, 2]
        drop_path_rate (float): Stochastic depth rate.           Default: 0.1
    """

    def __init__(
        self,
        in_channels=3,
        out_channels=1,
        img_size=256,
        embed_dim=64,
        depths=None,
        drop_path_rate=0.1,
        **kwargs,
    ):
        super().__init__()

        if depths is None:
            depths = [2, 2, 6, 2]

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.img_size = img_size
        self.embed_dim = embed_dim
        self.depths = depths
        self.num_stages = len(depths)              # e.g. 4
        self.num_dec_stages = self.num_stages - 1  # e.g. 3
        self.patch_size = 4

        # ---- Patch Embedding --------------------------------------------
        self.patch_embed = PatchEmbed(in_channels, embed_dim, patch_size=self.patch_size)
        patch_grid = img_size // self.patch_size          # 64 for img_size=256

        # ---- Build stochastic-depth schedule ----------------------------
        # Total blocks = encoder + bottleneck + decoder
        n_dec_blocks = sum(depths[:self.num_dec_stages])   # [2,2,6] -> 10
        total_blocks = sum(depths) + 2 + n_dec_blocks
        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, total_blocks)
        ]
        idx = 0

        # ---- Encoder ----------------------------------------------------
        # num_stages encoder stages.
        # PatchMerging after stages 0 .. num_stages-2 (not after the last).
        self.encoder_stages = nn.ModuleList()
        self.encoder_merges = nn.ModuleList()
        enc_dims = []

        for i in range(self.num_stages):
            dim = embed_dim * (2 ** i)
            enc_dims.append(dim)
            stage_blocks = nn.ModuleList([
                RWKVBlock(dim, drop_path=dpr[idx + j]) for j in range(depths[i])
            ])
            idx += depths[i]
            self.encoder_stages.append(stage_blocks)

            # Merge after all stages except the last
            if i < self.num_stages - 1:
                self.encoder_merges.append(PatchMerging(dim))
            else:
                self.encoder_merges.append(nn.Identity())

        # ---- Bottleneck -------------------------------------------------
        bottleneck_dim = enc_dims[-1]
        self.bottleneck = nn.ModuleList([
            RWKVBlock(bottleneck_dim, drop_path=dpr[idx + j]) for j in range(2)
        ])
        idx += 2

        # ---- Decoder ----------------------------------------------------
        # num_dec_stages = num_stages - 1 decoder stages.
        # Decoder depths mirror the first (num_stages-1) encoder depths in
        # reverse order.  E.g. depths=[2,2,6,2] -> dec_depths=[6,2,2].
        dec_depths = list(reversed(depths[:self.num_dec_stages]))

        self.decoder_expands = nn.ModuleList()
        self.decoder_fusions = nn.ModuleList()
        self.decoder_stages = nn.ModuleList()

        for i in range(self.num_dec_stages):
            # Dimension entering this decoder stage
            # dec 0: from bottleneck (dim = enc_dims[-1])
            # dec i>0: from previous dec stage output = enc_dims[num_stages - 1 - i]
            if i == 0:
                cur_dim = bottleneck_dim
            else:
                cur_dim = enc_dims[self.num_stages - 1 - i]

            # Skip connection comes from encoder stage (num_stages - 2 - i)
            # dec 0 -> enc 2,  dec 1 -> enc 1,  dec 2 -> enc 0
            skip_idx = self.num_stages - 2 - i
            skip_dim = enc_dims[skip_idx]

            # After PatchExpanding: channels = cur_dim / 2
            # After concat with skip: cur_dim/2 + skip_dim = 2 * skip_dim
            #   (since cur_dim/2 == skip_dim by construction)
            target_dim = skip_dim

            self.decoder_expands.append(PatchExpanding(cur_dim))

            self.decoder_fusions.append(nn.Sequential(
                nn.LayerNorm(2 * target_dim),
                nn.Linear(2 * target_dim, target_dim, bias=False),
            ))

            stage_blocks = nn.ModuleList([
                RWKVBlock(target_dim, drop_path=dpr[idx + j])
                for j in range(dec_depths[i])
            ])
            idx += dec_depths[i]
            self.decoder_stages.append(stage_blocks)

        # ---- Segmentation Head ------------------------------------------
        # After the last decoder stage the token dim is enc_dims[0] = embed_dim.
        head_dim = embed_dim
        self.head_norm = nn.LayerNorm(head_dim)
        self.head_linear = nn.Linear(head_dim, out_channels, bias=False)

        # The last decoder stage output lives on the patch-grid (H/P x W/P).
        # Bilinear upsample by patch_size to recover the full image resolution.
        self.head_up_factor = self.patch_size                # = 4

        # ---- Weight initialisation --------------------------------------
        self.apply(self._init_weights)

    # --------------------------------------------------------------------- #
    # Weight init                                                            #
    # --------------------------------------------------------------------- #
    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, nn.LayerNorm):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    # --------------------------------------------------------------------- #
    # Forward                                                                #
    # --------------------------------------------------------------------- #
    def forward(self, x):
        """
        Args:
            x: (B, in_channels, img_size, img_size)  input image tensor
        Returns:
            (B, out_channels, img_size, img_size)    segmentation logits
        """
        B = x.shape[0]

        # ---- Patch Embedding ----
        x, (H, W) = self.patch_embed(x)                   # (B, H0*W0, C)

        # ---- Encoder (save skip connections before each merge) ----
        skips = []
        for i in range(self.num_stages):
            for blk in self.encoder_stages[i]:
                x = blk(x)                                 # (B, H*W, Ci)
            skips.append(x)

            if i < self.num_stages - 1:
                x, (H, W) = self.encoder_merges[i](x, H, W)

        # ---- Bottleneck ----
        for blk in self.bottleneck:
            x = blk(x)                                     # (B, Hn*Wn, Cn)

        # ---- Decoder ----
        for i in range(self.num_dec_stages):
            # Upsample 2x
            x, (H, W) = self.decoder_expands[i](x, H, W)

            # Concatenate skip connection
            skip_idx = self.num_stages - 2 - i
            skip = skips[skip_idx]
            x = torch.cat([x, skip], dim=-1)               # (B, H*W, 2*target)

            # Fusion (LayerNorm + Linear)
            x = self.decoder_fusions[i](x)                 # (B, H*W, target)

            # RWKV blocks
            for blk in self.decoder_stages[i]:
                x = blk(x)

        # ---- Head ----
        x = self.head_norm(x)                              # (B, H0*W0, C)
        x = self.head_linear(x)                            # (B, H0*W0, out_channels)

        H0 = W0 = self.img_size // self.patch_size
        x = x.transpose(1, 2).reshape(B, self.out_channels, H0, W0)

        if self.head_up_factor > 1:
            x = F.interpolate(
                x,
                scale_factor=float(self.head_up_factor),
                mode="bilinear",
                align_corners=False,
            )

        return x                                            # (B, out_channels, img_size, img_size)


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RWKVSeg(
        in_channels=3,
        out_channels=1,
        img_size=256,
        embed_dim=64,
        depths=[2, 2, 6, 2],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"RWKVSeg parameter count: {n_params:,}")

    dummy = torch.randn(1, 3, 256, 256, device=device)
    with torch.no_grad():
        out = model(dummy)
    print(f"Input  shape: {dummy.shape}")
    print(f"Output shape: {out.shape}")
    assert out.shape == (1, 1, 256, 256), f"Expected (1,1,256,256), got {out.shape}"
    print("Sanity check PASSED.")
