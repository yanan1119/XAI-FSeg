"""
GPDA-SwinUNet: Swin Transformer U-Net + GPDA modules
在SwinUNet的编码器各stage后插入GPDA，提供可解释注意力输出

SwinUNet内部使用序列格式 (B, N, C)，GPDA需要空间格式 (B, C, H, W)，
在每个stage后进行格式转换。与GPDA-TransUNet的处理方式一致。

需要 models/swin_unet.py 提供 SwinUNet 类。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from models.components.gpda import GradientPriorDistilledAttention, EdgePreservingLoss
from models.components.ccar import CausalConstrainedAttentionReweighting
from models.components.msap import MultiScaleAttentionPyramid

try:
    from models.swin_unet import SwinUNet
    _HAS_SWIN_UNET = True
except Exception as e:
    _HAS_SWIN_UNET = False
    _SW_IMPORT_ERROR = str(e)


class GPDASwinUNet(nn.Module):
    """
    GPDA-SwinUNet
    包装SwinUNet，在encoder各stage后插入GPDA模块。
    SwinUNet内部使用序列格式 (B, N, C)，在每个encoder stage之后转换为
    (B, C, H, W) 应用GPDA，再转换回去。

    Actual SwinUNet attributes used:
      - patch_embed: 4x4 patch convolution
      - patch_norm: LayerNorm after patch embedding
      - encoder_layers: nn.ModuleList of 4 encoder stages (BasicLayer)
      - downsample_layers: nn.ModuleList of PatchMerging layers
      - bottleneck: bottleneck BasicLayer
      - upsample_layers: nn.ModuleList of PatchExpanding layers
      - decoder_concat_layers: nn.ModuleList for skip-connection projection
      - decoder_layers: nn.ModuleList of decoder stages (BasicLayer)
      - final_upsample: final PatchExpanding
      - final_norm: LayerNorm after final upsample
      - output_upsample: second PatchExpanding restoring the remaining 2x scale
      - output_norm: LayerNorm after the second output upsample
      - norm: LayerNorm before head
      - head: Linear output projection
    """
    def __init__(self, n_channels=3, n_classes=1, img_size=256,
                 embed_dim=96, depths=None, num_heads=None,
                 window_size=8, mlp_ratio=4., dropout=0.1,
                 use_gpda=True, use_ccar=True, use_msap=True,
                 gpda_positions=None,
                 gpda_config=None, ccar_config=None, msap_config=None):
        super().__init__()
        if not _HAS_SWIN_UNET:
            raise ImportError(
                f"SwinUNet not available: {_SW_IMPORT_ERROR}\n"
                f"Please create models/swin_unet.py with a SwinUNet class, or install the "
                f"required dependencies."
            )

        self.n_channels = n_channels
        self.n_classes = n_classes
        self.img_size = img_size
        self.use_gpda = use_gpda
        self.use_ccar = use_ccar
        self.use_msap = use_msap

        if depths is None:
            depths = [2, 2, 6, 2]
        if num_heads is None:
            num_heads = [3, 6, 12, 24]
        self.num_stages = len(depths)
        self.depths = depths
        dims = [embed_dim * (2 ** i) for i in range(self.num_stages)]
        self.dims = dims

        # Default GPDA positions: 4 encoder stages (0-indexed)
        if gpda_positions is None:
            gpda_positions = [f'enc{i}' for i in range(self.num_stages)]
        self.gpda_positions = [p.lower() for p in gpda_positions]

        if gpda_config is None:
            gpda_config = {'lambda_align': 0.1, 'use_edge_loss': True, 'edge_loss_weight': 0.05}
        if ccar_config is None:
            ccar_config = {'causal_weight': 0.15, 'apply_stages': [1, 2, 3, 4]}
        if msap_config is None:
            msap_config = {'num_scales': 4, 'fusion_strength': 0.3}

        self.gpda_config = gpda_config
        self.ccar_config = ccar_config
        self.msap_config = msap_config
        self.modify_features = bool(gpda_config.get('modify_features', True))

        # ---- Swin UNet backbone ----
        self.backbone = SwinUNet(
            in_channels=n_channels,
            out_channels=n_classes,
            img_size=img_size,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
        )

        # Patch embedding info (for spatial dimension tracking)
        self.patch_size = 4
        self.H0 = self.W0 = img_size // self.patch_size  # spatial dims after patch embed

        # ---- Position → channel mapping: encoder + bottleneck + decoder ----
        pos_to_channels = {}
        for i in range(self.num_stages):
            pos_to_channels[f'enc{i}'] = dims[i]
        pos_to_channels['bottleneck'] = dims[-1]
        for j in range(1, self.num_stages + 1):
            pos_to_channels[f'dec{j}'] = dims[max(0, self.num_stages - j)]

        self.gpda_modules = nn.ModuleDict()
        for pos in self.gpda_positions:
            if pos in pos_to_channels:
                self.gpda_modules[pos] = GradientPriorDistilledAttention(
                    pos_to_channels[pos], max_spatial_size=32
                )
        self.edge_loss_fn = EdgePreservingLoss()

        # ---- CCAR modules ----
        self.ccar_modules = nn.ModuleDict()
        ccar_stages = ccar_config.get('apply_stages', list(range(1, len(self.gpda_positions) + 1)))
        for stage in ccar_stages:
            if stage <= len(self.gpda_positions):
                pos = self.gpda_positions[stage - 1]
                ch = pos_to_channels.get(pos, dims[-1])
                self.ccar_modules[str(stage)] = CausalConstrainedAttentionReweighting(
                    ch, ccar_config.get('causal_weight', 0.15),
                    normalize_output=ccar_config.get('renormalize_output', True),
                )

        # ---- MSAP ----
        num_scales = min(msap_config.get('num_scales', 4), len(self.gpda_positions))
        if num_scales < 1:
            num_scales = 1
        self.msap_num_scales = num_scales
        msap_channels = []
        for pos in self.gpda_positions[:num_scales]:
            msap_channels.append(pos_to_channels.get(pos, dims[-1]))
        if len(msap_channels) == 0:
            msap_channels = [dims[0]]
        self.msap = MultiScaleAttentionPyramid(
            msap_channels, len(msap_channels),
            fusion_strength=msap_config.get('fusion_strength', 0.3)
        )

    def _apply_gpda(self, x_seq, H, W, pos_name, gradcam_target, B):
        """
        Apply GPDA on sequence-format features by converting to spatial format.
        Args:
            x_seq: (B, H*W, C) sequence features
            H, W: current spatial dimensions
            pos_name: GPDA position name
            gradcam_target: Grad-CAM interpretability guidance
            B: batch size
        Returns:
            x_seq: (B, H*W, C) processed sequence features
            attn_map: attention map or None
            loss: alignment loss
        """
        if not self.use_gpda or pos_name not in self.gpda_modules:
            return x_seq, None, 0.0

        # Convert (B, H*W, C) -> (B, C, H, W)
        feat_spatial = x_seq.transpose(1, 2).contiguous().view(B, -1, H, W)
        gpda_input = feat_spatial if self.modify_features else feat_spatial.detach()
        out, attn_map, align_loss = self.gpda_modules[pos_name](gpda_input, gradcam_target)
        if not self.modify_features:
            out = feat_spatial
        # Convert back (B, C, H, W) -> (B, H*W, C)
        x_seq = out.view(B, -1, H * W).transpose(1, 2).contiguous()
        return x_seq, attn_map, align_loss

    def forward(self, x, gradcam_target=None, return_all=False):
        B, C_in, H_img, W_img = x.shape
        H, W = self.H0, self.W0

        align_losses = []
        attention_maps = []
        encoder_features_spatial = []  # (B, C, H, W) for CCAR/MSAP

        # ---- Patch Embedding ----
        # patch_embed is nn.Sequential(nn.Conv2d(...)) -> (B, C, H/4, W/4)
        x = self.backbone.patch_embed(x)
        B, C, H, W = x.shape
        # Flatten to sequence: (B, C, H, W) -> (B, H*W, C)
        x = x.flatten(2).transpose(1, 2)
        x = self.backbone.patch_norm(x)

        # ---- Encoder stages with GPDA ----
        skip_features = []
        for i in range(self.num_stages):
            # Run encoder stage: BasicLayer(x, H, W) -> (B, H*W, C)
            x = self.backbone.encoder_layers[i](x, H, W)

            # Apply GPDA (convert to spatial, apply, convert back)
            pos_name = f'enc{i}'
            x, attn_map, loss = self._apply_gpda(x, H, W, pos_name, gradcam_target, B)

            if attn_map is not None:
                align_losses.append(loss)
                attention_maps.append((attn_map.unsqueeze(1), pos_name))

            # Save spatial feature for CCAR/MSAP
            feat_spatial = x.transpose(1, 2).contiguous().view(B, -1, H, W)
            encoder_features_spatial.append(feat_spatial)

            # Save skip connection and downsample (except after last stage)
            skip_features.append(x.clone())
            if i < self.num_stages - 1:
                x = self.backbone.downsample_layers[i](x, H, W)
                H, W = H // 2, W // 2

        # ---- Bottleneck ----
        x = self.backbone.bottleneck(x, H, W)

        # GPDA at bottleneck (if configured)
        x, attn_bn, loss_bn = self._apply_gpda(x, H, W, 'bottleneck', gradcam_target, B)
        if attn_bn is not None:
            align_losses.append(loss_bn)
            attention_maps.append((attn_bn.unsqueeze(1), 'bottleneck'))

        feat_bn = x.transpose(1, 2).contiguous().view(B, -1, H, W)
        encoder_features_spatial.append(feat_bn)

        # ---- Decoder stages (num_stages - 1 stages with skip connections) ----
        for k in range(self.num_stages - 1):
            skip_idx = self.num_stages - 2 - k
            skip = skip_features[skip_idx]

            # Upsample: PatchExpanding(x, H, W) -> (B, 2H*2W, C/2)
            x = self.backbone.upsample_layers[k](x, H, W)
            H, W = H * 2, W * 2

            # Concatenate skip connection and project
            x = torch.cat([x, skip], dim=-1)
            x = self.backbone.decoder_concat_layers[k](x)

            # Decoder Swin blocks
            x = self.backbone.decoder_layers[k](x, H, W)

        # GPDA at decoder positions (e.g. dec4) — before final_upsample, channels=dims[0]
        for pos in self.gpda_positions:
            if pos.startswith('dec') and pos in self.gpda_modules:
                x, attn_map, loss = self._apply_gpda(x, H, W, pos, gradcam_target, B)
                if attn_map is not None:
                    align_losses.append(loss)
                    attention_maps.append((attn_map.unsqueeze(1), pos))

        # ---- Final upsample and head ----
        # The shared SwinUNet restores the 4x patch-embedding stride in two
        # learned 2x expansions (64 -> 128 -> 256 for a 256px input).  Keep
        # this wrapper on the same path; using only ``final_upsample`` leaves
        # a half-resolution token grid and also feeds the wrong channel count
        # into ``backbone.norm`` after the backbone's output head was updated.
        x = self.backbone.final_upsample(x, H, W)
        H, W = H * 2, W * 2
        x = self.backbone.final_norm(x)
        x = self.backbone.output_upsample(x, H, W)
        H, W = H * 2, W * 2
        x = self.backbone.output_norm(x)

        # Segmentation head
        x = self.backbone.norm(x)
        x = self.backbone.head(x)  # (B, H*W, out_channels)

        # Reshape to spatial: (B, H*W, C) -> (B, C, H, W)
        logits = x.transpose(1, 2).contiguous().view(B, self.n_classes, H, W)

        # Interpolate to original input resolution
        if logits.shape[-2:] != (H_img, W_img):
            logits = F.interpolate(logits, size=(H_img, W_img),
                                   mode='bilinear', align_corners=False)

        # ---- Taylor seg_output for CCAR Taylor decomposition ----
        taylor_seg = None
        if self.training and self.use_ccar and len(self.ccar_modules) > 0 and getattr(self, '_taylor_enabled', True):
            taylor_seg = torch.sigmoid(logits)

        # ---- CCAR ----
        stage_map = {pos: idx + 1 for idx, pos in enumerate(self.gpda_positions)}

        calibrated_attns = []
        msap_features = []
        for (attn, pos_name) in attention_maps:
            stage = stage_map.get(pos_name, 1)
            # Find matching encoder feature by spatial size
            feat = None
            for f in encoder_features_spatial:
                if f.shape[-2:] == attn.shape[-2:]:
                    feat = f
                    break
            if feat is None:
                feat = encoder_features_spatial[-1]
                feat = F.interpolate(feat, size=attn.shape[-2:],
                                     mode='bilinear', align_corners=False)
            if not self.modify_features:
                feat = feat.detach()
            if self.use_ccar and str(stage) in self.ccar_modules:
                seg_for_ccar = None
                if taylor_seg is not None:
                    if taylor_seg.shape[-2:] != feat.shape[-2:]:
                        seg_for_ccar = F.interpolate(taylor_seg, size=feat.shape[-2:],
                                                     mode='bilinear', align_corners=False)
                    else:
                        seg_for_ccar = taylor_seg
                attn_cal, _ = self.ccar_modules[str(stage)](feat, attn.squeeze(1), seg_output=seg_for_ccar)
                calibrated_attns.append(attn_cal.unsqueeze(1))
            else:
                calibrated_attns.append(attn)
            msap_features.append(feat)

        # ---- MSAP ----
        if len(calibrated_attns) == 0:
            final_attn = torch.zeros(B, 1, H_img, W_img, device=x.device, dtype=x.dtype)
            fused_attns = [final_attn]
        elif self.use_msap and len(calibrated_attns) >= self.msap_num_scales:
            final_attn, fused_attns = self.msap(
                calibrated_attns[:self.msap_num_scales],
                msap_features[:self.msap_num_scales]
            )
        else:
            final_attn = F.interpolate(calibrated_attns[-1], size=(H_img, W_img),
                                       mode='bilinear', align_corners=False)
            fused_attns = calibrated_attns

        total_align_loss = sum(align_losses) if align_losses else 0.0

        # Ensure attention matches input resolution
        final_attn_hw = final_attn.squeeze(1) if final_attn.dim() == 4 else final_attn
        if final_attn_hw.shape[-2:] != (H_img, W_img):
            final_attn_hw = F.interpolate(final_attn_hw.unsqueeze(1), size=(H_img, W_img),
                                          mode='bilinear', align_corners=False).squeeze(1)

        out_dict = {
            'pred': logits,
            'attention': final_attn_hw,
            'multi_scale_attns': [a.squeeze(1) if a.dim() == 4 else a for a in fused_attns],
            'align_loss': total_align_loss,
            'edge_loss': 0.0,
        }
        if return_all:
            out_dict['encoder_features'] = encoder_features_spatial
            out_dict['calibrated_attns'] = [a.squeeze(1) if a.dim() == 4 else a for a in calibrated_attns]
        return out_dict

    def compute_edge_loss(self, final_attn, mask):
        """Compute edge-preserving loss between attention map and ground-truth mask."""
        if not self.use_gpda or not self.gpda_config.get('use_edge_loss', True):
            return 0.0
        if final_attn.dim() == 3:
            final_attn = final_attn.unsqueeze(1)
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        if final_attn.shape[-2:] != mask.shape[-2:]:
            final_attn = F.interpolate(final_attn, size=mask.shape[-2:],
                                       mode='bilinear', align_corners=False)
        return self.edge_loss_fn(final_attn.squeeze(1), mask)
