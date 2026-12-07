"""
GPDA-FunKAN: 在真正的 FunKAN (Hermite basis, arXiv:2509.13508) 基础上集成GPDA模块
FunKAN uses Hermite basis functions + adaptive grid (NOT B-spline KAN as in UKAN)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from models.funkan import (
    FunKAN, FunKANLayer, _ResBlock, _ResidualEncoderBlock,
    _ResidualDecoderBlock, _conv3x3, _conv1x1,
)
from models.components.gpda import GradientPriorDistilledAttention, EdgePreservingLoss
from models.components.ccar import CausalConstrainedAttentionReweighting
from models.components.msap import MultiScaleAttentionPyramid


class GPDAFunKANReal(nn.Module):
    """
    GPDA-FunKAN (基于真正的 FunKAN 架构, Hermite basis)
    在 FunKAN 的 Encoder/Decoder 各层后插入 GPDA 注意力模块

    FunKAN architecture (filters=(16,32,64,128)):
        Embedding:   3x3 conv -> 16 ch    (H)
        Encoder[0]:  ResBlock+stride2, 16->32   (H/2)   -- GPDA pos: 'enc0'
        Encoder[1]:  ResBlock+stride2, 32->64   (H/4)   -- GPDA pos: 'enc1'
        Encoder[2]:  ResBlock+stride2, 64->128  (H/8)   -- GPDA pos: 'enc2'
        Backbone:    3x FunKANLayer(128->128) w/ residual
        Decoder[0]:  upsample+ResBlock, 128->64 (H/4)   -- GPDA pos: 'dec0'
        Decoder[1]:  upsample+ResBlock, 64->32  (H/2)   -- GPDA pos: 'dec1'
        Decoder[2]:  upsample+ResBlock, 32->16  (H)     -- GPDA pos: 'dec2'
        Restoration: ReLU + 1x1 conv -> out_ch
    """

    def __init__(self, in_channels=3, out_channels=1,
                 filters=(16, 32, 64, 128), depth=3, r=6,
                 phi_grid_size=33, img_size=256,
                 use_gpda=True, use_ccar=True, use_msap=True,
                 gpda_positions=None,
                 gpda_config=None, ccar_config=None, msap_config=None,
                 **kwargs):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.img_size = img_size
        self.use_gpda = use_gpda
        self.use_ccar = use_ccar
        self.use_msap = use_msap

        if gpda_positions is None:
            gpda_positions = ['enc0', 'enc1', 'enc2', 'dec0', 'dec1', 'dec2']
        self.gpda_positions = [p.lower() for p in gpda_positions]

        if gpda_config is None:
            gpda_config = {'lambda_align': 0.1, 'use_edge_loss': True, 'edge_loss_weight': 0.05}
        if ccar_config is None:
            ccar_config = {'causal_weight': 0.15, 'apply_stages': list(range(1, len(self.gpda_positions) + 1))}
        if msap_config is None:
            msap_config = {'num_scales': 4, 'fusion_strength': 0.3}

        self.gpda_config = gpda_config
        self.ccar_config = ccar_config
        self.msap_config = msap_config

        # Channel mapping for each GPDA position
        pos_to_channels = {}
        # encoder positions
        for i in range(len(filters) - 1):
            pos_to_channels[f'enc{i}'] = filters[i + 1]
        # decoder positions (reversed filters)
        rev_filters = filters[::-1]
        for i in range(len(rev_filters) - 1):
            pos_to_channels[f'dec{i}'] = rev_filters[i + 1]

        # ---- FunKAN backbone ----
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
        rev_f = filters[::-1]
        self.decoder = nn.ModuleList([
            _ResidualDecoderBlock(rev_f[i], rev_f[i + 1])
            for i in range(len(rev_f) - 1)
        ])

        # Restoration
        self.restoration = _conv1x1(filters[0], out_channels)

        # ---- GPDA modules ----
        self.gpda_modules = nn.ModuleDict()
        for pos in self.gpda_positions:
            if pos in pos_to_channels:
                self.gpda_modules[pos] = GradientPriorDistilledAttention(
                    pos_to_channels[pos], max_spatial_size=32
                )
        self.edge_loss_fn = EdgePreservingLoss()

        # ---- CCAR modules ----
        self.ccar_modules = nn.ModuleDict()
        ccar_stages = ccar_config.get('apply_stages',
                                       list(range(1, len(self.gpda_positions) + 1)))
        for stage in ccar_stages:
            if stage <= len(self.gpda_positions):
                ch = pos_to_channels[self.gpda_positions[stage - 1]]
                self.ccar_modules[str(stage)] = CausalConstrainedAttentionReweighting(
                    ch, ccar_config.get('causal_weight', 0.15),
                    normalize_output=ccar_config.get('renormalize_output', True),
                )

        # ---- MSAP ----
        num_scales = min(msap_config.get('num_scales', 4), len(self.gpda_positions))
        self.msap_num_scales = max(num_scales, 1)
        msap_channels = [pos_to_channels[pos] for pos in self.gpda_positions[:self.msap_num_scales]]
        if len(msap_channels) == 0:
            msap_channels = [pos_to_channels[self.gpda_positions[0]]]
        self.msap = MultiScaleAttentionPyramid(
            msap_channels, len(msap_channels),
            fusion_strength=msap_config.get('fusion_strength', 0.3)
        )

    def forward(self, x, gradcam_target=None, return_all=False):
        B = x.shape[0]
        H_img, W_img = x.shape[2], x.shape[3]
        align_losses = []
        attention_maps = []
        encoder_features = []

        # Embedding
        out = self.embedding(x)
        embed_feat = out  # skip from embedding

        # Encoder with skip connections + GPDA
        skips = []
        for i, enc in enumerate(self.encoder):
            out, feat = enc(out, return_feature=True)
            # GPDA after encoder
            pos_name = f'enc{i}'
            if self.use_gpda and pos_name in self.gpda_modules:
                out, attn, loss = self.gpda_modules[pos_name](out, gradcam_target)
                if attn is not None:
                    align_losses.append(loss)
                    attention_maps.append(attn.unsqueeze(1))
                    encoder_features.append(out)
            else:
                encoder_features.append(out)
            skips.append(feat)

        # Bottleneck: FunKAN layers with residual
        for blk in self.backbone:
            out = out + blk(out)

        # Decoder with skip connections + GPDA
        for j, dec in enumerate(self.decoder):
            skip_idx = len(skips) - 1 - j
            if skip_idx >= 0:
                skip = skips[skip_idx]
            else:
                skip = None
            if skip_idx == 0 and j == len(self.decoder) - 1:
                skip = embed_feat
            out = dec(out, skip)

            # GPDA after decoder
            pos_name = f'dec{j}'
            if self.use_gpda and pos_name in self.gpda_modules:
                out, attn, loss = self.gpda_modules[pos_name](out, gradcam_target)
                if attn is not None:
                    align_losses.append(loss)
                    attention_maps.append(attn.unsqueeze(1))
                    encoder_features.append(out)

        # Restoration
        logits = self.restoration(F.relu(out))

        # Taylor seg_output for CCAR
        taylor_seg = None
        if self.training and self.use_ccar and getattr(self, '_taylor_enabled', True):
            taylor_seg = torch.sigmoid(logits)

        # CCAR
        calibrated_attns = []
        for i, attn in enumerate(attention_maps):
            stage = i + 1
            if self.use_ccar and str(stage) in self.ccar_modules:
                feat = encoder_features[i] if i < len(encoder_features) else encoder_features[-1]
                if feat.shape[-2:] != attn.shape[-2:]:
                    feat = F.interpolate(feat, size=attn.shape[-2:], mode='bilinear', align_corners=False)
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

        # MSAP
        if len(calibrated_attns) == 0:
            final_attn = torch.zeros(B, 1, H_img, W_img, device=x.device, dtype=x.dtype)
            fused_attns = [final_attn]
        elif self.use_msap and len(calibrated_attns) >= self.msap_num_scales:
            msap_feats = []
            for attn in calibrated_attns[:self.msap_num_scales]:
                feat = None
                for f in encoder_features:
                    if f.shape[-2:] == attn.shape[-2:]:
                        feat = f
                        break
                if feat is None:
                    feat = F.interpolate(encoder_features[-1], size=attn.shape[-2:],
                                          mode='bilinear', align_corners=False)
                msap_feats.append(feat)
            final_attn, fused_attns = self.msap(calibrated_attns[:self.msap_num_scales], msap_feats)
        else:
            final_attn = F.interpolate(calibrated_attns[-1], size=(H_img, W_img),
                                        mode='bilinear', align_corners=False)
            fused_attns = calibrated_attns

        # Ensure attention is always at input resolution
        if final_attn.dim() == 4 and final_attn.shape[-2:] != (H_img, W_img):
            final_attn = F.interpolate(final_attn, size=(H_img, W_img),
                                        mode='bilinear', align_corners=False)

        total_align_loss = sum(align_losses) if align_losses else 0.0

        out = {
            'pred': logits,
            'attention': final_attn.squeeze(1) if final_attn.dim() == 4 else final_attn,
            'multi_scale_attns': [a.squeeze(1) if a.dim() == 4 else a for a in fused_attns],
            'align_loss': total_align_loss,
            'edge_loss': 0.0,
        }
        return out

    def compute_edge_loss(self, final_attn, mask):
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
