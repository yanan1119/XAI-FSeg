"""
GPDA-RWKVSeg: RWKV-based segmentation model + GPDA modules
在RWKVSeg的编码器各stage后插入GPDA，提供可解释注意力输出
Bottleneck保留RWKV token mixing blocks
纯PyTorch实现，无需mamba-ssm等Linux-only依赖

需要 models/rwkv_seg.py 提供 RWKVSeg, RWKVBlock, ConvBlock 类。
若 models/rwkv_seg.py 不可用，可回退至 models/rwkv_unet.py 中的同名组件。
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

# Try importing from models.rwkv_seg first, then fall back to models.rwkv_unet
try:
    from models.rwkv_seg import RWKVSeg, RWKVBlock, ConvBlock
    _HAS_RWKV_SEG = True
    _RWKV_SOURCE = 'models.rwkv_seg'
except Exception:
    try:
        from models.rwkv_unet import RWKVBlock, ConvBlock
        _HAS_RWKV_SEG = True
        _RWKV_SOURCE = 'models.rwkv_unet (fallback)'
    except Exception as e:
        _HAS_RWKV_SEG = False
        _RWK_IMPORT_ERROR = str(e)
        _RWKV_SOURCE = 'unavailable'


class GPDARWKVSeg(nn.Module):
    """
    GPDA-RWKVSeg
    在RWKVSeg的编码器各stage后插入GPDA模块，bottleneck保留RWKV token mixing。
    编码器各stage (0-indexed: enc0..enc3) 对应 4 个 ConvBlock + MaxPool 层。
    支持通过 gpda_positions 灵活控制GPDA插入位置。
    返回字典格式与其他GPDA模型一致:
      {'pred', 'attention', 'multi_scale_attns', 'align_loss', 'edge_loss'}
    """
    def __init__(self, in_channels=3, out_channels=1, base_channels=64,
                 features=None, bilinear=True, img_size=256,
                 use_gpda=True, use_ccar=True, use_msap=True,
                 gpda_positions=None,
                 gpda_config=None, ccar_config=None, msap_config=None):
        super().__init__()
        if not _HAS_RWKV_SEG:
            raise ImportError(
                f"RWKVSeg dependencies not available: {_RWKV_IMPORT_ERROR}\n"
                f"Please create models/rwkv_seg.py with RWKVSeg, RWKVBlock, ConvBlock classes, "
                f"or ensure models/rwkv_unet.py is importable."
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear
        self.use_gpda = use_gpda
        self.use_ccar = use_ccar
        self.use_msap = use_msap

        if features is None:
            features = [64, 128, 256, 512]
        self.features = features
        num_stages = len(features)

        # Default GPDA positions: all encoder stages (0-indexed)
        if gpda_positions is None:
            gpda_positions = [f'enc{i}' for i in range(num_stages)]
        self.gpda_positions = [p.lower() for p in gpda_positions]

        if gpda_config is None:
            gpda_config = {'lambda_align': 0.1, 'use_edge_loss': True, 'edge_loss_weight': 0.05}
        if ccar_config is None:
            ccar_config = {'causal_weight': 0.15, 'apply_stages': [2, 3, 4]}
        if msap_config is None:
            msap_config = {'num_scales': 4, 'fusion_strength': 0.3}

        self.gpda_config = gpda_config
        self.ccar_config = ccar_config
        self.msap_config = msap_config

        # ---- U-Net Encoder ----
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        in_ch = in_channels
        for i in range(num_stages):
            self.encoders.append(ConvBlock(in_ch, features[i]))
            self.pools.append(nn.MaxPool2d(2, 2))
            in_ch = features[i]

        # ---- Bottleneck (ConvBlock + RWKV blocks) ----
        self.bottleneck_conv = ConvBlock(features[-1], features[-1] * 2)
        self.rwkv_blocks = nn.ModuleList([
            RWKVBlock(features[-1] * 2, drop_path=0.0),
            RWKVBlock(features[-1] * 2, drop_path=0.0),
        ])

        # ---- GPDA modules ----
        pos_to_channels = {}
        for i in range(num_stages):
            pos_to_channels[f'enc{i}'] = features[i]
        pos_to_channels['bottleneck'] = features[-1] * 2

        self.gpda_modules = nn.ModuleDict()
        for pos in self.gpda_positions:
            if pos in pos_to_channels:
                self.gpda_modules[pos] = GradientPriorDistilledAttention(
                    pos_to_channels[pos], max_spatial_size=32
                )
        self.edge_loss_fn = EdgePreservingLoss()

        # ---- CCAR modules ----
        self.ccar_modules = nn.ModuleDict()
        ccar_stages = self._get_ccar_stages_from_positions()
        for stage in ccar_stages:
            if stage <= num_stages:
                ch = features[stage - 1]
            else:
                ch = features[-1] * 2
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
            if pos in pos_to_channels:
                msap_channels.append(pos_to_channels[pos])
        if len(msap_channels) == 0:
            msap_channels = [features[0]]
        self.msap = MultiScaleAttentionPyramid(
            msap_channels, len(msap_channels),
            fusion_strength=msap_config.get('fusion_strength', 0.3)
        )

        # ---- Decoder ----
        factor = 2 if bilinear else 1
        self.upsamples = nn.ModuleList()
        self.decoders = nn.ModuleList()

        # dec0: from bottleneck (features[-1]*2) -> features[-1]
        if bilinear:
            self.upsamples.append(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True))
            self.decoders.append(ConvBlock(features[-1] * 2 + features[-1], features[-1]))
        else:
            self.upsamples.append(nn.ConvTranspose2d(features[-1] * 2, features[-1], kernel_size=2, stride=2))
            self.decoders.append(ConvBlock(features[-1] + features[-1], features[-1]))

        # Remaining decoder stages
        for i in range(num_stages - 2, -1, -1):
            in_ch_dec = features[i + 1]
            out_ch_dec = features[i]
            if bilinear:
                self.upsamples.append(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True))
                self.decoders.append(ConvBlock(in_ch_dec + features[i], out_ch_dec))
            else:
                self.upsamples.append(nn.ConvTranspose2d(in_ch_dec, out_ch_dec, kernel_size=2, stride=2))
                self.decoders.append(ConvBlock(out_ch_dec + features[i], out_ch_dec))

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def _get_ccar_stages_from_positions(self):
        """Derive CCAR stage numbers from gpda_positions (1-indexed)."""
        stages = []
        for pos in self.gpda_positions:
            if pos.startswith('enc'):
                idx = int(pos.replace('enc', ''))
                stages.append(idx + 1)
            elif pos == 'bottleneck':
                stages.append(len(self.features) + 1)
        return stages if stages else [2, 3, 4]

    def _apply_gpda(self, feat, pos_name, gradcam_target):
        """Apply GPDA at a named position."""
        if not self.use_gpda or pos_name not in self.gpda_modules:
            return feat, None, 0.0
        out, attn_map, align_loss = self.gpda_modules[pos_name](feat, gradcam_target)
        return out, attn_map, align_loss

    def forward(self, x, gradcam_target=None, return_all=False):
        B, C, H, W = x.shape
        align_losses = []
        attention_maps = []
        encoder_features = []

        # ---- Encoder with GPDA ----
        out = x
        for i in range(len(self.features)):
            out = self.encoders[i](out)
            pos_name = f'enc{i}'
            out, attn, loss = self._apply_gpda(out, pos_name, gradcam_target)
            if attn is not None:
                align_losses.append(loss)
                attention_maps.append((attn.unsqueeze(1), pos_name))
            encoder_features.append(out)
            out = self.pools[i](out)

        # ---- Bottleneck (ConvBlock + RWKV) ----
        bn = self.bottleneck_conv(out)
        bn_B, bn_C, bn_H, bn_W = bn.shape

        # Flatten spatial -> sequence for RWKV
        x_seq = bn.flatten(2).transpose(1, 2)  # (B, H*W, C)
        resolution = (bn_H, bn_W)
        for blk in self.rwkv_blocks:
            x_seq = blk(x_seq, resolution)
        bn = x_seq.transpose(1, 2).reshape(bn_B, bn_C, bn_H, bn_W)

        # GPDA at bottleneck (if configured)
        bn, attn_bn, loss_bn = self._apply_gpda(bn, 'bottleneck', gradcam_target)
        if attn_bn is not None:
            align_losses.append(loss_bn)
            attention_maps.append((attn_bn.unsqueeze(1), 'bottleneck'))
        encoder_features.append(bn)

        # ---- Decoder ----
        d = bn
        for i in range(len(self.upsamples)):
            skip = encoder_features[-(i + 2)]  # skip from encoder
            d = self.upsamples[i](d)
            # Pad if sizes mismatch
            diffY = skip.size(2) - d.size(2)
            diffX = skip.size(3) - d.size(3)
            d = F.pad(d, [diffX // 2, diffX - diffX // 2,
                          diffY // 2, diffY - diffY // 2])
            d = torch.cat([d, skip], dim=1)
            d = self.decoders[i](d)

        logits = self.final_conv(d)

        # ---- Taylor seg_output for CCAR Taylor decomposition ----
        taylor_seg = None
        if self.training and self.use_ccar and len(self.ccar_modules) > 0 and getattr(self, '_taylor_enabled', True):
            taylor_seg = torch.sigmoid(logits)

        # ---- CCAR ----
        stage_map = {}
        for idx, pos in enumerate(self.gpda_positions):
            if pos.startswith('enc'):
                stage_map[pos] = int(pos.replace('enc', '')) + 1
            elif pos == 'bottleneck':
                stage_map[pos] = len(self.features) + 1

        calibrated_attns = []
        msap_features = []
        for (attn, pos_name) in attention_maps:
            stage = stage_map.get(pos_name, 1)
            # Find matching encoder feature by spatial size
            feat = None
            for f in encoder_features:
                if f.shape[-2:] == attn.shape[-2:]:
                    feat = f
                    break
            if feat is None:
                feat = encoder_features[0]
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
            final_attn = torch.zeros(B, 1, H, W, device=x.device, dtype=x.dtype)
            fused_attns = [final_attn]
        elif self.use_msap and len(calibrated_attns) >= self.msap_num_scales:
            final_attn, fused_attns = self.msap(
                calibrated_attns[:self.msap_num_scales],
                msap_features[:self.msap_num_scales]
            )
        else:
            final_attn = F.interpolate(calibrated_attns[-1], size=(H, W),
                                       mode='bilinear', align_corners=False)
            fused_attns = calibrated_attns

        total_align_loss = sum(align_losses) if align_losses else 0.0

        # Ensure attention matches input resolution
        final_attn_hw = final_attn.squeeze(1) if final_attn.dim() == 4 else final_attn
        if final_attn_hw.shape[-2:] != (H, W):
            final_attn_hw = F.interpolate(final_attn_hw.unsqueeze(1), size=(H, W),
                                          mode='bilinear', align_corners=False).squeeze(1)

        out_dict = {
            'pred': logits,
            'attention': final_attn_hw,
            'multi_scale_attns': [a.squeeze(1) if a.dim() == 4 else a for a in fused_attns],
            'align_loss': total_align_loss,
            'edge_loss': 0.0,
        }
        if return_all:
            out_dict['encoder_features'] = encoder_features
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
