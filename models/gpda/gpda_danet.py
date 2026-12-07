"""
GPDA-DANet: Dual Attention Network + GPDA modules
在DANet的编码器各stage后插入GPDA，bottleneck保留PAM/CAM双路注意力
提供可解释注意力输出
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from models.unet import DoubleConv, Down, Up, OutConv
from models.danet import DANet, PositionAttentionModule, ChannelAttentionModule
from models.components.gpda import GradientPriorDistilledAttention, EdgePreservingLoss
from models.components.ccar import CausalConstrainedAttentionReweighting
from models.components.msap import MultiScaleAttentionPyramid


class GPDADANet(nn.Module):
    """
    GPDA-DANet
    在DANet的编码器各stage后插入GPDA模块，bottleneck保留PAM+CAM双路注意力。
    编码器各stage (0-indexed: enc0..enc3) 对应 inc, down1, down2, down3。
    down4 为最深层(bottleneck前)，PAM+CAM在其后应用。
    返回字典格式与其他GPDA模型一致:
      {'pred', 'attention', 'multi_scale_attns', 'align_loss', 'edge_loss'}
    """
    def __init__(self, n_channels=3, n_classes=1, base_channels=64,
                 bilinear=True, img_size=256,
                 use_gpda=True, use_ccar=True, use_msap=True,
                 gpda_positions=None,
                 gpda_config=None, ccar_config=None, msap_config=None):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.use_gpda = use_gpda
        self.use_ccar = use_ccar
        self.use_msap = use_msap

        factor = 2 if bilinear else 1

        # Channel dimensions for each encoder stage (0-indexed)
        # enc0 = inc output:  base_channels
        # enc1 = down1 output: base_channels * 2
        # enc2 = down2 output: base_channels * 4
        # enc3 = down3 output: base_channels * 8
        # deepest (down4):     base_channels * 16 // factor
        enc_channels = [
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
        ]
        deepest_ch = base_channels * 16 // factor
        self.enc_channels = enc_channels
        self.deepest_ch = deepest_ch

        # Default GPDA positions: 4 encoder stages (0-indexed)
        if gpda_positions is None:
            gpda_positions = ['enc0', 'enc1', 'enc2', 'enc3']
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

        # ---- U-Net Encoder (mirrors DANet) ----
        self.inc = DoubleConv(n_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.down4 = Down(base_channels * 8, deepest_ch)

        # ---- Dual Attention at bottleneck (mirrors DANet) ----
        self.pam = PositionAttentionModule(deepest_ch)
        self.cam = ChannelAttentionModule(deepest_ch)

        # ---- GPDA modules ----
        pos_to_channels = {
            'enc0': enc_channels[0],
            'enc1': enc_channels[1],
            'enc2': enc_channels[2],
            'enc3': enc_channels[3],
            'bottleneck': deepest_ch,
        }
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
            if stage <= len(enc_channels):
                ch = enc_channels[stage - 1]
            else:
                ch = deepest_ch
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
            msap_channels = [enc_channels[0]]
        self.msap = MultiScaleAttentionPyramid(
            msap_channels, len(msap_channels),
            fusion_strength=msap_config.get('fusion_strength', 0.3)
        )

        # 特征重标定：用 MSAP 融合后的注意力图对解码器特征进行空间加权
        # 使 CCAR/MSAP 真正影响分割预测，而非仅产生可视化输出
        # alpha 初始化为 -10 → sigmoid(-10)≈0.00005，训练初期近似等价于 baseline
        self.recalibrate_alpha = nn.Parameter(torch.tensor(-5.0))

        # ---- Decoder (mirrors DANet) ----
        self.up1 = Up(base_channels * 16, base_channels * 8 // factor, bilinear)
        self.up2 = Up(base_channels * 8, base_channels * 4 // factor, bilinear)
        self.up3 = Up(base_channels * 4, base_channels * 2 // factor, bilinear)
        self.up4 = Up(base_channels * 2, base_channels, bilinear)
        self.outc = OutConv(base_channels, n_classes)

    def _get_ccar_stages_from_positions(self):
        """Derive CCAR stage numbers from gpda_positions (1-indexed)."""
        stages = []
        for pos in self.gpda_positions:
            if pos.startswith('enc'):
                idx = int(pos.replace('enc', ''))
                stages.append(idx + 1)
            elif pos == 'bottleneck':
                stages.append(len(self.enc_channels) + 1)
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
        # enc0: inc
        x1 = self.inc(x)
        x1, attn0, loss0 = self._apply_gpda(x1, 'enc0', gradcam_target)
        if attn0 is not None:
            align_losses.append(loss0)
            attention_maps.append((attn0.unsqueeze(1), 'enc0'))
        encoder_features.append(x1)

        # enc1: down1
        x2 = self.down1(x1)
        x2, attn1, loss1 = self._apply_gpda(x2, 'enc1', gradcam_target)
        if attn1 is not None:
            align_losses.append(loss1)
            attention_maps.append((attn1.unsqueeze(1), 'enc1'))
        encoder_features.append(x2)

        # enc2: down2
        x3 = self.down2(x2)
        x3, attn2, loss2 = self._apply_gpda(x3, 'enc2', gradcam_target)
        if attn2 is not None:
            align_losses.append(loss2)
            attention_maps.append((attn2.unsqueeze(1), 'enc2'))
        encoder_features.append(x3)

        # enc3: down3
        x4 = self.down3(x3)
        x4, attn3, loss3 = self._apply_gpda(x4, 'enc3', gradcam_target)
        if attn3 is not None:
            align_losses.append(loss3)
            attention_maps.append((attn3.unsqueeze(1), 'enc3'))
        encoder_features.append(x4)

        # Deepest layer: down4 (not a default GPDA position, but supports 'bottleneck')
        x5 = self.down4(x4)

        # ---- Dual Attention at bottleneck (PAM + CAM, as in original DANet) ----
        pam_out, _pam_attn = self.pam(x5)
        cam_out, _cam_attn = self.cam(x5)
        x5 = pam_out + cam_out

        # GPDA after bottleneck (if configured)
        x5, attn_bn, loss_bn = self._apply_gpda(x5, 'bottleneck', gradcam_target)
        if attn_bn is not None:
            align_losses.append(loss_bn)
            attention_maps.append((attn_bn.unsqueeze(1), 'bottleneck'))
        encoder_features.append(x5)

        # ---- Decoder ----
        d = self.up1(x5, x4)
        d = self.up2(d, x3)
        d = self.up3(d, x2)
        d = self.up4(d, x1)

        # ---- Taylor: 临时 logits 仅供 CCAR 泰勒展开使用 ----
        taylor_seg = None
        if self.training and self.use_ccar and len(self.ccar_modules) > 0 and getattr(self, '_taylor_enabled', True):
            taylor_logits = self.outc(d)
            taylor_seg = torch.sigmoid(taylor_logits)

        # ---- CCAR ----
        stage_map = {}
        for idx, pos in enumerate(self.gpda_positions):
            if pos.startswith('enc'):
                stage_map[pos] = int(pos.replace('enc', '')) + 1
            elif pos == 'bottleneck':
                stage_map[pos] = len(self.enc_channels) + 1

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

        # ---- 特征重标定 ----
        # 用融合后的注意力图对最深层解码器特征 (d) 进行空间加权
        # alpha 初始 sigmoid(-10)≈0 → 训练初期近似 baseline，逐步学习标定强度
        # detach 注意力图以防止梯度回传干扰 CCAR/MSAP 自身学习
        if final_attn_hw.shape[-2:] != d.shape[-2:]:
            recal_attn = F.interpolate(final_attn_hw.unsqueeze(1), size=d.shape[-2:],
                                       mode='bilinear', align_corners=False).squeeze(1)
        else:
            recal_attn = final_attn_hw
        alpha = torch.sigmoid(self.recalibrate_alpha)  # 初始 ≈ 0，训练中逐步增大
        d_recalibrated = d * (1.0 + alpha * recal_attn.detach().unsqueeze(1))
        logits = self.outc(d_recalibrated)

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
