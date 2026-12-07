"""
GPDA-RWKV-UNet: 在RWKV-UNet基础上集成GPDA模块
RWKV-UNet = U-Net编码器/解码器 + bottleneck中的RWKV token mixing blocks
GPDA在编码器各stage后插入，提供可解释注意力
纯PyTorch实现，无需mamba-ssm等Linux-only依赖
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
from models.rwkv_unet import RWKVBlock, ConvBlock


class GPDARWKVUNet(nn.Module):
    """
    GPDA-RWKV-UNet
    在RWKV-UNet的编码器各stage后插入GPDA模块。
    Bottleneck保留RWKV token mixing blocks。
    支持通过 gpda_positions 灵活控制GPDA插入位置:
      - enc1, enc2, enc3, enc4: 编码器各stage后
      - bottleneck: bottleneck后
      - dec1, dec2, dec3, dec4: 解码器各stage后
    返回字典格式与其他GPDA模型一致:
      {'pred', 'attention', 'multi_scale_attns', 'align_loss', 'edge_loss'}
    """
    def __init__(self, in_channels=3, out_channels=1, base_channels=64,
                 bilinear=True, img_size=256,
                 features=None,
                 use_gpda=True, use_ccar=True, use_msap=True,
                 gpda_positions=None,
                 gpda_config=None, ccar_config=None, msap_config=None):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear
        self.use_gpda = use_gpda
        self.use_ccar = use_ccar
        self.use_msap = use_msap

        if features is None:
            features = [64, 128, 256, 512]
        self.features = features

        # 默认GPDA位置: 4个编码器层
        if gpda_positions is None:
            gpda_positions = ['enc1', 'enc2', 'enc3', 'enc4']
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

        # ---- U-Net Encoder (与RWKVUNet一致) ----
        self.enc1 = ConvBlock(in_channels, features[0])
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = ConvBlock(features[0], features[1])
        self.pool2 = nn.MaxPool2d(2, 2)
        self.enc3 = ConvBlock(features[1], features[2])
        self.pool3 = nn.MaxPool2d(2, 2)
        self.enc4 = ConvBlock(features[2], features[3])
        self.pool4 = nn.MaxPool2d(2, 2)

        # ---- Bottleneck (ConvBlock + RWKV blocks) ----
        self.bottleneck = ConvBlock(features[3], features[3] * 2)
        self.rwkv_blocks = nn.ModuleList([
            RWKVBlock(features[3] * 2, drop_path=0.0),
            RWKVBlock(features[3] * 2, drop_path=0.0),
        ])

        # Keep the paired RWKV baseline and Full model identical through the
        # segmentation decoder at initialization.  The auxiliary GPDA/CCAR/
        # MSAP modules are registered before the decoder for historical state
        # dict compatibility, but their random initialization must not shift
        # the decoder RNG stream relative to ``RWKVUNet``.
        decoder_rng_state = torch.random.get_rng_state()

        # ---- GPDA modules ----
        # 命名约定与 GPDAUNetV2 一致:
        #   dec1 = 靠近bottleneck的第一层 (高通道 features[3])
        #   dec2 = 第二层 (features[2])
        #   dec3 = 第三层 (features[1])
        #   dec4 = 靠近输出的最后一层 (低通道 features[0])
        pos_to_channels = {
            'enc1': features[0],       # 64
            'enc2': features[1],       # 128
            'enc3': features[2],       # 256
            'enc4': features[3],       # 512
            'bottleneck': features[3] * 2,  # 1024
            'dec1': features[3],       # 512  (最靠近bottleneck)
            'dec2': features[2],       # 256
            'dec3': features[1],       # 128
            'dec4': features[0],       # 64   (最靠近输出)
        }
        self.gpda_modules = nn.ModuleDict()
        for pos in self.gpda_positions:
            if pos in pos_to_channels:
                self.gpda_modules[pos] = GradientPriorDistilledAttention(pos_to_channels[pos])

        self.edge_loss_fn = EdgePreservingLoss()

        # ---- CCAR modules ----
        self.ccar_modules = nn.ModuleDict()
        ccar_stages = self._get_ccar_stages_from_positions()
        for stage in ccar_stages:
            ch = features[0] * (2 ** (stage - 1)) if stage <= 4 else features[3] * 2
            if ch > features[3] * 2:
                ch = features[3] * 2
            self.ccar_modules[str(stage)] = CausalConstrainedAttentionReweighting(
                ch, ccar_config.get('causal_weight', 0.15),
                normalize_output=ccar_config.get('renormalize_output', True),
            )

        # ---- MSAP ----
        num_scales = min(msap_config.get('num_scales', 4), len(self.gpda_positions))
        if num_scales < 1:
            num_scales = 1
        self.msap_num_scales = num_scales
        channels = []
        for pos in self.gpda_positions[:num_scales]:
            if pos in pos_to_channels:
                channels.append(pos_to_channels[pos])
        if len(channels) == 0:
            channels = [features[0]]
        self.msap = MultiScaleAttentionPyramid(channels, len(channels),
                                               fusion_strength=msap_config.get('fusion_strength', 0.3))

        # Resume the RNG stream at the point where the baseline starts its
        # decoder construction.  Auxiliary weights retain their own sampled
        # values while all common decoder/final layers become paired fairly.
        torch.random.set_rng_state(decoder_rng_state)

        # ---- Decoder (与RWKVUNet一致) ----
        factor = 2 if bilinear else 1
        if bilinear:
            self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.dec4 = ConvBlock(features[3] * 2 + features[3], features[3])
        else:
            self.up4 = nn.ConvTranspose2d(features[3] * 2, features[3], kernel_size=2, stride=2)
            self.dec4 = ConvBlock(features[3] + features[3], features[3])

        if bilinear:
            self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.dec3 = ConvBlock(features[3] + features[2], features[2])
        else:
            self.up3 = nn.ConvTranspose2d(features[3], features[2], kernel_size=2, stride=2)
            self.dec3 = ConvBlock(features[2] + features[2], features[2])

        if bilinear:
            self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.dec2 = ConvBlock(features[2] + features[1], features[1])
        else:
            self.up2 = nn.ConvTranspose2d(features[2], features[1], kernel_size=2, stride=2)
            self.dec2 = ConvBlock(features[1] + features[1], features[1])

        if bilinear:
            self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.dec1 = ConvBlock(features[1] + features[0], features[0])
        else:
            self.up1 = nn.ConvTranspose2d(features[1], features[0], kernel_size=2, stride=2)
            self.dec1 = ConvBlock(features[0] + features[0], features[0])

        self.final = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def _get_ccar_stages_from_positions(self):
        """从gpda_positions推断CCAR stage编号"""
        stage_map = {'enc1': 1, 'enc2': 2, 'enc3': 3, 'enc4': 4, 'bottleneck': 5}
        stages = []
        for pos in self.gpda_positions:
            if pos in stage_map:
                stages.append(stage_map[pos])
        return stages if stages else [2, 3, 4]

    def _apply_gpda(self, feat, pos_name, gradcam_target):
        """在指定位置应用GPDA"""
        if not self.use_gpda or pos_name not in self.gpda_modules:
            return feat, None, 0.0
        modify_features = self.gpda_config.get('modify_features', True)
        feature_scale = float(getattr(self, '_auxiliary_feature_scale', 1.0))
        modify_features = bool(modify_features) and feature_scale > 0.0
        gpda_input = feat if modify_features else feat.detach()
        out, attn_map, align_loss = self.gpda_modules[pos_name](gpda_input, gradcam_target)
        if not modify_features:
            out = feat
        else:
            out = feat + feature_scale * (out - feat)
        return out, attn_map, align_loss

    def forward(self, x, gradcam_target=None, return_all=False):
        B, C, H, W = x.shape
        align_losses = []
        attention_maps = []
        encoder_features = []
        decoder_features = []

        # ---- Encoder ----
        e1 = self.enc1(x)
        e1, attn1, loss1 = self._apply_gpda(e1, 'enc1', gradcam_target)
        if attn1 is not None:
            align_losses.append(loss1)
            attention_maps.append((attn1.unsqueeze(1), 'enc1'))
        encoder_features.append(e1)

        e2 = self.enc2(self.pool1(e1))
        e2, attn2, loss2 = self._apply_gpda(e2, 'enc2', gradcam_target)
        if attn2 is not None:
            align_losses.append(loss2)
            attention_maps.append((attn2.unsqueeze(1), 'enc2'))
        encoder_features.append(e2)

        e3 = self.enc3(self.pool2(e2))
        e3, attn3, loss3 = self._apply_gpda(e3, 'enc3', gradcam_target)
        if attn3 is not None:
            align_losses.append(loss3)
            attention_maps.append((attn3.unsqueeze(1), 'enc3'))
        encoder_features.append(e3)

        e4 = self.enc4(self.pool3(e3))
        e4, attn4, loss4 = self._apply_gpda(e4, 'enc4', gradcam_target)
        if attn4 is not None:
            align_losses.append(loss4)
            attention_maps.append((attn4.unsqueeze(1), 'enc4'))
        encoder_features.append(e4)

        # ---- Bottleneck (ConvBlock + RWKV) ----
        bn = self.bottleneck(self.pool4(e4))
        bn_B, bn_C, bn_H, bn_W = bn.shape

        # Flatten spatial → sequence for RWKV
        x_seq = bn.flatten(2).transpose(1, 2)  # (B, H*W, C)
        resolution = (bn_H, bn_W)
        for blk in self.rwkv_blocks:
            x_seq = blk(x_seq, resolution)
        bn = x_seq.transpose(1, 2).reshape(bn_B, bn_C, bn_H, bn_W)

        bn, attn_bn, loss_bn = self._apply_gpda(bn, 'bottleneck', gradcam_target)
        if attn_bn is not None:
            align_losses.append(loss_bn)
            attention_maps.append((attn_bn.unsqueeze(1), 'bottleneck'))
        encoder_features.append(bn)

        # ---- Decoder ----
        # GPDA位置命名约定: dec1=靠近bottleneck(高通道), dec4=靠近输出(低通道)
        # 与 GPDAUNetV2 保持一致
        d4 = self.dec4(torch.cat([self.up4(bn), e4], dim=1))
        d4, attn_d1, loss_d1 = self._apply_gpda(d4, 'dec1', gradcam_target)
        if attn_d1 is not None:
            align_losses.append(loss_d1)
            attention_maps.append((attn_d1.unsqueeze(1), 'dec1'))
        decoder_features.append(d4)

        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d3, attn_d2, loss_d2 = self._apply_gpda(d3, 'dec2', gradcam_target)
        if attn_d2 is not None:
            align_losses.append(loss_d2)
            attention_maps.append((attn_d2.unsqueeze(1), 'dec2'))
        decoder_features.append(d3)

        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d2, attn_d3, loss_d3 = self._apply_gpda(d2, 'dec3', gradcam_target)
        if attn_d3 is not None:
            align_losses.append(loss_d3)
            attention_maps.append((attn_d3.unsqueeze(1), 'dec3'))
        decoder_features.append(d2)

        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        d1, attn_d4, loss_d4 = self._apply_gpda(d1, 'dec4', gradcam_target)
        if attn_d4 is not None:
            align_losses.append(loss_d4)
            attention_maps.append((attn_d4.unsqueeze(1), 'dec4'))
        decoder_features.append(d1)

        logits = self.final(d1)

        # ---- Taylor seg_output: 训练时计算sigmoid输出供CCAR泰勒分解使用 ----
        taylor_seg = None
        if self.training and self.use_ccar and getattr(self, '_taylor_enabled', True):
            taylor_seg = torch.sigmoid(logits)

        # ---- CCAR ----
        stage_map = {
            'enc1': 1, 'enc2': 2, 'enc3': 3, 'enc4': 4, 'bottleneck': 5,
            'dec1': 6, 'dec2': 7, 'dec3': 8, 'dec4': 9
        }
        calibrated_attns = []
        msap_features = []
        all_features = encoder_features + decoder_features
        for (attn, pos_name) in attention_maps:
            stage = stage_map.get(pos_name, 1)
            # 找到与注意力图空间尺寸匹配的特征图
            feat = None
            for f in all_features:
                if f.shape[-2:] == attn.shape[-2:]:
                    feat = f
                    break
            if feat is None:
                feat = all_features[0]
            if self.use_ccar and str(stage) in self.ccar_modules:
                seg_for_ccar = None
                if taylor_seg is not None:
                    if taylor_seg.shape[-2:] != feat.shape[-2:]:
                        seg_for_ccar = F.interpolate(taylor_seg, size=feat.shape[-2:], mode='bilinear', align_corners=False)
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
            final_attn, fused_attns = self.msap(calibrated_attns[:self.msap_num_scales],
                                                msap_features[:self.msap_num_scales])
        else:
            final_attn = F.interpolate(calibrated_attns[-1], size=(H, W), mode='bilinear', align_corners=False)
            fused_attns = calibrated_attns

        total_align_loss = sum(align_losses) if align_losses else 0.0

        # 确保 attention 与输入图像同分辨率
        final_attn_hw = final_attn.squeeze(1) if final_attn.dim() == 4 else final_attn
        if final_attn_hw.shape[-2:] != (H, W):
            final_attn_hw = F.interpolate(final_attn_hw.unsqueeze(1), size=(H, W),
                                          mode='bilinear', align_corners=False).squeeze(1)

        out = {
            'pred': logits,
            'attention': final_attn_hw,
            'multi_scale_attns': [a.squeeze(1) if a.dim() == 4 else a for a in fused_attns],
            'align_loss': total_align_loss,
            'edge_loss': 0.0,
        }
        if return_all:
            out['encoder_features'] = encoder_features
            out['decoder_features'] = decoder_features
            out['calibrated_attns'] = [a.squeeze(1) if a.dim() == 4 else a for a in calibrated_attns]
        return out

    def compute_edge_loss(self, final_attn, mask):
        if not self.use_gpda or not self.gpda_config.get('use_edge_loss', True):
            return 0.0
        if final_attn.dim() == 3:
            final_attn = final_attn.unsqueeze(1)
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        if final_attn.shape[-2:] != mask.shape[-2:]:
            final_attn = F.interpolate(final_attn, size=mask.shape[-2:], mode='bilinear', align_corners=False)
        return self.edge_loss_fn(final_attn.squeeze(1), mask)
