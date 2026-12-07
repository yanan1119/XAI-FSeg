"""
GPDA-UNet: 主模型
集成 GPDA + CCAR + MSAP 的类Grad-CAM内在可解释分割网络
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .unet import DoubleConv, Down, Up, OutConv
from .components.gpda import GradientPriorDistilledAttention, EdgePreservingLoss
from .components.ccar import CausalConstrainedAttentionReweighting
from .components.msap import MultiScaleAttentionPyramid
from .components.gradcam import GradCAM


class GPDAUNet(nn.Module):
    """
    GPDA-UNet主模型
    返回字典：{'pred': 分割预测, 'attention': 最终注意力图, 'multi_scale_attns': 各层注意力}
    """
    def __init__(self, n_channels=3, n_classes=1, base_channels=64, bilinear=True,
                 use_gpda=True, use_ccar=True, use_msap=True,
                 gpda_config=None, ccar_config=None, msap_config=None):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.use_gpda = use_gpda
        self.use_ccar = use_ccar
        self.use_msap = use_msap

        if gpda_config is None:
            gpda_config = {'lambda_align': 0.1, 'use_edge_loss': True, 'edge_loss_weight': 0.05}
        if ccar_config is None:
            ccar_config = {'causal_weight': 0.3, 'apply_stages': [2, 3, 4]}
        if msap_config is None:
            msap_config = {'num_scales': 4}

        self.gpda_config = gpda_config
        self.ccar_config = ccar_config
        self.msap_config = msap_config

        # U-Net encoder
        self.inc = DoubleConv(n_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(base_channels * 8, base_channels * 16 // factor)

        # GPDA modules at encoder stages（始终创建以支持二阶段软插入）
        self.gpda1 = GradientPriorDistilledAttention(base_channels)
        self.gpda2 = GradientPriorDistilledAttention(base_channels * 2)
        self.gpda3 = GradientPriorDistilledAttention(base_channels * 4)
        self.gpda4 = GradientPriorDistilledAttention(base_channels * 8)
        self.edge_loss_fn = EdgePreservingLoss()

        # CCAR modules（始终创建以支持二阶段软插入）
        self.ccar_modules = nn.ModuleDict()
        for stage in ccar_config.get('apply_stages', [2, 3, 4]):
            ch = base_channels * (2 ** (stage - 1))
            self.ccar_modules[str(stage)] = CausalConstrainedAttentionReweighting(
                ch, ccar_config.get('causal_weight', 0.3)
            )

        # MSAP（始终创建以支持二阶段软插入）
        num_scales = msap_config.get('num_scales', 4)
        fusion_strength = msap_config.get('fusion_strength', 0.5)
        channels = [base_channels * (2 ** i) for i in range(num_scales)]
        self.msap = MultiScaleAttentionPyramid(channels, num_scales, fusion_strength=fusion_strength)

        # Decoder
        self.up1 = Up(base_channels * 16, base_channels * 8 // factor, bilinear)
        self.up2 = Up(base_channels * 8, base_channels * 4 // factor, bilinear)
        self.up3 = Up(base_channels * 4, base_channels * 2 // factor, bilinear)
        self.up4 = Up(base_channels * 2, base_channels, bilinear)
        self.outc = OutConv(base_channels, n_classes)

    def forward(self, x, gradcam_target=None, return_all=False):
        """
        Args:
            x: [B, C, H, W]
            gradcam_target: [B, H, W] Grad-CAM教师信号（训练时使用）
            return_all: 是否返回所有中间结果
        Returns:
            dict with 'pred', 'attention', 'multi_scale_attns', 'align_loss'
        """
        B, C, H, W = x.shape
        align_losses = []
        attention_maps = []
        encoder_features = []

        # Encoder with GPDA
        x1 = self.inc(x)
        if self.use_gpda:
            x1, attn1, loss1 = self.gpda1(x1, gradcam_target)
            align_losses.append(loss1)
            attention_maps.append(attn1.unsqueeze(1))
        encoder_features.append(x1)

        x2 = self.down1(x1)
        if self.use_gpda:
            x2, attn2, loss2 = self.gpda2(x2, gradcam_target)
            align_losses.append(loss2)
            attention_maps.append(attn2.unsqueeze(1))
        encoder_features.append(x2)

        x3 = self.down2(x2)
        if self.use_gpda:
            x3, attn3, loss3 = self.gpda3(x3, gradcam_target)
            align_losses.append(loss3)
            attention_maps.append(attn3.unsqueeze(1))
        encoder_features.append(x3)

        x4 = self.down3(x3)
        if self.use_gpda:
            x4, attn4, loss4 = self.gpda4(x4, gradcam_target)
            align_losses.append(loss4)
            attention_maps.append(attn4.unsqueeze(1))
        encoder_features.append(x4)

        x5 = self.down4(x4)
        encoder_features.append(x5)

        # CCAR: 对注意力图进行因果校准
        calibrated_attns = []
        for i, attn in enumerate(attention_maps):
            stage = i + 1
            if self.use_ccar and str(stage) in self.ccar_modules:
                feat = encoder_features[i]
                attn_cal, causal_map = self.ccar_modules[str(stage)](
                    feat, attn.squeeze(1), seg_output=None
                )
                calibrated_attns.append(attn_cal.unsqueeze(1))
            else:
                calibrated_attns.append(attn)

        # MSAP融合
        if len(calibrated_attns) == 0:
            final_attn = torch.zeros(B, 1, H, W, device=x.device, dtype=x.dtype)
            fused_attns = [final_attn]
        elif self.use_msap and len(calibrated_attns) >= self.msap_config.get('num_scales', 4):
            final_attn, fused_attns = self.msap(calibrated_attns, encoder_features[:len(calibrated_attns)])
        else:
            final_attn = F.interpolate(
                calibrated_attns[-1], size=(H, W), mode='bilinear', align_corners=False
            )
            fused_attns = calibrated_attns

        # Decoder
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)

        # 汇总对齐损失
        total_align_loss = sum(align_losses) if align_losses else 0.0

        out = {
            'pred': logits,
            'attention': final_attn.squeeze(1) if final_attn.dim() == 4 else final_attn,
            'multi_scale_attns': [a.squeeze(1) if a.dim() == 4 else a for a in fused_attns],
            'align_loss': total_align_loss,
            'edge_loss': 0.0,
        }

        if return_all:
            out['encoder_features'] = encoder_features
            out['calibrated_attns'] = [a.squeeze(1) if a.dim() == 4 else a for a in calibrated_attns]

        return out

    def compute_edge_loss(self, final_attn, mask):
        """外部调用：计算边缘保持损失"""
        if not self.use_gpda or not self.gpda_config.get('use_edge_loss', True):
            return 0.0
        if final_attn.dim() == 3:
            final_attn = final_attn.unsqueeze(1)
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        return self.edge_loss_fn(final_attn.squeeze(1), mask)
