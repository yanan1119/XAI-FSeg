"""
Multi-Scale Attention Pyramid (MSAP)
多尺度注意力金字塔：自顶向下融合多层注意力图
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionFusionBlock(nn.Module):
    """单层注意力融合块：融合深层语义注意力和当前层空间注意力"""
    def __init__(self, feat_channels, out_channels=1, fusion_strength=0.3):
        super().__init__()
        self.fusion_strength = fusion_strength
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Sequential(
            nn.Conv2d(2 + feat_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        # 注意力门控：选择性地融合深层信息
        self.attention_gate = nn.Sequential(
            nn.Conv2d(out_channels, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, deep_attn, current_attn, current_feat):
        """
        Args:
            deep_attn: [B, 1, H/2, W/2] 深层注意力（已上采样或待上采样）
            current_attn: [B, 1, H, W] 当前层注意力
            current_feat: [B, C, H, W] 当前层特征（用于门控）
        Returns:
            fused_attn: [B, 1, H, W]
            fused_feat: [B, C, H, W]
        """
        deep_up = self.upsample(deep_attn)  # [B, 1, H, W]
        # 尺寸对齐
        if deep_up.shape[-2:] != current_attn.shape[-2:]:
            deep_up = F.interpolate(deep_up, size=current_attn.shape[-2:], mode='bilinear', align_corners=False)

        # 拼接注意力
        concat = torch.cat([deep_up, current_attn], dim=1)  # [B, 2, H, W]
        if current_feat is not None:
            fused = self.conv(torch.cat([concat, current_feat], dim=1))
        else:
            fused = self.conv(concat)

        # 门控：基线为平均融合，gate 只控制偏离程度，避免极端扰动
        gate = self.attention_gate(fused)
        gated = gate * deep_up + (1 - gate) * current_attn
        avg = (deep_up + current_attn) / 2.0
        fused_attn = self.fusion_strength * gated + (1 - self.fusion_strength) * avg

        return fused_attn, fused


class MultiScaleAttentionPyramid(nn.Module):
    """
    MSAP：在编码器多个层级部署GPDA，并自顶向下融合
    """
    def __init__(self, channel_list, num_scales=4, fusion_strength=0.3):
        """
        Args:
            channel_list: 各层通道数列表，如 [64, 128, 256, 512]
            num_scales: 使用的尺度数量
            fusion_strength: 门控融合强度，0 为纯平均融合，1 为纯门控融合
        """
        super().__init__()
        self.num_scales = num_scales
        self.channel_list = channel_list[:num_scales]

        # 可学习 MSAP 融合门控
        # sigmoid(-5)≈0.007，训练初期 MSAP 融合几乎不生效，逐步学习保守融合
        self.msap_gate = nn.Parameter(torch.tensor(-5.0))

        # 为每个尺度创建融合块（除最深一层外）
        self.fusion_blocks = nn.ModuleList()
        for i in range(num_scales - 1):
            # 从深到浅：第i层接收第i+1层的注意力
            self.fusion_blocks.append(
                AttentionFusionBlock(self.channel_list[i], 1, fusion_strength=fusion_strength)
            )

        # 最终输出投影（移除 Sigmoid，保留注意力图动态范围）
        self.final_proj = nn.Sequential(
            nn.Conv2d(1, 1, 3, padding=1),
        )

    def forward(self, attention_maps, features=None):
        """
        Args:
            attention_maps: list of [B, 1, H_i, W_i]，从浅到深
            features: list of [B, C_i, H_i, W_i]，从浅到深（可选，用于门控）
        Returns:
            final_attention: [B, 1, H_0, W_0] 融合后的高分辨率注意力图
            multi_scale_attns: list of 各层融合后的注意力图
        """
        assert len(attention_maps) >= self.num_scales

        # 只取前num_scales层
        attns = attention_maps[:self.num_scales]
        feats = features[:self.num_scales] if features is not None else [None] * self.num_scales

        # 自顶向下融合
        # 最深层的注意力不变
        fused = [attns[-1]]
        gate_val = torch.sigmoid(self.msap_gate)  # 可学习门控，初始≈0.007

        for i in range(self.num_scales - 2, -1, -1):
            fused_attn, _ = self.fusion_blocks[i](
                fused[0],  # 深层融合结果
                attns[i],   # 当前层注意力
                feats[i]
            )
            # msap_gate 控制融合强度：gate_val≈0 时保留当前层注意力，逐步学习融合
            fused_attn = gate_val * fused_attn + (1 - gate_val) * attns[i]
            fused.insert(0, fused_attn)

        # 最终上采样到最浅层分辨率
        final = fused[0]
        if final.shape[-2:] != attns[0].shape[-2:]:
            final = F.interpolate(final, size=attns[0].shape[-2:], mode='bilinear', align_corners=False)

        final = self.final_proj(final)

        return final, fused


# ==============================================================================
# MSAP V2: 修复版（5项改进）
# ==============================================================================

class AttentionFusionBlockV2(nn.Module):
    """轻量融合块：移除特征拼接，提高门控主导性"""
    def __init__(self, out_channels=1, fusion_strength=0.7):
        super().__init__()
        self.fusion_strength = fusion_strength
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        # 仅用注意力图拼接（2通道），不拼接特征图
        self.conv = nn.Sequential(
            nn.Conv2d(2, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.attention_gate = nn.Sequential(
            nn.Conv2d(out_channels, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, deep_attn, current_attn):
        deep_up = self.upsample(deep_attn)
        if deep_up.shape[-2:] != current_attn.shape[-2:]:
            deep_up = F.interpolate(deep_up, size=current_attn.shape[-2:],
                                    mode='bilinear', align_corners=False)

        concat = torch.cat([deep_up, current_attn], dim=1)
        fused = self.conv(concat)

        gate = self.attention_gate(fused)
        gated = gate * deep_up + (1 - gate) * current_attn
        avg = (deep_up + current_attn) / 2.0
        fused_attn = self.fusion_strength * gated + (1 - self.fusion_strength) * avg

        return fused_attn


class MultiScaleAttentionPyramidV2(nn.Module):
    """
    MSAP V2 — 修复版（5项改进）：
      1. msap_gate 初始值 -5.0 → 0.0 (sigmoid(0)=0.5)
      2. fusion_strength 0.3 → 0.7（门控主导）
      3. final_proj 移除 Sigmoid（保留动态范围）
      4. 增加残差连接：output = alpha * fused + (1-alpha) * original
      5. 移除特征图拼接（减少参数量）
    """
    def __init__(self, channel_list, num_scales=4, fusion_strength=0.7):
        super().__init__()
        self.num_scales = num_scales

        # 改进1：msap_gate 初始值 0.0 → sigmoid(0)=0.5，模块从一开始就有实质性贡献
        self.msap_gate = nn.Parameter(torch.tensor(0.0))

        # 改进5：不再使用 feat_channels（移除特征拼接）
        self.fusion_blocks = nn.ModuleList()
        for i in range(num_scales - 1):
            self.fusion_blocks.append(
                AttentionFusionBlockV2(1, fusion_strength=fusion_strength)
            )

        # 改进3：移除 Sigmoid，保留注意力图的动态范围
        self.final_proj = nn.Sequential(
            nn.Conv2d(1, 1, 3, padding=1),
        )

        # 改进4：可学习残差混合比例 alpha
        # alpha=1.0 完全使用融合结果，alpha=0 保留原始注意力
        self.residual_alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, attention_maps, features=None):
        assert len(attention_maps) >= self.num_scales

        attns = attention_maps[:self.num_scales]

        # 自顶向下融合
        fused = [attns[-1]]
        gate_val = torch.sigmoid(self.msap_gate)  # 初始=0.5

        for i in range(self.num_scales - 2, -1, -1):
            fused_attn = self.fusion_blocks[i](fused[0], attns[i])
            fused_attn = gate_val * fused_attn + (1 - gate_val) * attns[i]
            fused.insert(0, fused_attn)

        # 上采样到最浅层分辨率
        final = fused[0]
        original = attns[0]
        if final.shape[-2:] != original.shape[-2:]:
            final = F.interpolate(final, size=original.shape[-2:],
                                  mode='bilinear', align_corners=False)

        final = self.final_proj(final)

        # 改进4：残差连接 — 模型有能力回退到原始注意力图
        alpha = torch.sigmoid(self.residual_alpha)
        final = alpha * final + (1 - alpha) * original

        return final, fused


# ==============================================================================
# Lightweight Multi-Scale Fusion: 极简替代方案
# ==============================================================================

class LightweightMultiScaleFusion(nn.Module):
    """
    轻量多尺度融合：可学习权重 + 双线性上采样 + 加权平均
    参数量极低（仅 num_scales 个标量权重 + 1x1 conv 投影）
    """
    def __init__(self, channel_list, num_scales=4, **kwargs):
        super().__init__()
        self.num_scales = num_scales

        # 可学习尺度权重（softmax 归一化）
        self.scale_weights = nn.Parameter(torch.zeros(num_scales))

        # 轻量投影：平滑融合后的注意力图
        self.proj = nn.Conv2d(1, 1, 3, padding=1)

        # 残差 alpha
        self.residual_alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, attention_maps, features=None):
        attns = attention_maps[:self.num_scales]
        target_size = attns[0].shape[-2:]

        # softmax 归一化权重
        weights = torch.softmax(self.scale_weights, dim=0)

        # 将所有尺度上采样到统一分辨率并加权求和
        fused_sum = torch.zeros_like(attns[0])
        for i, (attn, w) in enumerate(zip(attns, weights)):
            if attn.shape[-2:] != target_size:
                attn_up = F.interpolate(attn, size=target_size,
                                        mode='bilinear', align_corners=False)
            else:
                attn_up = attn
            fused_sum = fused_sum + w * attn_up

        projected = self.proj(fused_sum)

        # 残差：混合融合结果和原始最浅层注意力
        alpha = torch.sigmoid(self.residual_alpha)
        output = alpha * projected + (1 - alpha) * attns[0]

        return output, attns


# ==============================================================================
# MSAP V3: 通道感知 + 空间精炼（Lightweight 基础上吸收 V1 边界优势）
# ==============================================================================

class ChannelScaleAttention(nn.Module):
    """
    通道-尺度联合注意力：为每个尺度学习通道级权重（SE 风格）
    参数量极低：仅 num_scales 个长度为 C 的向量
    """
    def __init__(self, channel_list, num_scales):
        super().__init__()
        self.channel_weights = nn.ParameterList([
            nn.Parameter(torch.ones(1, c, 1, 1))
            for c in channel_list[:num_scales]
        ])

    def forward(self, features):
        """
        Args:
            features: list of [B, C_i, H_i, W_i]
        Returns:
            list of [B, C_i, H_i, W_i] 通道加权后的特征
        """
        weighted = []
        for feat, cw in zip(features, self.channel_weights):
            w = torch.sigmoid(cw)
            weighted.append(feat * w)
        return weighted


class MultiScaleAttentionPyramidV3(nn.Module):
    """
    MSAP V3 — 通道感知融合 + 空间精炼

    设计理念：以 Lightweight 为骨架（Dice 最优），吸收 V1 的两个优势：
      1. 特征引导的通道选择 → 提升边界质量（HD95/BF1/ASSD）
      2. 空间精炼卷积 → 融合后的注意力图更平滑

    结构：
      - channel_se: 每个尺度独立的通道 SE 权重（sigmoid 归一化）
      - scale_weights: softmax 全局尺度权重
      - spatial_refine: 3×3 卷积精炼融合后的注意力图
      - residual_alpha: 残差连接，保留原始浅层注意力

    新增参数：约 384 (channel_se) + 10 (spatial_refine) + 5 (scale) + 1 (alpha) ≈ 400
    """
    def __init__(self, channel_list, num_scales=4, feature_signal_strength=0.3,
                 feature_signal_normalize=False, residual_alpha_init=0.5,
                 **kwargs):
        super().__init__()
        self.num_scales = num_scales
        self.feature_signal_strength = float(feature_signal_strength)
        self.feature_signal_normalize = bool(feature_signal_normalize)

        # 通道 SE 权重：为每个尺度的特征学习通道级重要性
        self.channel_se = nn.ParameterList([
            nn.Parameter(torch.ones(1, c, 1, 1) * 0.5)
            for c in channel_list[:num_scales]
        ])

        # 尺度权重（softmax 归一化）
        self.scale_weights = nn.Parameter(torch.zeros(num_scales))

        # 空间精炼：3×3 卷积平滑融合后的注意力图
        self.spatial_refine = nn.Sequential(
            nn.Conv2d(1, 1, 3, padding=1, bias=False),
            nn.BatchNorm2d(1),
        )

        # 残差连接 alpha
        self.residual_alpha = nn.Parameter(torch.tensor(float(residual_alpha_init)))

    def forward(self, attention_maps, features=None, scale_weights=None):
        """
        Args:
            attention_maps: list of [B, 1, H_i, W_i]，从浅到深
            features: list of [B, C_i, H_i, W_i]，从浅到深（用于通道 SE）
        Returns:
            final_attention: [B, 1, H_0, W_0]
            attns: 原始注意力图列表
        """
        attns = attention_maps[:self.num_scales]
        target_size = attns[0].shape[-2:]

        # Step 1: 通道 SE 加权注意力图
        # 将特征通道信息注入注意力图，增强空间选择性
        if features is not None:
            feats = features[:self.num_scales]
            se_attns = []
            for i, (attn, feat) in enumerate(zip(attns, feats)):
                # 对特征做通道加权 → GAP → 生成空间调制信号
                ch_w = torch.sigmoid(self.channel_se[i])
                weighted_feat = feat * ch_w
                # Global-average the channels into a spatial signal. Newer
                # profiles optionally bound this signal so feature magnitudes
                # cannot turn the attention modulation negative or unbounded.
                spatial_signal = weighted_feat.mean(dim=1, keepdim=True)  # [B, 1, H_i, W_i]
                if self.feature_signal_normalize:
                    spatial_signal = torch.tanh(spatial_signal)
                # 上采样到注意力图尺寸（如有差异）
                if spatial_signal.shape[-2:] != attn.shape[-2:]:
                    spatial_signal = F.interpolate(spatial_signal, size=attn.shape[-2:],
                                                   mode='bilinear', align_corners=False)
                # 调制注意力图：增强特征激活区域的注意力
                se_attns.append(
                    attn * (1.0 + self.feature_signal_strength * spatial_signal)
                )
            attns = se_attns

        # Step 2: softmax 尺度权重 + 上采样 + 加权平均
        logits = self.scale_weights if scale_weights is None else scale_weights
        weights = torch.softmax(logits, dim=0)

        fused_sum = torch.zeros_like(attns[0])
        for i, (attn, w) in enumerate(zip(attns, weights)):
            if attn.shape[-2:] != target_size:
                attn_up = F.interpolate(attn, size=target_size,
                                        mode='bilinear', align_corners=False)
            else:
                attn_up = attn
            fused_sum = fused_sum + w * attn_up

        # Step 3: 空间精炼（3×3 卷积平滑）
        refined = self.spatial_refine(fused_sum)

        # Step 4: 残差连接
        alpha = torch.sigmoid(self.residual_alpha)
        original = attention_maps[0]  # 使用原始浅层注意力（未被 SE 修改）
        if refined.shape[-2:] != original.shape[-2:]:
            original_aligned = F.interpolate(original, size=refined.shape[-2:],
                                             mode='bilinear', align_corners=False)
        else:
            original_aligned = original
        output = alpha * refined + (1 - alpha) * original_aligned

        return output, attention_maps
