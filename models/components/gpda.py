"""
Gradient-Prior Distilled Attention (GPDA)
梯度先验蒸馏注意力模块
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.components.feedback import bounded_feature_residual


def robust_spatial_normalize(x, lower_q=0.02, upper_q=0.98, eps=1e-6):
    """Per-sample winsorized normalization for spatial explanation maps."""
    shape = x.shape
    flat = x.reshape(x.size(0), -1)
    # Detached bounds prevent gradients from being routed through the selected
    # percentile pixels. Fall back to the full range for near-constant maps.
    low = torch.quantile(flat.detach().float(), lower_q, dim=1, keepdim=True).to(flat.dtype)
    high = torch.quantile(flat.detach().float(), upper_q, dim=1, keepdim=True).to(flat.dtype)
    full_low = flat.detach().amin(dim=1, keepdim=True)
    full_high = flat.detach().amax(dim=1, keepdim=True)
    valid = (high - low) > eps
    low = torch.where(valid, low, full_low)
    high = torch.where(valid, high, full_high)
    normalized = (flat.clamp(min=low, max=high) - low) / (high - low).clamp_min(eps)
    return normalized.reshape(shape)


class GradientPriorDistilledAttention(nn.Module):
    """
    GPDA模块：训练阶段用Grad-CAM监督，推理阶段纯前向传播
    为避免高分辨率OOM，注意力在降采样后的特征上计算，再插值回原尺寸
    """
    def __init__(self, in_channels, num_heads=4, dropout=0.1, max_spatial_size=32):
        super().__init__()
        assert in_channels % num_heads == 0
        self.in_channels = in_channels
        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads
        self.scale = self.head_dim ** -0.5
        self.max_spatial_size = max_spatial_size

        # 独立的Q/K/V映射
        self.query = nn.Conv2d(in_channels, in_channels, 1, bias=False)
        self.key = nn.Conv2d(in_channels, in_channels, 1, bias=False)
        self.value = nn.Conv2d(in_channels, in_channels, 1, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.proj = nn.Conv2d(in_channels, in_channels, 1, bias=False)
        self.proj_dropout = nn.Dropout(dropout)

        # LayerNorm (通过 GroupNorm(num_groups=1) 实现)：
        # 对每个样本的通道维度做归一化，比 BatchNorm 在小 batch 下更稳定
        self.norm = nn.GroupNorm(1, in_channels)

        # 可学习特征修改强度门控
        # Start close to identity. A strong randomly initialized residual branch
        # can damage a pretrained-quality backbone before attention is useful.
        self.feature_gate = nn.Parameter(torch.tensor(-6.0))
        # Evaluation-time global multiplier used by Exp8. It scales the
        # checkpoint's learned feedback instead of replacing its gate.
        self.feedback_strength = 1.0
        # Evaluation-only intervention used by Exp7. ``normal`` preserves
        # training behaviour; other modes alter the feedback path only.
        self.intervention = 'normal'
        # Optional inspection cache used by one-pass tracing experiments.
        # Disabled by default so ordinary training/inference is unchanged.
        self.trace_enabled = False
        self.trace_cache = {}

    def forward(self, x, gradcam_target=None):
        """
        Args:
            x: [B, C, H, W]
            gradcam_target: [B, H, W] 训练阶段的Grad-CAM引导性可解释信息，推理时为None
        Returns:
            out: [B, C, H, W]
            attn_map: [B, H, W] 空间注意力图（用于解释可视化）
            align_loss: float or 0
        """
        B, C, H, W = x.shape
        residual = x

        # 若空间尺寸过大，先降采样以避免OOM
        if max(H, W) > self.max_spatial_size:
            x_att = F.adaptive_avg_pool2d(x, (self.max_spatial_size, self.max_spatial_size))
            att_h = att_w = self.max_spatial_size
        else:
            x_att = x
            att_h, att_w = H, W

        q = self.query(x_att)  # [B, C, att_h, att_w]
        k = self.key(x_att)
        v = self.value(x_att)

        # 多头注意力 reshape：将 Q/K/V 拆分为多个头并转置为 [B, heads, HW, dim] 格式
        q = q.view(B, self.num_heads, self.head_dim, att_h * att_w).transpose(2, 3)  # [B, heads, HW, dim]
        k = k.view(B, self.num_heads, self.head_dim, att_h * att_w).transpose(2, 3)
        v = v.view(B, self.num_heads, self.head_dim, att_h * att_w).transpose(2, 3)

        # 缩放点积注意力：Q·K^T / √d_k → softmax → dropout → 加权 V
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, heads, HW, HW]
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        # 多头输出拼接并投影回原始通道数
        out = torch.matmul(attn, v)  # [B, heads, HW, dim]
        out = out.transpose(2, 3).contiguous().view(B, C, att_h, att_w)
        out = self.proj(out)
        out = self.proj_dropout(out)

        # 插值回原分辨率
        if att_h != H or att_w != W:
            out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)

        if self.trace_enabled:
            # O_att: projected attention output after returning to the input
            # feature resolution, before feedback normalization.
            self.trace_cache = {'o_att': out.detach()}

        # 残差连接：先 GroupNorm 归一化注意力输出，再乘以可学习门控强度后加回原始特征
        # gate 从 sigmoid(-10)≈0 逐步学习，控制注意力对特征的修改幅度
        gate = torch.sigmoid(self.feature_gate)
        feedback = self.norm(out)
        if self.trace_enabled:
            # F_att: normalized local feedback immediately before the gated
            # residual addition.
            self.trace_cache['f_att'] = feedback.detach()
        mode = getattr(self, 'intervention', 'normal')
        if mode == 'stop':
            feedback = torch.zeros_like(feedback)
        elif mode in ('random', 'permutation'):
            # Preserve the feedback distribution while breaking its spatial
            # alignment. This isolates location from feedback magnitude.
            flat = feedback.flatten(2)
            indices = torch.stack([
                torch.randperm(H * W, device=feedback.device)
                for _ in range(B)
            ])
            feedback = flat.gather(
                2, indices.unsqueeze(1).expand(-1, C, -1)).view(B, C, H, W)
        elif mode == 'counterfactual':
            # Reverse the spatial feedback while preserving its magnitude.
            feedback = -feedback
        candidate = residual + float(getattr(self, 'feedback_strength', 1.0)) * gate * feedback
        # Stable profiles bound the feature residual relative to the incoming
        # backbone activation.  The historical path remains unchanged when
        # the attribute is absent/None.
        max_relative_rms = getattr(self, 'max_feature_residual_rms', None)
        if max_relative_rms is None:
            out = candidate
        else:
            out = bounded_feature_residual(
                residual,
                candidate,
                scale=1.0,
                max_relative_rms=float(max_relative_rms),
            )

        # 生成空间注意力图用于可视化和可解释性分析
        # 对多头取均值后，再对 query 位置取均值，得到每个 key 位置被关注的强度
        attn_map = attn.mean(dim=1).mean(dim=1).view(B, att_h, att_w)  # [B, att_h, att_w]

        # Winsorize the extreme 1% tails before scaling. Plain min-max lets a
        # single spike compress almost the entire spatial map toward zero.
        attn_map = robust_spatial_normalize(attn_map)

        # 将降采样后的注意力图插值回输入分辨率，与 Grad-CAM 引导性可解释信息空间对齐
        if att_h != H or att_w != W:
            attn_map = F.interpolate(attn_map.unsqueeze(1), size=(H, W), mode='bilinear', align_corners=False).squeeze(1)

        # 仅在训练阶段且有引导性可解释信息时，计算注意力与 Grad-CAM 的对齐损失
        align_loss = 0.0
        if gradcam_target is not None and self.training:
            align_loss = self.compute_alignment_loss(attn_map, gradcam_target)

        return out, attn_map, align_loss

    def compute_alignment_loss(self, attn_map, gradcam_target):
        """
        计算注意力图与引导性可解释信息（GradCAM/LRP）的对齐损失
        使用 KL 散度 + 余弦相似度，替代原来的 MSE + 余弦。
        KL 散度只要求分布形状对齐，不强迫像素级数值匹配，
        更适合两种不同来源（attention vs. gradient-based XAI）的空间分布比较。
        Args:
            attn_map: [B, H, W] 注意力图，已 min-max 归一化到 [0,1]
            gradcam_target: [B, H, W] 引导性可解释信息，已 min-max 归一化到 [0,1]
        """
        # 确保注意力图与引导性可解释信息空间尺寸一致，不一致时双线性插值对齐
        if attn_map.shape[-2:] != gradcam_target.shape[-2:]:
            gradcam_target = F.interpolate(
                gradcam_target.unsqueeze(1), size=attn_map.shape[-2:],
                mode='bilinear', align_corners=False
            ).squeeze(1)

        # Apply the same robust rule to both sides. This also fixes xai_guidances
        # that were already min-max normalized upstream but still contain a
        # few saturated pixels.
        attn_map = robust_spatial_normalize(attn_map)
        gradcam_target = robust_spatial_normalize(gradcam_target)
        eps = 1e-6
        attn_flat = attn_map.reshape(attn_map.size(0), -1) + eps
        grad_flat = gradcam_target.reshape(gradcam_target.size(0), -1) + eps

        # 归一化为概率分布（和为1），使 KL 散度有意义
        attn_prob = attn_flat / attn_flat.sum(dim=1, keepdim=True)
        grad_prob = grad_flat / grad_flat.sum(dim=1, keepdim=True)

        # KL 散度：KL(grad || attn) — 衡量"用 attn 近似 grad"时的信息损失
        # F.kl_div 要求第一个参数是 log-probability
        kl_loss = F.kl_div(attn_prob.log(), grad_prob, reduction='batchmean')

        # 余弦相似度：约束分布形态的整体方向对齐（作为 KL 的补充）
        cos_loss = F.cosine_embedding_loss(
            attn_flat, grad_flat,
            torch.ones(attn_flat.size(0), device=attn_map.device)
        )
        return kl_loss + 0.5 * cos_loss


class EdgePreservingLoss(nn.Module):
    """
    边缘保持损失：约束注意力图在分割目标边界处具有锐利的梯度过渡。
    通过 Sobel 算子检测掩膜边界和注意力图梯度，鼓励两者在边界区域对齐。
    损失是 soft-edge 与二值 mask-edge 的 Dice 距离，而不是 BCE。
    """
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
        # Sobel算子
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def forward(self, attn_map, mask):
        """
        Args:
            attn_map: [B, H, W] 注意力图，值域 [0, 1]
            mask: [B, 1, H, W] 分割掩膜
        Returns:
            loss: scalar >= 0，注意力图边缘与掩膜边缘的 Dice 距离
        """
        attn = attn_map.unsqueeze(1)  # [B, 1, H, W]

        # 用 Sobel 算子提取掩膜的边界（二值）
        mask_edge = self._compute_edge(mask)  # [B, 1, H, W]，值为 0 或 1

        # 用 Sobel 算子计算注意力图的梯度幅值，归一化到 [0, 1] 作为软边缘
        gx = F.conv2d(attn, self.sobel_x, padding=1)
        gy = F.conv2d(attn, self.sobel_y, padding=1)
        grad_mag = torch.sqrt(gx**2 + gy**2 + 1e-8)
        # 归一化到 [0, 1] 作为注意力图的软边缘概率
        scale = grad_mag.flatten(1).amax(dim=1).view(-1, 1, 1, 1)
        grad_norm = (grad_mag / scale.clamp_min(self.smooth)).clamp(0.0, 1.0)

        # Dice 损失：鼓励注意力图边缘与掩膜边缘重合（正值，越小越好）
        pred = grad_norm.flatten(1)
        target = mask_edge.flatten(1)
        intersection = (pred * target).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (
            pred.sum(dim=1) + target.sum(dim=1) + self.smooth
        )
        return (1.0 - dice).mean()

    def _compute_edge(self, mask):
        """用 Sobel 算子提取二值掩膜的边缘，返回 [B, 1, H, W] 的边缘二值图"""
        gx = F.conv2d(mask, self.sobel_x, padding=1)
        gy = F.conv2d(mask, self.sobel_y, padding=1)
        edge = (gx.abs() + gy.abs()) > 0.5
        return edge.float()
