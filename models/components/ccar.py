"""
Causal-Constrained Attention Reweighting (CCAR)
因果约束的注意力重加权模块

通过一阶泰勒展开估计特征对分割输出的因果贡献，对注意力图进行因果校准。
训练和推理阶段均可启用因果校准，消除训练-推理不一致问题。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConstrainedAttentionReweighting(nn.Module):
    """
    CCAR 模块：利用泰勒展开近似估计特征擦除效应，对注意力进行因果校准。

    泰勒展开使用 detach 的 seg_output，仅作为因果贡献的"测量"工具，
    不产生与 seg_loss 冲突的二阶梯度。训练和推理行为一致。

    支持任意输入通道数（通过自适应池化到固定维度实现通道无关门控）。
    """
    def __init__(self, channels, causal_weight=0.15, memory_threshold=0.9,
                 robust_normalize=False, smooth_kernel=1,
                 normalize_output=True, blend_scale_init=-1.0):
        """
        Args:
            channels: 输入特征通道数
            causal_weight: 因果修正的最大权重上限 (0~1)，防止过度校准
            memory_threshold: GPU 显存使用率阈值，超过此值自动关闭高阶可微
            normalize_output: whether to apply a second per-sample min-max
                normalization after blending.  The historical behavior is
                kept by default.  Disabling it preserves the GPDA map's
                calibration and avoids amplifying tiny Taylor corrections.
        """
        super().__init__()
        self.channels = channels
        self.causal_weight = causal_weight
        self.memory_threshold = memory_threshold
        self.robust_normalize = robust_normalize
        self.smooth_kernel = smooth_kernel if smooth_kernel % 2 == 1 else smooth_kernel + 1
        self.normalize_output = bool(normalize_output)

        # 可学习因果融合缩放因子。Older profiles keep -1.0; newer
        # profiles can start with a useful causal contribution without changing
        # the checkpoint semantics of the historical runs.
        self.blend_scale = nn.Parameter(torch.tensor(float(blend_scale_init)))

        # 通道自适应门控网络：
        # 将 attn_map 和 causal_effect 各池化到 pool_dim 维后拼接，
        # 使门控网络输入维度固定为 pool_dim*2，不依赖实际特征通道数
        self.pool_dim = max(channels // 4, 8)
        self.attn_proj = nn.Conv2d(1, self.pool_dim, 1)
        self.causal_proj = nn.Conv2d(1, self.pool_dim, 1)
        self.gate = nn.Sequential(
            nn.Conv2d(self.pool_dim * 2, self.pool_dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.pool_dim, 1, 1),
            nn.Sigmoid()
        )
        # Optional diagnostics for exp10 process-figure extraction. Disabled
        # by default so normal training/inference retains no extra state.
        self.trace_enabled = False
        self.trace_cache = {}

    def forward(self, x, attn_map, seg_output=None):
        """
        因果校准前向传播（训练和推理均可用）。

        Args:
            x: 编码器/解码器特征 [B, C, H, W]
            attn_map: 原始注意力图 [B, H, W]，来自 GPDA 或伪注意力
            seg_output: 分割输出概率图 [B, 1, H, W]，用于泰勒展开的因果梯度计算
        Returns:
            calibrated_attn: [B, H, W] 因果校准后的注意力图
            causal_map: [B, H, W] 因果贡献图（用于可视化）
        """
        B, C, H, W = x.shape
        if self.trace_enabled:
            self.trace_cache = {}

        # 无分割输出时无法计算泰勒展开，回退到原始注意力
        if seg_output is None:
            if self.trace_enabled:
                self.trace_cache.update({
                    "features": x.detach(),
                    "seg_output": None,
                    "causal_effect_norm": torch.zeros_like(attn_map).detach(),
                    "attn_proj": self.attn_proj(attn_map.unsqueeze(1)).detach(),
                    "causal_proj": torch.zeros(
                        B, self.pool_dim, H, W, device=x.device, dtype=x.dtype
                    ),
                    "gate_weight": torch.zeros_like(attn_map.unsqueeze(1)).detach(),
                })
            return attn_map, torch.zeros_like(attn_map)

        # 训练阶段需要梯度可微；推理阶段需临时启用梯度以完成泰勒展开
        need_grad = self.training or x.requires_grad
        if not need_grad:
            x = x.detach().requires_grad_(True)

        # 空间对齐 + 泰勒展开均在 enable_grad 上下文中执行，
        # 确保即使在外部 torch.no_grad() 环境中，插值和梯度计算仍保留计算图
        with torch.enable_grad():
            if seg_output.shape[-2:] != (H, W):
                seg_output = F.interpolate(seg_output, size=(H, W),
                                           mode='bilinear', align_corners=False)

            # 泰勒近似估计每个空间位置的因果贡献
            causal_effect = self._taylor_approximation(x, seg_output)  # [B, H, W]

        if self.trace_enabled:
            self.trace_cache["features"] = x.detach()
            self.trace_cache["seg_output"] = seg_output.detach()
            self.trace_cache["causal_effect_abs"] = causal_effect.detach()

        if self.smooth_kernel > 1:
            causal_effect = F.avg_pool2d(
                causal_effect.unsqueeze(1), self.smooth_kernel, stride=1,
                padding=self.smooth_kernel // 2).squeeze(1)
        if self.trace_enabled:
            self.trace_cache["causal_effect_smoothed"] = causal_effect.detach()

        # Robust percentiles prevent isolated Taylor-gradient spikes from
        # compressing the full causal map during normalization.
        flat = causal_effect.view(B, -1)
        if self.robust_normalize:
            ce_min = torch.quantile(flat, 0.05, dim=1, keepdim=True).view(B, 1, 1)
            ce_max = torch.quantile(flat, 0.95, dim=1, keepdim=True).view(B, 1, 1)
            causal_effect = torch.maximum(torch.minimum(causal_effect, ce_max), ce_min)
        else:
            ce_min = flat.min(dim=1, keepdim=True)[0].view(B, 1, 1)
            ce_max = flat.max(dim=1, keepdim=True)[0].view(B, 1, 1)
        causal_effect_norm = (causal_effect - ce_min) / (ce_max - ce_min + 1e-8)
        if self.trace_enabled:
            self.trace_cache["causal_effect_clipped"] = causal_effect.detach()

        # 门控融合（通道自适应）：
        # 将 attn_map 和 causal_effect_norm 各投影到 pool_dim 维后拼接，
        # 通过门控卷积得到每个空间位置的因果修正强度
        attn_pooled = self.attn_proj(attn_map.unsqueeze(1))           # [B, pool_dim, H, W]
        causal_pooled = self.causal_proj(causal_effect_norm.unsqueeze(1))  # [B, pool_dim, H, W]
        gate_input = torch.cat([attn_pooled, causal_pooled], dim=1)   # [B, pool_dim*2, H, W]
        gate_weight = self.gate(gate_input)                           # [B, 1, H, W]
        if self.trace_enabled:
            self.trace_cache.update({
                "causal_effect_norm": causal_effect_norm.detach(),
                "attn_proj": attn_pooled.detach(),
                "causal_proj": causal_pooled.detach(),
                "gate_weight": gate_weight.detach(),
            })

        # 融合：gate_weight 控制每个空间位置的因果修正强度，
        # effective_cw = causal_weight * sigmoid(blend_scale)，可学习渐进校准
        gw = gate_weight.squeeze(1)  # [B, H, W]
        effective_cw = self.causal_weight * torch.sigmoid(self.blend_scale)
        calibrated_attn = (1 - effective_cw * gw) * attn_map + \
                          (effective_cw * gw) * causal_effect_norm

        # The old unconditional min-max pass can turn a very small causal
        # correction into a large spatial rearrangement.  GPDA and the
        # normalized Taylor map are already in [0, 1], so a conservative
        # profile can preserve their range and only clamp round-off drift.
        if self.normalize_output:
            ca_min = calibrated_attn.view(B, -1).min(dim=1, keepdim=True)[0].view(B, 1, 1)
            ca_max = calibrated_attn.view(B, -1).max(dim=1, keepdim=True)[0].view(B, 1, 1)
            calibrated_attn = (calibrated_attn - ca_min) / (ca_max - ca_min + 1e-8)
        else:
            calibrated_attn = calibrated_attn.clamp(0.0, 1.0)
        if self.trace_enabled:
            self.trace_cache["calibrated_attn"] = calibrated_attn.detach()

        return calibrated_attn, causal_effect_norm

    def _taylor_approximation(self, features, seg_output):
        """
        泰勒展开近似：估计每个空间位置特征对分割输出的因果贡献。

        Δy ≈ Σ (∂y/∂f_i) * f_i

        使用 create_graph=False + grads.detach() 确保泰勒近似仅作为"测量"工具，
        不产生与 seg_loss 冲突的二阶梯度。retain_graph=True 保护 seg_output
        在后续计算中仍可使用。

        Args:
            features: [B, C, H, W] 编码器/解码器特征（需 requires_grad=True）
            seg_output: [B, 1, H, W] 分割输出概率图
        Returns:
            causal_map: [B, H, W] 每个空间位置的因果贡献幅度
        """
        B, C, H, W = features.shape

        # Either side may have been produced by an evaluation/profiling
        # no-grad forward. ``allow_unused=True`` does not cover an output that
        # itself has no grad_fn, so guard both tensors before autograd.grad.
        if not features.requires_grad or not seg_output.requires_grad:
            return torch.zeros(B, H, W, device=features.device, dtype=features.dtype)

        # 使用 enable_grad 确保在外部 torch.no_grad() 上下文中仍可计算泰勒梯度
        # 修复：create_graph=False 阻止二阶梯度，retain_graph=True 保护 seg_output 后续使用
        # 计算出的 grads 做 detach()，彻底切断 CCAR 对 seg_loss 梯度路径的干扰
        with torch.enable_grad():
            grad_output = torch.ones_like(seg_output)
            grads = torch.autograd.grad(
                seg_output, features,
                grad_outputs=grad_output,
                create_graph=False,  # 关闭二阶图，泰勒仅做测量
                retain_graph=True,   # 保留计算图，seg_output 后续仍被使用
                allow_unused=True
            )[0]  # [B, C, H, W]

        # 梯度为 None 表示特征与输出不在同一计算图，回退到零因果图
        if grads is None:
            return torch.zeros(B, H, W, device=features.device, dtype=features.dtype)

        # detach 梯度，防止 CCAR 的因果校准信号干扰 seg_loss 的主训练梯度
        if grads is not None:
            grads = grads.detach()

        # 梯度裁剪到 [-1, 1]，防止极端梯度导致泰勒近似发散
        grads = torch.clamp(grads, -1.0, 1.0)
        if self.trace_enabled:
            # Retain the exact first-order ds/df tensor used by the Taylor term.
            self.trace_cache["taylor_grad"] = grads.detach()

        # 一阶泰勒近似：逐元素梯度×特征后沿通道维度求和
        taylor_term = (grads * features).sum(dim=1)  # [B, H, W]

        # 取绝对值表示因果贡献幅度（不区分兴奋/抑制方向）
        causal_map = taylor_term.abs()

        if self.trace_enabled:
            self.trace_cache["taylor_raw"] = taylor_term.detach()
            self.trace_cache["taylor_abs"] = causal_map.detach()

        return causal_map
