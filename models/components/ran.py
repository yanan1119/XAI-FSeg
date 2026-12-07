"""
RAN (Rational ANOVA Networks) components
======================================
参考 RAN 论文 (arXiv:2602.04006) 的思路，实现 Padé 风格可学习有理单元，用于构建 URAN。

核心思想:
  用有理函数 r(x) = P(x) / Q(x) 替代 KAN 中的 B-spline 样条基元。

关键设计:
  1. 严格正分母: Q(x) = 1 + softplus(·) 以避免极点/数值不稳定
  2. 残差门控: 输出 = gate * r(x) + (1-gate) * x
     gate 初始化为接近 0，使训练初期近似恒等映射，逐步激活非线性
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RationalUnit(nn.Module):
    """
    Padé 风格可学习有理单元（受 RAN 论文启发）。

    r(x) = P(x) / Q(x)

    其中:
      - P(x) = Σ_{i=0..n} a_i * x^i                 (num_degree=n)
      - Q(x) = 1 + softplus(Σ_{j=0..m-1} b_j*x^j + bias)  (denom_degree=m，严格正)
    """

    def __init__(self, num_degree: int = 2, denom_degree: int = 2):
        super().__init__()
        self.num_degree = int(num_degree)
        self.denom_degree = int(denom_degree)

        # 分子系数: a_0, a_1, ..., a_n
        self.num_coeffs = nn.Parameter(torch.zeros(self.num_degree + 1))
        # 分母内部系数（通过 softplus 变换保证正性）
        self.denom_raw_coeffs = nn.Parameter(torch.zeros(self.denom_degree))
        # 分母 bias
        self.denom_bias = nn.Parameter(torch.zeros(1))

        # 残差门控（sigmoid 输出，初始化为 ~0.1 → 接近线性）
        self.gate = nn.Parameter(torch.tensor(-2.0))

        self._init_params()

    def _init_params(self) -> None:
        # 分子初始化为近似恒等: a_1 ≈ 1, 其他 ≈ 0
        nn.init.zeros_(self.num_coeffs)
        if self.num_degree >= 1:
            nn.init.constant_(self.num_coeffs[1], 1.0)

        # 分母初始化为小值（softplus 后 ≈ ln(2) ≈ 0.69）
        nn.init.zeros_(self.denom_raw_coeffs)
        nn.init.zeros_(self.denom_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ── 分子 P(x) ──
        x_powers = [torch.ones_like(x)]
        for _ in range(1, self.num_degree + 1):
            x_powers.append(x_powers[-1] * x)
        numerator = sum(self.num_coeffs[i] * x_powers[i] for i in range(self.num_degree + 1))

        # ── 分母 Q(x) = 1 + softplus(·) ──
        denom_internal = self.denom_bias.clone()
        x_powers_d = [torch.ones_like(x)]
        for _ in range(1, self.denom_degree):
            x_powers_d.append(x_powers_d[-1] * x)
        for j in range(self.denom_degree):
            denom_internal = denom_internal + self.denom_raw_coeffs[j] * x_powers_d[j]
        denominator = 1.0 + F.softplus(denom_internal)

        rational_out = numerator / denominator

        # ── 残差门控 ──
        gate_val = torch.sigmoid(self.gate)  # (0,1)
        return gate_val * rational_out + (1 - gate_val) * x


class RANLinear(nn.Module):
    """
    RAN 风格的线性层（对标 KANLinear）。

    每个输入维度通过独立的 RationalUnit 变换，然后线性混合得到输出：
      y = (W_mix * scaler) @ r(x)
    """

    def __init__(self, in_features: int, out_features: int, num_degree: int = 2, denom_degree: int = 2):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)

        # 每个输入维度一个独立的有理单元
        self.rational_units = nn.ModuleList(
            [RationalUnit(num_degree=num_degree, denom_degree=denom_degree) for _ in range(self.in_features)]
        )

        # 线性混合层（对标 KAN 的 base_weight）
        self.linear_mix = nn.Linear(self.in_features, self.out_features)

        # 对标 KAN 的 spline_scaler（重要性缩放）
        self.spline_scaler = nn.Parameter(torch.ones(self.out_features, self.in_features))

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.kaiming_uniform_(self.linear_mix.weight, a=math.sqrt(5))
        fan_in = self.in_features
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.linear_mix.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, in_features)
        transformed = [unit(x[:, i]) for i, unit in enumerate(self.rational_units)]
        x_transformed = torch.stack(transformed, dim=1)  # (batch, in_features)

        scaled_weight = self.linear_mix.weight * self.spline_scaler
        return F.linear(x_transformed, scaled_weight, self.linear_mix.bias)

