"""Segmentation-preserving residual feedback helpers.

The GPDA branch is trained jointly with the segmentation backbone.  A raw
feature replacement or a positive-only attention multiplier can therefore
change the operating point of a backbone before the auxiliary signal is
reliable.  These helpers keep the intervention residual, bounded, and tied to
the current segmentation confidence.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def bounded_feature_residual(
    base: torch.Tensor,
    candidate: torch.Tensor,
    scale: float,
    max_relative_rms: float = 0.10,
) -> torch.Tensor:
    """Blend a candidate feature while bounding its per-sample RMS change."""
    if scale <= 0.0:
        return base
    delta = candidate - base
    if max_relative_rms <= 0.0:
        return base
    flat_delta = delta.flatten(1)
    flat_base = base.flatten(1)
    delta_rms = flat_delta.square().mean(dim=1, keepdim=True).sqrt()
    base_rms = flat_base.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
    ratio = (delta_rms / base_rms).clamp_min(1e-8)
    limiter = (float(max_relative_rms) / ratio).clamp(max=1.0)
    limiter = limiter.view(-1, *([1] * (base.ndim - 1)))
    return base + float(scale) * limiter * delta


def confidence_gated_feedback(
    feature: torch.Tensor,
    attention: torch.Tensor,
    head,
    scale: float,
    feedback_strength: float,
    alpha_factor: torch.Tensor,
    max_relative_gain: float = 0.08,
) -> torch.Tensor:
    """Apply a centered attention residual gated by segmentation confidence.

    The head is evaluated on the unmodified feature.  Its confidence is
    detached so this safety gate cannot become a shortcut for the auxiliary
    objective.  Centering the attention prevents a global foreground bias;
    the signed confidence lets the same residual suppress background logits.
    """
    if scale <= 0.0 or feedback_strength <= 0.0:
        return feature
    if attention.ndim == 3:
        attention = attention.unsqueeze(1)
    if attention.shape[-2:] != feature.shape[-2:]:
        attention = F.interpolate(
            attention, size=feature.shape[-2:], mode="bilinear", align_corners=False
        )
    with torch.no_grad():
        confidence = torch.tanh(head(feature)).detach()
    attention = attention.clamp(0.0, 1.0)
    centered = attention - attention.mean(dim=(-2, -1), keepdim=True)
    signed_residual = centered * confidence
    gain = (
        float(scale)
        * float(feedback_strength)
        * alpha_factor
        * signed_residual
    )
    gain = gain.clamp(-float(max_relative_gain), float(max_relative_gain))
    return feature * (1.0 + gain)
