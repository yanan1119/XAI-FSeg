"""
Spurious Correlation Suppression Rate (SCSR)
虚假相关抑制率
"""
import torch
import numpy as np


def compute_scsr(attn_map, spurious_mask, foreground_mask):
    """
    计算虚假相关抑制率
    SCSR = 1 - (伪影区域注意力响应占比 / 前景区域注意力响应占比)

    Args:
        attn_map: [B, H, W] tensor，注意力图（已归一化）
        spurious_mask: [B, H, W] tensor，伪影区域掩膜（1表示伪影区域）
        foreground_mask: [B, H, W] tensor，前景目标区域掩膜
    Returns:
        scsr: float
        details: dict
    """
    # 确保尺寸一致
    if attn_map.shape != spurious_mask.shape:
        spurious_mask = torch.nn.functional.interpolate(
            spurious_mask.unsqueeze(1).float(), size=attn_map.shape[-2:],
            mode='nearest'
        ).squeeze(1)
    if attn_map.shape != foreground_mask.shape:
        foreground_mask = torch.nn.functional.interpolate(
            foreground_mask.unsqueeze(1).float(), size=attn_map.shape[-2:],
            mode='nearest'
        ).squeeze(1)

    B = attn_map.shape[0]
    scsr_list = []
    spurious_ratios = []
    fg_ratios = []

    for i in range(B):
        attn = attn_map[i]
        spu = spurious_mask[i]
        fg = foreground_mask[i]

        spu_sum = spu.sum()
        fg_sum = fg.sum()

        if spu_sum == 0 or fg_sum == 0:
            continue

        # 伪影区域注意力响应占比
        spurious_response = (attn * spu).sum() / spu_sum
        # 前景区域注意力响应占比
        fg_response = (attn * fg).sum() / fg_sum

        spurious_ratios.append(spurious_response.item())
        fg_ratios.append(fg_response.item())

        # SCSR
        ratio = spurious_response / (fg_response + 1e-8)
        scsr_val = 1 - ratio.item()
        scsr_list.append(max(0.0, scsr_val))

    return {
        'scsr': np.mean(scsr_list) if scsr_list else 0.0,
        'spurious_response': np.mean(spurious_ratios) if spurious_ratios else 0.0,
        'foreground_response': np.mean(fg_ratios) if fg_ratios else 0.0,
    }
