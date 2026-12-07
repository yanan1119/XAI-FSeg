"""
Explanation-PostHoc Agreement (EPA)
解释-事后方法一致性指标
"""
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim_skimage
import numpy as np


def min_max_normalize(tensor):
    """对每张图独立进行min-max归一化"""
    B = tensor.shape[0]
    flat = tensor.view(B, -1)
    t_min = flat.min(dim=1, keepdim=True)[0].view(B, *([1] * (tensor.dim() - 1)))
    t_max = flat.max(dim=1, keepdim=True)[0].view(B, *([1] * (tensor.dim() - 1)))
    return (tensor - t_min) / (t_max - t_min + 1e-8)


def compute_ssim(attn_map, gradcam_map):
    """
    计算结构相似性指数 SSIM
    Args:
        attn_map: [B, H, W] numpy or tensor
        gradcam_map: [B, H, W]
    Returns:
        ssim: float
    """
    if torch.is_tensor(attn_map):
        attn_map = attn_map.detach().cpu().numpy()
    if torch.is_tensor(gradcam_map):
        gradcam_map = gradcam_map.detach().cpu().numpy()

    ssim_vals = []
    for i in range(attn_map.shape[0]):
        s = ssim_skimage(attn_map[i], gradcam_map[i], data_range=1.0)
        ssim_vals.append(s)
    return np.mean(ssim_vals)


def compute_pcc(attn_map, gradcam_map):
    """
    计算皮尔逊相关系数 PCC
    Args:
        attn_map: [B, H, W] tensor
        gradcam_map: [B, H, W] tensor
    Returns:
        pcc: float
    """
    B = attn_map.shape[0]
    attn_flat = attn_map.view(B, -1)
    grad_flat = gradcam_map.view(B, -1)

    # 逐样本计算PCC
    pccs = []
    for i in range(B):
        a = attn_flat[i]
        g = grad_flat[i]
        mean_a = a.mean()
        mean_g = g.mean()
        num = ((a - mean_a) * (g - mean_g)).sum()
        den = torch.sqrt(((a - mean_a) ** 2).sum() * ((g - mean_g) ** 2).sum())
        pccs.append((num / (den + 1e-8)).item())
    return np.mean(pccs)


def compute_iou(attn_map, gradcam_map, threshold_method='otsu'):
    """
    计算高响应区域交并比 IoU
    Args:
        attn_map: [B, H, W] tensor
        gradcam_map: [B, H, W] tensor
        threshold_method: 'otsu' 或 'mean'
    Returns:
        iou: float
    """
    def _threshold(map_b, method):
        if method == 'otsu':
            try:
                from skimage.filters import threshold_otsu
                thresh = threshold_otsu(map_b.cpu().numpy())
            except Exception:
                thresh = map_b.mean().item()
        elif method == 'mean':
            thresh = map_b.mean().item()
        elif method == 'top20':
            # 取前20%像素作为高响应
            flat = map_b.view(-1)
            k = int(flat.numel() * 0.2)
            thresh = torch.topk(flat, k).values.min().item()
        else:
            thresh = 0.5
        return (map_b > thresh).float()

    ious = []
    B = attn_map.shape[0]
    for i in range(B):
        attn_bin = _threshold(attn_map[i], threshold_method)
        grad_bin = _threshold(gradcam_map[i], threshold_method)
        intersection = (attn_bin * grad_bin).sum()
        union = ((attn_bin + grad_bin) > 0).float().sum()
        ious.append((intersection / (union + 1e-8)).item())
    return np.mean(ious)


def compute_epa(attn_map, gradcam_map, threshold_method='otsu'):
    """
    计算EPA指标：SSIM、PCC、IoU的加权调和平均
    Args:
        attn_map: [B, H, W] tensor，已归一化到[0,1]
        gradcam_map: [B, H, W] tensor，已归一化到[0,1]
    Returns:
        epa: float
        details: dict with ssim, pcc, iou
    """
    attn_norm = min_max_normalize(attn_map)
    grad_norm = min_max_normalize(gradcam_map)

    # 确保尺寸一致
    if attn_norm.shape != grad_norm.shape:
        grad_norm = F.interpolate(
            grad_norm.unsqueeze(1), size=attn_norm.shape[-2:],
            mode='bilinear', align_corners=False
        ).squeeze(1)

    ssim_val = compute_ssim(attn_norm, grad_norm)
    pcc_val = compute_pcc(attn_norm, grad_norm)
    iou_val = compute_iou(attn_norm, grad_norm, threshold_method)

    # 加权调和平均：SSIM权重0.4, PCC权重0.3, IoU权重0.3
    w_ssim, w_pcc, w_iou = 0.4, 0.3, 0.3
    vals = [ssim_val, pcc_val, iou_val]
    weights = [w_ssim, w_pcc, w_iou]

    # 调和平均
    numerator = sum(weights)
    denominator = sum(w / max(v, 1e-8) for w, v in zip(weights, vals))
    epa = numerator / denominator

    return epa, {
        'ssim': ssim_val,
        'pcc': pcc_val,
        'iou': iou_val
    }
