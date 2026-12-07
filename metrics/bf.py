"""
Boundary Faithfulness (BF)
边界忠实度指标
"""
import torch
import torch.nn.functional as F
import numpy as np
from scipy.spatial.distance import directed_hausdorff


def extract_boundary(mask, kernel_size=3):
    """
    提取二值掩膜的边界
    Args:
        mask: [B, H, W] tensor
    Returns:
        boundary: [B, H, W] tensor
    """
    # 使用形态学梯度提取边界
    kernel = torch.ones(1, 1, kernel_size, kernel_size, device=mask.device)
    mask = mask.unsqueeze(1).float()  # [B, 1, H, W]
    erosion = -F.max_pool2d(-mask, kernel_size, stride=1, padding=kernel_size//2)
    dilation = F.max_pool2d(mask, kernel_size, stride=1, padding=kernel_size//2)
    boundary = (dilation - erosion).squeeze(1)
    return (boundary > 0).float()


def compute_boundary_band(mask, band_width=5):
    """
    在边界周围建立宽度为w的边界带
    Args:
        mask: [B, H, W] tensor
        band_width: 边界带半宽
    Returns:
        band: [B, H, W] tensor
    """
    mask = mask.unsqueeze(1).float()
    # 膨胀得到边界外部区域
    dilated = F.max_pool2d(mask, band_width*2+1, stride=1, padding=band_width)
    # 腐蚀得到边界内部区域
    eroded = -F.max_pool2d(-mask, band_width*2+1, stride=1, padding=band_width)
    band = (dilated - eroded).squeeze(1)
    return (band > 0).float()


def compute_bf(attn_map, pred_mask, gt_mask, band_width=5):
    """
    计算边界忠实度指标 BF
    Args:
        attn_map: [B, H, W] tensor，注意力图
        pred_mask: [B, H, W] tensor，预测掩膜
        gt_mask: [B, H, W] tensor，真实掩膜
        band_width: 边界带宽度
    Returns:
        bf: float
        details: dict
    """
    # 确保尺寸一致
    if attn_map.shape != gt_mask.shape:
        attn_map = F.interpolate(
            attn_map.unsqueeze(1), size=gt_mask.shape[-2:],
            mode='bilinear', align_corners=False
        ).squeeze(1)

    B = attn_map.shape[0]
    device = attn_map.device

    # Sobel算子计算梯度
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)

    sharpness_scores = []
    hausdorff_scores = []

    for i in range(B):
        attn = attn_map[i]  # [H, W]
        gt = gt_mask[i]     # [H, W]

        # 边界带
        band = compute_boundary_band(gt.unsqueeze(0), band_width).squeeze(0)  # [H, W]

        if band.sum() == 0:
            continue

        # 1. 边界锐利度：边界带内注意力图梯度幅值均值
        attn_u = attn.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        gx = F.conv2d(attn_u, sobel_x, padding=1)
        gy = F.conv2d(attn_u, sobel_y, padding=1)
        grad_mag = torch.sqrt(gx**2 + gy**2 + 1e-8).squeeze()

        sharpness = (grad_mag * band).sum() / (band.sum() + 1e-8)
        sharpness_scores.append(sharpness.item())

        # 2. Hausdorff距离：注意力高响应区域与真实边界的距离
        # 取注意力图top-k区域作为高响应区域
        k = int(attn.numel() * 0.2)
        threshold = torch.topk(attn.view(-1), k).values.min()
        high_response = (attn > threshold).cpu().numpy()
        gt_boundary = extract_boundary(gt.unsqueeze(0)).squeeze(0).cpu().numpy()

        hr_points = np.argwhere(high_response)
        bd_points = np.argwhere(gt_boundary > 0.5)

        if len(hr_points) == 0 or len(bd_points) == 0:
            hd = 0.0
        else:
            d1 = directed_hausdorff(hr_points, bd_points)[0]
            d2 = directed_hausdorff(bd_points, hr_points)[0]
            hd = max(d1, d2)
            # 归一化到[0,1]：假设最大距离为图像对角线
            diag = np.sqrt(gt.shape[0]**2 + gt.shape[1]**2)
            hd = 1 - min(hd / diag, 1.0)

        hausdorff_scores.append(hd)

    # 组合：锐利度（越高越好）+ Hausdorff（越高越好）
    if sharpness_scores and hausdorff_scores:
        sharp_norm = min(np.mean(sharpness_scores) / 0.5, 1.0)  # 假设0.5为较好值
        bf = 0.5 * sharp_norm + 0.5 * np.mean(hausdorff_scores)
    else:
        bf = 0.0

    return bf, {
        'sharpness': np.mean(sharpness_scores) if sharpness_scores else 0.0,
        'hausdorff': np.mean(hausdorff_scores) if hausdorff_scores else 0.0,
    }
