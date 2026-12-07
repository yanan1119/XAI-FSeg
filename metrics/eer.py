"""
Explanation Efficiency and Robustness (EER)
解释效率与鲁棒性指标
"""
import torch
import torch.nn.functional as F
import numpy as np


def compute_sparsity(attn_map, threshold=0.5):
    """
    解释稀疏度：高响应像素占比
    Args:
        attn_map: [B, H, W] tensor
        threshold: 阈值
    Returns:
        sparsity: float，越高越聚焦
    """
    binary = (attn_map > threshold).float()
    return binary.mean().item()


def compute_sufficiency(model, x, attn_map, threshold=0.5):
    """
    解释充分性：仅输入高响应区域，评估分割性能保持率
    Args:
        model: 分割模型
        x: [B, C, H, W] 输入图像
        attn_map: [B, H, W] 注意力图
        threshold: 阈值
    Returns:
        sufficiency: float，越高说明解释越充分
    """
    device = x.device
    B, C, H, W = x.shape

    # 上采样注意力图到输入尺寸
    if attn_map.shape[-2:] != (H, W):
        attn_map = F.interpolate(attn_map.unsqueeze(1), size=(H, W), mode='bilinear', align_corners=False).squeeze(1)

    # 生成掩膜：保留高响应区域
    mask = (attn_map > threshold).float().unsqueeze(1)  # [B, 1, H, W]
    # 扩展到3通道
    mask = mask.expand(-1, C, -1, -1)

    # 遮蔽低响应区域
    x_masked = x * mask

    with torch.no_grad():
        out_full = model(x)
        if isinstance(out_full, dict):
            out_full = out_full['pred']
        out_masked = model(x_masked)
        if isinstance(out_masked, dict):
            out_masked = out_masked['pred']

    # 计算性能保持率：用IoU衡量
    from .segmentation import iou_coeff
    ious = []
    for i in range(B):
        # 使用原始预测的掩膜作为参考
        pred_full = (out_full[i] > 0.5).float()
        pred_masked = (out_masked[i] > 0.5).float()
        iou = iou_coeff(pred_masked, pred_full)
        ious.append(iou.item())

    return np.mean(ious)


def compute_necessity(model, x, attn_map, threshold=0.5):
    """
    解释必要性：移除高响应区域，评估性能下降幅度
    Args:
        model: 分割模型
        x: [B, C, H, W]
        attn_map: [B, H, W]
        threshold: 阈值
    Returns:
        necessity: float，越高说明解释区域越必要
    """
    device = x.device
    B, C, H, W = x.shape

    if attn_map.shape[-2:] != (H, W):
        attn_map = F.interpolate(attn_map.unsqueeze(1), size=(H, W), mode='bilinear', align_corners=False).squeeze(1)

    # 移除高响应区域
    mask = (attn_map <= threshold).float().unsqueeze(1).expand(-1, C, -1, -1)
    x_removed = x * mask

    with torch.no_grad():
        out_full = model(x)
        if isinstance(out_full, dict):
            out_full = out_full['pred']
        out_removed = model(x_removed)
        if isinstance(out_removed, dict):
            out_removed = out_removed['pred']

    from .segmentation import dice_coeff
    dices_full = []
    dices_removed = []
    for i in range(B):
        pred_full = (out_full[i] > 0.5).float()
        pred_removed = (out_removed[i] > 0.5).float()
        # 以原始输入的预测为参考
        d_full = dice_coeff(pred_full, pred_full)  # =1.0
        d_removed = dice_coeff(pred_removed, pred_full)
        dices_full.append(d_full.item())
        dices_removed.append(d_removed.item())

    # 必要性 = 性能下降幅度
    necessity = np.mean(dices_full) - np.mean(dices_removed)
    return max(0.0, necessity)


def compute_adversarial_robustness(model, x, attn_map, epsilon=8/255, alpha=2/255, steps=10):
    """
    对抗鲁棒性：对输入施加PGD扰动，观察注意力图稳定性
    Args:
        model: 分割模型，需返回attention
        x: [B, C, H, W]
        attn_map: [B, H, W] 原始注意力图
        epsilon: 扰动上限
        alpha: 步长
        steps: 迭代次数
    Returns:
        robustness: float，SSIM越高越鲁棒
    """
    device = x.device
    x_adv = x.clone().detach()

    for _ in range(steps):
        x_adv.requires_grad_(True)
        out = model(x_adv)
        if isinstance(out, dict):
            pred = out['pred']
        else:
            pred = out

        # 最大化预测变化
        loss = pred.var()
        grad = torch.autograd.grad(loss, x_adv)[0]

        x_adv = x_adv.detach() + alpha * grad.sign()
        # 投影到epsilon球内
        x_adv = torch.min(torch.max(x_adv, x - epsilon), x + epsilon)
        x_adv = torch.clamp(x_adv, 0, 1)

    # 获取扰动后的注意力图
    with torch.no_grad():
        out_adv = model(x_adv)
        if isinstance(out_adv, dict) and 'attention' in out_adv:
            attn_adv = out_adv['attention']
        else:
            # 如果模型不返回attention，无法计算
            return 0.0

    # 尺寸对齐
    if attn_adv.shape != attn_map.shape:
        attn_adv = F.interpolate(attn_adv.unsqueeze(1), size=attn_map.shape[-2:], mode='bilinear', align_corners=False).squeeze(1)

    # 计算SSIM（简化版：用结构相似性近似）
    # 归一化
    attn_map_n = (attn_map - attn_map.mean()) / (attn_map.std() + 1e-8)
    attn_adv_n = (attn_adv - attn_adv.mean()) / (attn_adv.std() + 1e-8)

    # 协方差/方差近似SSIM
    B = attn_map.shape[0]
    ssim_vals = []
    for i in range(B):
        a1 = attn_map_n[i].view(-1)
        a2 = attn_adv_n[i].view(-1)
        cov = (a1 * a2).mean()
        var = torch.sqrt((a1**2).mean() * (a2**2).mean())
        ssim = cov / (var + 1e-8)
        ssim_vals.append(ssim.item())

    return np.mean(ssim_vals)


def compute_eer(model, x, attn_map, pred_mask, threshold=0.5):
    """
    综合计算EER指标
    Args:
        model: 分割模型
        x: [B, C, H, W]
        attn_map: [B, H, W]
        pred_mask: [B, H, W] 预测掩膜
        threshold: 阈值
    Returns:
        eer: float
        details: dict
    """
    sparsity = compute_sparsity(attn_map, threshold)
    sufficiency = compute_sufficiency(model, x, attn_map, threshold)
    necessity = compute_necessity(model, x, attn_map, threshold)
    robustness = compute_adversarial_robustness(model, x, attn_map)

    # 加权综合：稀疏度0.2, 充分性0.3, 必要性0.3, 鲁棒性0.2
    eer = 0.2 * sparsity + 0.3 * sufficiency + 0.3 * necessity + 0.2 * max(0, robustness)

    return eer, {
        'sparsity': sparsity,
        'sufficiency': sufficiency,
        'necessity': necessity,
        'robustness': robustness,
    }
