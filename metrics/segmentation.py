"""
分割任务标准评估指标
"""
import torch
import torch.nn.functional as F
import numpy as np
from scipy.spatial.distance import directed_hausdorff
from scipy.ndimage import binary_erosion, distance_transform_edt


def dice_coeff(pred, target, smooth=1e-6):
    """Dice系数"""
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)


def dice_loss(pred, target, smooth=1e-6):
    """Dice损失"""
    return 1 - dice_coeff(pred, target, smooth)


def iou_coeff(pred, target, smooth=1e-6):
    """IoU (Jaccard)系数"""
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + smooth) / (union + smooth)


def pixel_accuracy(pred, target):
    """像素准确率 (PA)"""
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    correct = (pred == target).float().sum()
    return (correct / pred.numel()).item()


def specificity(pred, target, smooth=1e-6):
    """特异度 (Specificity) = TN / (TN + FP)"""
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    tn = ((1 - pred) * (1 - target)).sum()
    fp = (pred * (1 - target)).sum()
    return (tn + smooth) / (tn + fp + smooth)


def precision_recall_f1(pred, target, smooth=1e-6):
    """精确率、召回率、F1"""
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    tp = (pred * target).sum()
    fp = (pred * (1 - target)).sum()
    fn = ((1 - pred) * target).sum()

    precision = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)
    f1 = (2 * precision * recall) / (precision + recall + 1e-8)
    return precision.item(), recall.item(), f1.item()


def hausdorff_distance(pred, target):
    """Hausdorff距离 (numpy实现)"""
    try:
        pred_np = pred.cpu().numpy().squeeze()
        target_np = target.cpu().numpy().squeeze()

        pred_points = np.argwhere(pred_np > 0.5)
        target_points = np.argwhere(target_np > 0.5)

        if len(pred_points) == 0 or len(target_points) == 0:
            return 0.0

        d1 = directed_hausdorff(pred_points, target_points)[0]
        d2 = directed_hausdorff(target_points, pred_points)[0]
        return max(d1, d2)
    except Exception:
        return 0.0


def hausdorff_distance_95(pred, target):
    """95%分位数Hausdorff距离 (HD95)"""
    try:
        pred_np = pred.cpu().numpy().squeeze() > 0.5
        target_np = target.cpu().numpy().squeeze() > 0.5

        pred_pts = np.argwhere(pred_np)
        target_pts = np.argwhere(target_np)

        if len(pred_pts) == 0 or len(target_pts) == 0:
            return 0.0

        from scipy.spatial import cKDTree
        tree_target = cKDTree(target_pts)
        tree_pred = cKDTree(pred_pts)

        d_pred_to_target = tree_target.query(pred_pts)[0]
        d_target_to_pred = tree_pred.query(target_pts)[0]

        all_dists = np.concatenate([d_pred_to_target, d_target_to_pred])
        return float(np.percentile(all_dists, 95))
    except Exception:
        return 0.0


def assd(pred, target):
    """平均对称表面距离 (Average Symmetric Surface Distance)"""
    try:
        pred_np = pred.cpu().numpy().squeeze() > 0.5
        target_np = target.cpu().numpy().squeeze() > 0.5

        pred_boundary = pred_np & ~binary_erosion(pred_np)
        target_boundary = target_np & ~binary_erosion(target_np)

        if pred_boundary.sum() == 0 or target_boundary.sum() == 0:
            return 0.0

        dist_to_target = distance_transform_edt(~target_boundary)
        dist_to_pred = distance_transform_edt(~pred_boundary)

        d_pred_to_target = dist_to_target[pred_boundary].mean()
        d_target_to_pred = dist_to_pred[target_boundary].mean()
        return float((d_pred_to_target + d_target_to_pred) / 2.0)
    except Exception:
        return 0.0


def boundary_f1(pred, target, tolerance=1):
    """边界F1分数 (Boundary F1)"""
    try:
        pred_np = pred.cpu().numpy().squeeze() > 0.5
        target_np = target.cpu().numpy().squeeze() > 0.5

        pred_boundary = pred_np & ~binary_erosion(pred_np)
        target_boundary = target_np & ~binary_erosion(target_np)

        if pred_boundary.sum() == 0 and target_boundary.sum() == 0:
            return 1.0
        if pred_boundary.sum() == 0 or target_boundary.sum() == 0:
            return 0.0

        dist_to_target = distance_transform_edt(~target_boundary)
        dist_to_pred = distance_transform_edt(~pred_boundary)

        pred_distances = dist_to_target[pred_boundary]
        target_distances = dist_to_pred[target_boundary]

        precision = (pred_distances <= tolerance).mean()
        recall = (target_distances <= tolerance).mean()

        if precision + recall == 0:
            return 0.0
        return float(2 * precision * recall / (precision + recall))
    except Exception:
        return 0.0


def compute_auc(probs, targets):
    """AUC-ROC，支持sklearn回退到numpy手动实现"""
    probs = np.asarray(probs).reshape(-1)
    targets = np.asarray(targets).reshape(-1)
    # ROC AUC requires both positive and negative targets. Recent sklearn
    # versions warn and return NaN instead of raising, so handle the undefined
    # case explicitly and preserve this project's historical 0.0 fallback.
    if targets.size == 0 or np.unique(targets).size < 2:
        return 0.0
    try:
        from sklearn.metrics import roc_auc_score
        value = float(roc_auc_score(targets, probs))
        return value if np.isfinite(value) else 0.0
    except Exception:
        # 手动数值积分实现
        order = np.argsort(probs)[::-1]
        targets_sorted = targets[order]
        tps = np.cumsum(targets_sorted)
        fps = np.cumsum(1 - targets_sorted)
        n_pos = tps[-1]
        n_neg = fps[-1]
        if n_pos == 0 or n_neg == 0:
            return 0.0
        tpr = tps / n_pos
        fpr = fps / n_neg
        return float(np.trapz(tpr, fpr))


class SegmentationMetrics:
    """分割指标聚合器
    - IoU / Dice：与参考实现 Seg_UKAN 一致，每个 batch 内全局计算（所有像素池化），
      跨 batch 按 batch size 加权平均（等价于 AverageMeter）。
    - Precision / Recall / Specificity / PA：逐样本计算后取均值。
    - HD / HD95 / ASSD / Boundary-F1：逐样本计算后取均值。
    """
    def __init__(self):
        self.reset()

    def reset(self):
        # batch 级加权累计（IoU / Dice）
        self.weighted_iou_sum = 0.0
        self.weighted_dice_sum = 0.0
        self.total_weight = 0
        # 像素准确率累计
        self.total_pixels_correct = 0
        self.total_pixels = 0
        # 逐样本指标
        self.precisions = []
        self.recalls = []
        self.specificities = []
        self.pas = []
        self.hds = []
        self.hd95s = []
        self.assds = []
        self.boundary_f1s = []
        self.probs = []
        self.targets = []

    def update(self, pred, target):
        """pred, target: [B, 1, H, W] or [B, H, W]
        pred 为概率值（sigmoid 后），target 为二值标签
        """
        if pred.dim() == 3:
            pred = pred.unsqueeze(1)
        if target.dim() == 3:
            target = target.unsqueeze(1)

        pred_binary = (pred > 0.5).float()
        target_binary = (target > 0.5).float()

        B = pred_binary.shape[0]

        # ---- Batch 级全局 IoU / Dice（与参考 iou_score() 一致）----
        smooth = 1e-5
        intersection = (pred_binary * target_binary).sum().item()
        union = ((pred_binary + target_binary) > 0).float().sum().item()
        batch_iou = (intersection + smooth) / (union + smooth)
        batch_dice = (2.0 * batch_iou) / (batch_iou + 1.0)

        self.weighted_iou_sum += batch_iou * B
        self.weighted_dice_sum += batch_dice * B
        self.total_weight += B

        # 像素准确率
        self.total_pixels_correct += (pred_binary == target_binary).float().sum().item()
        self.total_pixels += pred_binary.numel()

        # ---- 逐样本指标（距离类 & precision/recall/specificity）----
        for i in range(B):
            p = pred_binary[i]
            t = target_binary[i]
            p_prob = pred[i]

            self.pas.append(pixel_accuracy(p, t))
            self.specificities.append(specificity(p, t).item())
            prec, rec, _ = precision_recall_f1(p, t)
            self.precisions.append(prec)
            self.recalls.append(rec)
            self.hds.append(hausdorff_distance(p, t))
            self.hd95s.append(hausdorff_distance_95(p, t))
            self.assds.append(assd(p, t))
            self.boundary_f1s.append(boundary_f1(p, t))

            # 收集概率和标签用于全局AUC计算
            self.probs.append(p_prob.detach().cpu().numpy().flatten())
            self.targets.append(t.detach().cpu().numpy().flatten())

    def compute(self):
        result = {
            'dice': self.weighted_dice_sum / self.total_weight if self.total_weight > 0 else 0.0,
            'iou': self.weighted_iou_sum / self.total_weight if self.total_weight > 0 else 0.0,
            'pa': self.total_pixels_correct / self.total_pixels if self.total_pixels > 0 else 0.0,
            'precision': np.mean(self.precisions) if self.precisions else 0.0,
            'recall': np.mean(self.recalls) if self.recalls else 0.0,
            'specificity': np.mean(self.specificities) if self.specificities else 0.0,
            'f1': self.weighted_dice_sum / self.total_weight if self.total_weight > 0 else 0.0,  # F1 == Dice
            'hausdorff': np.mean(self.hds) if self.hds else 0.0,
            'hausdorff_95': np.mean(self.hd95s) if self.hd95s else 0.0,
            'assd': np.mean(self.assds) if self.assds else 0.0,
            'boundary_f1': np.mean(self.boundary_f1s) if self.boundary_f1s else 0.0,
        }

        # AUC需要基于全局概率排序计算
        if self.probs and self.targets:
            all_probs = np.concatenate(self.probs)
            all_targets = np.concatenate(self.targets)
            result['auc'] = compute_auc(all_probs, all_targets)
        else:
            result['auc'] = 0.0

        return result
