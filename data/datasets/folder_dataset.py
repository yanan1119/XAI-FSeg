"""
通用文件夹格式医学图像分割数据集加载器
兼容结构：
    DATASET_NAME/
        images/
            xxx.png
        masks/
            0/
                xxx.png   (或与图像同名、带后缀)
支持自动随机划分 train/val/test
"""
import os
import glob
import numpy as np
import cv2
from PIL import Image
from .base_dataset import BaseMedicalDataset, get_default_transforms


class GenericFolderDataset(BaseMedicalDataset):
    """
    通用医学图像分割数据集
    Args:
        data_root: 数据根目录
        dataset_name: 数据集文件夹名称，如 'glas', 'isic', 'cvc'
        split: 'train' / 'val' / 'test'
        img_size: 统一尺寸
        transform: 数据增强
        spurious_config: 伪影配置
        mask_suffix: 掩膜文件名相对于图像名的后缀，如 '_mask'；None 表示无后缀
        mask_ext: 强制掩膜扩展名，如 '.png'；None 则自动查找
        mask_class_idx: 使用 masks/哪个子目录，默认 0（二分类）
        train_ratio: 训练集比例
        val_ratio: 验证集比例
    """
    def __init__(self, data_root, dataset_name='generic', split='train', img_size=256,
                 transform=None, spurious_config=None,
                 mask_suffix=None, mask_ext=None, mask_class_idx=0,
                 train_ratio=0.7, val_ratio=0.15):
        self.dataset_name = dataset_name
        self.mask_suffix = mask_suffix
        self.mask_ext = mask_ext
        self.mask_class_idx = mask_class_idx
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        if transform is None:
            transform = get_default_transforms(split, img_size)
        super().__init__(data_root, split, img_size, transform, None, spurious_config)

    def _load_data_list(self):
        image_dir = os.path.join(self.data_root, self.dataset_name, 'images')
        mask_dir = os.path.join(self.data_root, self.dataset_name, 'masks', str(self.mask_class_idx))

        if not os.path.exists(image_dir):
            raise RuntimeError(
                f"[{self.dataset_name}] 图像目录不存在: {image_dir}\n"
                f"请确认 data_root='{self.data_root}' 下存在 {self.dataset_name}/images/ 文件夹。"
            )

        # 如果按类别分的子目录不存在，尝试直接取 masks/ 下
        if not os.path.exists(mask_dir):
            mask_dir = os.path.join(self.data_root, self.dataset_name, 'masks')

        # 收集图像
        valid_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
        image_paths = sorted([
            p for p in glob.glob(os.path.join(image_dir, '*.*'))
            if p.lower().endswith(valid_exts)
        ])

        if len(image_paths) == 0:
            raise RuntimeError(
                f"[{self.dataset_name}] 在 {image_dir} 中未找到任何图像。"
            )

        # 匹配掩膜
        mask_paths = []
        unmatched = []
        for img_path in image_paths:
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            if self.mask_suffix:
                base_name = base_name + self.mask_suffix

            found = False
            # 优先使用指定的 mask_ext
            if self.mask_ext:
                candidate = os.path.join(mask_dir, base_name + self.mask_ext)
                if os.path.exists(candidate):
                    mask_paths.append(candidate)
                    found = True
            else:
                # 尝试常见扩展名
                for ext in ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'):
                    candidate = os.path.join(mask_dir, base_name + ext)
                    if os.path.exists(candidate):
                        mask_paths.append(candidate)
                        found = True
                        break

            if not found:
                # 尝试与图像完全同名（扩展名可能不同）
                for ext in ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'):
                    candidate = os.path.join(mask_dir, os.path.splitext(os.path.basename(img_path))[0] + ext)
                    if os.path.exists(candidate):
                        mask_paths.append(candidate)
                        found = True
                        break

            if not found:
                unmatched.append(img_path)
                mask_paths.append(None)

        # 过滤掉未匹配的
        paired = [(im, mk) for im, mk in zip(image_paths, mask_paths) if mk is not None]
        if len(paired) == 0:
            raise RuntimeError(
                f"[{self.dataset_name}] 未能匹配到任何掩膜文件。请检查 masks 目录: {mask_dir}"
            )
        if unmatched:
            print(f"[{self.dataset_name}] Warning: {len(unmatched)} 张图像未找到对应掩膜，已跳过。")

        all_images = [p[0] for p in paired]
        all_masks = [p[1] for p in paired]
        n = len(all_images)

        # 固定随机种子划分，保证可复现（与参考 Seg_UKAN dataseed=2981 对齐）
        indices = list(range(n))
        np.random.seed(2981)
        np.random.shuffle(indices)
        train_end = int(n * self.train_ratio)
        val_end = int(n * (self.train_ratio + self.val_ratio))

        # 当 train_ratio + val_ratio = 1.0 时，无独立测试集
        # split='test' 返回与 val 相同的数据，用于最终评估
        if self.split == 'train':
            sel = indices[:train_end]
        elif self.split == 'val':
            sel = indices[train_end:val_end]
        elif self.split == 'test':
            if val_end >= n:
                # 无独立测试集，使用验证集数据
                sel = indices[train_end:val_end]
            else:
                sel = indices[val_end:]
        else:
            raise ValueError(f"Unknown split: {self.split}")

        self.image_paths = [all_images[i] for i in sel]
        self.mask_paths = [all_masks[i] for i in sel]

        if len(self.image_paths) == 0:
            raise RuntimeError(
                f"[{self.dataset_name}] {self.split} 集样本数为 0。"
                f"请检查数据量是否足够，或调整 train_ratio/val_ratio。"
            )

    def _load_image(self, path):
        img = cv2.imread(path)
        return img

    def _load_mask(self, path):
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        return mask


# ========== 以下为各数据集快捷封装 ==========

class CVCDataset(GenericFolderDataset):
    """CVC-ClinicDB 息肉分割数据集"""
    def __init__(self, data_root, split='train', img_size=256, transform=None, spurious_config=None, **kwargs):
        super().__init__(data_root, dataset_name='cvc', split=split, img_size=img_size,
                         transform=transform, spurious_config=spurious_config, **kwargs)


class GlaSDataset(GenericFolderDataset):
    """GlaS 腺体分割数据集"""
    def __init__(self, data_root, split='train', img_size=256, transform=None, spurious_config=None, **kwargs):
        super().__init__(data_root, dataset_name='glas', split=split, img_size=img_size,
                         transform=transform, spurious_config=spurious_config, **kwargs)


class ISICDataset(GenericFolderDataset):
    """ISIC 皮肤病变分割数据集（通用扁平格式）"""
    def __init__(self, data_root, split='train', img_size=256, transform=None, spurious_config=None, **kwargs):
        super().__init__(data_root, dataset_name='isic', split=split, img_size=img_size,
                         transform=transform, spurious_config=spurious_config, **kwargs)


class KiTS23Dataset(GenericFolderDataset):
    """KiTS23 肾脏肿瘤分割数据集（2D切片版）"""
    def __init__(self, data_root, split='train', img_size=256, transform=None, spurious_config=None, **kwargs):
        super().__init__(data_root, dataset_name='kits23', split=split, img_size=img_size,
                         transform=transform, spurious_config=spurious_config, mask_suffix='_mask', **kwargs)


class KvasirDataset(GenericFolderDataset):
    """Kvasir-SEG 息肉分割数据集"""
    def __init__(self, data_root, split='train', img_size=256, transform=None, spurious_config=None, **kwargs):
        super().__init__(data_root, dataset_name='kvasir', split=split, img_size=img_size,
                         transform=transform, spurious_config=spurious_config, **kwargs)


class OPGMandibleDataset(GenericFolderDataset):
    """OPG 下颌骨分割数据集"""
    def __init__(self, data_root, split='train', img_size=256, transform=None, spurious_config=None, **kwargs):
        super().__init__(data_root, dataset_name='opg_mandible', split=split, img_size=img_size,
                         transform=transform, spurious_config=spurious_config, **kwargs)


class OPGTeethDataset(GenericFolderDataset):
    """OPG 牙齿分割数据集"""
    def __init__(self, data_root, split='train', img_size=256, transform=None, spurious_config=None, **kwargs):
        super().__init__(data_root, dataset_name='opg_teeth', split=split, img_size=img_size,
                         transform=transform, spurious_config=spurious_config, **kwargs)


class BUSIDataset(GenericFolderDataset):
    """BUSI 乳腺超声图像分割数据集"""
    def __init__(self, data_root, split='train', img_size=256, transform=None, spurious_config=None, **kwargs):
        super().__init__(data_root, dataset_name='busi', split=split, img_size=img_size,
                         transform=transform, spurious_config=spurious_config, mask_suffix='_mask', **kwargs)
