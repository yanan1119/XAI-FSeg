"""
统一数据集基类，兼容不同医学图像分割数据集
支持ISIC2018, BraTS2020, REFUGE等常见数据集格式
"""
import os
os.environ['NO_ALBUMENTATIONS_UPDATE_CHECK'] = '1'
import glob
import random
from abc import ABC, abstractmethod
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import cv2


class BaseMedicalDataset(Dataset, ABC):
    """
    医学图像分割数据集基类
    子类需实现: _get_image_paths, _get_mask_paths, _load_image, _load_mask
    """
    def __init__(self, data_root, split='train', img_size=256, 
                 transform=None, target_transform=None, 
                 spurious_config=None, single_normalization=False):
        """
        Args:
            data_root: 数据根目录
            split: 'train' / 'val' / 'test'
            img_size: 统一resize尺寸
            transform: 图像变换
            target_transform: 掩膜变换
            spurious_config: 虚假相关注入配置 (dict或None)
        """
        self.data_root = data_root
        self.split = split
        self.img_size = img_size
        self.transform = transform
        self.target_transform = target_transform
        self.spurious_config = spurious_config
        self.single_normalization = bool(single_normalization)

        self.image_paths = []
        self.mask_paths = []
        self._load_data_list()

        if spurious_config is not None and spurious_config.get('enabled', False):
            self._setup_spurious_artifacts()

    @abstractmethod
    def _load_data_list(self):
        """子类实现：填充self.image_paths和self.mask_paths"""
        pass

    @abstractmethod
    def _load_image(self, path):
        """子类实现：加载图像为numpy数组 [H, W, C]"""
        pass

    @abstractmethod
    def _load_mask(self, path):
        """子类实现：加载掩膜为numpy数组 [H, W]"""
        pass

    def _setup_spurious_artifacts(self):
        """初始化虚假相关伪影模板"""
        cfg = self.spurious_config
        artifact_type = cfg.get('artifact_type', 'marker')
        size = cfg.get('artifact_size', 16)

        if artifact_type == 'marker':
            # 白色方块标记
            self.artifact_template = np.ones((size, size, 3), dtype=np.uint8) * 255
        elif artifact_type == 'texture':
            # 棋盘格纹理
            pattern = np.zeros((size, size, 3), dtype=np.uint8)
            block = size // 4
            for i in range(4):
                for j in range(4):
                    if (i + j) % 2 == 0:
                        pattern[i*block:(i+1)*block, j*block:(j+1)*block] = 200
            self.artifact_template = pattern
        elif artifact_type == 'noise':
            # 高斯噪声块
            np.random.seed(42)
            self.artifact_template = (np.random.randn(size, size, 3) * 50 + 128).astype(np.uint8)
        else:
            self.artifact_template = np.ones((size, size, 3), dtype=np.uint8) * 255

    def _inject_spurious(self, image, mask):
        """注入虚假相关伪影"""
        if self.spurious_config is None or not self.spurious_config.get('enabled', False):
            return image

        cfg = self.spurious_config
        # 只对训练集且按比例注入
        if self.split != 'train' or random.random() > cfg.get('inject_ratio', 0.3):
            return image

        img_h, img_w = image.shape[:2]
        size = cfg.get('artifact_size', 16)
        position = cfg.get('artifact_position', 'fixed')

        # 只在背景区域（mask=0的位置）注入
        bg_coords = np.argwhere(mask == 0)
        if len(bg_coords) == 0:
            return image

        if position == 'fixed':
            # 固定位置（如左上角）
            x, y = 10, 10
        else:
            # 随机选择背景位置
            choice = random.choice(bg_coords)
            y, x = choice[0], choice[1]
            y = max(0, min(y - size // 2, img_h - size))
            x = max(0, min(x - size // 2, img_w - size))

        # 混合伪影
        artifact = self.artifact_template.copy()
        if artifact.shape[2] != image.shape[2]:
            artifact = artifact[:, :, :image.shape[2]]

        y1, y2 = max(0, y), min(img_h, y + size)
        x1, x2 = max(0, x), min(img_w, x + size)
        h_actual = y2 - y1
        w_actual = x2 - x1

        image[y1:y2, x1:x2] = cv2.addWeighted(
            image[y1:y2, x1:x2], 0.5, artifact[:h_actual, :w_actual], 0.5, 0
        )
        return image

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        image = self._load_image(img_path)
        mask = self._load_mask(mask_path)

        # 虚假相关注入
        image = self._inject_spurious(image, mask)

        # Resize
        image = cv2.resize(image, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        # 变换
        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
            # Legacy experiments divided by 255 after Albumentations had
            # already normalized the image.  Formal profiles can opt into the
            # standard single ImageNet normalization used by ExpA2 v12.
            image = image.float()
            if not self.single_normalization:
                image = image / 255.0
            mask = mask.float() / 255.0
        else:
            # 默认归一化
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            mask = torch.from_numpy(mask).float()
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)

        # 确保mask是 [C, H, W]
        if isinstance(mask, torch.Tensor) and mask.dim() == 2:
            mask = mask.unsqueeze(0)
        elif isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask).float().unsqueeze(0)

        # 确保mask是二值化的
        mask = (mask > 0.5).float()

        return {
            'image': image,
            'mask': mask,
            'image_path': img_path,
            'mask_path': mask_path
        }


def get_default_transforms(split='train', img_size=256):
    """获取默认的数据增强变换"""
    if split == 'train':
        try:
            import albumentations as A
            from albumentations.pytorch import ToTensorV2
            transform = A.Compose([
                A.RandomRotate90(),
                A.HorizontalFlip(),
                A.VerticalFlip(),
                A.Normalize(),
                ToTensorV2()
            ])
            return transform
        except ImportError:
            pass
    else:
        try:
            import albumentations as A
            from albumentations.pytorch import ToTensorV2
            transform = A.Compose([
                A.Normalize(),
                ToTensorV2()
            ])
            return transform
        except ImportError:
            pass
    return None
