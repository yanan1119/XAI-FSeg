"""
ISIC2018 皮肤病变分割数据集
格式：images/ 和 masks/ 文件夹，文件名一一对应
"""
import os
import glob
from PIL import Image
import numpy as np
from .base_dataset import BaseMedicalDataset, get_default_transforms


class ISIC2018Dataset(BaseMedicalDataset):
    """ISIC2018皮肤病变分割数据集"""
    def __init__(self, data_root, split='train', img_size=256, transform=None,
                 spurious_config=None):
        if transform is None:
            transform = get_default_transforms(split, img_size)
        super().__init__(data_root, split, img_size, transform, None, spurious_config)

    def _load_data_list(self):
        image_dir = os.path.join(self.data_root, 'ISIC2018', 'images', self.split)
        mask_dir = os.path.join(self.data_root, 'ISIC2018', 'masks', self.split)

        # 如果分文件夹不存在，尝试从总数据集中划分
        if not os.path.exists(image_dir):
            all_image_dir = os.path.join(self.data_root, 'ISIC2018', 'images')
            all_mask_dir = os.path.join(self.data_root, 'ISIC2018', 'masks')
            if os.path.exists(all_image_dir):
                all_imgs = sorted(glob.glob(os.path.join(all_image_dir, '*.jpg')) +
                                  glob.glob(os.path.join(all_image_dir, '*.png')))
                all_masks = []
                for p in all_imgs:
                    base = os.path.basename(p)
                    if base.lower().endswith('.jpg'):
                        base = base.replace('.jpg', '_segmentation.png')
                    elif base.lower().endswith('.png'):
                        base = base.replace('.png', '_segmentation.png')
                    all_masks.append(os.path.join(all_mask_dir, base))
                # 划分
                n = len(all_imgs)
                if n == 0:
                    raise RuntimeError(
                        f"未在 {all_image_dir} 找到任何图像。请检查 data_root 路径或运行 generate_dummy_data.py 生成测试数据。"
                    )
                indices = list(range(n))
                np.random.seed(42)
                np.random.shuffle(indices)
                train_end = int(n * 0.7)
                val_end = int(n * 0.85)
                if self.split == 'train':
                    sel = indices[:train_end]
                elif self.split == 'val':
                    sel = indices[train_end:val_end]
                else:
                    sel = indices[val_end:]
                self.image_paths = [all_imgs[i] for i in sel]
                self.mask_paths = [all_masks[i] for i in sel]
                return

        self.image_paths = sorted(glob.glob(os.path.join(image_dir, '*.jpg')) +
                                  glob.glob(os.path.join(image_dir, '*.png')))
        self.mask_paths = []
        for img_path in self.image_paths:
            basename = os.path.basename(img_path)
            if basename.lower().endswith('.jpg'):
                basename = basename.replace('.jpg', '_segmentation.png')
            elif basename.lower().endswith('.png'):
                basename = basename.replace('.png', '_segmentation.png')
            self.mask_paths.append(os.path.join(mask_dir, basename))

        if len(self.image_paths) == 0:
            raise RuntimeError(
                f"ISIC2018 数据集在 {image_dir} 中未找到任何图像。\n"
                f"请确认 data_root='{self.data_root}' 正确，或运行 generate_dummy_data.py 生成测试数据。"
            )

    def _load_image(self, path):
        img = Image.open(path).convert('RGB')
        return np.array(img)

    def _load_mask(self, path):
        if not os.path.exists(path):
            # 尝试其他命名格式
            alt = path.replace('_segmentation.png', '.png')
            if os.path.exists(alt):
                path = alt
            else:
                return np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        mask = Image.open(path).convert('L')
        return np.array(mask)
