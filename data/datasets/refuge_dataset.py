"""
REFUGE 眼底视盘分割数据集
格式：images/ 和 masks/ 文件夹
"""
import os
import glob
from PIL import Image
import numpy as np
from .base_dataset import BaseMedicalDataset, get_default_transforms


class REFUGEDataset(BaseMedicalDataset):
    """REFUGE眼底视盘分割数据集"""
    def __init__(self, data_root, split='train', img_size=256, transform=None,
                 spurious_config=None):
        if transform is None:
            transform = get_default_transforms(split, img_size)
        super().__init__(data_root, split, img_size, transform, None, spurious_config)

    def _load_data_list(self):
        image_dir = os.path.join(self.data_root, 'REFUGE', self.split, 'images')
        mask_dir = os.path.join(self.data_root, 'REFUGE', self.split, 'masks')

        # 回退：从总数据集划分
        if not os.path.exists(image_dir):
            all_img_dir = os.path.join(self.data_root, 'REFUGE', 'images')
            all_mask_dir = os.path.join(self.data_root, 'REFUGE', 'masks')
            if os.path.exists(all_img_dir):
                all_imgs = sorted(glob.glob(os.path.join(all_img_dir, '*.jpg')) +
                                  glob.glob(os.path.join(all_img_dir, '*.png')))
                all_masks = [os.path.join(all_mask_dir, os.path.basename(p))
                             for p in all_imgs]
                n = len(all_imgs)
                if n == 0:
                    raise RuntimeError(
                        f"未在 {all_img_dir} 找到任何图像。请检查 data_root 路径或运行 generate_dummy_data.py 生成测试数据。"
                    )
                indices = list(range(n))
                np.random.seed(42)
                np.random.shuffle(indices)
                t_end = int(n * 0.7)
                v_end = int(n * 0.85)
                if self.split == 'train':
                    sel = indices[:t_end]
                elif self.split == 'val':
                    sel = indices[t_end:v_end]
                else:
                    sel = indices[v_end:]
                self.image_paths = [all_imgs[i] for i in sel]
                self.mask_paths = [all_masks[i] for i in sel]
                return

        self.image_paths = sorted(glob.glob(os.path.join(image_dir, '*.jpg')) +
                                  glob.glob(os.path.join(image_dir, '*.png')))
        self.mask_paths = []
        for img_path in self.image_paths:
            basename = os.path.basename(img_path)
            mask_path = os.path.join(mask_dir, basename)
            if not os.path.exists(mask_path):
                mask_path = os.path.join(mask_dir, basename.replace('.jpg', '.png'))
            self.mask_paths.append(mask_path)

        if len(self.image_paths) == 0:
            raise RuntimeError(
                f"REFUGE 数据集在 {image_dir} 中未找到任何图像。\n"
                f"请确认 data_root='{self.data_root}' 正确，或运行 generate_dummy_data.py 生成测试数据。"
            )

    def _load_image(self, path):
        img = Image.open(path).convert('RGB')
        return np.array(img)

    def _load_mask(self, path):
        if not os.path.exists(path):
            return np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        mask = Image.open(path).convert('L')
        return np.array(mask)
