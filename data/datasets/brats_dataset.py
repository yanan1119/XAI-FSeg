"""
BraTS2020 脑肿瘤分割数据集
格式：NIfTI (.nii.gz) 或 PNG切片
默认处理2D切片版本，每个case包含flair, t1, t1ce, t2 和 seg
"""
import os
import glob
import numpy as np
from PIL import Image
from .base_dataset import BaseMedicalDataset, get_default_transforms


class BraTS2020Dataset(BaseMedicalDataset):
    """
    BraTS2020 脑肿瘤分割数据集（2D切片版本）
    期望目录结构：
        BraTS2020/
            train/
                case_001/
                    flair_*.png
                    t1_*.png
                    t1ce_*.png
                    t2_*.png
                    seg_*.png
            val/
            test/
    或使用单个模态：flair作为输入，seg作为掩膜
    """
    def __init__(self, data_root, split='train', img_size=256, transform=None,
                 spurious_config=None, modality='flair', slice_axis=2):
        self.modality = modality
        self.slice_axis = slice_axis
        if transform is None:
            transform = get_default_transforms(split, img_size)
        super().__init__(data_root, split, img_size, transform, None, spurious_config)

    def _load_data_list(self):
        base_dir = os.path.join(self.data_root, 'BraTS2020', self.split)
        if not os.path.exists(base_dir):
            # 尝试从总数据划分
            all_dir = os.path.join(self.data_root, 'BraTS2020')
            if os.path.exists(all_dir):
                cases = sorted(glob.glob(os.path.join(all_dir, '*/')))
                # 简单划分
                n = len(cases)
                if n == 0:
                    raise RuntimeError(
                        f"未在 {all_dir} 找到任何病例。请检查 data_root 路径或运行 generate_dummy_data.py 生成测试数据。"
                    )
                np.random.seed(42)
                indices = list(range(n))
                np.random.shuffle(indices)
                t_end = int(n * 0.7)
                v_end = int(n * 0.85)
                if self.split == 'train':
                    sel = indices[:t_end]
                elif self.split == 'val':
                    sel = indices[t_end:v_end]
                else:
                    sel = indices[v_end:]
                for i in sel:
                    case = cases[i]
                    imgs = sorted(glob.glob(os.path.join(case, f'{self.modality}_*.png')))
                    segs = sorted(glob.glob(os.path.join(case, 'seg_*.png')))
                    for im, sm in zip(imgs, segs):
                        self.image_paths.append(im)
                        self.mask_paths.append(sm)
                return

        cases = sorted(glob.glob(os.path.join(base_dir, '*/')))
        for case in cases:
            imgs = sorted(glob.glob(os.path.join(case, f'{self.modality}_*.png')))
            segs = sorted(glob.glob(os.path.join(case, 'seg_*.png')))
            for im, sm in zip(imgs, segs):
                self.image_paths.append(im)
                self.mask_paths.append(sm)

        if len(self.image_paths) == 0:
            raise RuntimeError(
                f"BraTS2020 数据集在 {base_dir} 中未找到任何图像。\n"
                f"请确认 data_root='{self.data_root}' 正确，或运行 generate_dummy_data.py 生成测试数据。"
            )

    def _load_image(self, path):
        img = Image.open(path).convert('L')
        arr = np.array(img, dtype=np.float32)
        # 归一化到0-255然后转3通道
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255
        arr = np.stack([arr, arr, arr], axis=-1).astype(np.uint8)
        return arr

    def _load_mask(self, path):
        mask = Image.open(path).convert('L')
        arr = np.array(mask)
        # BraTS seg中1,2,4为肿瘤区域，统一为1
        arr = ((arr > 0) * 255).astype(np.uint8)
        return arr
