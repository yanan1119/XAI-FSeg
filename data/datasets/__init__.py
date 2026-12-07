"""
数据集工厂
"""
from .isic_dataset import ISIC2018Dataset
from .brats_dataset import BraTS2020Dataset
from .refuge_dataset import REFUGEDataset
from .folder_dataset import (
    GenericFolderDataset,
    CVCDataset,
    GlaSDataset,
    ISICDataset,
    KiTS23Dataset,
    KvasirDataset,
    OPGMandibleDataset,
    OPGTeethDataset,
    BUSIDataset,
)


def get_dataset(name, data_root, split='train', img_size=256, transform=None, spurious_config=None,
                train_ratio=0.8, val_ratio=0.2):
    """
    根据名称获取数据集实例
    Args:
        name: 数据集名称，如 'isic2018', 'glas', 'cvc' 等
        data_root: 数据根目录
        split: 'train' / 'val' / 'test'
        img_size: 图像尺寸
        transform: 数据增强变换
        spurious_config: 虚假相关注入配置
        train_ratio: 训练集比例，默认0.8
        val_ratio: 验证集比例，默认0.2
    Returns:
        dataset: Dataset实例
    """
    name = name.lower()
    dataset_map = {
        'isic2018': ISIC2018Dataset,
        'brats2020': BraTS2020Dataset,
        'refuge': REFUGEDataset,
        'cvc': CVCDataset,
        'glas': GlaSDataset,
        'isic': ISICDataset,
        'kits23': KiTS23Dataset,
        'kvasir': KvasirDataset,
        'opg_mandible': OPGMandibleDataset,
        'opg_teeth': OPGTeethDataset,
        'busi': BUSIDataset,
    }

    if name in dataset_map:
        return dataset_map[name](data_root, split, img_size, transform, spurious_config,
                                 train_ratio=train_ratio, val_ratio=val_ratio)
    else:
        supported = ', '.join(dataset_map.keys())
        raise ValueError(f"Unknown dataset: {name}. Supported: {supported}")
