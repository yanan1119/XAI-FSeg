"""
EccoMamba 包装器
兼容项目模型接口，基于 VSSM (Vision State Space Model)
"""
import torch
import torch.nn as nn

try:
    from .ecco_mamba_impl.vmamba import VSSM
    _HAS_ECCO_MAMBA = True
except Exception as e:
    _HAS_ECCO_MAMBA = False
    _ECC_IMPORT_ERROR = str(e)


class EccoMambaNet(nn.Module):
    """
    EccoMamba 分割网络包装器
    接口与项目其他模型保持一致：
        in_channels, out_channels, base_channels, bilinear, img_size
    """
    def __init__(self, in_channels=3, out_channels=1, base_channels=64,
                 bilinear=True, img_size=256):
        super().__init__()
        if not _HAS_ECCO_MAMBA:
            raise ImportError(
                f"EccoMamba dependencies not available: {_ECC_IMPORT_ERROR}\n"
                f"Please install: pip install mamba-ssm causal-conv1d einops timm cupy-cuda11x"
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.img_size = img_size

        # VSSM 原生参数
        self.model = VSSM(
            patch_size=4,
            in_chans=in_channels,
            num_classes=out_channels,
            depths=[2, 2, 9, 2],
            depths_decoder=[2, 9, 2, 2],
            dims=[96, 192, 384, 768],
            dims_decoder=[768, 384, 192, 96],
            d_state=16,
            drop_path_rate=0.2,
            norm_layer=nn.LayerNorm,
            patch_norm=True,
            use_checkpoint=False,
        )

    def forward(self, x):
        # 兼容单通道输入（EccoMamba 原逻辑）
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        # VSSM 返回 raw logits
        return self.model(x)
