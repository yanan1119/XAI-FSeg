"""
统一模型工厂
支持多种 backbone 及其 GPDA 变体（含 CNN / KAN / Transformer / Mamba / RWKV）
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# ---- Base models ----
from models.unet import UNet
from models.ukan import UKAN
from models.funkan import FunKAN
from models.transunet import TransUNet
from models.attention_unet import AttentionUNet
from models.cbam_unet import CBAMUNet

# ---- GPDA wrappers ----
from models.gpda.gpda_unet import GPDAUNetV2
from models.gpda.gpda_ukan import GPDAUKAN
from models.gpda.gpda_funkan import GPDAFunKANReal
from models.gpda.gpda_transunet import GPDATransUNet

try:
    from models.danet import DANet
    from models.gpda.gpda_danet import GPDADANet
    _HAS_DANET = True
except Exception:
    _HAS_DANET = False
    DANet = None
    GPDADANet = None

try:
    from models.mamba_unet import MambaUNet
    from models.gpda.gpda_mamba_unet import GPDAMambaUNet
    _HAS_MAMBA = True
except Exception:
    _HAS_MAMBA = False
    MambaUNet = None
    GPDAMambaUNet = None

try:
    from models.ecco_mamba import EccoMambaNet
    from models.gpda.gpda_ecco_mamba import GPDAEccoMambaNet
    _HAS_ECCO_MAMBA = True
except Exception:
    _HAS_ECCO_MAMBA = False
    EccoMambaNet = None
    GPDAEccoMambaNet = None

try:
    from models.rwkv_seg import RWKVSeg
    from models.gpda.gpda_rwkv_seg import GPDARWKVSeg
    _HAS_RWKV = True
except Exception:
    _HAS_RWKV = False
    RWKVSeg = None
    GPDARWKVSeg = None

try:
    from models.rwkv_unet import RWKVUNet
    from models.gpda.gpda_rwkv_unet import GPDARWKVUNet
    _HAS_RWKV_UNET = True
except Exception:
    _HAS_RWKV_UNET = False
    RWKVUNet = None
    GPDARWKVUNet = None

try:
    from models.swin_unet import SwinUNet
    from models.gpda.gpda_swin_unet import GPDASwinUNet
    _HAS_SWIN = True
except Exception:
    _HAS_SWIN = False
    SwinUNet = None
    GPDASwinUNet = None


def get_model(name, in_channels=3, out_channels=1, base_channels=64,
              bilinear=True, img_size=256, **kwargs):
    """
    获取模型实例。
    支持多种 backbone (baseline + GPDA 变体):

    1. unet           / gpda_unet (+ shallow/deep/encdec/bottleneck/lastenc)
    2. ukan           / gpda_ukan (+ shallow/deep/encoder/decoder/lastenc)
    3. funkan         / gpda_funkan (+ shallow/deep/encoder/decoder/lastenc)
    4. danet          / gpda_danet
    5. transunet      / gpda_transunet (+ shallow/deep/bottleneck/lastenc/enc_all)
    6. swin_unet      / gpda_swin_unet
    7. mamba_unet     / gpda_mamba_unet
    8. ecco_mamba     / gpda_ecco_mamba
    9. rwkv           / gpda_rwkv
    10. rwkv_unet     / gpda_rwkv_unet
    11. attention_unet (门控注意力 U-Net baseline)
    12. cbam_unet      (CBAM 注意力 U-Net baseline)
    """
    name = name.lower()
    gpda_cfg = kwargs.get('gpda_config')
    ccar_cfg = kwargs.get('ccar_config')
    msap_cfg = kwargs.get('msap_config')

    # ===================== 1. UNet =====================
    if name == 'unet':
        return UNet(in_channels, out_channels, base_channels, bilinear)
    if name == 'gpda_unet':
        return GPDAUNetV2(in_channels, out_channels, base_channels, bilinear,
                          gpda_positions=['enc1', 'enc2', 'enc3', 'enc4'],
                          gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)
    if name == 'gpda_unet_shallow':
        return GPDAUNetV2(in_channels, out_channels, base_channels, bilinear,
                          gpda_positions=['enc1', 'enc2'],
                          gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)
    if name == 'gpda_unet_deep':
        return GPDAUNetV2(in_channels, out_channels, base_channels, bilinear,
                          gpda_positions=['enc3', 'enc4'],
                          gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)
    if name == 'gpda_unet_encdec':
        return GPDAUNetV2(in_channels, out_channels, base_channels, bilinear,
                          gpda_positions=['enc1', 'enc2', 'enc3', 'enc4', 'dec1', 'dec2', 'dec3', 'dec4'],
                          gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)
    if name == 'gpda_unet_bottleneck':
        return GPDAUNetV2(in_channels, out_channels, base_channels, bilinear,
                          gpda_positions=['bottleneck'],
                          gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)
    if name == 'gpda_unet_lastenc':
        return GPDAUNetV2(in_channels, out_channels, base_channels, bilinear,
                          gpda_positions=['enc4'],
                          gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)
    if name == 'gpda_unet_enc1_dec4':
        return GPDAUNetV2(in_channels, out_channels, base_channels, bilinear,
                          gpda_positions=['enc1', 'dec4'],
                          gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)

    # ===================== 1b. Attention U-Net / CBAM U-Net (注意力基线) =====================
    if name == 'attention_unet':
        return AttentionUNet(in_channels, out_channels, base_channels, bilinear)
    if name == 'cbam_unet':
        return CBAMUNet(in_channels, out_channels, base_channels, bilinear)

    # ===================== 2. UKAN =====================
    if name == 'ukan':
        return UKAN(in_channels=in_channels, out_channels=out_channels, img_size=img_size)
    if name == 'gpda_ukan':
        return GPDAUKAN(in_channels=in_channels, out_channels=out_channels, img_size=img_size,
                        gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg,
                        align_loss_position=kwargs.get(
                            'align_loss_position',
                            (gpda_cfg or {}).get('align_loss_position', 'gpda'),
                        ))
    if name == 'gpda_ukan_shallow':
        return GPDAUKAN(in_channels=in_channels, out_channels=out_channels, img_size=img_size,
                        gpda_positions=['enc1', 'enc2'],
                        gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg,
                        align_loss_position=kwargs.get(
                            'align_loss_position',
                            (gpda_cfg or {}).get('align_loss_position', 'gpda'),
                        ))
    if name == 'gpda_ukan_deep':
        return GPDAUKAN(in_channels=in_channels, out_channels=out_channels, img_size=img_size,
                        gpda_positions=['enc3', 'dec3'],
                        gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg,
                        align_loss_position=kwargs.get(
                            'align_loss_position',
                            (gpda_cfg or {}).get('align_loss_position', 'gpda'),
                        ))
    if name == 'gpda_ukan_encoder':
        return GPDAUKAN(in_channels=in_channels, out_channels=out_channels, img_size=img_size,
                        gpda_positions=['enc1', 'enc2', 'enc3'],
                        gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg,
                        align_loss_position=kwargs.get(
                            'align_loss_position',
                            (gpda_cfg or {}).get('align_loss_position', 'gpda'),
                        ))
    if name == 'gpda_ukan_decoder':
        return GPDAUKAN(in_channels=in_channels, out_channels=out_channels, img_size=img_size,
                        gpda_positions=['dec3', 'dec4'],
                        gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg,
                        align_loss_position=kwargs.get(
                            'align_loss_position',
                            (gpda_cfg or {}).get('align_loss_position', 'gpda'),
                        ))
    if name == 'gpda_ukan_lastenc':
        return GPDAUKAN(in_channels=in_channels, out_channels=out_channels, img_size=img_size,
                        gpda_positions=['enc3'],
                        gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg,
                        align_loss_position=kwargs.get(
                            'align_loss_position',
                            (gpda_cfg or {}).get('align_loss_position', 'gpda'),
                        ))
    # Exp2.2.2 新增变体
    if name == 'gpda_ukan_dec3_only':
        return GPDAUKAN(in_channels=in_channels, out_channels=out_channels, img_size=img_size,
                        gpda_positions=['dec3'],
                        gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg,
                        align_loss_position=kwargs.get(
                            'align_loss_position',
                            (gpda_cfg or {}).get('align_loss_position', 'gpda'),
                        ))
    if name == 'gpda_ukan_dec4_only':
        return GPDAUKAN(in_channels=in_channels, out_channels=out_channels, img_size=img_size,
                        gpda_positions=['dec4'],
                        gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg,
                        align_loss_position=kwargs.get(
                            'align_loss_position',
                            (gpda_cfg or {}).get('align_loss_position', 'gpda'),
                        ))
    if name == 'gpda_ukan_enc1_dec4':
        return GPDAUKAN(in_channels=in_channels, out_channels=out_channels, img_size=img_size,
                        gpda_positions=['enc1', 'dec4'],
                        gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg,
                        align_loss_position=kwargs.get(
                            'align_loss_position',
                            (gpda_cfg or {}).get('align_loss_position', 'gpda'),
                        ))
    if name == 'gpda_ukan_shallow_dec4':
        return GPDAUKAN(in_channels=in_channels, out_channels=out_channels, img_size=img_size,
                        gpda_positions=['enc1', 'enc2', 'dec4'],
                        gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg,
                        align_loss_position=kwargs.get(
                            'align_loss_position',
                            (gpda_cfg or {}).get('align_loss_position', 'gpda'),
                        ))

    # ===================== 3. FunKAN =====================
    if name == 'funkan':
        return FunKAN(in_channels=in_channels, out_channels=out_channels, img_size=img_size)
    if name == 'gpda_funkan':
        return GPDAFunKANReal(in_channels=in_channels, out_channels=out_channels, img_size=img_size,
                              gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)
    if name == 'gpda_funkan_shallow':
        return GPDAFunKANReal(in_channels=in_channels, out_channels=out_channels, img_size=img_size,
                              gpda_positions=['enc0', 'enc1'],
                              gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)
    if name == 'gpda_funkan_deep':
        return GPDAFunKANReal(in_channels=in_channels, out_channels=out_channels, img_size=img_size,
                              gpda_positions=['enc2', 'dec0'],
                              gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)
    if name == 'gpda_funkan_encoder':
        return GPDAFunKANReal(in_channels=in_channels, out_channels=out_channels, img_size=img_size,
                              gpda_positions=['enc0', 'enc1', 'enc2'],
                              gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)
    if name == 'gpda_funkan_decoder':
        return GPDAFunKANReal(in_channels=in_channels, out_channels=out_channels, img_size=img_size,
                              gpda_positions=['dec0', 'dec1', 'dec2'],
                              gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)
    if name == 'gpda_funkan_lastenc':
        return GPDAFunKANReal(in_channels=in_channels, out_channels=out_channels, img_size=img_size,
                              gpda_positions=['enc2'],
                              gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)

    # ===================== 4. DANet (Dual Attention, CNN-based) =====================
    if name == 'danet':
        _check_available(_HAS_DANET, 'DANet')
        return DANet(in_channels, out_channels)
    if name == 'gpda_danet':
        _check_available(_HAS_DANET, 'DANet')
        return GPDADANet(in_channels, out_channels,
                         gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)

    # ===================== 5. TransUNet (Pure Transformer U-Net) =====================
    if name == 'transunet':
        return TransUNet(n_channels=in_channels, n_classes=out_channels, img_size=img_size)
    if name == 'gpda_transunet':
        return GPDATransUNet(n_channels=in_channels, n_classes=out_channels, img_size=img_size,
                             gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)
    if name == 'gpda_transunet_shallow':
        return GPDATransUNet(n_channels=in_channels, n_classes=out_channels, img_size=img_size,
                             gpda_positions=['enc0', 'enc1'],
                             gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)
    if name == 'gpda_transunet_deep':
        return GPDATransUNet(n_channels=in_channels, n_classes=out_channels, img_size=img_size,
                             gpda_positions=['enc2', 'enc3'],
                             gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)
    if name == 'gpda_transunet_bottleneck':
        return GPDATransUNet(n_channels=in_channels, n_classes=out_channels, img_size=img_size,
                             gpda_positions=['bottleneck'],
                             gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)
    if name == 'gpda_transunet_lastenc':
        return GPDATransUNet(n_channels=in_channels, n_classes=out_channels, img_size=img_size,
                             gpda_positions=['enc3'],
                             gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)
    if name == 'gpda_transunet_enc_all':
        return GPDATransUNet(n_channels=in_channels, n_classes=out_channels, img_size=img_size,
                             gpda_positions=['enc0', 'enc1', 'enc2', 'enc3'],
                             gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)
    if name == 'gpda_transunet_enc1_dec4':
        return GPDATransUNet(n_channels=in_channels, n_classes=out_channels, img_size=img_size,
                             gpda_positions=['enc1', 'dec4'],
                             gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)

    # ===================== 5.5 SwinUNet (Pure Transformer U-Net) =====================
    if name == 'swin_unet':
        _check_available(_HAS_SWIN, 'SwinUNet')
        return SwinUNet(in_channels=in_channels, out_channels=out_channels, img_size=img_size)
    if name == 'gpda_swin_unet':
        _check_available(_HAS_SWIN, 'SwinUNet')
        return GPDASwinUNet(n_channels=in_channels, n_classes=out_channels, img_size=img_size,
                            gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)
    if name == 'gpda_swin_unet_enc1_dec4':
        _check_available(_HAS_SWIN, 'SwinUNet')
        return GPDASwinUNet(n_channels=in_channels, n_classes=out_channels, img_size=img_size,
                            gpda_positions=['enc1', 'dec4'],
                            gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)

    # ===================== 6. MambaUNet =====================
    if name == 'mamba_unet':
        _check_available(_HAS_MAMBA, 'MambaUNet')
        return MambaUNet(in_channels, out_channels)
    if name == 'gpda_mamba_unet':
        _check_available(_HAS_MAMBA, 'MambaUNet')
        return GPDAMambaUNet(in_channels, out_channels,
                             gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)

    # ===================== 7. EccoMamba =====================
    if name == 'ecco_mamba':
        _check_available(_HAS_ECCO_MAMBA, 'EccoMamba')
        return EccoMambaNet(in_channels, out_channels, base_channels, bilinear=bilinear, img_size=img_size)
    if name == 'gpda_ecco_mamba':
        _check_available(_HAS_ECCO_MAMBA, 'EccoMamba')
        return GPDAEccoMambaNet(in_channels, out_channels, base_channels, bilinear=bilinear,
                                img_size=img_size,
                                gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)

    # ===================== 8. RWKV (pure) =====================
    if name == 'rwkv':
        _check_available(_HAS_RWKV, 'RWKVSeg')
        return RWKVSeg(in_channels=in_channels, out_channels=out_channels, img_size=img_size)
    if name == 'gpda_rwkv':
        _check_available(_HAS_RWKV, 'RWKVSeg')
        return GPDARWKVSeg(in_channels=in_channels, out_channels=out_channels, img_size=img_size,
                           gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)

    # ===================== 9. RWKVUNet =====================
    if name == 'rwkv_unet':
        _check_available(_HAS_RWKV_UNET, 'RWKVUNet')
        return RWKVUNet(in_channels, out_channels, base_channels, bilinear=bilinear)
    if name == 'gpda_rwkv_unet':
        _check_available(_HAS_RWKV_UNET, 'RWKVUNet')
        return GPDARWKVUNet(in_channels, out_channels, base_channels, bilinear=bilinear,
                            img_size=img_size,
                            gpda_config=gpda_cfg, ccar_config=ccar_cfg, msap_config=msap_cfg)

    raise ValueError(f"Unknown model: {name}")


def _check_available(flag, name):
    if not flag:
        raise ImportError(f"{name} dependencies not available. Install required packages.")


# Convenience: list all supported backbone names
SUPPORTED_BACKBONES = [
    'unet', 'ukan', 'funkan', 'danet', 'transunet',
    'swin_unet', 'attention_unet', 'cbam_unet',
    'mamba_unet', 'ecco_mamba', 'rwkv', 'rwkv_unet',
]
