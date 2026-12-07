"""
GPDA-UNet V2: 支持灵活配置GPDA插入位置
可指定在编码器/解码器的任意层级插入GPDA模块
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from models.unet import DoubleConv, Down, Up, OutConv
from models.components.gpda import GradientPriorDistilledAttention, EdgePreservingLoss
from models.components.ccar import CausalConstrainedAttentionReweighting
from models.components.msap import MultiScaleAttentionPyramid
from models.components.msap import MultiScaleAttentionPyramidV2, LightweightMultiScaleFusion, MultiScaleAttentionPyramidV3


class GPDAUNetV2(nn.Module):
    """
    GPDA-UNet V2
    支持通过 gpda_positions 灵活控制GPDA插入位置:
      - enc1, enc2, enc3, enc4: 编码器各stage后
      - bottleneck: bottleneck后 (down4后)
      - dec1, dec2, dec3, dec4: 解码器各stage后
    返回字典格式与V1保持一致
    """
    def __init__(self, n_channels=3, n_classes=1, base_channels=64, bilinear=True,
                 use_gpda=True, use_ccar=True, use_msap=True,
                 gpda_positions=None,
                 gpda_config=None, ccar_config=None, msap_config=None):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.use_gpda = use_gpda
        self.use_ccar = use_ccar
        self.use_msap = use_msap

        # 默认GPDA位置: 4个编码器层
        if gpda_positions is None:
            gpda_positions = ['enc1', 'enc2', 'enc3', 'enc4']
        self.gpda_positions = [p.lower() for p in gpda_positions]

        if gpda_config is None:
            gpda_config = {'lambda_align': 0.1, 'use_edge_loss': True, 'edge_loss_weight': 0.05}
        if ccar_config is None:
            ccar_config = {'causal_weight': 0.15, 'apply_stages': [2, 3, 4]}
        if msap_config is None:
            msap_config = {'num_scales': 4, 'fusion_strength': 0.3}

        self.gpda_config = gpda_config
        self.ccar_config = ccar_config
        self.msap_config = msap_config

        factor = 2 if bilinear else 1

        # U-Net Encoder
        self.inc = DoubleConv(n_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.down4 = Down(base_channels * 8, base_channels * 16 // factor)

        # Auxiliary modules must not consume the RNG stream used by the
        # segmentation backbone.  Several protocol adapters replace ``down4``
        # with a ViT bottleneck after this constructor returns; preserving the
        # stream here keeps paired baseline/Full models identical at the same
        # seed when ``modify_features`` is disabled.
        backbone_rng_state = torch.random.get_rng_state()

        # GPDA 模块（延迟初始化：此处创建以支持 state_dict 一致性，forward 中按需使用）
        self.gpda_modules = nn.ModuleDict()
        pos_to_channels = {
            'enc1': base_channels,
            'enc2': base_channels * 2,
            'enc3': base_channels * 4,
            'enc4': base_channels * 8,
            'bottleneck': base_channels * 16 // factor,
            'dec1': base_channels * 8 // factor,
            'dec2': base_channels * 4 // factor,
            'dec3': base_channels * 2 // factor,
            'dec4': base_channels,
        }
        for pos in self.gpda_positions:
            if pos in pos_to_channels:
                ch = pos_to_channels[pos]
                gpda_heads = gpda_config.get('num_heads', 4)
                # 自动降级头数以确保通道可整除
                while ch % gpda_heads != 0 and gpda_heads > 1:
                    gpda_heads //= 2
                self.gpda_modules[pos] = GradientPriorDistilledAttention(
                    ch, num_heads=gpda_heads
                )

        self.edge_loss_fn = EdgePreservingLoss()

        # CCAR modules: 优先读取 ccar_config['apply_stages']，否则从 gpda_positions 推导
        # 使用 pos_to_channels 获取正确通道数（兼容编码器 1~5 和解码器 6~9）
        self.ccar_modules = nn.ModuleDict()
        ccar_stages = ccar_config.get('apply_stages', None)
        if ccar_stages is None:
            ccar_stages = self._get_ccar_stages_from_positions()
        # 阶段编号 → 位置名的反向映射（用于查找正确的通道数）
        stage_to_pos = {v: k for k, v in
                        {'enc1': 1, 'enc2': 2, 'enc3': 3, 'enc4': 4, 'bottleneck': 5,
                         'dec1': 6, 'dec2': 7, 'dec3': 8, 'dec4': 9}.items()}
        for stage in ccar_stages:
            pos_name = stage_to_pos.get(stage)
            if pos_name and pos_name in pos_to_channels:
                ch = pos_to_channels[pos_name]
            else:
                # 回退：对未知阶段用编码器公式（仅 stage 1~5 正确）
                ch = base_channels * (2 ** (stage - 1))
            self.ccar_modules[str(stage)] = CausalConstrainedAttentionReweighting(
                ch, ccar_config.get('causal_weight', 0.15),
                normalize_output=ccar_config.get('renormalize_output', True),
            )

        # MSAP: 需要知道实际会产生多少个attention map
        num_scales = min(msap_config.get('num_scales', 4), len(self.gpda_positions))
        if num_scales < 1:
            num_scales = 1
        self.msap_num_scales = num_scales
        channels = []
        for pos in self.gpda_positions[:num_scales]:
            if pos in pos_to_channels:
                channels.append(pos_to_channels[pos])
        if len(channels) == 0:
            channels = [base_channels]
        # 根据 msap_config['version'] 选择 MSAP 实现
        msap_version = msap_config.get('version', 'v1')
        if msap_version == 'v2':
            self.msap = MultiScaleAttentionPyramidV2(
                channels, len(channels),
                fusion_strength=msap_config.get('fusion_strength', 0.7))
        elif msap_version == 'lightweight':
            self.msap = LightweightMultiScaleFusion(
                channels, len(channels))
        elif msap_version == 'v3':
            self.msap = MultiScaleAttentionPyramidV3(
                channels, len(channels))
        else:  # v1 (default, original)
            self.msap = MultiScaleAttentionPyramid(
                channels, len(channels),
                fusion_strength=msap_config.get('fusion_strength', 0.3))

        # 特征重标定：用 MSAP 融合后的注意力图对解码器特征进行空间加权
        # 使 CCAR/MSAP 真正影响分割预测，而非仅产生可视化输出
        # alpha 初始化为 -2 → sigmoid(-2)≈0.12，训练初期即有12%的特征调制强度
        self.recalibrate_alpha = nn.Parameter(torch.tensor(-2.0))
        self.feedback_floor = float(gpda_config.get('feedback_floor', 0.0))
        self.feedback_strength = min(
            max(float(gpda_config.get('feedback_strength', 1.0)), 0.0), 1.0
        )

        # Resume the backbone RNG stream before constructing decoder layers;
        # auxiliary initialization above is intentionally isolated from it.
        torch.random.set_rng_state(backbone_rng_state)

        # 解码器：逐层上采样并与 skip connection 拼接恢复空间分辨率
        self.up1 = Up(base_channels * 16, base_channels * 8 // factor, bilinear)
        self.up2 = Up(base_channels * 8, base_channels * 4 // factor, bilinear)
        self.up3 = Up(base_channels * 4, base_channels * 2 // factor, bilinear)
        self.up4 = Up(base_channels * 2, base_channels, bilinear)
        self.outc = OutConv(base_channels, n_classes)


    def _get_ccar_stages_from_positions(self):
        """从 gpda_positions 推断 CCAR 需要校准的阶段编号（编码器 1~5 + 解码器 6~9）"""
        stage_map = {'enc1': 1, 'enc2': 2, 'enc3': 3, 'enc4': 4, 'bottleneck': 5,
                     'dec1': 6, 'dec2': 7, 'dec3': 8, 'dec4': 9}
        stages = []
        for pos in self.gpda_positions:
            if pos in stage_map:
                stages.append(stage_map[pos])
        return stages if stages else [2, 3, 4]

    def _apply_gpda(self, feat, pos_name, gradcam_target):
        """在指定位置应用 GPDA（若启用且该位置已配置）；
        GPDA 关闭但 CCAR/MSAP 启用时，从特征生成层级特定的伪注意力作为替代输入"""
        if not self.use_gpda or pos_name not in self.gpda_modules:
            # GPDA 关闭但 CCAR/MSAP 需要注意力时，从特征激活生成伪注意力
            if not self.use_gpda and (self.use_ccar or self.use_msap):
                pseudo_attn = self._generate_pseudo_attention(feat)
                return feat, pseudo_attn, 0.0
            return feat, None, 0.0
        modify_features = self.gpda_config.get('modify_features', True)
        gpda_input = feat if modify_features else feat.detach()
        out, attn_map, align_loss = self.gpda_modules[pos_name](gpda_input, gradcam_target)
        # modify_features=False 时 GPDA 仅生成注意力图，不修改编码器特征（保护 skip connection）
        if not self.gpda_config.get('modify_features', True):
            return feat, attn_map, align_loss
        return out, attn_map, align_loss

    def _generate_pseudo_attention(self, feat):
        """
        从特征图生成伪注意力图（GradCAM 风格）。
        当 GPDA 关闭但 CCAR/MSAP 启用时，提供有意义的注意力输入。
        Args:
            feat: [B, C, H, W]
        Returns:
            attn_map: [B, H, W] 归一化到 [0, 1]
        """
        # 通道维度均值池化 → 空间激活强度
        attn = feat.mean(dim=1)  # [B, H, W]
        # 逐样本归一化到 [0, 1]
        B = attn.size(0)
        attn_flat = attn.view(B, -1)
        attn_min = attn_flat.min(dim=1, keepdim=True)[0].view(B, 1, 1)
        attn_max = attn_flat.max(dim=1, keepdim=True)[0].view(B, 1, 1)
        attn = (attn - attn_min) / (attn_max - attn_min + 1e-8)
        return attn

    def _xai_guidance_attn_at_scale(self, gradcam_target, feat):
        """将引导性可解释信息下采样到特征图的空间尺寸。
        Args:
            gradcam_target: [B, H_img, W_img] 引导性可解释信息注意力图
            feat: [B, C, H, W] 当前特征图（用于获取目标空间尺寸）
        Returns:
            attn_map: [B, H, W] 与特征图空间尺寸匹配的引导性可解释信息注意力
        """
        H, W = feat.shape[2], feat.shape[3]
        if gradcam_target.shape[-2:] != (H, W):
            attn = F.interpolate(gradcam_target.unsqueeze(1), size=(H, W),
                                 mode='bilinear', align_corners=False).squeeze(1)
        else:
            attn = gradcam_target
        return attn

    def forward(self, x, gradcam_target=None, return_all=False):
        B, C, H, W = x.shape
        align_losses = []
        attention_maps = []
        encoder_features = []
        decoder_features = []

        # ---- 编码器：逐层下采样并通过 GPDA 生成注意力图 ----
        x1 = self.inc(x)
        x1, attn1, loss1 = self._apply_gpda(x1, 'enc1', gradcam_target)
        if attn1 is not None:
            align_losses.append(loss1)
            attention_maps.append((attn1.unsqueeze(1), 'enc1'))
        encoder_features.append(x1)

        x2 = self.down1(x1)
        x2, attn2, loss2 = self._apply_gpda(x2, 'enc2', gradcam_target)
        if attn2 is not None:
            align_losses.append(loss2)
            attention_maps.append((attn2.unsqueeze(1), 'enc2'))
        encoder_features.append(x2)

        x3 = self.down2(x2)
        x3, attn3, loss3 = self._apply_gpda(x3, 'enc3', gradcam_target)
        if attn3 is not None:
            align_losses.append(loss3)
            attention_maps.append((attn3.unsqueeze(1), 'enc3'))
        encoder_features.append(x3)

        x4 = self.down3(x3)
        x4, attn4, loss4 = self._apply_gpda(x4, 'enc4', gradcam_target)
        if attn4 is not None:
            align_losses.append(loss4)
            attention_maps.append((attn4.unsqueeze(1), 'enc4'))
        encoder_features.append(x4)

        x5 = self.down4(x4)
        x5, attn5, loss5 = self._apply_gpda(x5, 'bottleneck', gradcam_target)
        if attn5 is not None:
            align_losses.append(loss5)
            attention_maps.append((attn5.unsqueeze(1), 'bottleneck'))
        encoder_features.append(x5)

        # ---- 解码器：逐层上采样并通过 GPDA 生成注意力图 ----
        d1 = self.up1(x5, x4)
        d1, attn_d1, loss_d1 = self._apply_gpda(d1, 'dec1', gradcam_target)
        if attn_d1 is not None:
            align_losses.append(loss_d1)
            attention_maps.append((attn_d1.unsqueeze(1), 'dec1'))
        decoder_features.append(d1)

        d2 = self.up2(d1, x3)
        d2, attn_d2, loss_d2 = self._apply_gpda(d2, 'dec2', gradcam_target)
        if attn_d2 is not None:
            align_losses.append(loss_d2)
            attention_maps.append((attn_d2.unsqueeze(1), 'dec2'))
        decoder_features.append(d2)

        d3 = self.up3(d2, x2)
        d3, attn_d3, loss_d3 = self._apply_gpda(d3, 'dec3', gradcam_target)
        if attn_d3 is not None:
            align_losses.append(loss_d3)
            attention_maps.append((attn_d3.unsqueeze(1), 'dec3'))
        decoder_features.append(d3)

        d4 = self.up4(d3, x1)
        d4, attn_d4, loss_d4 = self._apply_gpda(d4, 'dec4', gradcam_target)
        if attn_d4 is not None:
            align_losses.append(loss_d4)
            attention_maps.append((attn_d4.unsqueeze(1), 'dec4'))
        decoder_features.append(d4)

        # ---- Taylor + CCAR: 因果校准注意力图 ----
        # 整个校准流程在 enable_grad 上下文中执行，确保即使在外部 torch.no_grad() 环境中，
        # 临时解码器路径（taylor_seg）、F.interpolate 和 autograd.grad 均保留计算图
        # 位置名 → 阶段编号的显式映射（避免空间尺寸匹配导致的多对一歧义）
        stage_map = {'enc1': 1, 'enc2': 2, 'enc3': 3, 'enc4': 4, 'bottleneck': 5, 'dec1': 6, 'dec2': 7, 'dec3': 8, 'dec4': 9}
        # 位置名 → 特征张量的显式索引映射（替代按空间尺寸匹配，避免歧义）
        pos_to_feat = {
            'enc1': encoder_features[0], 'enc2': encoder_features[1],
            'enc3': encoder_features[2], 'enc4': encoder_features[3],
            'bottleneck': encoder_features[4],
            'dec1': decoder_features[0], 'dec2': decoder_features[1],
            'dec3': decoder_features[2], 'dec4': decoder_features[3],
        }
        if not bool(self.gpda_config.get('modify_features', True)):
            pos_to_feat = {name: feat.detach() for name, feat in pos_to_feat.items()}

        modify_features = bool(self.gpda_config.get('modify_features', True))
        if self.use_ccar:
            # GPU 显存监控：显存紧张时跳过泰勒展开以保护稳定性
            _skip_taylor = False
            if torch.cuda.is_available():
                try:
                    _allocated = torch.cuda.memory_allocated()
                    _total = torch.cuda.get_device_properties(0).total_memory
                    if _allocated / _total > 0.9:
                        _skip_taylor = True
                except Exception:
                    pass

            if _skip_taylor:
                # 显存不足，跳过 CCAR 校准，直接使用原始注意力图
                calibrated_attns = [attn for (attn, _) in attention_maps]
                msap_features = [pos_to_feat.get(pos, encoder_features[0]) for (_, pos) in attention_maps]
            else:
                with torch.enable_grad():
                    # 为所有编码器/解码器特征启用梯度，使泰勒展开可微
                    for _ef in encoder_features:
                        _ef.requires_grad_(True)
                    for _df in decoder_features:
                        _df.requires_grad_(True)
                    # 临时解码器路径：重新计算 d4 以建立可微计算图
                    # （主路径的 d4 在 no_grad 下无 grad_fn，此处重建梯度链）
                    _t_d1 = self.up1(x5, x4)
                    _t_d2 = self.up2(_t_d1, x3)
                    _t_d3 = self.up3(_t_d2, x2)
                    _t_d4 = self.up4(_t_d3, x1)
                    taylor_logits = self.outc(_t_d4)
                    taylor_seg = torch.sigmoid(taylor_logits)

                    calibrated_attns = []
                    msap_features = []
                    for (attn, pos_name) in attention_maps:
                        stage = stage_map.get(pos_name, 1)
                        feat = pos_to_feat.get(pos_name, encoder_features[0])
                        if str(stage) in self.ccar_modules:
                            # 将 taylor_seg 对齐到当前特征图的空间尺寸（在 enable_grad 内，保留 grad_fn）
                            if taylor_seg.shape[-2:] != feat.shape[-2:]:
                                seg_for_ccar = F.interpolate(taylor_seg, size=feat.shape[-2:],
                                                             mode='bilinear', align_corners=False)
                            else:
                                seg_for_ccar = taylor_seg
                            attn_cal, _ = self.ccar_modules[str(stage)](
                                feat, attn.squeeze(1), seg_output=seg_for_ccar
                            )
                            calibrated_attns.append(attn_cal.unsqueeze(1))
                        else:
                            calibrated_attns.append(attn)
                        msap_features.append(feat)
        else:
            calibrated_attns = [attn for (attn, _) in attention_maps]
            msap_features = [pos_to_feat.get(pos, encoder_features[0]) for (_, pos) in attention_maps]

        # ---- MSAP 多尺度注意力融合 ----
        if len(calibrated_attns) == 0:
            final_attn = torch.zeros(B, 1, H, W, device=x.device, dtype=x.dtype)
            fused_attns = [final_attn]
        elif self.use_msap and self.msap_num_scales >= 2 and len(calibrated_attns) >= self.msap_num_scales:
            final_attn, fused_attns = self.msap(calibrated_attns[:self.msap_num_scales],
                                                msap_features[:self.msap_num_scales])
        else:
            final_attn = F.interpolate(calibrated_attns[-1], size=(H, W), mode='bilinear', align_corners=False)
            fused_attns = calibrated_attns

        total_align_loss = sum(align_losses) if align_losses else 0.0

        # 确保 attention 始终与输入图像同分辨率
        final_attn_hw = final_attn.squeeze(1) if final_attn.dim() == 4 else final_attn
        if final_attn_hw.shape[-2:] != (H, W):
            final_attn_hw = F.interpolate(final_attn_hw.unsqueeze(1), size=(H, W), mode='bilinear', align_corners=False).squeeze(1)

        # ---- P2: 辅助注意力监督损失（KL散度 + 余弦）----
        if self.training and gradcam_target is not None:
            target = gradcam_target
            if final_attn_hw.shape[-2:] != target.shape[-2:]:
                target = F.interpolate(target.unsqueeze(1), size=final_attn_hw.shape[-2:],
                                       mode='bilinear', align_corners=False).squeeze(1)
            eps = 1e-8
            attn_flat = final_attn_hw.view(final_attn_hw.size(0), -1) + eps
            tgt_flat = target.view(target.size(0), -1) + eps
            attn_prob = attn_flat / attn_flat.sum(dim=1, keepdim=True)
            tgt_prob = tgt_flat / tgt_flat.sum(dim=1, keepdim=True)
            aux_kl = F.kl_div(attn_prob.log(), tgt_prob, reduction='batchmean')
            aux_cos = F.cosine_embedding_loss(
                attn_flat, tgt_flat,
                torch.ones(final_attn_hw.size(0), device=final_attn_hw.device)
            )
            total_align_loss = total_align_loss + 0.1 * (aux_kl + 0.5 * aux_cos)

        # ---- 特征重标定 ----
        # 仅在 GPDA 启用时生效，避免伪注意力干扰分割特征
        if self.use_gpda and modify_features:
            if final_attn_hw.shape[-2:] != d4.shape[-2:]:
                recal_attn = F.interpolate(final_attn_hw.unsqueeze(1), size=d4.shape[-2:],
                                           mode='bilinear', align_corners=False).squeeze(1)
            else:
                recal_attn = final_attn_hw
            alpha = self.feedback_floor + (
                1.0 - self.feedback_floor
            ) * torch.sigmoid(self.recalibrate_alpha)
            d4 = d4 * (
                1.0 + self.feedback_strength * alpha * recal_attn.unsqueeze(1)
            )
        logits = self.outc(d4)

        out = {
            'pred': logits,
            'attention': final_attn_hw,
            'multi_scale_attns': [a.squeeze(1) if a.dim() == 4 else a for a in fused_attns],
            'align_loss': total_align_loss,
            'edge_loss': 0.0,
        }
        if return_all:
            out['encoder_features'] = encoder_features
            out['decoder_features'] = decoder_features
            out['calibrated_attns'] = [a.squeeze(1) if a.dim() == 4 else a for a in calibrated_attns]
        return out

    def compute_edge_loss(self, final_attn, mask):
        if not self.use_gpda or not self.gpda_config.get('use_edge_loss', True):
            return 0.0
        if final_attn.dim() == 3:
            final_attn = final_attn.unsqueeze(1)
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        # 尺寸对齐保护
        if final_attn.shape[-2:] != mask.shape[-2:]:
            final_attn = F.interpolate(final_attn, size=mask.shape[-2:], mode='bilinear', align_corners=False)
        return self.edge_loss_fn(final_attn.squeeze(1), mask)
