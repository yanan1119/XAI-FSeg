"""
GPDA-UKAN: 在U-KAN结构 (B-spline KAN) 基础上集成GPDA模块
U-KAN based on B-spline KAN layers (CUHK-AIM-Group U-KAN)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from models.ukan import ConvLayer, D_ConvLayer, PatchEmbed, KANBlock
from models.components.gpda import (
    GradientPriorDistilledAttention, EdgePreservingLoss,
    robust_spatial_normalize,
)
from models.components.ccar import CausalConstrainedAttentionReweighting
from models.components.msap import MultiScaleAttentionPyramid
from models.components.msap import MultiScaleAttentionPyramidV2, LightweightMultiScaleFusion, MultiScaleAttentionPyramidV3
from models.components.feedback import confidence_gated_feedback


class GPDAUKAN(nn.Module):
    """
    GPDA-UKAN (原 GPDAFunKAN, 基于 B-spline UKAN 架构)
    在UKAN的卷积Encoder和Decoder各层后插入GPDA模块
    """
    def __init__(self, in_channels=3, out_channels=1, img_size=256,
                 embed_dims=[128, 160, 256], no_kan=False,
                 drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm, depths=[1, 1, 1],
                 use_gpda=True, use_ccar=True, use_msap=True,
                 gpda_positions=None,
                 gpda_config=None, ccar_config=None, msap_config=None,
                 align_loss_position='gpda'):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.img_size = img_size
        self.use_gpda = use_gpda
        self.use_ccar = use_ccar
        self.use_msap = use_msap
        kan_input_dim = embed_dims[0]

        # align_loss_position: 控制对齐损失计算位置
        #   'gpda'  — 在 GPDA 内部计算（默认，原始行为）
        #   'ccar'  — 在 CCAR 校准后计算
        #   'msap'  — 在 MSAP 融合后计算
        self.align_loss_position = align_loss_position

        if gpda_positions is None:
            gpda_positions = ['enc1', 'enc2', 'enc3', 'dec3', 'dec4']
        self.gpda_positions = [p.lower() for p in gpda_positions]

        if gpda_config is None:
            gpda_config = {'lambda_align': 0.1, 'use_edge_loss': True, 'edge_loss_weight': 0.05}
        if ccar_config is None:
            ccar_config = {'causal_weight': 0.15, 'apply_stages': list(range(1, len(self.gpda_positions) + 1))}
        if msap_config is None:
            msap_config = {'num_scales': 4, 'fusion_strength': 0.3}

        self.gpda_config = gpda_config
        self.ccar_config = ccar_config
        self.msap_config = msap_config

        pos_to_channels = {
            'enc1': kan_input_dim // 8,
            'enc2': kan_input_dim // 4,
            'enc3': kan_input_dim,
            'dec3': embed_dims[0] // 4,
            'dec4': embed_dims[0] // 8,
        }

        # Encoder conv layers
        self.encoder1 = ConvLayer(in_channels, kan_input_dim // 8)
        self.encoder2 = ConvLayer(kan_input_dim // 8, kan_input_dim // 4)
        self.encoder3 = ConvLayer(kan_input_dim // 4, kan_input_dim)

        self.norm3 = norm_layer(embed_dims[1])
        self.norm4 = norm_layer(embed_dims[2])
        self.dnorm3 = norm_layer(embed_dims[1])
        self.dnorm4 = norm_layer(embed_dims[0])

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.block1 = nn.ModuleList([KANBlock(dim=embed_dims[1], drop=drop_rate, drop_path=dpr[0], norm_layer=norm_layer, no_kan=no_kan)])
        self.block2 = nn.ModuleList([KANBlock(dim=embed_dims[2], drop=drop_rate, drop_path=dpr[1], norm_layer=norm_layer, no_kan=no_kan)])
        self.dblock1 = nn.ModuleList([KANBlock(dim=embed_dims[1], drop=drop_rate, drop_path=dpr[0], norm_layer=norm_layer, no_kan=no_kan)])
        self.dblock2 = nn.ModuleList([KANBlock(dim=embed_dims[0], drop=drop_rate, drop_path=dpr[1], norm_layer=norm_layer, no_kan=no_kan)])

        self.patch_embed3 = PatchEmbed(img_size=img_size // 4, patch_size=3, stride=2, in_chans=embed_dims[0], embed_dim=embed_dims[1])
        self.patch_embed4 = PatchEmbed(img_size=img_size // 8, patch_size=3, stride=2, in_chans=embed_dims[1], embed_dim=embed_dims[2])

        self.decoder1 = D_ConvLayer(embed_dims[2], embed_dims[1])
        self.decoder2 = D_ConvLayer(embed_dims[1], embed_dims[0])
        self.decoder3 = D_ConvLayer(embed_dims[0], embed_dims[0] // 4)
        self.decoder4 = D_ConvLayer(embed_dims[0] // 4, embed_dims[0] // 8)
        self.decoder5 = D_ConvLayer(embed_dims[0] // 8, embed_dims[0] // 8)
        self.final = nn.Conv2d(embed_dims[0] // 8, out_channels, kernel_size=1)

        # GPDA modules
        self.gpda_modules = nn.ModuleDict()
        # Attention dropout breaks the spatial correspondence between the
        # EigenCAM target and the online GPDA map.  Keep the default compatible
        # with the historical model, while allowing formal ablations to turn
        # it off for a deterministic residual attention path.
        gpda_dropout = float(gpda_config.get('dropout', 0.1))
        if not 0.0 <= gpda_dropout < 1.0:
            raise ValueError(f'gpda.dropout must be in [0, 1), got {gpda_dropout}')
        for pos in self.gpda_positions:
            if pos in pos_to_channels:
                self.gpda_modules[pos] = GradientPriorDistilledAttention(
                    pos_to_channels[pos], dropout=gpda_dropout, max_spatial_size=32)
        self.edge_loss_fn = EdgePreservingLoss()

        # CCAR
        self.ccar_modules = nn.ModuleDict()
        ccar_stages = ccar_config.get('apply_stages', list(range(1, len(self.gpda_positions) + 1)))
        for stage in ccar_stages:
            if stage <= len(self.gpda_positions):
                ch = pos_to_channels[self.gpda_positions[stage - 1]]
                self.ccar_modules[str(stage)] = CausalConstrainedAttentionReweighting(
                    ch, ccar_config.get('causal_weight', 0.15),
                    robust_normalize=ccar_config.get('robust_normalize', False),
                    smooth_kernel=ccar_config.get('smooth_kernel', 1),
                    normalize_output=ccar_config.get('renormalize_output', True),
                    blend_scale_init=ccar_config.get('blend_scale_init', -1.0))

        # MSAP: 根据 msap_config['version'] 选择 MSAP 实现
        num_scales = min(msap_config.get('num_scales', 4), len(self.gpda_positions))
        self.msap_num_scales = num_scales if num_scales >= 1 else 1
        msap_channels = [pos_to_channels[pos] for pos in self.gpda_positions[:self.msap_num_scales]]
        if len(msap_channels) == 0:
            msap_channels = [pos_to_channels[self.gpda_positions[0]]]
        msap_version = msap_config.get('version', 'v1')
        if msap_version == 'v2':
            self.msap = MultiScaleAttentionPyramidV2(
                msap_channels, len(msap_channels),
                fusion_strength=msap_config.get('fusion_strength', 0.7))
        elif msap_version == 'lightweight':
            self.msap = LightweightMultiScaleFusion(
                msap_channels, len(msap_channels))
        elif msap_version == 'v3':
            self.msap = MultiScaleAttentionPyramidV3(
                msap_channels, len(msap_channels),
                feature_signal_strength=msap_config.get('feature_signal_strength', 0.3),
                feature_signal_normalize=msap_config.get('feature_signal_normalize', False),
                residual_alpha_init=msap_config.get('residual_alpha_init', 0.5))
        else:  # v1 (default, original)
            self.msap = MultiScaleAttentionPyramid(
                msap_channels, len(msap_channels),
                fusion_strength=msap_config.get('fusion_strength', 0.3))

        # 特征重标定：用 MSAP 融合后的注意力图对解码器特征进行空间加权
        # 使 CCAR/MSAP 真正影响分割预测，而非仅产生可视化输出
        # alpha 初始化为 -5 → sigmoid(-5)≈0.007，训练初期轻微重标定
        # 梯度可回传到 MSAP/CCAR/GPDA，使注意力模块学到对分割有益的注意力模式
        self.recalibrate_alpha = nn.Parameter(torch.tensor(
            float(gpda_config.get('recalibrate_alpha_init', -5.0))))
        self.feedback_floor = float(gpda_config.get('feedback_floor', 0.0))
        # Optional segmentation-preserving attenuation for optimization
        # profiles.  The formal protocol keeps the historical value 1.0.
        self.feedback_strength = min(
            max(float(gpda_config.get('feedback_strength', 1.0)), 0.0),
            1.0,
        )
        self.feedback_intervention = 'normal'
        # Evaluation-only replacement of the FINAL spatial feedback. Stage
        # GPDA residuals stay intact; this adds no checkpoint parameters.
        self.feedback_override = None
        self.capture_final_feedback = False
        self.last_final_feedback = None
        self.ccar_residual = bool(ccar_config.get('residual', False))
        self.ccar_residual_beta = float(ccar_config.get('residual_beta', 0.25))
        # Historical checkpoints disabled the Taylor probe in eval because
        # validation ran under no_grad. New profiles can opt into the same
        # CCAR path in training and inference without changing old results.
        self.ccar_eval_taylor = bool(ccar_config.get('eval_taylor', False))
        self.msap_learned_scale = bool(msap_config.get('learned_scale', False))
        self.msap_learned_scale_fusion_strength = min(
            max(float(msap_config.get('learned_scale_fusion_strength', 1.0)), 0.0),
            1.0,
        )
        # Learned-scale MSAP is the formal UKAN path.  Keep its useful
        # adaptivity, but optionally prevent one scale from taking over after
        # a noisy early gradient update.  Defaults reproduce the historical
        # unconstrained softmax exactly.
        self.msap_scale_temperature = max(
            float(msap_config.get('scale_temperature', 1.0)), 1e-3
        )
        self.msap_scale_weight_floor = min(
            max(float(msap_config.get('scale_weight_floor', 0.0)), 0.0), 1.0
        )
        self.msap_scale_logit_clip = msap_config.get('scale_logit_clip', None)
        self.msap_learned_scale_refine = bool(
            msap_config.get('learned_scale_refine', False)
        )
        if self.msap_scale_logit_clip is not None:
            self.msap_scale_logit_clip = max(
                float(self.msap_scale_logit_clip), 0.0
            )
        if self.msap_learned_scale:
            self.msap_scale_logits = nn.Parameter(torch.zeros(self.msap_num_scales))

    def _compute_alignment_loss(self, attn_map, gradcam_target):
        """
        计算注意力图与引导性可解释信息的对齐损失（KL散度 + 余弦相似度）
        KL 散度只要求分布形状对齐，不强迫像素级数值匹配。
        Args:
            attn_map: [B, H, W] 或 [B, 1, H, W]
            gradcam_target: [B, H, W]
        """
        if attn_map.dim() == 4:
            attn_map = attn_map.squeeze(1)
        if attn_map.shape[-2:] != gradcam_target.shape[-2:]:
            gradcam_target = F.interpolate(
                gradcam_target.unsqueeze(1), size=attn_map.shape[-2:],
                mode='bilinear', align_corners=False
            ).squeeze(1)
        attn_map = robust_spatial_normalize(attn_map)
        gradcam_target = robust_spatial_normalize(gradcam_target)
        eps = 1e-6
        attn_flat = attn_map.reshape(attn_map.size(0), -1) + eps
        grad_flat = gradcam_target.reshape(gradcam_target.size(0), -1) + eps
        # 归一化为概率分布
        attn_prob = attn_flat / attn_flat.sum(dim=1, keepdim=True)
        grad_prob = grad_flat / grad_flat.sum(dim=1, keepdim=True)
        # KL 散度 + 余弦相似度
        kl_loss = F.kl_div(attn_prob.log(), grad_prob, reduction='batchmean')
        cos_loss = F.cosine_embedding_loss(
            attn_flat, grad_flat,
            torch.ones(attn_flat.size(0), device=attn_map.device)
        )
        return kl_loss + 0.5 * cos_loss

    def forward(self, x, gradcam_target=None, return_all=False, mask=None):
        B = x.shape[0]
        H_img, W_img = x.shape[2], x.shape[3]
        if getattr(self, "trace_enabled", False):
            self.trace_cache = {}
        align_losses = []
        attention_maps = []
        attention_features = []
        encoder_features = []
        # 是否仅在 GPDA 阶段收集 align_loss
        collect_gpda_align = (self.align_loss_position == 'gpda')
        # ``modify_features`` is the protocol switch between an auxiliary
        # explanation head and an actual feature intervention.  The original
        # UKAN path ignored this flag: GPDA output always replaced the U-Net
        # feature and the final attention feedback always rescaled logits.
        # That made the formal ``modify_features: false`` control silently
        # change segmentation predictions (and let auxiliary losses update
        # the backbone).  Keep the GPDA/CCAR/MSAP branch trainable while
        # detaching it from segmentation features in control mode.
        modify_features = bool(self.gpda_config.get('modify_features', True))
        feature_scale = float(getattr(self, '_auxiliary_feature_scale', 1.0))
        modify_features = modify_features and feature_scale > 0.0

        def apply_gpda(feature, position):
            if not self.use_gpda or position not in self.gpda_modules:
                return feature
            gpda_target = gradcam_target if collect_gpda_align else None
            gpda_input = feature if modify_features else feature.detach()
            modified, attn, loss = self.gpda_modules[position](gpda_input, gpda_target)
            selected = (
                feature + feature_scale * (modified - feature)
                if modify_features else feature
            )
            if attn is not None:
                if collect_gpda_align:
                    align_losses.append(loss)
                attention_maps.append(attn.unsqueeze(1))
                attention_features.append(
                    selected if modify_features else selected.detach()
                )
            return selected

        # Encoder1
        out = F.relu(F.max_pool2d(self.encoder1(x), 2, 2))
        out = apply_gpda(out, 'enc1')
        t1 = out
        encoder_features.append(out)

        # Encoder2
        out = F.relu(F.max_pool2d(self.encoder2(out), 2, 2))
        out = apply_gpda(out, 'enc2')
        t2 = out
        encoder_features.append(out)

        # Encoder3
        out = F.relu(F.max_pool2d(self.encoder3(out), 2, 2))
        out = apply_gpda(out, 'enc3')
        t3 = out
        encoder_features.append(out)

        # Tokenized KAN Stage
        out, H, W = self.patch_embed3(out)
        for i, blk in enumerate(self.block1):
            out = blk(out, H, W)
        out = self.norm3(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        t4 = out

        # Bottleneck
        out, H, W = self.patch_embed4(out)
        for i, blk in enumerate(self.block2):
            out = blk(out, H, W)
        out = self.norm4(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        # Decoder
        out = F.relu(F.interpolate(self.decoder1(out), scale_factor=(2, 2), mode='bilinear'))
        out = torch.add(out, t4)
        _, _, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)
        for i, blk in enumerate(self.dblock1):
            out = blk(out, H, W)
        out = self.dnorm3(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        out = F.relu(F.interpolate(self.decoder2(out), scale_factor=(2, 2), mode='bilinear'))
        out = torch.add(out, t3)
        _, _, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)
        for i, blk in enumerate(self.dblock2):
            out = blk(out, H, W)
        out = self.dnorm4(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        out = F.relu(F.interpolate(self.decoder3(out), scale_factor=(2, 2), mode='bilinear'))
        out = torch.add(out, t2)
        out = apply_gpda(out, 'dec3')

        out = F.relu(F.interpolate(self.decoder4(out), scale_factor=(2, 2), mode='bilinear'))
        out = torch.add(out, t1)
        out = apply_gpda(out, 'dec4')

        out = F.relu(F.interpolate(self.decoder5(out), scale_factor=(2, 2), mode='bilinear'))

        # ---- 特征伪注意力替代 ----
        # GPDA 关闭但 CCAR/MSAP 启用时，从各层特征生成层级特定的伪注意力图
        if not self.use_gpda and (self.use_ccar or self.use_msap):
            # encoder_features 有 3 个条目（enc1, enc2, enc3），gpda_positions 有 5 个
            _all_feats = list(encoder_features) + [t3, t2]  # dec3≈t3尺度, dec4≈t2尺度
            for _feat in _all_feats[:len(self.gpda_positions)]:
                _attn = _feat.mean(dim=1, keepdim=True)  # [B, 1, H, W] 通道均值池化
                _a_flat = _attn.view(B, -1)
                _a_min = _a_flat.min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
                _a_max = _a_flat.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
                _attn = (_attn - _a_min) / (_a_max - _a_min + 1e-8)
                attention_maps.append(_attn)
                attention_features.append(_feat)

        # ---- Taylor: 临时 logits 仅供 CCAR 泰勒展开使用 ----
        taylor_seg = None
        use_eval_taylor = bool(getattr(self, 'ccar_eval_taylor', False))
        # Eval-time Taylor probes require a graph from ``self.final(out)``.
        # Skip them in no-grad forwards (EigenCAM target generation and THOP
        # FLOPs profiling); CCAR then falls back to the unmodified attention
        # map. Validation can still opt in because Trainer explicitly enables
        # gradients for that pass.
        eval_taylor_active = use_eval_taylor and torch.is_grad_enabled()
        if ((self.training or eval_taylor_active) and self.use_ccar
                and getattr(self, '_taylor_enabled', True)):
            taylor_logits = self.final(out)
            taylor_seg = torch.sigmoid(taylor_logits)
            if getattr(self, "trace_enabled", False):
                self.trace_cache["taylor_logits"] = taylor_logits.detach()
                self.trace_cache["taylor_seg"] = taylor_seg.detach()

        # CCAR
        calibrated_attns = []
        for i, attn in enumerate(attention_maps):
            stage = i + 1
            if self.use_ccar and str(stage) in self.ccar_modules:
                # Use the exact feature that generated this attention map.
                # The previous index-based encoder lookup paired dec4 attention
                # with enc2 features, mixing incompatible semantic stages.
                feat = attention_features[i]
                if feat.shape[-2:] != attn.shape[-2:]:
                    feat = F.interpolate(feat, size=attn.shape[-2:], mode='bilinear', align_corners=False)
                seg_for_ccar = None
                if taylor_seg is not None:
                    if taylor_seg.shape[-2:] != feat.shape[-2:]:
                        seg_for_ccar = F.interpolate(taylor_seg, size=feat.shape[-2:], mode='bilinear', align_corners=False)
                    else:
                        seg_for_ccar = taylor_seg
                attn_cal, _ = self.ccar_modules[str(stage)](feat, attn.squeeze(1), seg_output=seg_for_ccar)
                if self.ccar_residual:
                    # Limit CCAR to a bounded residual correction of GPDA.
                    attn_base = attn.squeeze(1)
                    attn_cal = attn_base + self.ccar_residual_beta * (attn_cal - attn_base)
                calibrated_attns.append(attn_cal.unsqueeze(1))
            else:
                calibrated_attns.append(attn)

        # ---- CCAR 后计算 align loss ----
        if self.align_loss_position == 'ccar' and self.training:
            if gradcam_target is not None:
                for cal_attn in calibrated_attns:
                    align_losses.append(self._compute_alignment_loss(cal_attn, gradcam_target))

        # MSAP
        if len(calibrated_attns) == 0:
            final_attn = torch.zeros(B, 1, H_img, W_img, device=x.device, dtype=x.dtype)
            fused_attns = [final_attn]
        elif self.use_msap and self.msap_learned_scale and len(calibrated_attns) >= self.msap_num_scales:
            maps = [F.interpolate(a, size=(H_img, W_img), mode='bilinear', align_corners=False)
                    for a in calibrated_attns[:self.msap_num_scales]]
            scale_logits = self.msap_scale_logits / self.msap_scale_temperature
            if self.msap_scale_logit_clip is not None:
                limit = self.msap_scale_logit_clip
                scale_logits = scale_logits.clamp(-limit, limit)
            weights = torch.softmax(scale_logits, dim=0)
            if self.msap_scale_weight_floor > 0.0:
                uniform = torch.full_like(weights, 1.0 / weights.numel())
                floor = self.msap_scale_weight_floor
                weights = (1.0 - floor) * weights + floor * uniform
            if (self.msap_learned_scale_refine
                    and isinstance(self.msap, MultiScaleAttentionPyramidV3)):
                # The old learned-scale path stopped after a scalar weighted
                # average and therefore bypassed the configured MSAP-v3
                # feature-aware refinement. Reuse the same learned weights in
                # v3 so the spatial refiner and channel signals can affect the
                # segmentation path without introducing a second set of scale
                # parameters.
                selected_feats = attention_features[:self.msap_num_scales]
                if len(selected_feats) < len(maps):
                    raise RuntimeError(
                        'MSAP feature provenance is incomplete for learned-scale refinement'
                    )
                refined_feats = []
                selected_maps = calibrated_attns[:self.msap_num_scales]
                for attn, feat in zip(selected_maps, selected_feats):
                    if feat.shape[-2:] != attn.shape[-2:]:
                        feat = F.interpolate(
                            feat, size=attn.shape[-2:], mode='bilinear', align_corners=False
                        )
                    refined_feats.append(feat)
                learned_scale_attn, fused_attns = self.msap(
                    selected_maps,
                    refined_feats,
                    scale_weights=weights.clamp_min(1e-8).log(),
                )
                if learned_scale_attn.shape[-2:] != (H_img, W_img):
                    learned_scale_attn = F.interpolate(
                        learned_scale_attn, size=(H_img, W_img),
                        mode='bilinear', align_corners=False,
                    )
            else:
                learned_scale_attn = sum(w * a for w, a in zip(weights, maps))
                fused_attns = maps
            fusion_strength = self.msap_learned_scale_fusion_strength
            if fusion_strength < 1.0:
                # Residual MSAP: preserve the last GPDA map as the identity
                # path, and add only a bounded contribution from the learned
                # multi-scale encoder fusion. At strength=1 this exactly
                # reproduces the previous learned-scale behavior.
                gpda_anchor = F.interpolate(
                    calibrated_attns[-1], size=(H_img, W_img),
                    mode='bilinear', align_corners=False,
                )
                final_attn = gpda_anchor + fusion_strength * (
                    learned_scale_attn - gpda_anchor
                )
            else:
                final_attn = learned_scale_attn
        elif self.use_msap and len(calibrated_attns) >= self.msap_num_scales:
            # Preserve the one-to-one provenance recorded when each GPDA map
            # was created. Encoder and decoder stages can have identical
            # spatial/channel shapes (for example enc1 and dec4 in UKAN), so
            # shape-based lookup silently pairs decoder attention with an
            # encoder feature and corrupts feature-aware MSAP variants.
            selected_attns = calibrated_attns[:self.msap_num_scales]
            selected_feats = attention_features[:self.msap_num_scales]
            if len(selected_feats) < len(selected_attns):
                raise RuntimeError(
                    'MSAP feature provenance is incomplete: '
                    f'{len(selected_attns)} attention maps but {len(selected_feats)} features'
                )
            msap_feats = []
            for attn, feat in zip(
                    selected_attns, selected_feats):
                if feat.shape[-2:] != attn.shape[-2:]:
                    feat = F.interpolate(
                        feat, size=attn.shape[-2:], mode='bilinear', align_corners=False)
                msap_feats.append(feat)
            final_attn, fused_attns = self.msap(selected_attns, msap_feats)
        else:
            final_attn = F.interpolate(calibrated_attns[-1], size=(H_img, W_img), mode='bilinear', align_corners=False)
            fused_attns = calibrated_attns

        # Ensure attention is always at input resolution
        if final_attn.dim() == 4 and final_attn.shape[-2:] != (H_img, W_img):
            final_attn = F.interpolate(final_attn, size=(H_img, W_img), mode='bilinear', align_corners=False)

        # ---- MSAP 后计算 align loss（edge_loss 始终在最终注意力图上计算，不在此处） ----
        if self.align_loss_position == 'msap' and self.training:
            if gradcam_target is not None:
                align_losses.append(self._compute_alignment_loss(final_attn, gradcam_target))

        # ---- 特征重标定 ----
        # 仅在 GPDA 启用时生效，避免伪注意力干扰分割特征
        # 修复：移除 .detach()，允许 seg_loss 梯度回传到 MSAP/CCAR/GPDA
        # 使注意力模块能学到"对分割有益"的注意力模式，而非盲目扭曲
        if self.use_gpda and modify_features:
            final_attn_for_recal = final_attn.squeeze(1) if final_attn.dim() == 4 else final_attn
            if final_attn_for_recal.shape[-2:] != out.shape[-2:]:
                recal_attn = F.interpolate(final_attn_for_recal.unsqueeze(1), size=out.shape[-2:],
                                           mode='bilinear', align_corners=False).squeeze(1)
            else:
                recal_attn = final_attn_for_recal
            if self.capture_final_feedback:
                self.last_final_feedback = recal_attn.detach().clone()
            override = getattr(self, 'feedback_override', None)
            if override is not None:
                if override.shape != recal_attn.shape:
                    raise ValueError('Final feedback override must match [B,H,W]')
                if not torch.isfinite(override).all():
                    raise ValueError('Final feedback override contains non-finite values')
                recal_attn = override.to(device=recal_attn.device, dtype=recal_attn.dtype)
            alpha = self.feedback_floor + (1.0 - self.feedback_floor) * torch.sigmoid(self.recalibrate_alpha)
            mode = getattr(self, 'feedback_intervention', 'normal')
            if mode == 'stop':
                recal_attn = torch.zeros_like(recal_attn)
            elif mode in ('random', 'permutation'):
                # Keep the attention histogram fixed while destroying its
                # correspondence to image locations.
                batch_size, height, width = recal_attn.shape
                flat = recal_attn.flatten(1)
                indices = torch.stack([
                    torch.randperm(height * width, device=recal_attn.device)
                    for _ in range(batch_size)
                ])
                recal_attn = flat.gather(1, indices).view(
                    batch_size, height, width)
            elif mode == 'counterfactual':
                recal_attn = -recal_attn
            strength = float(getattr(self, 'feedback_strength', 1.0))
            if bool(getattr(self, 'bounded_feedback', False)):
                out = confidence_gated_feedback(
                    out,
                    recal_attn,
                    self.final,
                    scale=feature_scale,
                    feedback_strength=strength,
                    alpha_factor=alpha,
                    max_relative_gain=float(getattr(self, 'max_feedback_gain', 0.05)),
                )
            else:
                out = out * (1.0 + feature_scale * strength * alpha * recal_attn.unsqueeze(1))
        logits = self.final(out)

        # Keep the auxiliary-loss scale independent of the number of GPDA
        # insertion points. Align is part of GPDA, so all GPDA ablation arms
        # use the same averaged supervision.
        # Some GPDA blocks return the Python scalar 0.0 when no xai_guidance is
        # supplied. Filter those sentinels before stacking; otherwise a CAM
        # dry-run or THOP dummy forward crashes with a float/Tensor mismatch.
        tensor_align_losses = [v for v in align_losses if isinstance(v, torch.Tensor)]
        if tensor_align_losses:
            total_align_loss = torch.stack(tensor_align_losses).mean()
        else:
            total_align_loss = out.new_zeros(())

        out = {
            'pred': logits,
            'attention': final_attn.squeeze(1) if final_attn.dim() == 4 else final_attn,
            'multi_scale_attns': [a.squeeze(1) if a.dim() == 4 else a for a in fused_attns],
            'align_loss': total_align_loss,
            'edge_loss': 0.0,  # edge_loss 由 trainer 通过 compute_edge_loss() 在最终注意力图上计算
        }
        return out

    def compute_edge_loss(self, final_attn, mask):
        """
        外部调用的 edge_loss 计算接口（由 trainer 调用）。
        始终在最终注意力图上计算边缘损失，与 align_loss_position 无关。
        """
        if not self.use_gpda or not self.gpda_config.get('use_edge_loss', True):
            return 0.0
        if final_attn.dim() == 3:
            final_attn = final_attn.unsqueeze(1)
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        if final_attn.shape[-2:] != mask.shape[-2:]:
            final_attn = F.interpolate(final_attn, size=mask.shape[-2:], mode='bilinear', align_corners=False)
        return self.edge_loss_fn(final_attn.squeeze(1), mask)
