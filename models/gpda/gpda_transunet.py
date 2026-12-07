"""
GPDA-TransUNet: 在TransUNet中集成GPDA模块
在Encoder各stage后和Bottleneck后插入GPDA，提供可解释注意力输出
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from models.transunet import PatchEmbed, TransformerBlock, DownSample, UpSampleMerge
from models.components.gpda import GradientPriorDistilledAttention, EdgePreservingLoss
from models.components.ccar import CausalConstrainedAttentionReweighting
from models.components.msap import MultiScaleAttentionPyramid


class GPDATransUNet(nn.Module):
    """
    GPDA-TransUNet
    在TransUNet的Encoder各stage后插入GPDA模块，支持可解释分割
    """
    def __init__(self, n_channels=3, n_classes=1, img_size=256,
                 embed_dim=96, depths=[2, 2, 2, 2], num_heads=[3, 6, 12, 24],
                 mlp_ratio=4., dropout=0.1,
                 use_gpda=True, use_ccar=True, use_msap=True,
                 gpda_positions=None,
                 gpda_config=None, ccar_config=None, msap_config=None):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.img_size = img_size
        self.num_stages = len(depths)
        self.use_gpda = use_gpda
        self.use_ccar = use_ccar
        self.use_msap = use_msap

        dims = [embed_dim * (2 ** i) for i in range(self.num_stages)]

        if gpda_positions is None:
            gpda_positions = [f'enc{i}' for i in range(self.num_stages)] + ['bottleneck']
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

        # Patch Embedding
        self.patch_embed = PatchEmbed(img_size, patch_size=4, in_chans=n_channels, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        nn.init.normal_(self.pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(dropout)

        # Encoder
        self.encoder_blocks = nn.ModuleList()
        self.encoder_downs = nn.ModuleList()
        dims = [embed_dim * (2 ** i) for i in range(self.num_stages)]
        for i in range(self.num_stages):
            blocks = nn.ModuleList([
                TransformerBlock(dims[i], num_heads[i], mlp_ratio, dropout)
                for _ in range(depths[i])
            ])
            self.encoder_blocks.append(blocks)
            if i < self.num_stages - 1:
                self.encoder_downs.append(DownSample(dims[i], dims[i+1]))

        # Position → channel mapping: encoder + bottleneck + decoder
        pos_to_channels = {}
        for i in range(self.num_stages):
            pos_to_channels[f'enc{i}'] = dims[i]
        pos_to_channels['bottleneck'] = dims[-1]
        for j in range(1, self.num_stages + 1):
            pos_to_channels[f'dec{j}'] = dims[self.num_stages - j]

        self.gpda_modules = nn.ModuleDict()
        for pos in self.gpda_positions:
            if pos in pos_to_channels:
                self.gpda_modules[pos] = GradientPriorDistilledAttention(
                    pos_to_channels[pos], max_spatial_size=32)

        self.edge_loss_fn = EdgePreservingLoss()

        # CCAR
        self.ccar_modules = nn.ModuleDict()
        ccar_stages = ccar_config.get('apply_stages', list(range(1, len(self.gpda_positions) + 1)))
        for stage in ccar_stages:
            if stage <= len(self.gpda_positions):
                pos = self.gpda_positions[stage - 1]
                ch = pos_to_channels.get(pos, dims[-1])
                self.ccar_modules[str(stage)] = CausalConstrainedAttentionReweighting(
                    ch, ccar_config.get('causal_weight', 0.15),
                    normalize_output=ccar_config.get('renormalize_output', True),
                )

        # MSAP
        num_scales = min(msap_config.get('num_scales', 4), len(self.gpda_positions))
        self.msap_num_scales = num_scales if num_scales >= 1 else 1
        msap_channels = []
        for pos in self.gpda_positions[:self.msap_num_scales]:
            msap_channels.append(pos_to_channels.get(pos, dims[-1]))
        if len(msap_channels) == 0:
            msap_channels = [dims[-1]]
        self.msap = MultiScaleAttentionPyramid(msap_channels, len(msap_channels), fusion_strength=msap_config.get('fusion_strength', 0.3))

        # 特征重标定：用 MSAP 融合后的注意力图对解码器特征进行空间加权
        # 使 CCAR/MSAP 真正影响分割预测，而非仅产生可视化输出
        # alpha 初始化为 -5 → sigmoid(-5)≈0.007，训练初期轻微重标定，加速收敛
        self.recalibrate_alpha = nn.Parameter(torch.tensor(-5.0))

        # Bottleneck
        self.bottleneck = nn.ModuleList([
            TransformerBlock(dims[-1], num_heads[-1], mlp_ratio, dropout)
            for _ in range(2)
        ])

        # Decoder
        self.upsample_merge = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        for i in range(self.num_stages - 1, -1, -1):
            if i > 0:
                self.upsample_merge.append(
                    UpSampleMerge(dims[i], dims[i-1], dims[i-1])
                )
            dec_blocks = nn.ModuleList([
                TransformerBlock(dims[i-1] if i > 0 else dims[0],
                                 num_heads[i-1] if i > 0 else num_heads[0],
                                 mlp_ratio, dropout)
                for _ in range(depths[i])
            ])
            self.decoder_blocks.append(dec_blocks)

        # Final expansion
        self.final_up = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False)
        self.final_conv = nn.Sequential(
            nn.Conv2d(dims[0], dims[0] // 2, 3, padding=1),
            nn.BatchNorm2d(dims[0] // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(dims[0] // 2, n_classes, 1),
        )

    def forward(self, x, gradcam_target=None, return_all=False):
        B, C, H_img, W_img = x.shape
        H0 = W0 = self.img_size // 4

        x = self.patch_embed(x)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        skips = []
        align_losses = []
        attention_maps = []
        encoder_features = []
        H, W = H0, W0

        # Encoder
        for i in range(self.num_stages):
            for blk in self.encoder_blocks[i]:
                x = blk(x)
            pos_name = f'enc{i}'
            if self.use_gpda and pos_name in self.gpda_modules:
                feat_spatial = x.transpose(1, 2).contiguous().view(B, -1, H, W)
                out, attn_map, loss = self.gpda_modules[pos_name](feat_spatial, gradcam_target)
                # modify_features=False 时 GPDA 仅生成注意力图，不修改编码器特征（保护 skip connection）
                if self.gpda_config.get('modify_features', True):
                    x = out.view(B, -1, H * W).transpose(1, 2).contiguous()
                if attn_map is not None:
                    align_losses.append(loss)
                    attention_maps.append((attn_map.unsqueeze(1), pos_name))
            encoder_features.append((x, H, W))
            if i < self.num_stages - 1:
                skips.append((x.clone(), H, W))
                x, H, W = self.encoder_downs[i](x, H, W)

        # Bottleneck with GPDA
        for blk in self.bottleneck:
            x = blk(x)
        if self.use_gpda and 'bottleneck' in self.gpda_modules:
            feat_spatial = x.transpose(1, 2).contiguous().view(B, -1, H, W)
            out, attn_map, loss = self.gpda_modules['bottleneck'](feat_spatial, gradcam_target)
            if self.gpda_config.get('modify_features', True):
                x = out.view(B, -1, H * W).transpose(1, 2).contiguous()
            if attn_map is not None:
                align_losses.append(loss)
                attention_maps.append((attn_map.unsqueeze(1), 'bottleneck'))

        # ---- 特征伪注意力替代 ----
        # GPDA 关闭但 CCAR/MSAP 启用时，从各层编码器特征生成层级特定的伪注意力图
        # 每层特征通道数和感受野不同，产生不同的空间模式，使 MSAP 多尺度融合有意义
        if not self.use_gpda and (self.use_ccar or self.use_msap):
            for _idx, (_feat_seq, _fH, _fW) in enumerate(encoder_features):
                _feat_sp = _feat_seq.transpose(1, 2).contiguous().view(B, -1, _fH, _fW)
                _attn = _feat_sp.mean(dim=1, keepdim=True)  # [B, 1, H, W] 通道均值池化
                # 逐样本 min-max 归一化到 [0, 1]
                _a_flat = _attn.view(B, -1)
                _a_min = _a_flat.min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
                _a_max = _a_flat.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
                _attn = (_attn - _a_min) / (_a_max - _a_min + 1e-8)
                attention_maps.append((_attn, f'enc{_idx}'))

        # Decoder
        for i in range(len(self.upsample_merge)):
            x_skip, H_skip, W_skip = skips.pop()
            H_up, W_up = H, W
            x = self.upsample_merge[i](x, x_skip, H_up, W_up, H_skip, W_skip)
            H, W = H_skip, W_skip
            for blk in self.decoder_blocks[i]:
                x = blk(x)

        # Final stage
        for blk in self.decoder_blocks[-1]:
            x = blk(x)

        # GPDA at decoder positions (e.g. dec4)
        for pos in self.gpda_positions:
            if pos.startswith('dec') and pos in self.gpda_modules:
                feat_spatial = x.transpose(1, 2).contiguous().view(B, -1, H, W)
                out, attn_map, loss = self.gpda_modules[pos](feat_spatial, gradcam_target)
                if self.gpda_config.get('modify_features', True):
                    x = out.view(B, -1, H * W).transpose(1, 2).contiguous()
                if attn_map is not None:
                    align_losses.append(loss)
                    attention_maps.append((attn_map.unsqueeze(1), pos))

        x = x.transpose(1, 2).contiguous().view(B, -1, H, W)
        x = self.final_up(x)

        # ---- Taylor: 临时 logits 仅供 CCAR 泰勒展开使用 ----
        taylor_seg = None
        if self.training and self.use_ccar and len(self.ccar_modules) > 0 and getattr(self, '_taylor_enabled', True):
            taylor_logits = self.final_conv(x)
            taylor_seg = torch.sigmoid(taylor_logits)

        # CCAR
        stage_map = {pos: idx + 1 for idx, pos in enumerate(self.gpda_positions)}
        calibrated_attns = []
        msap_feats = []
        for attn, pos_name in attention_maps:
            stage = stage_map.get(pos_name, 1)
            feat = None
            for (f, Hf, Wf) in encoder_features:
                f_spatial = f.transpose(1, 2).contiguous().view(B, -1, Hf, Wf)
                if f_spatial.shape[-2:] == attn.shape[-2:]:
                    feat = f_spatial
                    break
            if feat is None:
                last_feat, last_H, last_W = encoder_features[-1]
                feat = last_feat.transpose(1, 2).contiguous().view(B, -1, last_H, last_W)
                feat = F.interpolate(feat, size=attn.shape[-2:], mode='bilinear', align_corners=False)
            if self.use_ccar and str(stage) in self.ccar_modules:
                seg_for_ccar = None
                if taylor_seg is not None:
                    if taylor_seg.shape[-2:] != feat.shape[-2:]:
                        seg_for_ccar = F.interpolate(taylor_seg, size=feat.shape[-2:], mode='bilinear', align_corners=False)
                    else:
                        seg_for_ccar = taylor_seg
                attn_cal, _ = self.ccar_modules[str(stage)](feat, attn.squeeze(1), seg_output=seg_for_ccar)
                calibrated_attns.append(attn_cal.unsqueeze(1))
            else:
                calibrated_attns.append(attn)
            msap_feats.append(feat)

        # MSAP
        if self.use_msap and len(calibrated_attns) >= self.msap_num_scales:
            final_attn, fused_attns = self.msap(
                calibrated_attns[:self.msap_num_scales],
                msap_feats[:self.msap_num_scales]
            )
        else:
            if len(calibrated_attns) > 0:
                final_attn = F.interpolate(calibrated_attns[-1], size=(H_img, W_img), mode='bilinear', align_corners=False)
            else:
                final_attn = torch.zeros(B, 1, H_img, W_img, device=x.device, dtype=x.dtype)
            fused_attns = calibrated_attns

        # Ensure attention is always at input resolution
        if final_attn.dim() == 4 and final_attn.shape[-2:] != (H_img, W_img):
            final_attn = F.interpolate(final_attn, size=(H_img, W_img), mode='bilinear', align_corners=False)

        # ---- 特征重标定 ----
        # 用融合后的注意力图对最深层解码器特征 (x) 进行空间加权
        # 仅在 GPDA 启用时生效：GPDA 提供有意义的注意力图用于重标定；
        # GPDA 关闭时伪注意力不具备空间定位能力，重标定反而干扰分割特征
        if self.use_gpda:
            final_attn_for_recal = final_attn.squeeze(1) if final_attn.dim() == 4 else final_attn
            if final_attn_for_recal.shape[-2:] != x.shape[-2:]:
                recal_attn = F.interpolate(final_attn_for_recal.unsqueeze(1), size=x.shape[-2:],
                                           mode='bilinear', align_corners=False).squeeze(1)
            else:
                recal_attn = final_attn_for_recal
            alpha = torch.sigmoid(self.recalibrate_alpha)  # 初始 ≈ 0，训练中逐步增大
            x = x * (1.0 + alpha * recal_attn.unsqueeze(1))
        logits = self.final_conv(x)

        total_align_loss = sum(align_losses) if align_losses else 0.0

        # ---- P2: 辅助注意力监督损失 ----
        # 为 CCAR/MSAP 融合后的最终注意力图提供直接的对齐监督信号
        if self.training and gradcam_target is not None:
            final_attn_hw = final_attn.squeeze(1) if final_attn.dim() == 4 else final_attn
            target = gradcam_target
            if final_attn_hw.shape[-2:] != target.shape[-2:]:
                target = F.interpolate(target.unsqueeze(1), size=final_attn_hw.shape[-2:],
                                       mode='bilinear', align_corners=False).squeeze(1)
            aux_l2 = F.mse_loss(final_attn_hw, target)
            aux_cos = F.cosine_embedding_loss(
                final_attn_hw.view(final_attn_hw.size(0), -1),
                target.view(target.size(0), -1),
                torch.ones(final_attn_hw.size(0), device=final_attn_hw.device)
            )
            total_align_loss = total_align_loss + 0.1 * (aux_l2 + aux_cos)

        out = {
            'pred': logits,
            'attention': final_attn.squeeze(1) if final_attn.dim() == 4 else final_attn,
            'multi_scale_attns': [a.squeeze(1) if a.dim() == 4 else a for a in fused_attns],
            'align_loss': total_align_loss,
            'edge_loss': 0.0,
        }
        return out

    def compute_edge_loss(self, final_attn, mask):
        if not self.use_gpda or not self.gpda_config.get('use_edge_loss', True):
            return 0.0
        if final_attn.dim() == 3:
            final_attn = final_attn.unsqueeze(1)
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        if final_attn.shape[-2:] != mask.shape[-2:]:
            final_attn = F.interpolate(final_attn, size=mask.shape[-2:], mode='bilinear', align_corners=False)
        return self.edge_loss_fn(final_attn.squeeze(1), mask)
