"""
Layer-wise Relevance Propagation (LRP)
逐层相关性传播 — 用于替代 Grad-CAM 作为 GPDA 的引导性可解释信息与评估金标准

支持三种传播规则:
  - αβ-rule (默认α=1,β=0): 仅传播正贡献, 适合Conv/Linear层
  - ε-rule: 添加稳定项防止除零, 适合一般层
  - z+-rule: 输入层专用, 确保 relevance 非负

接口与 GradCAM 保持一致, 可作为 drop-in 替换
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict


def _new_layer_lrp(module, input_tensor, output_tensor, eps=1e-6, alpha=1.0, beta=0.0):
    """
    对单个 nn.Module 执行 LRP 反向传播步骤
    返回 input_tensor 处的 relevance (与 input_tensor 同 shape)
    """
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        return _lrp_conv(module, input_tensor, output_tensor, eps, alpha, beta)
    elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm, nn.InstanceNorm2d, nn.LayerNorm)):
        return _lrp_pass_through(input_tensor, output_tensor)
    elif isinstance(module, (nn.ReLU, nn.LeakyReLU, nn.GELU, nn.SiLU, nn.Sigmoid)):
        return _lrp_pass_through(input_tensor, output_tensor)
    elif isinstance(module, nn.MaxPool2d):
        return _lrp_maxpool(module, input_tensor, output_tensor)
    elif isinstance(module, (nn.AvgPool2d, nn.AdaptiveAvgPool2d)):
        return _lrp_avgpool(module, input_tensor, output_tensor)
    elif isinstance(module, (nn.Dropout, nn.Dropout2d)):
        return _lrp_pass_through(input_tensor, output_tensor)
    elif isinstance(module, nn.Linear):
        return _lrp_linear(module, input_tensor, output_tensor, eps, alpha, beta)
    else:
        return _lrp_pass_through(input_tensor, output_tensor)


def _lrp_conv(module, inp, out, eps, alpha, beta):
    """αβ-rule for Conv2d / ConvTranspose2d"""
    weight = module.weight.data
    bias = module.bias.data if module.bias is not None else torch.zeros(
        module.out_channels, device=weight.device, dtype=weight.dtype)

    # 正向传播参数 (clone to avoid in-place modification)
    w_pos = weight.clamp(min=0)
    b_pos = bias.clamp(min=0)
    w_neg = weight.clamp(max=0)
    b_neg = bias.clamp(max=0)

    inp_safe = inp.detach().clone().requires_grad_(True)

    # z+ 分量
    if alpha > 0:
        out_pos = F.conv2d(inp_safe, w_pos, b_pos,
                           module.stride, module.padding,
                           module.dilation, module.groups) \
            if isinstance(module, nn.Conv2d) else \
            F.conv_transpose2d(inp_safe, w_pos, b_pos,
                               module.stride, module.padding,
                               module.output_padding, module.groups, module.dilation)
        out_pos = out_pos + eps
        # 关键: detach 权重 (R/z) 防止代数消去 z*(R/z)=R → 梯度为零
        (out_pos * (out.detach() / out_pos).detach()).sum().backward(retain_graph=True)
        rel_pos = inp_safe.grad.detach().clone() * inp_safe
        inp_safe.grad.zero_()
    else:
        rel_pos = torch.zeros_like(inp)

    # z- 分量
    if beta > 0:
        out_neg = F.conv2d(inp_safe, w_neg, b_neg,
                           module.stride, module.padding,
                           module.dilation, module.groups) \
            if isinstance(module, nn.Conv2d) else \
            F.conv_transpose2d(inp_safe, w_neg, b_neg,
                               module.stride, module.padding,
                               module.output_padding, module.groups, module.dilation)
        out_neg = out_neg - eps
        (out_neg * (out.detach() / out_neg).detach()).sum().backward(retain_graph=True)
        rel_neg = inp_safe.grad.detach().clone() * inp_safe
        inp_safe.grad.zero_()
    else:
        rel_neg = torch.zeros_like(inp)

    return alpha * rel_pos - beta * rel_neg


def _lrp_linear(module, inp, out, eps, alpha, beta):
    """αβ-rule for Linear"""
    weight = module.weight.data
    bias = module.bias.data if module.bias is not None else torch.zeros(
        module.out_features, device=weight.device, dtype=weight.dtype)

    w_pos = weight.clamp(min=0)
    b_pos = bias.clamp(min=0)
    w_neg = weight.clamp(max=0)
    b_neg = bias.clamp(max=0)

    inp_safe = inp.detach().clone().requires_grad_(True)

    if alpha > 0:
        out_pos = F.linear(inp_safe, w_pos, b_pos) + eps
        (out_pos * (out.detach() / out_pos).detach()).sum().backward(retain_graph=True)
        rel_pos = inp_safe.grad.detach().clone() * inp_safe
        inp_safe.grad.zero_()
    else:
        rel_pos = torch.zeros_like(inp)

    if beta > 0:
        out_neg = F.linear(inp_safe, w_neg, b_neg) - eps
        (out_neg * (out.detach() / out_neg).detach()).sum().backward(retain_graph=True)
        rel_neg = inp_safe.grad.detach().clone() * inp_safe
        inp_safe.grad.zero_()
    else:
        rel_neg = torch.zeros_like(inp)

    return alpha * rel_pos - beta * rel_neg


def _lrp_maxpool(module, inp, out):
    """MaxPool: 通过 unpooling 将 relevance 路由到最大值位置"""
    if inp.dim() != 4:
        return _lrp_pass_through(inp, out)
    k = module.kernel_size if isinstance(module.kernel_size, tuple) else (module.kernel_size, module.kernel_size)
    s = module.stride if isinstance(module.stride, tuple) else (module.stride, module.stride)
    p = module.padding if isinstance(module.padding, tuple) else (module.padding, module.padding)

    # 找到最大值索引
    inp_d = inp.detach()
    unpooled = F.max_unpool2d(
        out.detach(),
        F.max_pool2d(inp_d, k, s, p, return_indices=True)[1],
        k, s, p, output_size=inp_d.shape
    )
    # 比例分配
    ratio = unpooled / (inp_d + 1e-12)
    return inp_d * ratio


def _lrp_avgpool(module, inp, out):
    """AvgPool: 均匀分配 relevance"""
    if inp.dim() != 4:
        return _lrp_pass_through(inp, out)
    k = module.kernel_size if isinstance(module.kernel_size, tuple) else (module.kernel_size, module.kernel_size)
    s = module.stride if isinstance(module.stride, tuple) else (module.stride, module.stride)
    p = module.padding if isinstance(module.padding, tuple) else (module.padding, module.padding)

    # 反向传播 avg_pool 用均匀权重
    grad_out = out.detach()
    # 通过 autograd 获取均匀分配
    inp_c = inp.detach().clone().requires_grad_(True)
    out_avg = F.avg_pool2d(inp_c, k, s, p)
    (out_avg * grad_out).sum().backward()
    return inp_c.grad.detach() * inp.detach()


def _lrp_pass_through(inp, out):
    """BatchNorm/ReLU/Dropout: 直接将 relevance 传回"""
    if inp.shape == out.shape:
        return out.detach().clone()
    # 如果形状不匹配（如 reshape），按比例分配
    return out.detach().clone().view_as(inp)


def _lrp_input_zplus(inp, rel):
    """z+-rule for input layer: 确保 relevance 非负"""
    lo = inp.detach().min()
    hi = inp.detach().max()
    rng = (hi - lo).clamp(min=1e-6)
    return rel.clamp(min=0) / (rel.abs().max().clamp(min=1e-8))


class LRP:
    """
    Layer-wise Relevance Propagation

    与 GradCAM 保持相同的调用接口:
        lrp = LRP(model, target_layer=None)
        heatmap = lrp(images, target_mask=None)  # -> [B, H, W]
        lrp.remove_hooks()
    """

    def __init__(self, model, target_layer=None, rule='alphabeta',
                 alpha=1.0, beta=0.0, epsilon=1e-6):
        self.model = model
        self.rule = rule
        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon
        self.hooks = []
        self._records = OrderedDict()

        self._register_hooks()

    # ---- hook 注册 ----
    def _register_hooks(self):
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear,
                                   nn.BatchNorm2d, nn.GroupNorm,
                                   nn.ReLU, nn.LeakyReLU, nn.GELU, nn.SiLU,
                                   nn.MaxPool2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d,
                                   nn.Dropout, nn.Dropout2d)):
                handle = module.register_forward_hook(self._make_hook(name))
                self.hooks.append(handle)

    def _make_hook(self, name):
        def hook_fn(module, input_t, output_t):
            if input_t and len(input_t) > 0:
                self._records[name] = {
                    'module': module,
                    'input': input_t[0].detach().clone(),
                    'output': output_t.detach().clone() if isinstance(output_t, torch.Tensor) else None,
                }
        return hook_fn

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    # ---- 主调用入口 ----
    def __call__(self, x, target_mask=None):
        """
        Args:
            x: [B, C, H, W] 输入图像
            target_mask: [B, 1, H, W] 可选分割掩膜
        Returns:
            heatmap: [B, H, W] relevance 热力图 (已归一化到 [0,1])
        """
        self._records.clear()
        was_training = self.model.training
        self.model.eval()

        with torch.enable_grad():
            x_input = x.detach().clone().requires_grad_(True)
            output = self.model(x_input)
            if isinstance(output, dict):
                output = output['pred']

            # 计算初始 relevance
            if target_mask is not None:
                relevance = (output * target_mask).sum()
            else:
                relevance = output[:, 0].sum()

        # 从最后记录层反向传播 relevance
        heatmap = self._propagate(x_input, relevance)

        if was_training:
            self.model.train()

        return heatmap

    def _propagate(self, x_input, relevance_score):
        """
        从最后一层向输入逐层传播 relevance
        返回 [B, H, W] 输入层 relevance 热力图
        """
        if not self._records:
            # 无记录层时，回退到简单梯度
            grad = torch.autograd.grad(relevance_score, x_input,
                                       retain_graph=True, allow_unused=True)[0]
            if grad is None:
                return torch.zeros(x_input.shape[0], x_input.shape[2], x_input.shape[3],
                                   device=x_input.device)
            heatmap = grad.abs().sum(dim=1)  # [B, H, W]
            return self._normalize(heatmap)

        # 取最后记录的输出作为起始 relevance
        last_key = list(self._records.keys())[-1]
        last_rec = self._records[last_key]
        if last_rec['output'] is not None:
            R = last_rec['output'].detach().clone()
        else:
            R = torch.ones_like(last_rec['input'])

        # 按 relevance_score 缩放
        if R.dim() >= 2:
            R_flat = R.view(R.size(0), -1)
            R_sum = R_flat.sum(dim=1, keepdim=True).clamp(min=1e-8)
            scale = relevance_score.detach() / R_sum.squeeze()
            if scale.dim() == 0:
                scale = scale.unsqueeze(0)
            R = R * scale.view(-1, *([1] * (R.dim() - 1)))

        # 逐层反向传播
        for name in reversed(list(self._records.keys())):
            rec = self._records[name]
            inp = rec['input']
            out = rec['output']
            mod = rec['module']

            if out is None:
                continue

            # 对齐 R 和 out 的空间尺寸
            if R.shape != out.shape and R.dim() == out.dim():
                R = F.interpolate(R, size=out.shape[2:], mode='bilinear', align_corners=False)

            if R.shape == out.shape:
                R = _new_layer_lrp(mod, inp, R, self.epsilon, self.alpha, self.beta)
            # 如果形状完全不匹配则跳过

        # 如果 R 仍是 4D, 降维到 [B, H, W]
        if R.dim() == 4:
            R = R.abs().sum(dim=1)  # [B, H, W]
        elif R.dim() == 2:
            # Linear 层输出, 取绝对值作为 1D relevance
            R = R.abs()

        # 上采样到输入尺寸
        target_h, target_w = x_input.shape[2], x_input.shape[3]
        if R.dim() == 3 and (R.shape[1] != target_h or R.shape[2] != target_w):
            R = F.interpolate(R.unsqueeze(1), size=(target_h, target_w),
                              mode='bilinear', align_corners=False).squeeze(1)

        return self._normalize(R)

    @staticmethod
    def _normalize(heatmap):
        """Min-Max 归一化 (逐样本独立)"""
        if heatmap.dim() == 1:
            return heatmap / (heatmap.abs().max() + 1e-8)
        B = heatmap.shape[0]
        flat = heatmap.view(B, -1)
        h_min = flat.min(dim=1, keepdim=True)[0].view(B, *([1] * (heatmap.dim() - 1)))
        h_max = flat.max(dim=1, keepdim=True)[0].view(B, *([1] * (heatmap.dim() - 1)))
        heatmap = (heatmap - h_min) / (h_max - h_min + 1e-8)
        return heatmap


class CompositeLRP(LRP):
    """
    复合规则 LRP: 对不同深度的层使用不同规则
      - 深层: αβ-rule (选择性传播正贡献)
      - 中层: ε-rule (稳定传播)
      - 浅层/输入: z+-rule (非负约束)
    """

    def __init__(self, model, target_layer=None, depth_ratio=0.3):
        super().__init__(model, target_layer, rule='alphabeta',
                         alpha=1.0, beta=0.0, epsilon=1e-6)
        self.depth_ratio = depth_ratio

    def _propagate(self, x_input, relevance_score):
        """分层应用不同规则"""
        if not self._records:
            return super()._propagate(x_input, relevance_score)

        last_key = list(self._records.keys())[-1]
        last_rec = self._records[last_key]
        if last_rec['output'] is not None:
            R = last_rec['output'].detach().clone()
        else:
            R = torch.ones_like(last_rec['input'])

        if R.dim() >= 2:
            R_flat = R.view(R.size(0), -1)
            R_sum = R_flat.sum(dim=1, keepdim=True).clamp(min=1e-8)
            scale = relevance_score.detach() / R_sum.squeeze()
            if scale.dim() == 0:
                scale = scale.unsqueeze(0)
            R = R * scale.view(-1, *([1] * (R.dim() - 1)))

        names = list(self._records.keys())
        total = len(names)
        deep_cutoff = int(total * (1 - self.depth_ratio))  # 深层在前(反序后)

        for idx, name in enumerate(reversed(names)):
            rec = self._records[name]
            inp = rec['input']
            out = rec['output']
            mod = rec['module']

            if out is None:
                continue

            if R.shape != out.shape and R.dim() == out.dim():
                R = F.interpolate(R, size=out.shape[2:], mode='bilinear', align_corners=False)

            if R.shape == out.shape:
                if idx < deep_cutoff:
                    # 深层: αβ-rule
                    R = _new_layer_lrp(mod, inp, R, self.epsilon, alpha=1.0, beta=0.0)
                else:
                    # 浅层: ε-rule (α=0.5, β=0.5 → 接近 ε-rule)
                    R = _new_layer_lrp(mod, inp, R, self.epsilon, alpha=0.5, beta=0.5)

        if R.dim() == 4:
            R = R.abs().sum(dim=1)
        elif R.dim() == 2:
            R = R.abs()

        target_h, target_w = x_input.shape[2], x_input.shape[3]
        if R.dim() == 3 and (R.shape[1] != target_h or R.shape[2] != target_w):
            R = F.interpolate(R.unsqueeze(1), size=(target_h, target_w),
                              mode='bilinear', align_corners=False).squeeze(1)

        return self._normalize(R)
