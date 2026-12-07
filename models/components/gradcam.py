"""
Grad-CAM 及其变体实现
用于训练阶段作为GPDA的引导性可解释信息，以及评估阶段作为EPA的金标准
"""
import torch
import torch.nn.functional as F
import numpy as np


class GradCAM:
    """标准Grad-CAM实现"""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self.hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def __call__(self, x, target_mask=None):
        """
        Args:
            x: 输入图像 [B, C, H, W]
            target_mask: 分割掩膜 [B, 1, H, W]，用于计算分割任务的Grad-CAM
        Returns:
            cam: [B, H, W] 类激活图
        """
        self.model.zero_grad()
        output = self.model(x)

        if isinstance(output, dict):
            output = output['pred']

        if target_mask is not None:
            # 分割任务：以预测掩膜与目标掩膜的交集区域为目标
            score = (output * target_mask).sum()
        else:
            # 以预测的正类概率为目标
            score = output[:, 0].sum()

        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Gradients or activations not captured. Check hooks.")

        # 全局平均池化梯度得到通道权重
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # [B, C, 1, 1]
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # [B, 1, H, W]
        cam = F.relu(cam)

        # 上采样到输入尺寸
        cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)

        # Min-Max归一化（按样本独立）
        B = cam.shape[0]
        cam_flat = cam.view(B, -1)
        cam_min = cam_flat.min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        cam_max = cam_flat.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam.squeeze(1)  # [B, H, W]


class LayerCAM(GradCAM):
    """Layer-CAM: 逐层传播梯度，更细粒度的空间定位"""
    def __call__(self, x, target_mask=None):
        self.model.zero_grad()
        output = self.model(x)
        if isinstance(output, dict):
            output = output['pred']

        if target_mask is not None:
            score = (output * target_mask).sum()
        else:
            score = output[:, 0].sum()

        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Gradients or activations not captured.")

        # LayerCAM: 对每层特征图，逐像素计算梯度作为权重
        # 只保留正梯度贡献
        positive_gradients = F.relu(self.gradients)
        cam = (positive_gradients * self.activations).sum(dim=1, keepdim=True)

        cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)

        B = cam.shape[0]
        cam_flat = cam.view(B, -1)
        cam_min = cam_flat.min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        cam_max = cam_flat.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam.squeeze(1)


class EigenCAM:
    """Eigen-CAM with deterministic power iteration and PCA sign fixing.

    The principal eigenvector is defined only up to sign.  A random power
    iteration seed therefore made otherwise identical calls return opposite
    signed maps.  EigenCAM is used as a training target in ExpA, so both the
    initialization and the sign must be stable.  The target is also generated
    from an eval/no-grad forward pass: dropout and BatchNorm updates must not
    change the target or the backbone state.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.hook = None
        self._register_hook()

    def _register_hook(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        self.hook = self.target_layer.register_forward_hook(forward_hook)

    def remove_hooks(self):
        if self.hook is not None:
            self.hook.remove()
            self.hook = None

    def __call__(self, x, target_mask=None):
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                _ = self.model(x)
        finally:
            self.model.train(was_training)

        if self.activations is None:
            raise RuntimeError("Activations not captured.")

        return eigen_cam_from_activations(self.activations, x.shape[2:])


def eigen_cam_from_activations(activations, output_size=None, iterations=10):
    """Compute a deterministic EigenCAM map from one captured activation tensor.

    This helper is intentionally independent of a model forward pass.  It is
    used by one-pass tracing tools that already captured the target-layer
    activation and must not execute the network a second time.

    Args:
        activations: Tensor shaped ``[B, C, H, W]``.
        output_size: Optional ``(height, width)`` for bilinear upsampling.
        iterations: Number of deterministic power-iteration steps.
    Returns:
        Tensor shaped ``[B, H_out, W_out]`` normalized independently to
        ``[0, 1]`` for each sample.
    """
    if not isinstance(activations, torch.Tensor) or activations.ndim != 4:
        raise ValueError("EigenCAM activations must have shape [B, C, H, W]")
    batch_size, channels, _, _ = activations.shape
    if channels < 1:
        raise ValueError("EigenCAM requires at least one activation channel")

    # The activation tensor is detached by the hook, but detach here as well
    # so callers cannot accidentally retain a training graph.
    values = activations.detach()
    flattened = values.reshape(batch_size, channels, -1)
    projections = []
    for sample in flattened:
        covariance = sample @ sample.t()
        vector = torch.ones(channels, 1, device=sample.device, dtype=sample.dtype)
        vector = vector / vector.norm().clamp_min(1e-8)
        for _ in range(max(1, int(iterations))):
            updated = covariance @ vector
            norm = updated.norm()
            if float(norm.detach().item()) <= 1e-8:
                # A zero activation map has no preferred principal direction;
                # choose its strongest channel deterministically.
                index = int(covariance.diagonal().argmax().item())
                updated = torch.zeros_like(vector)
                updated[index] = 1.0
                norm = updated.norm()
            vector = updated / norm.clamp_min(1e-8)

        projection = (vector.t() @ sample).reshape(values.shape[-2:])
        # PCA vectors are sign ambiguous.  A largest-magnitude pivot provides
        # a deterministic sign without relying on a potentially noisy mean.
        pivot = projection.flatten()[projection.abs().argmax()]
        projection = projection * torch.where(
            pivot < 0, projection.new_tensor(-1.0), projection.new_tensor(1.0)
        )
        projections.append(projection)

    cam = torch.stack(projections, dim=0).unsqueeze(1)
    if output_size is not None and tuple(cam.shape[-2:]) != tuple(output_size):
        cam = F.interpolate(cam, size=output_size, mode="bilinear", align_corners=False)
    flat = cam.flatten(1)
    minimum = flat.amin(dim=1).view(batch_size, 1, 1, 1)
    maximum = flat.amax(dim=1).view(batch_size, 1, 1, 1)
    return ((cam - minimum) / (maximum - minimum).clamp_min(1e-8)).squeeze(1)


class LRP:
    """
    Layer-wise Relevance Propagation (LRP)
    基于梯度×激活的 LRP-epsilon 近似实现。
    与 GradCAM 的区别：
      - 使用逐元素梯度×激活（而非全局平均池化后的通道权重）
      - 分离正/负贡献分量，产生更细粒度的空间归因
      - 保留更多局部结构信息，适合作为 GPDA 的引导性可解释信息
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self.hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def __call__(self, x, target_mask=None):
        """
        LRP 正向分解：从模型输出逐层传播相关性回到目标层，
        生成空间归因热图。
        Args:
            x: 输入图像 [B, C, H, W]
            target_mask: 分割掩膜 [B, 1, H, W]
        Returns:
            heatmap: [B, H, W] 归一化相关性热图
        """
        self.model.zero_grad()
        output = self.model(x)

        if isinstance(output, dict):
            output = output['pred']

        if target_mask is not None:
            score = (output * target_mask).sum()
        else:
            score = output[:, 0].sum()

        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            raise RuntimeError("LRP: Gradients or activations not captured. Check hooks.")

        # --- LRP-epsilon 规则 ---
        # 正贡献：正梯度 × 正激活（支持预测的特征区域）
        # 负贡献：负梯度 × 负激活（抑制预测的特征区域）
        pos_grad = F.relu(self.gradients)
        neg_grad = F.relu(-self.gradients)
        pos_act = F.relu(self.activations)
        neg_act = F.relu(-self.activations)

        # 正相关性：正梯度与正激活的逐元素乘积
        R_pos = (pos_grad * pos_act).sum(dim=1, keepdim=True)
        # 负相关性：负梯度与负激活的逐元素乘积（表示抑制）
        R_neg = (neg_grad * neg_act).sum(dim=1, keepdim=True)

        # 合并：保留正负分量的绝对值信息
        R = R_pos + R_neg

        # 上采样到输入尺寸
        R = F.interpolate(R, size=x.shape[2:], mode='bilinear', align_corners=False)

        # Min-Max 归一化（按样本独立）
        B = R.shape[0]
        R_flat = R.view(B, -1)
        R_min = R_flat.min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        R_max = R_flat.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        R = (R - R_min) / (R_max - R_min + 1e-8)

        return R.squeeze(1)  # [B, H, W]


class AttentionCAM:
    """
    Attention-based CAM (基于注意力的类激活图)

    与 GradCAM 的本质区别：
      - GradCAM 使用梯度全局平均池化作为通道权重（一阶梯度的统计量）。
      - AttentionCAM 使用激活范数作为通道重要性权重 + 空间注意力统计，
        不依赖反向传播梯度，是一种"前向-only"的归因方法。

    具体步骤：
      1. 通道注意力：计算每个通道激活的 L2 范数作为重要性权重（范数越大 → 该通道越重要）
      2. 空间注意力：基于通道激活的统计量（方差 + 均值）生成空间权重图
      3. 最终 CAM = 通道加权激活 → 求和 → 空间加权

    这是一种"前向-only"的注意力方法，与基于梯度的 GradCAM/LRP 形成对比。
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.hook = None
        self._register_hook()

    def _register_hook(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        self.hook = self.target_layer.register_forward_hook(forward_hook)

    def remove_hooks(self):
        if self.hook is not None:
            self.hook.remove()
            self.hook = None

    def __call__(self, x, target_mask=None):
        with torch.no_grad():
            _ = self.model(x)

        if self.activations is None:
            raise RuntimeError("AttentionCAM: Activations not captured.")

        B, C, H, W = self.activations.shape
        A = self.activations  # [B, C, H, W]

        # === 通道注意力（基于激活范数）===
        # 每个通道的 L2 范数作为重要性权重
        # ||A_c||_2 越大 → 该通道响应越强 → 越重要
        channel_norms = A.norm(dim=(2, 3))  # [B, C]
        # Softmax 归一化为概率分布
        ch_weights = torch.softmax(channel_norms, dim=1)  # [B, C]

        # === 空间注意力（基于通道统计量）===
        # 跨通道的均值和标准差 → 反映空间位置的信息量
        sp_mean = A.mean(dim=1)  # [B, H, W]
        sp_std = A.std(dim=1)    # [B, H, W]
        # 均值 + 标准差 → 信息量高的区域权重更大
        sp_attn = sp_mean + sp_std  # [B, H, W]
        # 归一化到 [0, 1]
        sp_flat = sp_attn.view(B, -1)
        sp_min = sp_flat.min(dim=1, keepdim=True)[0].view(B, 1, 1)
        sp_max = sp_flat.max(dim=1, keepdim=True)[0].view(B, 1, 1)
        sp_attn = (sp_attn - sp_min) / (sp_max - sp_min + 1e-8)  # [B, H, W]

        # === 融合 ===
        # 通道加权: [B, C, 1, 1] × [B, C, H, W] → 求和 → [B, H, W]
        cam = (ch_weights.view(B, C, 1, 1) * A).sum(dim=1)  # [B, H, W]
        # 空间加权
        cam = cam * sp_attn  # [B, H, W]
        cam = F.relu(cam)

        # 上采样到输入尺寸
        cam = cam.unsqueeze(1)  # [B, 1, H, W]
        cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)

        # Min-Max 归一化
        B = cam.shape[0]
        cam_flat = cam.view(B, -1)
        cam_min = cam_flat.min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        cam_max = cam_flat.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam.squeeze(1)  # [B, H, W]


class IntegratedGradients:
    """
    Integrated Gradients (梯度积分)
    从基线（零向量）到输入 x 沿路径积分梯度，
    计算每个输入像素对模型输出的贡献。

    IG_i(x) = (x_i - baseline_i) × (1/N) Σ ∂F(baseline + α_k(x - baseline))/∂x_i

    离散近似：取 steps 个等间距 α 值，计算每个点的梯度并求均值。
    对通道维度求和得到空间归因热图，适合作为 GPDA 的引导性可解释信息。
    """
    def __init__(self, model, target_layer=None, steps=20):
        self.model = model
        self.target_layer = target_layer  # 接口兼容，IG 不需要 target_layer
        self.steps = steps

    def remove_hooks(self):
        pass  # IG 不依赖 hooks

    def __call__(self, x, target_mask=None):
        """
        Args:
            x: 输入图像 [B, C, H, W]
            target_mask: 分割掩膜 [B, 1, H, W]
        Returns:
            ig_map: [B, H, W] 归一化积分梯度热图
        """
        baseline = torch.zeros_like(x)

        # 沿 baseline → x 路径取 steps+1 个插值点（含端点）
        alphas = torch.linspace(0.0, 1.0, self.steps + 1, device=x.device, dtype=x.dtype)

        total_grads = torch.zeros_like(x)

        for alpha in alphas:
            scaled_input = baseline + alpha * (x - baseline)
            scaled_input = scaled_input.detach().requires_grad_(True)

            self.model.zero_grad()
            output = self.model(scaled_input)
            if isinstance(output, dict):
                output = output['pred']

            if target_mask is not None:
                score = (output * target_mask).sum()
            else:
                score = output[:, 0].sum()

            score.backward()

            if scaled_input.grad is not None:
                total_grads += scaled_input.grad.detach()

        # 梯形法则近似积分（端点权重减半）
        # 简化为均值近似（与标准 IG 实现一致）
        avg_grads = total_grads / (self.steps + 1)

        # IG = (x - baseline) × avg_grads
        ig = (x - baseline) * avg_grads

        # 对通道维度求绝对值后求和，得到空间热图 [B, H, W]
        ig_map = ig.abs().sum(dim=1)

        # Min-Max 归一化（按样本独立）
        B = ig_map.shape[0]
        ig_flat = ig_map.view(B, -1)
        ig_min = ig_flat.min(dim=1, keepdim=True)[0].view(B, 1, 1)
        ig_max = ig_flat.max(dim=1, keepdim=True)[0].view(B, 1, 1)
        ig_map = (ig_map - ig_min) / (ig_max - ig_min + 1e-8)

        return ig_map  # [B, H, W]


# ============================================================
# 以下为 00_XAI-original 17 种方法中补充实现的 13 种
# ============================================================


def _normalize_heatmap(heatmap, B):
    """通用 Min-Max 归一化，输入 [B, H, W]，输出同形状 [0,1] 范围"""
    flat = heatmap.reshape(B, -1)
    h_min = flat.min(dim=1, keepdim=True)[0].view(B, 1, 1)
    h_max = flat.max(dim=1, keepdim=True)[0].view(B, 1, 1)
    return (heatmap - h_min) / (h_max - h_min + 1e-8)


def _get_score(output, target_mask=None):
    """从模型输出提取标量分数，用于反向传播"""
    if isinstance(output, dict):
        output = output['pred']
    if target_mask is not None:
        return (output * target_mask).sum()
    return output[:, 0].sum()


class SmoothGrad:
    """
    SmoothGrad (Smilkov et al., 2017)
    对输入添加多次随机噪声，分别计算输入梯度归因后取平均，
    通过 Monte Carlo 采样抑制梯度图中的高频噪声。
    """
    def __init__(self, model, target_layer=None, n_samples=10, std=0.15):
        self.model = model
        self.target_layer = target_layer
        self.n_samples = n_samples
        self.std = std

    def remove_hooks(self):
        pass

    def __call__(self, x, target_mask=None):
        B, C, H, W = x.shape
        avg_attribution = torch.zeros(B, H, W, device=x.device)

        for _ in range(self.n_samples):
            noisy_x = x + torch.randn_like(x) * self.std
            noisy_x = noisy_x.detach().requires_grad_(True)
            self.model.zero_grad()
            output = self.model(noisy_x)
            score = _get_score(output, target_mask)
            score.backward()
            if noisy_x.grad is not None:
                avg_attribution += noisy_x.grad.abs().sum(dim=1).detach()

        avg_attribution /= self.n_samples
        return _normalize_heatmap(avg_attribution, B)


class HiResCAM:
    """
    HiResCAM (Draelos & Carin, 2020)
    与 GradCAM 不同之处：不先对梯度做全局平均池化得到通道权重，
    而是直接将梯度与特征图逐元素相乘再跨通道求和，保留更完整的空间信息。
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        self.hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self.hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def __call__(self, x, target_mask=None):
        self.model.zero_grad()
        output = self.model(x)
        score = _get_score(output, target_mask)
        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            raise RuntimeError("HiResCAM: Gradients or activations not captured.")

        # 核心区别：逐元素梯度×激活 → 跨通道求和（不做 GAP）
        cam = (self.gradients * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)
        return _normalize_heatmap(cam.squeeze(1), x.shape[0])


class GradCAMpp:
    """
    Grad-CAM++ (Chattopadhay et al., 2018)
    引入二阶和三阶梯度来计算像素级通道权重，
    对同一区域内多个同类目标和小物体的定位更精细。
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        self.hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self.hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def __call__(self, x, target_mask=None):
        self.model.zero_grad()
        output = self.model(x)
        score = _get_score(output, target_mask)
        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            raise RuntimeError("GradCAMpp: Gradients or activations not captured.")

        B, C, H, W = self.activations.shape
        grads = self.gradients

        # 高阶梯度（近似）
        grad2 = grads * grads          # 二阶
        grad3 = grad2 * grads           # 三阶
        acts = self.activations

        # 像素级系数 α = grad2 / (2*grad2 + sum(acts*grad3) + eps)
        denom = 2.0 * grad2 + (acts * grad3).sum(dim=(2, 3), keepdim=True) + 1e-8
        alpha = grad2 / denom

        # 对正梯度区域加权求和 → 通道权重 [B, C]
        weights = (alpha * F.relu(grads)).sum(dim=(2, 3))

        cam = (weights.view(B, C, 1, 1) * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)
        return _normalize_heatmap(cam.squeeze(1), x.shape[0])


class XGradCAM:
    """
    XGrad-CAM (Sherony et al., 2020)
    基于公理约束（敏感性 + 守恒性）重新设计通道权重：
    w_k = Σ (A_k * ∂Y/∂A_k) / Σ A_k，使 CAM 满足理论保证。
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        self.hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self.hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def __call__(self, x, target_mask=None):
        self.model.zero_grad()
        output = self.model(x)
        score = _get_score(output, target_mask)
        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            raise RuntimeError("XGradCAM: Gradients or activations not captured.")

        B, C, H, W = self.activations.shape
        acts = self.activations
        grads = self.gradients

        # XGrad 权重：w_k = Σ(A*∂Y/∂A) / Σ(A)
        numerator = (acts * grads).sum(dim=(2, 3))          # [B, C]
        denominator = acts.sum(dim=(2, 3)) + 1e-8           # [B, C]
        weights = numerator / denominator

        cam = (weights.view(B, C, 1, 1) * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)
        return _normalize_heatmap(cam.squeeze(1), x.shape[0])


class ScoreCAM:
    """
    Score-CAM (Wang et al., 2020)
    无需梯度：将各通道特征图上采样后作为遮罩，与原图逐元素相乘，
    再前向一次看目标分数变化来为通道赋权。
    代价是需要 C 次额外前向推理。
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.hook = None
        self._register_hook()

    def _register_hook(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        self.hook = self.target_layer.register_forward_hook(forward_hook)

    def remove_hooks(self):
        if self.hook is not None:
            self.hook.remove()
            self.hook = None

    def __call__(self, x, target_mask=None):
        B, C_in, H, W = x.shape
        with torch.no_grad():
            _ = self.model(x)

        if self.activations is None:
            raise RuntimeError("ScoreCAM: Activations not captured.")

        _, C, Hf, Wf = self.activations.shape
        # 上采样特征图到输入尺寸并归一化为遮罩
        maps = F.interpolate(self.activations, size=(H, W), mode='bilinear', align_corners=False)
        maps_flat = maps.view(B, C, -1)
        m_min = maps_flat.min(dim=2, keepdim=True)[0].view(B, C, 1, 1)
        m_max = maps_flat.max(dim=2, keepdim=True)[0].view(B, C, 1, 1)
        maps = (maps - m_min) / (m_max - m_min + 1e-8)  # [B, C, H, W]

        scores = torch.zeros(B, C, device=x.device)
        for c in range(C):
            mask_c = maps[:, c:c+1, :, :]            # [B, 1, H, W]
            masked_x = x * mask_c
            with torch.no_grad():
                out = self.model(masked_x)
            if isinstance(out, dict):
                out = out['pred']
            if target_mask is not None:
                scores[:, c] = (out * target_mask).sum(dim=(1, 2, 3))
            else:
                scores[:, c] = out[:, 0].sum(dim=list(range(1, out.dim())))

        # Softmax 归一化为权重
        weights = torch.softmax(scores, dim=1)          # [B, C]

        cam = (weights.view(B, C, 1, 1) * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(H, W), mode='bilinear', align_corners=False)
        return _normalize_heatmap(cam.squeeze(1), B)


class FullGrad:
    """
    FullGrad (Srinivas & Fleuret, 2019)
    完整梯度归因：聚合输入梯度 + 所有偏置项梯度的空间贡献，
    试图覆盖网络输出响应的全部来源。
    """
    def __init__(self, model, target_layer=None):
        self.model = model
        self.target_layer = target_layer
        self.bias_hooks = []
        self.bias_tensors = []

    def remove_hooks(self):
        for hook, _ in self.bias_hooks:
            hook.remove()
        self.bias_hooks.clear()
        self.bias_tensors.clear()

    def _collect_bias_params(self):
        """收集模型中所有带 bias 的 Conv2d / Linear 层"""
        biases = []
        for module in self.model.modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                if module.bias is not None:
                    biases.append(module.bias)
        return biases

    def __call__(self, x, target_mask=None):
        B = x.shape[0]
        x_var = x.detach().requires_grad_(True)

        # 注册 bias 梯度累积
        self.bias_tensors.clear()
        bias_params = self._collect_bias_params()
        for b in bias_params:
            b.grad = None

        self.model.zero_grad()
        output = self.model(x_var)
        score = _get_score(output, target_mask)
        score.backward()

        # 1) 输入梯度贡献
        if x_var.grad is not None:
            importance = x_var.grad.abs().sum(dim=1)     # [B, H, W]
        else:
            importance = torch.zeros(B, x.shape[2], x.shape[3], device=x.device)

        # 2) 偏置梯度贡献：|∂Y/∂b| 的绝对值之和，广播到空间维度
        bias_sum = torch.zeros(B, device=x.device)
        for b in bias_params:
            if b.grad is not None:
                bias_sum += b.grad.abs().sum()

        # 将标量偏置贡献均匀加到空间各位置（作为全局偏移）
        spatial_size = x.shape[2] * x.shape[3]
        importance = importance + bias_sum.view(B, 1, 1) / spatial_size

        return _normalize_heatmap(importance, B)


class DeepFeatureFactorization:
    """
    Deep Feature Factorization (Zhou et al., 2018)
    对目标层特征做 PCA（通过 SVD），取第一主成分映射回空间，
    揭示网络学到的主要概念区域。无需梯度，前向即可。
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.hook = None
        self._register_hook()

    def _register_hook(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        self.hook = self.target_layer.register_forward_hook(forward_hook)

    def remove_hooks(self):
        if self.hook is not None:
            self.hook.remove()
            self.hook = None

    def __call__(self, x, target_mask=None):
        with torch.no_grad():
            _ = self.model(x)

        if self.activations is None:
            raise RuntimeError("DFF: Activations not captured.")

        B, C, H, W = self.activations.shape
        A = self.activations.view(B, C, -1)               # [B, C, H*W]

        cams = []
        for b in range(B):
            a = A[b]                                        # [C, HW]
            # 幂迭代法求第一主成分
            v = torch.randn(C, 1, device=a.device)
            for _ in range(20):
                v_new = torch.matmul(a, torch.matmul(a.t(), v))
                v_new = v_new / (torch.norm(v_new) + 1e-8)
                if torch.norm(v_new - v) < 1e-6:
                    break
                v = v_new
            # 投影到空间
            proj = torch.matmul(v.t(), a).view(1, 1, H, W)
            # PCA eigenvectors are sign-indeterminate. Canonicalize the sign
            # before ReLU so an equivalent negative eigenvector cannot collapse
            # the entire DFF attribution map to zero.
            if proj.sum() < 0:
                proj = -proj
            proj = F.relu(proj)
            cams.append(proj)

        cam = torch.cat(cams, dim=0)                        # [B, 1, H, W]
        cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)
        return _normalize_heatmap(cam.squeeze(1), B)


class ShapleyCAM:
    """
    ShapleyCAM (Jiang et al., 2022)
    用 Shapley 值思想为 CAM 通道赋权：
    每个通道的贡献 = 梯度×激活 经 softmax 归一化后的权重，
    连接 CAM 与博弈论公平归因。
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        self.hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self.hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def __call__(self, x, target_mask=None):
        self.model.zero_grad()
        output = self.model(x)
        score = _get_score(output, target_mask)
        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            raise RuntimeError("ShapleyCAM: Gradients or activations not captured.")

        B, C, H, W = self.activations.shape
        # 通道级 Shapley 近似贡献
        contributions = (self.gradients * self.activations).sum(dim=(2, 3))  # [B, C]
        # Softmax 归一化为公平权重分布
        weights = torch.softmax(contributions, dim=1)

        cam = (weights.view(B, C, 1, 1) * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)
        return _normalize_heatmap(cam.squeeze(1), B)


class FinerCAM:
    """
    Finer-CAM
    针对细粒度识别：分别计算正/负预测的 GradCAM 权重，
    取差异突出真正区分类间差异的判别区域。
    在分割任务中，正=前景预测，负=背景预测。
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        self.hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self.hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def __call__(self, x, target_mask=None):
        B, C_in = x.shape[:2]

        # 正预测 GradCAM 权重
        self.model.zero_grad()
        output = self.model(x)
        if isinstance(output, dict):
            output = output['pred']
        pos_score = output.sum()
        pos_score.backward(retain_graph=True)
        pos_grads = self.gradients.clone()
        pos_weights = F.relu(pos_grads).mean(dim=(2, 3))       # [B, C]

        # 负预测 GradCAM 权重（反转目标）
        self.model.zero_grad()
        output = self.model(x)
        if isinstance(output, dict):
            output = output['pred']
        neg_score = -output.sum()
        neg_score.backward(retain_graph=True)
        neg_grads = self.gradients.clone()
        neg_weights = F.relu(neg_grads).mean(dim=(2, 3))       # [B, C]

        # 差异权重 → 突出判别区域
        diff_weights = pos_weights - neg_weights                # [B, C]
        C = diff_weights.shape[1]

        if self.activations is None:
            raise RuntimeError("FinerCAM: activations not captured by forward hook.")
        acts = self.activations

        cam = (diff_weights.view(B, C, 1, 1) * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)
        return _normalize_heatmap(cam.squeeze(1), B)


class LIME:
    """
    LIME (Ribeiro et al., 2016)
    模型无关局部解释：将图像分成超像素（网格），
    通过扰动-拟合稀疏线性模型得到各区域重要性。
    """
    def __init__(self, model, target_layer=None, n_samples=100, grid_size=4):
        self.model = model
        self.target_layer = target_layer  # 接口兼容，不使用
        self.n_samples = n_samples
        self.grid_size = grid_size

    def remove_hooks(self):
        pass

    def _create_segments(self, H, W):
        """创建网格超像素分割"""
        g = self.grid_size
        seg_h, seg_w = H // g, W // g
        segments = torch.zeros(H, W, dtype=torch.long)
        seg_id = 0
        for i in range(g):
            for j in range(g):
                h_start, h_end = i * seg_h, (i + 1) * seg_h if i < g - 1 else H
                w_start, w_end = j * seg_w, (j + 1) * seg_w if j < g - 1 else W
                segments[h_start:h_end, w_start:w_end] = seg_id
                seg_id += 1
        return segments, seg_id

    def __call__(self, x, target_mask=None):
        B, C, H, W = x.shape
        segments, n_seg = self._create_segments(H, W)
        segments = segments.to(x.device)

        heatmaps = []
        for b in range(B):
            img = x[b:b+1]                                  # [1, C, H, W]
            masks = torch.zeros(self.n_samples, n_seg, device=x.device)
            scores = torch.zeros(self.n_samples, device=x.device)

            for s in range(self.n_samples):
                mask = torch.bernoulli(
                    torch.full((n_seg,), 0.6, device=x.device)
                )                                            # 60% 概率保留
                masks[s] = mask
                binary_mask = torch.zeros(1, 1, H, W, device=x.device)
                for seg_id in range(n_seg):
                    if mask[seg_id] > 0.5:
                        binary_mask += (segments == seg_id).float().unsqueeze(0).unsqueeze(0)

                perturbed = img * binary_mask
                with torch.no_grad():
                    out = self.model(perturbed)
                if isinstance(out, dict):
                    out = out['pred']
                if target_mask is not None:
                    scores[s] = (out * target_mask[b:b+1]).sum()
                else:
                    scores[s] = out[:, 0].sum()

            # 指数核加权（距离越近权重越大）
            distances = ((masks - 1.0) ** 2).sum(dim=1)
            kernel_width = float(n_seg) * 0.25
            weights_vec = torch.exp(-distances / (2.0 * kernel_width ** 2))

            # 加权最小二乘拟合线性代理模型
            W_sqrt = torch.sqrt(weights_vec)
            X_w = masks * W_sqrt.unsqueeze(1)
            y_w = scores * W_sqrt
            try:
                coef = torch.linalg.lstsq(X_w, y_w).solution  # [n_seg]
            except Exception:
                coef = torch.zeros(n_seg, device=x.device)

            heatmap = torch.zeros(H, W, device=x.device)
            for seg_id in range(n_seg):
                seg_mask = (segments == seg_id).float()
                heatmap += coef[seg_id] * seg_mask
            heatmaps.append(heatmap.abs())

        result = torch.stack(heatmaps, dim=0)                 # [B, H, W]
        return _normalize_heatmap(result, B)


class SHAP:
    """
    SHAP / KernelSHAP (Lundberg & Lee, 2017)
    基于 Shapley 值的统一特征归因框架。
    使用 KernelSHAP 近似：对超像素 coalition 采样，
    用 Shapley 核权重做加权线性回归得到各区域 Shapley 值。
    """
    def __init__(self, model, target_layer=None, n_samples=100, grid_size=4):
        self.model = model
        self.target_layer = target_layer
        self.n_samples = n_samples
        self.grid_size = grid_size

    def remove_hooks(self):
        pass

    def _create_segments(self, H, W):
        g = self.grid_size
        seg_h, seg_w = H // g, W // g
        segments = torch.zeros(H, W, dtype=torch.long)
        seg_id = 0
        for i in range(g):
            for j in range(g):
                h_start, h_end = i * seg_h, (i + 1) * seg_h if i < g - 1 else H
                w_start, w_end = j * seg_w, (j + 1) * seg_w if j < g - 1 else W
                segments[h_start:h_end, w_start:w_end] = seg_id
                seg_id += 1
        return segments, seg_id

    def _shapley_kernel_weight(self, z, M):
        """SHAP 核权重: (M-1) / (C(M,|z|)*|z|*(M-|z|))"""
        s = z.sum().item()
        if s == 0 or s >= M:
            return 1e4  # 全包含/全不包含 → 极大权重
        from math import comb
        try:
            w = float(M - 1) / (comb(M, int(s)) * s * (M - s))
        except (OverflowError, ValueError):
            w = 1e4
        return max(w, 1e-8)

    def __call__(self, x, target_mask=None):
        B, C, H, W = x.shape
        segments, n_seg = self._create_segments(H, W)
        segments = segments.to(x.device)
        M = n_seg

        heatmaps = []
        for b in range(B):
            img = x[b:b+1]
            Z = torch.zeros(self.n_samples, M, device=x.device)
            y = torch.zeros(self.n_samples, device=x.device)
            shap_weights = torch.zeros(self.n_samples, device=x.device)

            for s in range(self.n_samples):
                z = torch.bernoulli(
                    torch.full((M,), 0.5, device=x.device)
                )
                Z[s] = z
                shap_weights[s] = self._shapley_kernel_weight(z, M)

                binary_mask = torch.zeros(1, 1, H, W, device=x.device)
                for seg_id in range(M):
                    if z[seg_id] > 0.5:
                        binary_mask += (segments == seg_id).float().unsqueeze(0).unsqueeze(0)

                perturbed = img * binary_mask
                with torch.no_grad():
                    out = self.model(perturbed)
                if isinstance(out, dict):
                    out = out['pred']
                if target_mask is not None:
                    y[s] = (out * target_mask[b:b+1]).sum()
                else:
                    y[s] = out[:, 0].sum()

            # Shapley 核权重加权最小二乘
            W_sqrt = torch.sqrt(shap_weights)
            X_w = Z * W_sqrt.unsqueeze(1)
            y_w = y * W_sqrt
            try:
                coef = torch.linalg.lstsq(X_w, y).solution
            except Exception:
                coef = torch.zeros(M, device=x.device)

            heatmap = torch.zeros(H, W, device=x.device)
            for seg_id in range(M):
                seg_mask = (segments == seg_id).float()
                heatmap += coef[seg_id] * seg_mask
            heatmaps.append(heatmap.abs())

        result = torch.stack(heatmaps, dim=0)
        return _normalize_heatmap(result, B)


class CounterfactualExplanations:
    """
    Counterfactual Explanations (Wachter et al., 2017)
    通过梯度优化寻找最小扰动使模型预测翻转，
    扰动图的反事实差异即作为归因热图。
    """
    def __init__(self, model, target_layer=None, n_steps=50, lr=0.01, lambda_reg=1.0):
        self.model = model
        self.target_layer = target_layer
        self.n_steps = n_steps
        self.lr = lr
        self.lambda_reg = lambda_reg

    def remove_hooks(self):
        pass

    def __call__(self, x, target_mask=None):
        B, C, H, W = x.shape
        heatmaps = []

        for b in range(B):
            img = x[b:b+1].detach().clone()                 # [1, C, H, W]
            delta = torch.zeros_like(img, requires_grad=True)
            optimizer = torch.optim.Adam([delta], lr=self.lr)

            # 获取原始预测
            with torch.no_grad():
                orig_out = self.model(img)
            if isinstance(orig_out, dict):
                orig_out = orig_out['pred']
            orig_pred = orig_out.mean()

            # 反事实目标：翻转预测方向
            cf_target = 1.0 - orig_pred.sigmoid() if orig_pred.sigmoid() > 0.5 \
                else torch.tensor(0.5, device=x.device)

            for step in range(self.n_steps):
                optimizer.zero_grad()
                perturbed = img + delta
                out = self.model(perturbed)
                if isinstance(out, dict):
                    out = out['pred']

                # 反事实损失：推动预测向翻转方向
                pred_mean = out.mean()
                cf_loss = (pred_mean - cf_target) ** 2
                # 距离损失：约束扰动尽量小
                dist_loss = (delta ** 2).mean()
                loss = cf_loss + self.lambda_reg * dist_loss
                loss.backward()
                optimizer.step()

            # 反事实热图 = |delta| 在通道维度求和
            heatmap = delta.detach().abs().sum(dim=1).squeeze(0)  # [H, W]
            heatmaps.append(heatmap)

        result = torch.stack(heatmaps, dim=0)                 # [B, H, W]
        return _normalize_heatmap(result, B)
