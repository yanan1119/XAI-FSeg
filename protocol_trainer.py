"""Trainer adapter for the validation-selected ExpA loss profile."""
from __future__ import annotations

import copy
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

EXPA_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EXPA_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from trainer import Trainer as BaseTrainer

from dataset_protocol import assert_checkpoint_protocol, assert_protocol_config


FINAL_CONFIG_NAME = "protocol.yaml"
SELECTED_LOSS_ARM = "xy_search"
SELECTED_LOSS_WEIGHTS = {"seg": 1.0, "align": 0.02, "edge": 1.0}
SELECTED_EDGE_VARIANT = "bce_balanced"
SELECTED_EDGE_POS_WEIGHT_MULTIPLIER = 0.875
SEG_ONLY_CONTROL_KIND = "seg_only_control"
MODULE_ABLATION_KIND = "module_ablation_seg_preserving_v1"
# The first five registered ExpA-2 v12 arms deliberately omit the external
# EigenCAM target.  Non-baseline arms keep supervised Edge while Align is zero.
# A separate kind makes that design variable explicit in every checkpoint.
NO_EIGENCAM_MODULE_ABLATION_KIND = "module_ablation_no_eigencam_v12"
# Final external coefficients selected by ExpA-5.2. The external Seg
# coefficient is always exactly one; only the deliberate baseline control
# disables the auxiliary terms.
MODULE_ABLATION_WEIGHTS = dict(SELECTED_LOSS_WEIGHTS)


def apply_module_ablation_profile(config: dict, arm: str) -> dict:
    """Install the segmentation-preserving loss profile used by ExpA-2.

    Non-baseline arms use the final ExpA-5.2 profile. The baseline is handled
    as an explicit Seg-only control so module effects are not confounded by a
    different segmentation coefficient.
    """
    arm = str(arm).strip()
    if not arm:
        raise ValueError("Module-ablation profile requires an arm name")
    if arm == "baseline":
        return apply_seg_only_control(
            config,
            reason="ExpA-2 baseline disables GPDA, CCAR, MSAP, Align, and Edge",
        )
    profile_weights = dict(MODULE_ABLATION_WEIGHTS)
    config["loss_weights"] = profile_weights
    config["loss_profile_override"] = {
        "kind": MODULE_ABLATION_KIND,
        "reason": (
            "Use the validation-selected 1/0.02/1 objective for the ExpA-2 "
            "Full arm with online EigenCAM alignment."
        ),
        "arm": arm,
        "base_selected_arm": SELECTED_LOSS_ARM,
        "weights": dict(profile_weights),
    }
    # Auxiliary targets are introduced only after the backbone has learned a
    # stable segmentation solution.  This schedule also ramps the GPDA feature
    # intervention because Trainer uses the same auxiliary scale for modules.
    config["auxiliary_schedule"] = {
        "warmup_epochs": 10,
        "ramp_epochs": 30,
        "initial_scale": 0.0,
        "final_scale": 1.0,
        "renormalize_seg": False,
        "checkpoint_min_epoch": 1,
    }
    config.setdefault("gpda", {})["dropout"] = 0.0
    diagnostics = config.setdefault("diagnostics", {})
    diagnostics["enforce_gradient_balance"] = True
    diagnostics["gradient_aux_to_seg_max_ratio"] = 0.5
    return config


def apply_no_eigencam_module_ablation_profile(config: dict, arm: str) -> dict:
    """Install the registered v12 Seg/Edge profile without EigenCAM Align."""
    arm = str(arm).strip()
    if not arm:
        raise ValueError("No-XAI module-ablation profile requires an arm name")
    # Keep the model-level declaration consistent with the external loss
    # contract.  The trainer's authoritative coefficient is
    # ``loss_weights.align``; setting this field as well prevents an effective
    # config from appearing to retain an Align objective after EigenCAM has
    # been removed.
    config.setdefault("gpda", {})["lambda_align"] = 0.0
    if arm == "baseline":
        return apply_seg_only_control(
            config,
            reason="ExpA-2 v12 Baseline disables GPDA, CCAR, MSAP, EigenCAM Align, and Edge",
        )
    profile_weights = {"seg": 1.0, "align": 0.0, "edge": 1.0}
    config["loss_weights"] = dict(profile_weights)
    config["loss_profile_override"] = {
        "kind": NO_EIGENCAM_MODULE_ABLATION_KIND,
        "reason": (
            "Keep the ExpA-2 v12 Seg/Edge path while this registered arm "
            "omits the external EigenCAM Align target."
        ),
        "arm": arm,
        "base_selected_arm": SELECTED_LOSS_ARM,
        "weights": dict(profile_weights),
    }
    config["auxiliary_schedule"] = {
        "warmup_epochs": 20,
        "ramp_epochs": 40,
        "initial_scale": 0.0,
        "final_scale": 0.5,
        "renormalize_seg": True,
        "checkpoint_min_epoch": 60,
    }
    config.setdefault("gpda", {})["dropout"] = 0.0
    diagnostics = config.setdefault("diagnostics", {})
    diagnostics["enforce_gradient_balance"] = True
    diagnostics["gradient_aux_to_seg_max_ratio"] = 0.5
    return config


def validate_xai_guidance_target(
    target, images, min_variance=1e-12, *, allow_degenerate_batch=False
):
    """Validate the formal [B,H,W] guidance contract and report diagnostics."""
    if not isinstance(target, torch.Tensor):
        raise TypeError(f"XAI guidance must be a Tensor, got {type(target).__name__}")
    if target.ndim != 3:
        raise ValueError(f"XAI guidance must have shape [B,H,W], got {list(target.shape)}")
    expected = (images.shape[0], images.shape[-2], images.shape[-1])
    if tuple(target.shape) != expected:
        raise ValueError(
            f"XAI guidance shape {list(target.shape)} does not match {list(expected)}"
        )
    values = target.detach().float()
    if not torch.isfinite(values).all():
        raise FloatingPointError("XAI guidance contains NaN or Inf")
    minimum = float(values.amin().item())
    maximum = float(values.amax().item())
    if minimum < -1e-5 or maximum > 1.0 + 1e-5:
        raise ValueError(
            f"XAI guidance must be normalized to [0,1], got [{minimum}, {maximum}]"
        )
    variances = values.flatten(1).var(dim=1, unbiased=False)
    collapsed_samples = int((variances <= float(min_variance)).sum().item())
    if collapsed_samples == values.shape[0] and not allow_degenerate_batch:
        raise ValueError(
            f"XAI guidance is degenerate for the whole batch: max variance="
            f"{float(variances.max().item()):.3e}"
        )
    return {
        "minimum": minimum,
        "maximum": maximum,
        "mean_variance": float(variances.mean().item()),
        "collapsed_samples": collapsed_samples,
        "samples": int(values.shape[0]),
    }


class _FatalGuidanceError(BaseException):
    """Cross BaseTrainer's broad ``except Exception`` without hiding XAI failure."""

    def __init__(self, error):
        super().__init__(str(error))
        self.error = error


def apply_seg_only_control(config: dict, reason: str) -> dict:
    """Mark a deliberate baseline arm that cannot use GPDA auxiliary losses."""
    if not str(reason).strip():
        raise ValueError("A seg-only control requires a non-empty reason")
    config["loss_weights"] = {"seg": 1.0, "align": 0.0, "edge": 0.0}
    config["loss_profile_override"] = {
        "kind": SEG_ONLY_CONTROL_KIND,
        "reason": str(reason).strip(),
        "base_selected_arm": SELECTED_LOSS_ARM,
    }
    return config


def assert_final_loss_config(config: dict) -> dict:
    """Reject configs that did not come from the protocol-v1 validation study."""
    protocol = assert_protocol_config(config)
    selection = config.get("loss_selection") or {}
    if selection.get("status") != "selected_from_validation":
        raise RuntimeError(
            "Formal ExpA training requires protocol.yaml generated by "
            "expA_5_loss_weight/run_expA_5_loss_pipeline.bat."
        )
    if selection.get("used_test_data") is not False:
        raise RuntimeError("Final loss selection must explicitly record used_test_data=false")
    selected_arm = str(selection.get("selected_arm", ""))
    if not (selected_arm == SELECTED_LOSS_ARM or selected_arm.startswith("xy_")):
        raise RuntimeError(
            "Formal ExpA training requires an ExpA-5.2 xy-search selection; "
            f"received {selected_arm!r}"
        )

    weights = config.get("loss_weights") or {}
    missing = [name for name in ("seg", "align", "edge") if name not in weights]
    if missing:
        raise RuntimeError(f"Final loss config is missing weights: {missing}")
    numeric_weights = {name: float(weights[name]) for name in ("seg", "align", "edge")}
    if any(value < 0 for value in numeric_weights.values()):
        raise RuntimeError("Final loss weights must be non-negative")
    if abs(numeric_weights["seg"] - 1.0) > 1e-6:
        raise RuntimeError("Final Seg external coefficient must be exactly 1")

    override = config.get("loss_profile_override")
    if override is None:
        if any(
            abs(numeric_weights[name] - SELECTED_LOSS_WEIGHTS[name]) > 1e-6
            for name in SELECTED_LOSS_WEIGHTS
        ):
            raise RuntimeError(
                "Formal ExpA training requires external loss weights "
                "Seg/Align/Edge=1/0.02/1"
            )
    else:
        if not isinstance(override, dict):
            raise RuntimeError("Unsupported loss_profile_override in formal ExpA config")
        kind = override.get("kind")
        if not str(override.get("base_selected_arm", "")).startswith((SELECTED_LOSS_ARM, "xy_")):
            raise RuntimeError("Loss override does not identify the selected xy-search arm")
        if not str(override.get("reason", "")).strip():
            raise RuntimeError("Loss override must record why auxiliary losses differ")
        if kind == SEG_ONLY_CONTROL_KIND:
            expected_control = {"seg": 1.0, "align": 0.0, "edge": 0.0}
            if any(abs(numeric_weights[name] - expected_control[name]) > 1e-6 for name in expected_control):
                raise RuntimeError("Seg-only control must use weights 1/0/0")
        elif kind == MODULE_ABLATION_KIND:
            expected_profile = dict(override.get("weights") or MODULE_ABLATION_WEIGHTS)
            if abs(float(expected_profile.get("seg", 0.0)) - 1.0) > 1e-6:
                raise RuntimeError("Module ablation profile must keep Seg coefficient at 1")
            if any(abs(numeric_weights[name] - expected_profile[name]) > 1e-6 for name in expected_profile):
                raise RuntimeError(
                    "Module ablation profile must use Seg/Align/Edge weights "
                    f"{expected_profile}"
                )
            if not str(override.get("arm", "")).strip():
                raise RuntimeError("Module ablation profile must record the arm name")
            recorded = override.get("weights") or {}
            if any(abs(float(recorded.get(name, -1.0)) - expected_profile[name]) > 1e-6
                   for name in expected_profile):
                raise RuntimeError("Module ablation override has inconsistent recorded weights")
        elif kind == NO_EIGENCAM_MODULE_ABLATION_KIND:
            expected_profile = {"seg": 1.0, "align": 0.0, "edge": 1.0}
            if any(
                abs(numeric_weights[name] - expected_profile[name]) > 1e-6
                for name in expected_profile
            ):
                raise RuntimeError(
                    "No-EigenCAM module ablation must use Seg/Align/Edge weights 1/0/1"
                )
            if not str(override.get("arm", "")).strip():
                raise RuntimeError("No-EigenCAM module ablation must record the arm name")
            recorded = override.get("weights") or {}
            if any(
                abs(float(recorded.get(name, -1.0)) - expected_profile[name]) > 1e-6
                for name in expected_profile
            ):
                raise RuntimeError(
                    "No-EigenCAM module ablation override has inconsistent recorded weights"
                )
        else:
            raise RuntimeError("Unsupported loss_profile_override in formal ExpA config")

    loss_cfg = config.get("loss_balance") or {}
    edge_variant = str(loss_cfg.get("edge_variant", "")).lower()
    if edge_variant != SELECTED_EDGE_VARIANT:
        raise RuntimeError(
            f"{SELECTED_LOSS_ARM} requires Edge variant {SELECTED_EDGE_VARIANT!r}, "
            f"received {edge_variant!r}"
        )
    if str(loss_cfg.get("edge_target_variant", "")).lower() != "hard":
        raise RuntimeError("The consolidated formal profile requires the hard Sobel Edge target")
    configured = loss_cfg.get("edge_pos_weight")
    if not (isinstance(configured, str) and configured.lower() == "auto"):
        raise RuntimeError("Balanced Edge BCE requires edge_pos_weight=auto")
    multiplier = float(loss_cfg.get("edge_pos_weight_multiplier", 0.0))
    if abs(multiplier - SELECTED_EDGE_POS_WEIGHT_MULTIPLIER) > 1e-9:
        raise RuntimeError(
            f"{SELECTED_LOSS_ARM} requires edge_pos_weight_multiplier="
            f"{SELECTED_EDGE_POS_WEIGHT_MULTIPLIER}; received {multiplier}"
        )

    schedule = config.get("align_schedule") or {}
    if int(schedule.get("warmup_epochs", -1)) != 0 or int(schedule.get("ramp_epochs", -1)) != 0:
        raise RuntimeError("The selected fixed-weight profile requires Align warmup/ramp = 0/0")

    return {
        **protocol,
        "selected_arm": selection.get("selected_arm"),
        "loss_weights": numeric_weights,
        "edge_variant": edge_variant,
        "loss_profile_override": override,
    }


def assert_final_checkpoint(checkpoint: dict, checkpoint_path=None) -> dict:
    """Require both the frozen split and the finalized loss profile."""
    assert_checkpoint_protocol(checkpoint, checkpoint_path)
    try:
        return assert_final_loss_config(checkpoint.get("config"))
    except Exception as exc:
        label = str(Path(checkpoint_path).resolve()) if checkpoint_path else "<checkpoint>"
        raise RuntimeError(f"Refusing non-final ExpA checkpoint: {label}: {exc}") from exc


class ProtocolEdgeLoss(nn.Module):
    """Hard Sobel Edge loss matching the consolidated expA_5 runner."""

    def __init__(self, config: dict, smooth: float = 1e-6):
        super().__init__()
        loss_cfg = copy.deepcopy(config.get("loss_balance") or {})
        self.variant = str(loss_cfg["edge_variant"]).lower()
        self.pos_weight = loss_cfg.get("edge_pos_weight", "auto")
        self.pos_weight_max = float(loss_cfg.get("edge_pos_weight_max", 64.0))
        self.pos_weight_multiplier = float(loss_cfg.get("edge_pos_weight_multiplier", 1.0))
        self.smooth = float(smooth)
        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def _compute_edge(self, mask):
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        gx = F.conv2d(mask, self.sobel_x, padding=1)
        gy = F.conv2d(mask, self.sobel_y, padding=1)
        return ((gx.abs() + gy.abs()) > 0.5).float()

    def _edge_prediction(self, attention, target_size):
        if attention.dim() == 3:
            attention = attention.unsqueeze(1)
        if attention.shape[-2:] != target_size:
            attention = F.interpolate(
                attention, size=target_size, mode="bilinear", align_corners=False
            )
        gx = F.conv2d(attention, self.sobel_x, padding=1)
        gy = F.conv2d(attention, self.sobel_y, padding=1)
        magnitude = torch.sqrt(gx.square() + gy.square() + 1e-8)
        scale = magnitude.flatten(1).amax(dim=1).view(-1, 1, 1, 1)
        return (magnitude / scale.clamp_min(self.smooth)).clamp(0.0, 1.0)

    def forward(self, attention, mask):
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        target = self._compute_edge(mask).flatten(1)
        prediction = self._edge_prediction(attention, mask.shape[-2:]).flatten(1)
        eps = 1e-6

        if self.variant == "dice":
            intersection = (prediction * target).sum(dim=1)
            score = (2.0 * intersection + self.smooth) / (
                prediction.sum(dim=1) + target.sum(dim=1) + self.smooth
            )
            return (1.0 - score).mean()

        positive = target.sum(dim=1)
        negative = target.shape[1] - positive
        if isinstance(self.pos_weight, str) and self.pos_weight.lower() == "auto":
            base_weight = (negative / positive.clamp_min(1.0)).clamp(
                1.0, self.pos_weight_max
            )
        else:
            base_weight = torch.full_like(positive, float(self.pos_weight)).clamp_min(1.0)
        positive_weight = (base_weight * self.pos_weight_multiplier).clamp_min(1.0)
        probability = prediction.clamp(eps, 1.0 - eps)
        per_pixel = -(
            positive_weight[:, None] * target * probability.log()
            + (1.0 - target) * (1.0 - probability).log()
        )
        normalizer = positive_weight[:, None] * target + (1.0 - target)
        return (per_pixel.sum(dim=1) / normalizer.sum(dim=1).clamp_min(1.0)).mean()


class ProtocolTrainer(BaseTrainer):
    """Shared Trainer with the finalized Edge definition installed on the model."""

    @staticmethod
    def _is_ukan_kan_parameter(name: str) -> bool:
        """Match UKAN spline parameters without catching transformer MLP ``fc`` layers.

        The shared trainer historically classified every parameter whose name
        contained both ``layer`` and ``fc`` as a KAN parameter.  Swin-UNet and
        TransUNet use names such as ``encoder_layers.*.mlp.fc1``; assigning
        those weights the UKAN learning rate (0.01) destabilizes the entire
        transformer.  UKAN's KAN layers have the unambiguous ``layer.fc``
        path and spline/base parameter suffixes.
        """
        return (
            ".layer.fc" in name
            and (
                name.endswith(".base_weight")
                or name.endswith(".spline_weight")
                or name.endswith(".spline_scaler")
            )
        )

    def _repair_parameter_groups(self, config: dict) -> None:
        """Correct the shared trainer's overly broad KAN parameter heuristic.

        ``BaseTrainer`` has already created the optimizer and scheduler.  At
        this point no optimizer step has occurred, so regrouping the existing
        parameter lists preserves all state while keeping the scheduler bound
        to the same optimizer object.
        """
        named = dict(self.model.named_parameters())
        base_names = []
        attention_names = []
        kan_names = []
        attention_prefixes = (
            "gpda_modules.",
            "ccar_modules.",
            "msap.",
            "recalibrate_alpha",
            "msap_scale_logits",
        )
        for name in named:
            if not named[name].requires_grad:
                continue
            if self._is_ukan_kan_parameter(name):
                kan_names.append(name)
            elif any(name.startswith(prefix) or name == prefix.rstrip(".") for prefix in attention_prefixes):
                attention_names.append(name)
            else:
                base_names.append(name)

        groups_by_name = {
            group.get("name"): group for group in self.optimizer.param_groups
        }
        # The base trainer always creates the base group.  Keep a defensive
        # fallback for custom optimizers/configurations used by smoke tests.
        base_group = groups_by_name.get("base", self.optimizer.param_groups[0])
        base_group["params"] = [named[name] for name in base_names]
        base_group["lr"] = float(config["training"]["lr"])
        base_group["weight_decay"] = float(config["training"]["weight_decay"])

        attention_group = groups_by_name.get("attention")
        if attention_group is not None:
            attention_group["params"] = [named[name] for name in attention_names]
            attention_group["lr"] = float(config["training"]["lr"]) * float(
                config["training"].get("gpda_lr_multiplier", 2.0)
            )
            attention_group["weight_decay"] = float(config["training"]["weight_decay"])

        kan_group = groups_by_name.get("kan")
        if kan_group is not None:
            kan_group["params"] = [named[name] for name in kan_names]
            kan_group["lr"] = float(config["training"].get("kan_lr", 1e-2))
            kan_group["weight_decay"] = float(
                config["training"].get("kan_weight_decay", 1e-4)
            )

    def __init__(self, model, config, device="cuda", exp_name="experiment"):
        profile = assert_final_loss_config(config)
        super().__init__(model, config, device=device, exp_name=exp_name)
        configured_align_position = str(
            (config.get("gpda") or {}).get("align_loss_position", "gpda")
        ).lower()
        model_align_position = getattr(model, "align_loss_position", None)
        if (
            getattr(model, "use_gpda", False)
            and model_align_position is not None
            and str(model_align_position).lower() != configured_align_position
        ):
            raise RuntimeError(
                "GPDA Align target mismatch: "
                f"model={model_align_position!r}, config={configured_align_position!r}"
            )
        self._repair_parameter_groups(config)
        if hasattr(self.model, "edge_loss_fn"):
            self.model.edge_loss_fn = ProtocolEdgeLoss(config).to(device)
        elif self.lambda_edge > 0:
            raise RuntimeError(
                f"Model {self.model.__class__.__name__} has Edge weight {self.lambda_edge} "
                "but exposes no edge_loss_fn"
            )
        override = profile.get("loss_profile_override") or {}
        profile_label = override.get("kind", profile["selected_arm"])
        print(
            "  Final loss profile: "
            f"arm={profile_label} "
            f"weights={self.lambda_seg:.6f}/{self.lambda_align:.6f}/{self.lambda_edge:.6f} "
            f"edge={profile['edge_variant']} hard"
        )

    def train_epoch(self, dataloader, gradcam_fn=None, epoch=0):
        xai_config = self.config.get("xai_guidance") or {}
        if not bool(xai_config.get("strict_validation", False)):
            return super().train_epoch(dataloader, gradcam_fn=gradcam_fn, epoch=epoch)

        # Structure-only, Edge-only, and Align warm-up epochs deliberately have
        # no teacher.  Check the effective scheduled coefficient rather than
        # the final configured coefficient, otherwise a valid warm-up epoch is
        # incorrectly reported as failed guidance generation.
        if self._get_loss_weights(epoch)["align"] <= 0:
            return super().train_epoch(dataloader, gradcam_fn=None, epoch=epoch)
        if gradcam_fn is None:
            raise RuntimeError("Strict formal training requires an XAI guidance function")

        state = {
            "calls": 0,
            "skipped_batches": 0,
            "minimum": 1.0,
            "maximum": 0.0,
            "variance_sum": 0.0,
            "collapsed_samples": 0,
            "samples": 0,
        }
        min_variance = float(xai_config.get("min_variance", 1e-12))
        skip_degenerate = xai_config.get("degenerate_batch_action") == "skip_align"

        def checked_guidance(images, masks):
            try:
                target = gradcam_fn(images, masks)
                stats = validate_xai_guidance_target(
                    target, images, min_variance, allow_degenerate_batch=skip_degenerate
                )
            except Exception as exc:
                raise _FatalGuidanceError(exc) from exc
            state["calls"] += 1
            state["minimum"] = min(state["minimum"], stats["minimum"])
            state["maximum"] = max(state["maximum"], stats["maximum"])
            state["variance_sum"] += stats["mean_variance"]
            state["collapsed_samples"] += stats["collapsed_samples"]
            state["samples"] += stats["samples"]
            if skip_degenerate and stats["collapsed_samples"] == stats["samples"]:
                state["skipped_batches"] += 1
                return None
            return target

        try:
            metrics = super().train_epoch(
                dataloader, gradcam_fn=checked_guidance, epoch=epoch
            )
        except _FatalGuidanceError as exc:
            raise RuntimeError(
                f"XAI guidance failed strict validation at epoch {epoch}: {exc.error}"
            ) from exc.error

        expected_calls = len(dataloader)
        if state["calls"] != expected_calls:
            raise RuntimeError(
                f"XAI guidance succeeded for {state['calls']}/{expected_calls} batches "
                f"at epoch {epoch}"
            )
        if state["skipped_batches"]:
            if state["skipped_batches"] == expected_calls:
                raise RuntimeError(f"No usable XAI guidance batches at epoch {epoch}")
            print(f"[XAI] Epoch {epoch}: skipped Align for "
                  f"{state['skipped_batches']}/{expected_calls} degenerate batches")
        metrics.update({
            "xai_guidance_success_batches": state["calls"] - state["skipped_batches"],
            "xai_guidance_skipped_batches": state["skipped_batches"],
            "xai_guidance_minimum": state["minimum"],
            "xai_guidance_maximum": state["maximum"],
            "xai_guidance_mean_variance": (
                state["variance_sum"] / max(state["calls"], 1)
            ),
            "xai_guidance_collapsed_fraction": (
                state["collapsed_samples"] / max(state["samples"], 1)
            ),
        })
        return metrics
