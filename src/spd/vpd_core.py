"""VPD (adVersarial Parameter Decomposition) engine for tiny MLPs.

A self-contained torch implementation of VPD (Bushnaq, Braun, Clive-Griffin et al.,
"Interpreting Language Model Parameters", Goodfire 2026), ported from the reference
single-file implementation in goodfire-ai/param-decomp `nano_param_decomp/run.py`
and adapted from LM token sequences to this project's tiny logic-gate MLPs:

  - inputs are float tensors [B, d_in] with no sequence dimension; masks are [B, C]
  - the causal-importance function is a small shared MLP over the concatenated
    (RMS-normed) pre-weight activations of all decomposed layers, replacing the
    LM-scale CI transformer
  - reconstruction losses are MSE on output logits (one logit per gate) instead of
    KL over a token vocabulary

The method is otherwise the same as the paper:
  W_l ~= sum_c U^l_c (V^l_c)^T, with a Delta-component absorbing the residual;
  a learned causal-importance function g in [0,1] per (input, component);
  losses: faithfulness (Delta MSE), importance minimality (annealed L_p with the
  frequency/description-length term), stochastic-mask reconstruction, and
  adversarial (persistent-PGD) reconstruction - the VPD addition over SPD.

Replaces the previous SPD engine (goodfire `spd` submodule, arXiv:2506.20790).
"""

import copy
import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    from src.model import MLP

    from .types import VPDConfig


# =============================================================================
# Leaky-hard sigmoids (straight-through lower; native upper)
# =============================================================================


class _LowerLeakyHardSigmoid(torch.autograd.Function):
    """Forward: clamp(x, 0, 1). Backward: pass-through on (0, 1); below 0, only
    alpha * grad when the gradient wants the output to increase (can resurrect a
    dead component); above 1 the gradient is blocked."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, alpha: float) -> Tensor:
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return x.clamp(0.0, 1.0)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor, None]:
        grad_output = grad_outputs[0]
        (x,) = ctx.saved_tensors
        alpha: float = ctx.alpha
        zero = torch.zeros_like(grad_output)
        grad = torch.where(
            x <= 0,
            torch.where(grad_output < 0, alpha * grad_output, zero),
            torch.where(x <= 1, grad_output, zero),
        )
        return grad, None


def lower_leaky(x: Tensor, alpha: float) -> Tensor:
    return _LowerLeakyHardSigmoid.apply(x, alpha)


def upper_leaky(x: Tensor, alpha: float) -> Tensor:
    """0 below 0, x on [0, 1], then 1 + alpha*(x-1) above 1 (native autograd)."""
    return torch.where(x > 1, 1 + alpha * (x - 1), x.clamp(0.0, 1.0))


# =============================================================================
# ComponentLinear: replaces one nn.Linear in the target model
# =============================================================================


class ComponentLinear(nn.Module):
    """Rank-1 component decomposition of one linear layer.

    Parameters: V [d_in, C], U [C, d_out]; the original weight and bias are kept
    as frozen buffers. The weight delta `W_target - (V @ U).T` acts as an extra
    spillover component, masked per-sample by the scalar `delta_mask`.

    Modes:
        "target":    F.linear(x, W_target, bias); caches x for the CI function.
        "component": masked component output; optionally routed per-sample
                     against the target output by `routing_mask`.
    """

    def __init__(self, linear: nn.Linear, C: int) -> None:
        super().__init__()
        d_out, d_in = linear.weight.shape
        self.C = C
        self.d_in = d_in
        self.d_out = d_out
        self.register_buffer("W_target", linear.weight.detach().clone())
        bias = linear.bias
        self.register_buffer("bias", bias.detach().clone() if bias is not None else None)
        self.V = nn.Parameter(torch.empty(d_in, C).normal_(0.0, 1.0 / math.sqrt(d_in)))
        self.U = nn.Parameter(torch.empty(C, d_out).normal_(0.0, 1.0 / math.sqrt(C)))
        # Transient per-forward state set by the training loop
        self.mode = "target"  # "target" | "component"
        self.mask: Tensor | None = None  # [B, C]
        self.delta_mask: Tensor | None = None  # [B]
        self.routing_mask: Tensor | None = None  # [B] bool
        self.last_input: Tensor | None = None

    @property
    def weight(self) -> Tensor:
        """The original (target) weight, [d_out, d_in]."""
        return self.W_target

    def weight_delta(self) -> Tensor:
        return self.W_target - (self.V @ self.U).T

    def forward(self, x: Tensor) -> Tensor:
        if self.mode == "target":
            self.last_input = x.detach()
            return F.linear(x, self.W_target, self.bias)
        assert self.mask is not None and self.delta_mask is not None
        comp_acts = x @ self.V  # [B, C]
        comp_out = (comp_acts * self.mask) @ self.U
        if self.bias is not None:
            comp_out = comp_out + self.bias
        delta_out = F.linear(x, self.weight_delta())
        comp_out = comp_out + self.delta_mask.unsqueeze(-1) * delta_out
        if self.routing_mask is not None:
            target_out = F.linear(x, self.W_target, self.bias)
            comp_out = torch.where(self.routing_mask.unsqueeze(-1), comp_out, target_out)
        return comp_out


# =============================================================================
# Causal-importance function: shared MLP over all layers' pre-weight acts
# =============================================================================


def _rms_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class CIFunction(nn.Module):
    """Global shared causal-importance function (the toy-scale analogue of the
    paper's `global_shared_transformer`): sees the RMS-normed pre-weight
    activations of every decomposed layer at once and emits one logit per
    component, split per module and passed through the two leaky-hard sigmoids."""

    def __init__(
        self,
        d_in_per_module: dict[str, int],
        c_per_module: dict[str, int],
        hidden_dims: list[int],
        leaky_alpha: float,
    ) -> None:
        super().__init__()
        self.module_order = sorted(d_in_per_module.keys())
        self.leaky_alpha = leaky_alpha
        self.c_splits = [c_per_module[n] for n in self.module_order]
        total_in = sum(d_in_per_module.values())
        total_C = sum(self.c_splits)
        dims = [total_in, *hidden_dims]
        layers: list[nn.Module] = []
        for d0, d1 in zip(dims, dims[1:]):
            layers += [nn.Linear(d0, d1), nn.GELU()]
        layers.append(nn.Linear(dims[-1], total_C))
        self.net = nn.Sequential(*layers)

    def forward(
        self, acts: dict[str, Tensor]
    ) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]]:
        normed = [_rms_norm(acts[n]) for n in self.module_order]
        logits = self.net(torch.cat(normed, dim=-1))  # [B, total_C]
        per_module = dict(
            zip(self.module_order, logits.split(self.c_splits, dim=-1), strict=True)
        )
        ci_lower = {n: lower_leaky(v, self.leaky_alpha) for n, v in per_module.items()}
        ci_upper = {n: upper_leaky(v, self.leaky_alpha) for n, v in per_module.items()}
        return ci_lower, ci_upper, per_module


@dataclass
class CIOutputs:
    """Causal importances per module. `lower_leaky` values are in [0, 1];
    `upper_leaky` values can slightly exceed 1 (leaky continuation)."""

    lower_leaky: dict[str, Tensor]
    upper_leaky: dict[str, Tensor]
    pre_sigmoid: dict[str, Tensor] = field(default_factory=dict)


# =============================================================================
# VPDComponentModel: container exposing the ComponentModel-compatible surface
# =============================================================================


class VPDComponentModel(nn.Module):
    """Holds a (dedicated copy of a) target MLP with ComponentLinears installed,
    plus the CI function. Exposes the surface the analysis pipeline consumes:
    `components`, `target_weight`, `forward(x, cache_type="input")`, and
    `calc_causal_importances`."""

    def __init__(
        self,
        target_model: "MLP",
        c_per_module: dict[str, int],
        ci_hidden_dims: list[int],
        leaky_alpha: float = 0.01,
    ) -> None:
        super().__init__()
        for p in target_model.parameters():
            p.requires_grad_(False)
        self.patched_model = target_model
        self.c_per_module = dict(c_per_module)
        self.ci_hidden_dims = list(ci_hidden_dims)
        self.leaky_alpha = leaky_alpha
        self._module_names = sorted(c_per_module.keys())
        wrappers: dict[str, ComponentLinear] = {}
        for path in self._module_names:
            parent_path, _, attr = path.rpartition(".")
            parent = target_model.get_submodule(parent_path) if parent_path else target_model
            linear = target_model.get_submodule(path)
            assert isinstance(linear, nn.Linear), f"{path} is not nn.Linear: {type(linear)}"
            wrapper = ComponentLinear(linear, c_per_module[path])
            setattr(parent, attr, wrapper)
            wrappers[path] = wrapper
        self._wrappers = wrappers
        d_in_per_module = {n: w.d_in for n, w in wrappers.items()}
        self.ci_fn = CIFunction(d_in_per_module, c_per_module, ci_hidden_dims, leaky_alpha)

    @property
    def components(self) -> dict[str, ComponentLinear]:
        return dict(self._wrappers)

    def target_weight(self, module_name: str) -> Tensor:
        return self._wrappers[module_name].weight

    def clear_masks(self) -> None:
        for w in self._wrappers.values():
            w.mode = "target"
            w.mask = None
            w.delta_mask = None
            w.routing_mask = None

    def set_masks(
        self,
        masks: dict[str, Tensor],
        delta_masks: dict[str, Tensor],
        routing: dict[str, Tensor] | None = None,
    ) -> None:
        for name, w in self._wrappers.items():
            w.mode = "component"
            w.mask = masks[name]
            w.delta_mask = delta_masks[name]
            w.routing_mask = None if routing is None else routing[name]

    def forward(self, x: Tensor, cache_type: str | None = None):
        """Target-mode forward. With `cache_type="input"`, returns an object with
        `.output` (logits) and `.cache` (per-module pre-weight activations)."""
        self.clear_masks()
        out = self.patched_model(x)
        if cache_type == "input":
            cache = {n: w.last_input for n, w in self._wrappers.items()}
            return SimpleNamespace(output=out, cache=cache)
        return out

    def masked_forward(
        self,
        x: Tensor,
        masks: dict[str, Tensor],
        delta_masks: dict[str, Tensor],
        routing: dict[str, Tensor] | None = None,
    ) -> Tensor:
        self.set_masks(masks, delta_masks, routing)
        try:
            return self.patched_model(x)
        finally:
            self.clear_masks()

    def calc_causal_importances(
        self,
        pre_weight_acts: dict[str, Tensor],
        sampling: str = "continuous",
        detach_inputs: bool = False,
    ) -> CIOutputs:
        acts = (
            {n: a.detach() for n, a in pre_weight_acts.items()}
            if detach_inputs
            else pre_weight_acts
        )
        ci_lower, ci_upper, pre = self.ci_fn(acts)
        return CIOutputs(lower_leaky=ci_lower, upper_leaky=ci_upper, pre_sigmoid=pre)


# =============================================================================
# Losses + mask/routing sampling
# =============================================================================


def faithfulness_loss(wrappers: dict[str, ComponentLinear]) -> Tensor:
    """Sum of squared weight-delta errors over total delta element count."""
    sum_sq = torch.zeros((), device=next(iter(wrappers.values())).V.device)
    numel = 0
    for w in wrappers.values():
        delta = w.weight_delta()
        sum_sq = sum_sq + delta.pow(2).sum()
        numel += delta.numel()
    return sum_sq / numel


def anneal_p(step: int, total_steps: int, p_start: float, p_end: float) -> float:
    t = min(max(step / total_steps, 0.0), 1.0)
    return p_start + (p_end - p_start) * t


def importance_minimality_loss(
    ci_upper: dict[str, Tensor], p: float, eps: float, beta: float
) -> Tensor:
    """Per module: sum_c [ mean_b[ci^p] * (1 + beta * log2(1 + sum_b[ci^p])) ].
    The log term is the frequency-minimality (description-length) penalty."""
    total = torch.zeros((), device=next(iter(ci_upper.values())).device)
    for v in ci_upper.values():
        vals = (v + eps).pow(p)  # [B, C]
        sum_c = vals.sum(dim=0)  # [C]
        mean_c = sum_c / vals.shape[0]
        total = total + (mean_c + beta * mean_c * torch.log2(1 + sum_c)).sum()
    return total


def recon_mse(pred_logits: Tensor, target_logits: Tensor) -> Tensor:
    return F.mse_loss(pred_logits, target_logits.detach())


def sample_continuous_masks(
    ci_lower: dict[str, Tensor],
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """mask = ci + (1 - ci) * U(0, 1); delta_mask ~ U(0, 1) per sample."""
    masks: dict[str, Tensor] = {}
    delta_masks: dict[str, Tensor] = {}
    for name, ci in ci_lower.items():
        u = torch.rand_like(ci)
        masks[name] = ci + (1 - ci) * u
        delta_masks[name] = torch.rand(ci.shape[0], device=ci.device, dtype=ci.dtype)
    return masks, delta_masks


def sample_uniform_k_subset_routing(
    module_names: list[str], batch: int, device: torch.device
) -> dict[str, Tensor]:
    """Per sample, k ~ Uniform{1..M} modules are routed through components."""
    M = len(module_names)
    k = torch.randint(1, M + 1, (batch,), device=device)
    noise = torch.rand(M, batch, device=device)
    ranks = noise.argsort(dim=0).argsort(dim=0)
    return {name: ranks[i] < k for i, name in enumerate(module_names)}


def stochastic_recon_loss(
    cm: VPDComponentModel, x: Tensor, target_logits: Tensor, ci_lower: dict[str, Tensor]
) -> Tensor:
    masks, delta_masks = sample_continuous_masks(ci_lower)
    routing = sample_uniform_k_subset_routing(cm._module_names, x.shape[0], x.device)
    pred = cm.masked_forward(x, masks, delta_masks, routing)
    return recon_mse(pred, target_logits)


# =============================================================================
# Persistent PGD (the adVersarial part)
# =============================================================================


class PersistentPGD:
    """Per-module adversarial mask sources persisted across training steps,
    shape [B, C + 1] (+1 for the delta component's scalar mask), updated by a
    private Adam. Each step: `warmup` runs `inner_steps` PGD updates on the
    current batch; `recon_loss` produces the loss term for the main total; the
    caller extracts source grads before `total.backward()` and applies them
    via `external_step` after."""

    def __init__(
        self,
        wrappers: dict[str, ComponentLinear],
        batch: int,
        device: torch.device,
        cfg: "VPDConfig",
    ) -> None:
        self.cfg = cfg
        self.sources: dict[str, Tensor] = {}
        self.m: dict[str, Tensor] = {}
        self.v: dict[str, Tensor] = {}
        for name, w in wrappers.items():
            shape = (batch, w.C + 1)
            self.sources[name] = torch.rand(shape, device=device).requires_grad_(True)
            self.m[name] = torch.zeros(shape, device=device)
            self.v[name] = torch.zeros(shape, device=device)
        self._source_names: list[str] = list(self.sources.keys())
        self._source_list: list[Tensor] = [self.sources[n] for n in self._source_names]
        self.t = 0

    def _masks_from_sources(
        self, ci_lower: dict[str, Tensor]
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        masks: dict[str, Tensor] = {}
        delta_masks: dict[str, Tensor] = {}
        for name, ci in ci_lower.items():
            s = self.sources[name]
            masks[name] = ci + (1 - ci) * s[:, : ci.shape[-1]]
            delta_masks[name] = s[:, -1]
        return masks, delta_masks

    def recon_loss(
        self,
        cm: VPDComponentModel,
        x: Tensor,
        target_logits: Tensor,
        ci_lower: dict[str, Tensor],
    ) -> Tensor:
        masks, delta_masks = self._masks_from_sources(ci_lower)
        pred = cm.masked_forward(x, masks, delta_masks, routing=None)
        return recon_mse(pred, target_logits)

    def warmup(
        self,
        cm: VPDComponentModel,
        x: Tensor,
        target_logits: Tensor,
        ci_lower: dict[str, Tensor],
        lr: float,
    ) -> None:
        for _ in range(self.cfg.ppgd_inner_steps):
            loss = self.recon_loss(cm, x, target_logits, ci_lower)
            grads = torch.autograd.grad(loss, self._source_list)
            self._adam_step_list(grads, lr)

    def external_step(self, grads: dict[str, Tensor], lr: float) -> None:
        self._adam_step_list([grads[n] for n in self._source_names], lr)

    def _adam_step_list(self, grads: tuple[Tensor, ...] | list[Tensor], lr: float) -> None:
        self.t += 1
        bc1 = 1 - self.cfg.ppgd_beta1**self.t
        bc2 = 1 - self.cfg.ppgd_beta2**self.t
        b1 = self.cfg.ppgd_beta1
        b2 = self.cfg.ppgd_beta2
        eps = self.cfg.ppgd_eps
        with torch.no_grad():
            for name, src, g in zip(self._source_names, self._source_list, grads, strict=True):
                m, v = self.m[name], self.v[name]
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                # Gradient ASCENT: adversary maximizes reconstruction error
                src.add_(lr * (m / bc1) / ((v / bc2).sqrt() + eps))
                src.clamp_(0.0, 1.0)


def cosine_lr(
    step: int, total: int, start: float, final_frac: float, warmup_pct: float = 0.0
) -> float:
    warmup_steps = int(warmup_pct * total)
    decay_steps = total - warmup_steps
    if warmup_steps > 0 and step < warmup_steps:
        return start * (step / warmup_steps)
    if decay_steps <= 1:
        return start
    progress = min(max((step - warmup_steps) / (decay_steps - 1), 0.0), 1.0)
    final = start * final_frac
    return final + 0.5 * (start - final) * (1 + math.cos(math.pi * progress))


# =============================================================================
# Training loop
# =============================================================================


def decompose_mlp_vpd(
    x: Tensor,
    target_model: "MLP",
    device: str,
    cfg: "VPDConfig",
    verbose: bool = True,
) -> tuple[VPDComponentModel, dict[str, float]]:
    """Train a VPD decomposition of `target_model` on inputs `x`.

    The target is deep-copied before ComponentLinears are installed, so the
    caller's model is untouched. Returns the trained VPDComponentModel and the
    final eval metrics."""
    torch.manual_seed(cfg.seed)
    dev = torch.device(device)
    x = x.to(dev)

    model_copy = copy.deepcopy(target_model).to(dev)
    model_copy.eval()
    c_per_module = {
        f"layers.{i}.0": cfg.n_components for i in range(target_model.num_layers)
    }
    cm = VPDComponentModel(
        model_copy, c_per_module, list(cfg.ci_hidden_dims), cfg.leaky_alpha
    ).to(dev)
    wrappers = cm.components

    component_params = [p for w in wrappers.values() for p in (w.V, w.U)]
    ci_params = list(cm.ci_fn.parameters())

    # Faithfulness warmup: fit V @ U to the target weights before the main loop.
    warmup_opt = torch.optim.AdamW(
        component_params, lr=cfg.faithfulness_warmup_lr, weight_decay=0.0
    )
    for _ in range(cfg.faithfulness_warmup_steps):
        warmup_opt.zero_grad()
        faithfulness_loss(wrappers).backward()
        warmup_opt.step()

    opt = torch.optim.AdamW(component_params + ci_params, lr=cfg.learning_rate, weight_decay=0.0)
    ppgd = PersistentPGD(wrappers, cfg.batch_size, dev, cfg)

    n = x.shape[0]
    # Optional target logit variance normalization for logit-scale-invariant sparsity
    recon_scale = 1.0
    if getattr(cfg, "normalize_recon", False):
        with torch.no_grad():
            y_ref = cm(x, cache_type="input").output
            recon_scale = float(y_ref.var(unbiased=False).clamp(min=1e-6).item())
            cm.clear_masks()

    for step in range(cfg.steps):
        main_lr = cosine_lr(step, cfg.steps, cfg.learning_rate, cfg.lr_final_frac)
        ppgd_lr = cosine_lr(
            step, cfg.steps, cfg.ppgd_lr, cfg.ppgd_lr_final_frac, cfg.ppgd_warmup_pct
        )
        for g in opt.param_groups:
            g["lr"] = main_lr

        idx = torch.randint(0, n, (cfg.batch_size,), device=dev)
        batch = x[idx]

        out = cm(batch, cache_type="input")
        target_logits = out.output
        ci_lower, ci_upper, _ = cm.ci_fn(out.cache)

        ppgd.warmup(cm, batch, target_logits, ci_lower, lr=ppgd_lr)

        loss_faith = faithfulness_loss(wrappers)
        loss_imp = importance_minimality_loss(
            ci_upper,
            anneal_p(step, cfg.steps, cfg.p_start, cfg.p_end),
            cfg.imp_eps,
            cfg.imp_beta,
        )
        loss_stoch = stochastic_recon_loss(cm, batch, target_logits, ci_lower) / recon_scale
        loss_ppgd = ppgd.recon_loss(cm, batch, target_logits, ci_lower) / recon_scale

        total = (
            cfg.coeff_faith * loss_faith
            + cfg.importance_coeff * loss_imp
            + cfg.coeff_stoch * loss_stoch
            + cfg.coeff_ppgd * loss_ppgd
        )

        ppgd_grads = torch.autograd.grad(
            loss_ppgd, ppgd._source_list, retain_graph=True
        )

        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(component_params, cfg.grad_clip_components)
        opt.step()
        ppgd._adam_step_list(ppgd_grads, ppgd_lr)

        if verbose and step % cfg.log_every == 0:
            print(
                f"    [VPD] step {step}: faith={loss_faith.item():.3e} "
                f"imp={loss_imp.item():.3f} stoch={loss_stoch.item():.4f} "
                f"ppgd={loss_ppgd.item():.4f}"
            )

    metrics = run_vpd_eval(cm, x, cfg)
    if verbose:
        printable = {k: round(v, 5) for k, v in metrics.items()}
        print(f"    [VPD] final eval: {printable}")
    return cm, metrics


# =============================================================================
# Eval
# =============================================================================


def run_vpd_eval(cm: VPDComponentModel, x: Tensor, cfg: "VPDConfig") -> dict[str, float]:
    """Final decomposition-quality metrics on `x`: faithfulness, per-strategy
    reconstruction MSEs, L0s, and the adversarial (sign-SGD PGD) recon MSE."""
    wrappers = cm.components
    metrics: dict[str, float] = {}
    with torch.no_grad():
        out = cm(x, cache_type="input")
        target_logits = out.output
        target_var = float(target_logits.var(unbiased=False).clamp(min=1e-6).item())
        ci_lower, _ci_upper, _ = cm.ci_fn(out.cache)

        metrics["target_logit_var"] = target_var
        metrics["faithfulness_loss"] = faithfulness_loss(wrappers).item()
        for name, ci in ci_lower.items():
            metrics[f"l0/{name}"] = (ci > cfg.ci_alive_threshold).float().sum(-1).mean().item()
        metrics["l0/total"] = sum(v for k, v in metrics.items() if k.startswith("l0/"))

        B = x.shape[0]
        zeros_delta = {n: torch.zeros(B, device=x.device) for n in ci_lower}
        stoch_masks, stoch_delta = sample_continuous_masks(ci_lower)
        strategies = {
            "ci_masked": ({n: ci for n, ci in ci_lower.items()}, zeros_delta),
            "rounded_masked": (
                {n: (c > cfg.rounding_threshold).float() for n, c in ci_lower.items()},
                zeros_delta,
            ),
            "stoch_masked": (stoch_masks, stoch_delta),
            "unmasked": ({n: torch.ones_like(c) for n, c in ci_lower.items()}, zeros_delta),
        }
        for name, (masks, delta_masks) in strategies.items():
            pred = cm.masked_forward(x, masks, delta_masks)
            mse_val = recon_mse(pred, target_logits).item()
            metrics[f"recon_mse/{name}"] = mse_val
            metrics[f"recon_nmse/{name}"] = mse_val / target_var

    # Adversarial eval: sign-SGD PGD over one shared source per module.
    sources = {
        name: torch.rand((1, w.C + 1), device=x.device).requires_grad_(True)
        for name, w in wrappers.items()
    }

    def pgd_loss() -> Tensor:
        masks: dict[str, Tensor] = {}
        delta_masks: dict[str, Tensor] = {}
        for name, ci in ci_lower.items():
            s = sources[name].expand(x.shape[0], -1)
            masks[name] = ci + (1 - ci) * s[:, :-1]
            delta_masks[name] = s[:, -1]
        pred = cm.masked_forward(x, masks, delta_masks)
        return recon_mse(pred, target_logits)

    with torch.enable_grad():
        for _ in range(cfg.pgd_eval_n_steps):
            loss = pgd_loss()
            grads = torch.autograd.grad(loss, list(sources.values()))
            with torch.no_grad():
                for name, g in zip(sources, grads, strict=True):
                    sources[name].add_(cfg.pgd_eval_step_size * g.sign())
                    sources[name].clamp_(0.0, 1.0)
        pgd_mse = pgd_loss().item()
        metrics["recon_mse/pgd"] = pgd_mse
        metrics["recon_nmse/pgd"] = pgd_mse / target_var

    cm.clear_masks()
    return metrics
