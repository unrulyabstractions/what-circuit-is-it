"""Interventional analysis functions.

Handles causal effect calculation for intervention experiments where
we patch activations with random values and measure the effect.
"""

import re
from typing import Optional

import numpy as np
import torch

from src.math import (
    calculate_best_match_rate,
    calculate_logit_similarity,
    calculate_match_rate,
    calculate_mse,
    logits_to_binary,
)
from src.model import MLP, Intervention, InterventionEffect, PatchShape
from src.schemas import InterventionalSample, PatchStatistics, Similarity


def calculate_intervention_effect(
    intervention: Intervention,
    y_target: torch.Tensor,  # [n_samples, n_gates]
    y_proxy: torch.Tensor,  # [n_samples, n_gates]
    target_activations: list = None,
    proxy_activations: list = None,
    original_target_activations: list = None,
    original_proxy_activations: list = None,
) -> InterventionEffect:
    """Calculate the effect of an intervention by comparing target and proxy outputs."""
    bit_target = logits_to_binary(y_target)  # [n_samples, n_gates]
    bit_proxy = logits_to_binary(y_proxy)  # [n_samples, n_gates]
    logit_similarity = calculate_logit_similarity(y_target, y_proxy).item()  # [] scalar
    bit_similarity = calculate_match_rate(bit_target, bit_proxy).item()  # [] scalar
    best_similarity = calculate_best_match_rate(y_target, y_proxy).item()  # [] scalar

    return InterventionEffect(
        intervention=intervention,
        y_target=y_target.detach(),
        y_proxy=y_proxy.detach(),
        logit_similarity=logit_similarity,
        bit_similarity=bit_similarity,
        best_similarity=best_similarity,
        target_activations=target_activations,
        proxy_activations=proxy_activations,
        original_target_activations=original_target_activations,
        original_proxy_activations=original_proxy_activations,
    )


def _sample_from_value_range(shape, value_range, device):
    """Sample uniformly from value_range (single or union of ranges)."""
    is_union = isinstance(value_range[0], (list, tuple))
    if not is_union:
        min_val, max_val = value_range
        return torch.empty(shape, device=device).uniform_(min_val, max_val)
    else:
        # Union of ranges: sample uniformly across all ranges
        ranges = value_range
        widths = torch.tensor([r[1] - r[0] for r in ranges])
        probs = widths / widths.sum()
        # Vectorized sampling: choose range for each element
        n_elements = int(np.prod(shape))
        range_choices = torch.multinomial(probs, n_elements, replacement=True)
        result = torch.empty(n_elements, device=device)
        for i, r in enumerate(ranges):
            mask = range_choices == i
            count = mask.sum().item()
            if count > 0:
                result[mask] = torch.empty(count, device=device).uniform_(r[0], r[1])
        return result.view(shape)


def calculate_patches_causal_effect(
    patches: list[PatchShape],
    x: torch.Tensor,
    target: MLP,
    proxy: MLP,
    n_interventions_per_patch: int,
    out_circuit: bool = False,
    device: str = "cpu",
    value_range: Optional[list] = None,
    store_activations: bool = True,
) -> dict[str, list[InterventionEffect]]:
    """
    Calculate causal effects for a list of patches (BATCHED for performance).

    Instead of running n_interventions forward passes per patch, this batches
    all interventions for each patch into a single forward pass.

    Args:
        patches: List of PatchShape objects to intervene on
        x: Input data [N, input_dim]
        target: Target model (full model)
        proxy: Proxy model (subcircuit)
        n_interventions_per_patch: Number of random interventions per patch
        out_circuit: If True, proxy output is computed once without intervention
        device: Device for tensor creation
        value_range: Single [lo, hi] or union [[lo1, hi1], ...]
        store_activations: If False, skips recording per-layer activations (much faster)

    Returns:
        Dict mapping patch string repr to list of InterventionEffect
    """
    if value_range is None:
        value_range = [-1, 1]

    N = x.shape[0]
    n_ivs = n_interventions_per_patch

    # Compute original outputs (and optionally activations for viz)
    with torch.inference_mode():
        if store_activations:
            original_target_acts = target(x, return_activations=True)
            original_proxy_acts = proxy(x, return_activations=True)
            original_target_acts_cpu = [a.cpu() for a in original_target_acts]
            original_proxy_acts_cpu = [a.cpu() for a in original_proxy_acts]
            if out_circuit:
                proxy_acts_base = original_proxy_acts
                y_proxy_base = proxy_acts_base[-1]
        else:
            original_target_acts_cpu = None
            original_proxy_acts_cpu = None
            proxy_acts_base = None
            if out_circuit:
                y_proxy_base = proxy(x)

    # Pre-expand x once for all patches
    x_expanded = x.repeat(n_ivs, 1)  # [n_ivs * N, input_dim]

    intervention_results = {}

    for patch in patches:
        k = len(patch.indices) if patch.indices else 1

        # Create batched intervention values: [n_ivs, k]
        batched_values = _sample_from_value_range((n_ivs, k), value_range, device)

        # Expand intervention values: each intervention applies to N consecutive samples
        values_expanded = batched_values.repeat_interleave(N, dim=0)

        # Create single batched intervention
        batched_patch = PatchShape(
            layers=patch.layers, indices=patch.indices, axis=patch.axis
        )
        batched_iv = Intervention(patches={batched_patch: ("add", values_expanded)})

        # Run single forward pass for all interventions
        with torch.inference_mode():
            if store_activations:
                target_acts_batched = target(
                    x_expanded, intervention=batched_iv, return_activations=True
                )
                y_target_batched = target_acts_batched[-1]

                if not out_circuit:
                    proxy_acts_batched = proxy(
                        x_expanded, intervention=batched_iv, return_activations=True
                    )
                    y_proxy_batched = proxy_acts_batched[-1]
            else:
                target_acts_batched = None
                proxy_acts_batched = None
                y_target_batched = target(x_expanded, intervention=batched_iv)
                if not out_circuit:
                    y_proxy_batched = proxy(x_expanded, intervention=batched_iv)

            # Reshape outputs: [n_ivs, N, output_dim]
            y_target_per_iv = y_target_batched.view(n_ivs, N, -1)
            if out_circuit:
                y_proxy_per_iv = y_proxy_base.view(1, N, -1).expand(n_ivs, -1, -1)
            else:
                y_proxy_per_iv = y_proxy_batched.view(n_ivs, N, -1)

            # Vectorized similarity metrics across all n_ivs at once
            bit_t = y_target_per_iv > 0
            bit_p = y_proxy_per_iv > 0
            bit_sims = (bit_t == bit_p).float().mean(dim=(1, 2)).cpu().tolist()
            mse_per_iv = ((y_target_per_iv - y_proxy_per_iv) ** 2).mean(dim=(1, 2))
            logit_sims = (1.0 / (1.0 + mse_per_iv)).cpu().tolist()

        if store_activations:
            target_acts_per_iv = [a.view(n_ivs, N, -1) for a in target_acts_batched]
            if not out_circuit:
                proxy_acts_per_iv = [a.view(n_ivs, N, -1) for a in proxy_acts_batched]

            patch_results = []
            for i in range(n_ivs):
                iv_values = batched_values[i]
                single_iv = Intervention(
                    patches={batched_patch: ("add", iv_values.unsqueeze(0))}
                )
                y_target_i = y_target_per_iv[i]
                if out_circuit:
                    y_proxy_i = y_proxy_base
                    proxy_acts_i = [a for a in proxy_acts_base]
                else:
                    y_proxy_i = y_proxy_per_iv[i]
                    proxy_acts_i = [a[i] for a in proxy_acts_per_iv]
                target_acts_i = [a[i] for a in target_acts_per_iv]
                patch_results.append(
                    InterventionEffect(
                        intervention=single_iv,
                        y_target=y_target_i.detach(),
                        y_proxy=y_proxy_i.detach(),
                        logit_similarity=float(logit_sims[i]),
                        bit_similarity=float(bit_sims[i]),
                        best_similarity=float(bit_sims[i]),
                        target_activations=target_acts_i,
                        proxy_activations=proxy_acts_i,
                        original_target_activations=original_target_acts_cpu,
                        original_proxy_activations=original_proxy_acts_cpu,
                    )
                )
        else:
            patch_results = [
                InterventionEffect(
                    intervention=None,
                    y_target=None,
                    y_proxy=None,
                    logit_similarity=float(logit_sims[i]),
                    bit_similarity=float(bit_sims[i]),
                    best_similarity=float(bit_sims[i]),
                )
                for i in range(n_ivs)
            ]

        intervention_results[str(patch)] = patch_results

    return intervention_results


def _create_intervention_samples(
    patch_key: str,
    effects: list[InterventionEffect],
    x: torch.Tensor = None,
) -> list[InterventionalSample]:
    """Create InterventionalSample objects from InterventionEffect list.

    Creates ONE sample per (effect, input) pair for per-canonical-input visualization.

    IMPORTANT: Activations from InterventionEffect are converted to lists
    so visualization code NEVER needs to run models. Visualization is READ-ONLY.

    Args:
        patch_key: String representation of the patch
        effects: List of InterventionEffect objects
        x: Input tensor [N, input_dim] - used to track base_input per sample
    """
    if not effects:
        return []

    samples = []

    # Parse patch info from key (e.g., "PatchShape(layers=(1,), indices=(0,), axis='neuron')")
    # Extract layer and indices using simple parsing
    layer_match = re.search(r"layers=\((\d+),?\)", patch_key)
    indices_match = re.search(r"indices=\(([^)]*)\)", patch_key)

    patch_layer = int(layer_match.group(1)) if layer_match else 0
    patch_indices = []
    if indices_match and indices_match.group(1).strip():
        patch_indices = [
            int(x.strip()) for x in indices_match.group(1).split(",") if x.strip()
        ]

    # Get number of inputs (N) from effects
    n_inputs = effects[0].y_target.shape[0] if effects else 0

    # Get base inputs as list
    base_inputs = []
    if x is not None:
        base_inputs = x.cpu().tolist()  # [[0, 0], [0, 1], [1, 0], [1, 1]] for 2-input

    # PRE-MOVE all effect tensors to CPU using BATCHED transfers
    # Stack tensors across effects, transfer once, then unstack
    # This is critical for MPS - one big transfer is ~100x faster than many small ones

    n_effects = len(effects)

    # Stack y_target and y_proxy across all effects
    y_targets_stacked = torch.stack([e.y_target for e in effects]).cpu()
    y_proxies_stacked = torch.stack([e.y_proxy for e in effects]).cpu()

    # Stack target activations per layer
    n_layers = (
        len(effects[0].target_activations) if effects[0].target_activations else 0
    )
    target_acts_stacked = []
    proxy_acts_stacked = []
    for layer in range(n_layers):
        target_acts_stacked.append(
            torch.stack([e.target_activations[layer] for e in effects]).cpu()
        )
        if effects[0].proxy_activations is not None:
            proxy_acts_stacked.append(
                torch.stack([e.proxy_activations[layer] for e in effects]).cpu()
            )

    # Stack intervention values
    iv_vals_stacked = []
    for e in effects:
        for ps, (mode, vals) in e.intervention.patches.items():
            iv_vals_stacked.append(vals)
            break  # Only one patch per effect
    iv_vals_tensor = torch.stack(iv_vals_stacked).cpu()

    # Unstack back to individual effects
    for i, effect in enumerate(effects):
        effect.y_target = y_targets_stacked[i]
        effect.y_proxy = y_proxies_stacked[i]
        effect.target_activations = [
            target_acts_stacked[layer][i] for layer in range(n_layers)
        ]
        if effect.proxy_activations is not None:
            effect.proxy_activations = [
                proxy_acts_stacked[layer][i] for layer in range(n_layers)
            ]
        for ps, (mode, vals) in effect.intervention.patches.items():
            effect.intervention.patches[ps] = (mode, iv_vals_tensor[i])
            break

    # LAZY SERIALIZATION: Store tensors directly, convert to lists in to_dict()
    # Create one sample per (effect, input) pair for per-canonical-input visualization
    for effect in effects:
        # Extract intervention values as tensor (lazy conversion)
        iv_values = None
        for ps, (mode, vals) in effect.intervention.patches.items():
            iv_values = vals.flatten()  # Keep as tensor
            break

        # Iterate over each input to create per-input samples
        for input_idx in range(n_inputs):
            # Get outputs for this specific input
            y_target_val = effect.y_target[input_idx].mean().item()
            y_proxy_val = effect.y_proxy[input_idx].mean().item()

            # Calculate per-input metrics
            y_t = effect.y_target[input_idx:input_idx+1]
            y_p = effect.y_proxy[input_idx:input_idx+1]
            logit_sim = calculate_logit_similarity(y_t, y_p).item()
            mse_val = calculate_mse(y_t, y_p).item()
            bit_target = logits_to_binary(y_t.mean()).item()
            bit_proxy = logits_to_binary(y_p.mean()).item()
            bit_agree = bit_target == bit_proxy

            # Get base input for this sample
            base_input = base_inputs[input_idx] if input_idx < len(base_inputs) else []

            # Store tensors directly - lazy serialization handles conversion
            gate_acts = []
            subcircuit_acts = []
            original_gate_acts = []
            original_subcircuit_acts = []
            if effect.target_activations is not None:
                gate_acts = [a[input_idx] for a in effect.target_activations]  # tensors
            if effect.proxy_activations is not None:
                subcircuit_acts = [
                    a[input_idx] for a in effect.proxy_activations
                ]  # tensors
            if effect.original_target_activations is not None:
                original_gate_acts = [
                    a[input_idx] for a in effect.original_target_activations
                ]  # tensors
            if effect.original_proxy_activations is not None:
                original_subcircuit_acts = [
                    a[input_idx] for a in effect.original_proxy_activations
                ]  # tensors

            samples.append(
                InterventionalSample(
                    patch_key=patch_key,
                    patch_layer=patch_layer,
                    patch_indices=patch_indices,
                    intervention_values=iv_values,  # tensor, converted lazily
                    base_input=base_input,  # Which canonical input this is for
                    gate_output=y_target_val,
                    subcircuit_output=y_proxy_val,
                    logit_similarity=logit_sim,
                    bit_agreement=bit_agree,
                    mse=mse_val,
                    gate_activations=gate_acts,  # tensors, converted lazily
                    subcircuit_activations=subcircuit_acts,  # tensors, converted lazily
                    original_gate_activations=original_gate_acts,  # tensors, converted lazily
                    original_subcircuit_activations=original_subcircuit_acts,  # tensors, converted lazily
                )
            )

    return samples


def _compute_patch_statistics(
    effects_dict: dict[str, list[InterventionEffect]],
    x: torch.Tensor = None,
    store_samples: bool = True,
) -> tuple[dict[str, PatchStatistics], list[float]]:
    """Helper to compute patch statistics from effects dict.

    Args:
        effects_dict: Dict mapping patch keys to lists of InterventionEffect
        x: Input tensor [N, input_dim] - used to track base_input per sample
        store_samples: If False, omits detailed InterventionalSample objects
    """
    stats = {}
    all_sims = []
    for patch_key, effects in effects_dict.items():
        if not effects:
            continue
        logit_sims = [e.logit_similarity for e in effects]
        bit_sims = [e.bit_similarity for e in effects]
        best_sims = [e.best_similarity for e in effects]
        all_sims.extend(bit_sims)

        samples = (
            _create_intervention_samples(patch_key, effects, x=x)
            if (store_samples and effects[0].y_target is not None)
            else []
        )

        stats[patch_key] = PatchStatistics(
            mean=Similarity(
                bit=float(np.mean(bit_sims)),
                logit=float(np.mean(logit_sims)),
                best=float(np.mean(best_sims)),
            ),
            std=Similarity(
                bit=float(np.std(bit_sims)),
                logit=float(np.std(logit_sims)),
                best=float(np.std(best_sims)),
            ),
            n_samples=len(effects),
            samples=samples,
        )
    return stats, all_sims
