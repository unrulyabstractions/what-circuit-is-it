"""Observational analysis functions (vectorized + precomputable across subcircuits).

Tests how well subcircuit matches gate_model when both receive the SAME perturbed input.
We compare:
  1. Both outputs to ground truth (accuracy)
  2. Subcircuit output to gate_model output (agreement + MSE)
"""

from dataclasses import dataclass

import torch

from src.math import logits_to_binary
from src.model import MLP
from src.schemas import (
    NoiseRobustnessMetrics,
    ObservationalMetrics,
    ObservationalSample,
    OutOfDistributionMetrics,
    SampleType,
    Similarity,
)

from .perturbations import (
    GROUND_TRUTH,
    _generate_noise_samples,
    _generate_ood_add_samples,
    _generate_ood_bimodal_samples,
    _generate_ood_multiply_samples,
    _generate_ood_subtract_samples,
    generate_noise_batch,
    generate_ood_batch,
    make_canonical_base_inputs,
)


@dataclass
class _PreparedSplit:
    perturbed: torch.Tensor  # [N, d] on device
    bases: torch.Tensor  # [N, d] on CPU
    mags: torch.Tensor  # [N] on CPU
    sample_types: list[str]
    gt_bits: torch.Tensor  # [N] float 0/1 on device
    inv_mask: torch.Tensor  # [N] bool (True for BIMODAL_INV) on device
    gate_outputs: torch.Tensor  # [N] on device
    gate_bits: torch.Tensor  # [N] float 0/1 (with BIMODAL_INV flipped) on device
    gate_acts_cpu: list[torch.Tensor] | None


@dataclass
class PrecomputedObservationalBatch:
    """Shared perturbed inputs and full-model predictions reused across all subcircuits."""

    noise: _PreparedSplit
    ood: _PreparedSplit
    n_inputs: int


def _prepare_split(
    full_model: MLP,
    perturbed: torch.Tensor,
    bases: torch.Tensor,
    mags: torch.Tensor,
    sample_types: list[str],
    device: str,
    ground_truth_fn=None,
    store_activations: bool = True,
) -> _PreparedSplit:
    perturbed_dev = perturbed.to(device)
    bases_cpu = bases.detach().cpu()

    if ground_truth_fn is not None:
        gt_vals = [float(ground_truth_fn(bases_cpu[i])) for i in range(bases_cpu.shape[0])]
    else:
        gt_vals = [
            GROUND_TRUTH.get(tuple(int(v) for v in bases_cpu[i].tolist()), 0.0)
            for i in range(bases_cpu.shape[0])
        ]
    gt_bits = torch.tensor(gt_vals, dtype=torch.float32, device=device)
    inv_mask = torch.tensor(
        [st == SampleType.BIMODAL_INV for st in sample_types],
        dtype=torch.bool,
        device=device,
    )

    with torch.inference_mode():
        if store_activations:
            gate_acts = full_model(perturbed_dev, return_activations=True)
            gate_outputs = gate_acts[-1].view(-1)
            gate_acts_cpu = [a.cpu() for a in gate_acts]
        else:
            gate_outputs = full_model(perturbed_dev).view(-1)
            gate_acts_cpu = None

    gate_bits = logits_to_binary(gate_outputs)
    gate_bits = torch.where(inv_mask, 1.0 - gate_bits, gate_bits)

    return _PreparedSplit(
        perturbed=perturbed_dev,
        bases=bases_cpu,
        mags=mags.detach().cpu(),
        sample_types=sample_types,
        gt_bits=gt_bits,
        inv_mask=inv_mask,
        gate_outputs=gate_outputs,
        gate_bits=gate_bits,
        gate_acts_cpu=gate_acts_cpu,
    )


def precompute_observational_batch(
    full_model: MLP,
    n_samples_per_base: int = 200,
    device: str = "cpu",
    n_inputs: int | None = None,
    ground_truth_fn=None,
    store_activations: bool = True,
) -> PrecomputedObservationalBatch:
    """Generate vectorized noise + OOD batches and evaluate `full_model` ONCE per gate."""
    if n_inputs is None:
        n_inputs = full_model.layers[0][0].in_features

    base_inputs = make_canonical_base_inputs(n_inputs, device=device)
    n_per_type = max(1, n_samples_per_base // 4)

    noise_p, noise_b, noise_m, noise_t = generate_noise_batch(base_inputs, n_samples_per_base)
    ood_p, ood_b, ood_m, ood_t = generate_ood_batch(base_inputs, n_per_type)

    noise_split = _prepare_split(
        full_model, noise_p, noise_b, noise_m, noise_t, device, ground_truth_fn, store_activations
    )
    ood_split = _prepare_split(
        full_model, ood_p, ood_b, ood_m, ood_t, device, ground_truth_fn, store_activations
    )
    return PrecomputedObservationalBatch(noise=noise_split, ood=ood_split, n_inputs=n_inputs)


def _eval_split_fast(
    subcircuit: MLP,
    split: _PreparedSplit,
    store_activations: bool = True,
):
    """Evaluate subcircuit on a prepared split; return vectorized stats + optional samples."""
    with torch.inference_mode():
        if store_activations:
            sc_acts = subcircuit(split.perturbed, return_activations=True)
            sc_outputs = sc_acts[-1].view(-1)
            sc_acts_cpu = [a.cpu() for a in sc_acts]
        else:
            sc_outputs = subcircuit(split.perturbed).view(-1)
            sc_acts_cpu = None

    sc_bits = logits_to_binary(sc_outputs)
    sc_bits = torch.where(split.inv_mask, 1.0 - sc_bits, sc_bits)

    gate_correct_t = split.gate_bits == split.gt_bits
    sc_correct_t = sc_bits == split.gt_bits
    agree_t = split.gate_bits == sc_bits
    mse_t = (split.gate_outputs - sc_outputs).pow(2)

    n = int(split.perturbed.shape[0])
    gate_acc = float(gate_correct_t.float().mean().item()) if n else 0.0
    sc_acc = float(sc_correct_t.float().mean().item()) if n else 0.0
    agree_bit = float(agree_t.float().mean().item()) if n else 0.0
    mean_mse = float(mse_t.mean().item()) if n else 0.0

    # Per-type agreements (vectorized over CPU bool list)
    agree_list = agree_t.cpu().tolist()
    type_hits: dict[str, list[int]] = {}
    for st, ok in zip(split.sample_types, agree_list):
        if st not in type_hits:
            type_hits[st] = [0, 0]
        type_hits[st][0] += int(ok)
        type_hits[st][1] += 1

    samples: list[ObservationalSample] = []
    if store_activations and split.gate_acts_cpu is not None and sc_acts_cpu is not None:
        perturbed_cpu = split.perturbed.detach().cpu()
        gate_out_list = split.gate_outputs.cpu().tolist()
        sc_out_list = sc_outputs.cpu().tolist()
        gt_list = split.gt_bits.cpu().tolist()
        gate_corr_list = gate_correct_t.cpu().tolist()
        sc_corr_list = sc_correct_t.cpu().tolist()
        mse_list = mse_t.cpu().tolist()
        mag_list = split.mags.tolist()
        for i in range(n):
            ok = bool(agree_list[i])
            samples.append(
                ObservationalSample(
                    input_values=perturbed_cpu[i],
                    base_input=split.bases[i],
                    noise_magnitude=float(mag_list[i]),
                    ground_truth=float(gt_list[i]),
                    gate_output=float(gate_out_list[i]),
                    subcircuit_output=float(sc_out_list[i]),
                    gate_correct=bool(gate_corr_list[i]),
                    subcircuit_correct=bool(sc_corr_list[i]),
                    agreement_bit=ok,
                    agreement_best=ok,
                    mse=float(mse_list[i]),
                    sample_type=split.sample_types[i],
                    gate_activations=[a[i] for a in split.gate_acts_cpu],
                    subcircuit_activations=[a[i] for a in sc_acts_cpu],
                )
            )

    return n, gate_acc, sc_acc, agree_bit, mean_mse, type_hits, samples


def _evaluate_samples(
    gate_model: MLP,
    subcircuit: MLP,
    samples: list[tuple[torch.Tensor, torch.Tensor, float, str]],
    device: str,
    ground_truth_fn=None,
) -> list[ObservationalSample]:
    """Backwards-compatible sample-list evaluator."""
    if not samples:
        return []
    perturbed = torch.stack([s[0] for s in samples])
    bases = torch.stack([s[1] for s in samples])
    mags = torch.tensor([s[2] for s in samples], dtype=torch.float32)
    types = [s[3] for s in samples]
    split = _prepare_split(
        gate_model, perturbed, bases, mags, types, device, ground_truth_fn, store_activations=True
    )
    _, _, _, _, _, _, out_samples = _eval_split_fast(subcircuit, split, store_activations=True)
    return out_samples


def calculate_observational_metrics(
    subcircuit: MLP,
    full_model: MLP,
    n_samples_per_base: int = 100,
    device: str = "cpu",
    n_inputs: int = None,
    precomputed: PrecomputedObservationalBatch | None = None,
    store_activations: bool = True,
) -> ObservationalMetrics:
    """Calculate observational metrics by perturbing gate_model and subcircuit identically.

    Pass `precomputed` (from `precompute_observational_batch`) to reuse the same
    perturbation batch and full-model activations across all subcircuits of a gate.
    """
    if precomputed is None:
        precomputed = precompute_observational_batch(
            full_model=full_model,
            n_samples_per_base=n_samples_per_base,
            device=device,
            n_inputs=n_inputs,
            store_activations=store_activations,
        )

    n_noise, noise_gate_acc, noise_sc_acc, noise_agree, noise_mse, _, noise_samples = (
        _eval_split_fast(subcircuit, precomputed.noise, store_activations=store_activations)
    )
    n_ood, ood_gate_acc, ood_sc_acc, ood_agree, ood_mse, ood_type_hits, ood_samples = (
        _eval_split_fast(subcircuit, precomputed.ood, store_activations=store_activations)
    )

    overall = (noise_agree + ood_agree) / 2.0

    noise_metrics = NoiseRobustnessMetrics(
        samples=noise_samples,
        gate_accuracy=noise_gate_acc,
        subcircuit_accuracy=noise_sc_acc,
        similarity=Similarity(
            bit=noise_agree,
            logit=1.0 - noise_mse,
            best=noise_agree,
        ),
        n_samples=n_noise,
    )

    def _type_stat(st: SampleType) -> tuple[float, int]:
        hits, cnt = ood_type_hits.get(st, [0, 0])
        return (hits / cnt if cnt > 0 else 0.0), cnt

    mult_pos_agree, mult_pos_n = _type_stat(SampleType.MULTIPLY_POSITIVE)
    mult_neg_agree, mult_neg_n = _type_stat(SampleType.MULTIPLY_NEGATIVE)
    add_agree, add_n = _type_stat(SampleType.ADD)
    sub_agree, sub_n = _type_stat(SampleType.SUBTRACT)
    bimodal_agree, bimodal_n = _type_stat(SampleType.BIMODAL)
    bimodal_inv_agree, bimodal_inv_n = _type_stat(SampleType.BIMODAL_INV)

    ood_metrics = OutOfDistributionMetrics(
        samples=ood_samples,
        gate_accuracy=ood_gate_acc,
        subcircuit_accuracy=ood_sc_acc,
        similarity=Similarity(
            bit=ood_agree,
            logit=1.0 - ood_mse,
            best=ood_agree,
        ),
        multiply_positive_agreement=mult_pos_agree,
        multiply_positive_n_samples=mult_pos_n,
        multiply_negative_agreement=mult_neg_agree,
        multiply_negative_n_samples=mult_neg_n,
        add_agreement=add_agree,
        add_n_samples=add_n,
        subtract_agreement=sub_agree,
        subtract_n_samples=sub_n,
        bimodal_agreement=bimodal_agree,
        bimodal_n_samples=bimodal_n,
        bimodal_inv_agreement=bimodal_inv_agree,
        bimodal_inv_n_samples=bimodal_inv_n,
    )

    return ObservationalMetrics(
        noise=noise_metrics,
        ood=ood_metrics,
        overall_observational=float(overall),
    )
