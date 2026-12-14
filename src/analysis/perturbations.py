"""Data generation functions for robustness analysis (vectorized).

Generates noise and OOD samples for testing subcircuit behavior under perturbation.
"""

import itertools

import torch

from src.schemas import SampleType

# Ground truth for 2-input logic gates (XOR by default)
GROUND_TRUTH = {
    (0, 0): 0.0,
    (0, 1): 1.0,
    (1, 0): 1.0,
    (1, 1): 0.0,
}


def generate_noise_batch(
    base_inputs: torch.Tensor,
    n_samples_per_base: int = 100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """Vectorized Gaussian noise perturbation batch with L2 magnitude in [0.01, 0.50)."""
    n_base, d = base_inputs.shape
    total = n_base * n_samples_per_base
    device = base_inputs.device
    dtype = base_inputs.dtype

    bases = base_inputs.repeat_interleave(n_samples_per_base, dim=0)  # [total, d]
    target_mags = 0.01 + torch.rand((total, 1), device=device, dtype=dtype) * 0.49
    noise = torch.randn((total, d), device=device, dtype=dtype)
    norms = noise.norm(dim=1, keepdim=True) + 1e-8
    perturbed = bases + (noise / norms) * target_mags
    return perturbed, bases, target_mags.squeeze(1), [SampleType.NOISE] * total


def generate_ood_batch(
    base_inputs: torch.Tensor,
    n_per_type: int = 25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """Vectorized OOD perturbation batch (multiply pos/neg, add, subtract, bimodal)."""
    n_base, d = base_inputs.shape
    device = base_inputs.device
    dtype = base_inputs.dtype

    pert_parts: list[torch.Tensor] = []
    base_parts: list[torch.Tensor] = []
    mag_parts: list[torch.Tensor] = []
    type_list: list[str] = []

    # 1. Multiply (skip all-zeros base inputs)
    nonzero_mask = (base_inputs != 0.0).any(dim=1)
    nz_bases = base_inputs[nonzero_mask]
    if nz_bases.shape[0] > 0:
        n_pos = n_per_type // 2
        n_neg = n_per_type - n_pos
        if n_pos > 0:
            b_pos = nz_bases.repeat_interleave(n_pos, dim=0)
            s_pos = torch.pow(10.0, torch.rand((b_pos.shape[0], 1), device=device, dtype=dtype) * 2.0)
            pert_parts.append(b_pos * s_pos)
            base_parts.append(b_pos)
            mag_parts.append(s_pos.squeeze(1))
            type_list.extend([SampleType.MULTIPLY_POSITIVE] * b_pos.shape[0])
        if n_neg > 0:
            b_neg = nz_bases.repeat_interleave(n_neg, dim=0)
            s_neg = torch.pow(10.0, torch.rand((b_neg.shape[0], 1), device=device, dtype=dtype) * 2.0)
            pert_parts.append(b_neg * (-s_neg))
            base_parts.append(b_neg)
            mag_parts.append(s_neg.squeeze(1))
            type_list.extend([SampleType.MULTIPLY_NEGATIVE] * b_neg.shape[0])

    # 2. Add [2, 100]
    b_add = base_inputs.repeat_interleave(n_per_type, dim=0)
    v_add = 2.0 + torch.rand((b_add.shape[0], 1), device=device, dtype=dtype) * 98.0
    pert_parts.append(b_add + v_add)
    base_parts.append(b_add)
    mag_parts.append(v_add.squeeze(1))
    type_list.extend([SampleType.ADD] * b_add.shape[0])

    # 3. Subtract [2, 100]
    b_sub = base_inputs.repeat_interleave(n_per_type, dim=0)
    v_sub = 2.0 + torch.rand((b_sub.shape[0], 1), device=device, dtype=dtype) * 98.0
    pert_parts.append(b_sub - v_sub)
    base_parts.append(b_sub)
    mag_parts.append(v_sub.squeeze(1))
    type_list.extend([SampleType.SUBTRACT] * b_sub.shape[0])

    # 4. Bimodal (order-preserving and inverted)
    n_bi = n_per_type // 2
    n_bi_inv = n_per_type - n_bi
    if n_bi > 0:
        b_bi = base_inputs.repeat_interleave(n_bi, dim=0)
        pert_parts.append(2.0 * b_bi - 1.0)
        base_parts.append(b_bi)
        mag_parts.append(torch.ones(b_bi.shape[0], device=device, dtype=dtype))
        type_list.extend([SampleType.BIMODAL] * b_bi.shape[0])
    if n_bi_inv > 0:
        b_bi_inv = base_inputs.repeat_interleave(n_bi_inv, dim=0)
        pert_parts.append(1.0 - 2.0 * b_bi_inv)
        base_parts.append(b_bi_inv)
        mag_parts.append(torch.full((b_bi_inv.shape[0],), -1.0, device=device, dtype=dtype))
        type_list.extend([SampleType.BIMODAL_INV] * b_bi_inv.shape[0])

    return (
        torch.cat(pert_parts, dim=0),
        torch.cat(base_parts, dim=0),
        torch.cat(mag_parts, dim=0),
        type_list,
    )


def _to_tuples(
    perturbed: torch.Tensor,
    bases: torch.Tensor,
    mags: torch.Tensor,
    types: list[str],
) -> list[tuple[torch.Tensor, torch.Tensor, float, str]]:
    mags_list = mags.cpu().tolist()
    return [
        (perturbed[i], bases[i], float(mags_list[i]), types[i])
        for i in range(perturbed.shape[0])
    ]


def _generate_noise_samples(
    base_inputs: list[torch.Tensor], n_samples_per_base: int = 100
) -> list[tuple[torch.Tensor, torch.Tensor, float, str]]:
    """Generate noisy inputs with magnitude always < 0.5."""
    if not base_inputs or n_samples_per_base <= 0:
        return []
    stacked = torch.stack(base_inputs)
    return _to_tuples(*generate_noise_batch(stacked, n_samples_per_base))


def _generate_ood_multiply_samples(
    base_inputs: list[torch.Tensor], n_samples_per_base: int = 100
) -> list[tuple[torch.Tensor, torch.Tensor, float, str]]:
    """Generate OOD inputs via multiplicative scaling."""
    if not base_inputs or n_samples_per_base <= 0:
        return []
    stacked = torch.stack(base_inputs)
    nz = stacked[(stacked != 0.0).any(dim=1)]
    if nz.shape[0] == 0:
        return []
    n_pos = n_samples_per_base // 2
    n_neg = n_samples_per_base - n_pos
    parts_p, parts_b, parts_m, types = [], [], [], []
    if n_pos > 0:
        b = nz.repeat_interleave(n_pos, dim=0)
        s = torch.pow(10.0, torch.rand((b.shape[0], 1), device=b.device, dtype=b.dtype) * 2.0)
        parts_p.append(b * s)
        parts_b.append(b)
        parts_m.append(s.squeeze(1))
        types.extend([SampleType.MULTIPLY_POSITIVE] * b.shape[0])
    if n_neg > 0:
        b = nz.repeat_interleave(n_neg, dim=0)
        s = torch.pow(10.0, torch.rand((b.shape[0], 1), device=b.device, dtype=b.dtype) * 2.0)
        parts_p.append(b * (-s))
        parts_b.append(b)
        parts_m.append(s.squeeze(1))
        types.extend([SampleType.MULTIPLY_NEGATIVE] * b.shape[0])
    return _to_tuples(torch.cat(parts_p), torch.cat(parts_b), torch.cat(parts_m), types)


def _generate_ood_add_samples(
    base_inputs: list[torch.Tensor], n_samples_per_base: int = 100
) -> list[tuple[torch.Tensor, torch.Tensor, float, str]]:
    """Generate OOD inputs by adding large positive values in [2, 100]."""
    if not base_inputs or n_samples_per_base <= 0:
        return []
    b = torch.stack(base_inputs).repeat_interleave(n_samples_per_base, dim=0)
    v = 2.0 + torch.rand((b.shape[0], 1), device=b.device, dtype=b.dtype) * 98.0
    return _to_tuples(b + v, b, v.squeeze(1), [SampleType.ADD] * b.shape[0])


def _generate_ood_subtract_samples(
    base_inputs: list[torch.Tensor], n_samples_per_base: int = 100
) -> list[tuple[torch.Tensor, torch.Tensor, float, str]]:
    """Generate OOD inputs by subtracting large values in [2, 100]."""
    if not base_inputs or n_samples_per_base <= 0:
        return []
    b = torch.stack(base_inputs).repeat_interleave(n_samples_per_base, dim=0)
    v = 2.0 + torch.rand((b.shape[0], 1), device=b.device, dtype=b.dtype) * 98.0
    return _to_tuples(b - v, b, v.squeeze(1), [SampleType.SUBTRACT] * b.shape[0])


def _generate_ood_bimodal_samples(
    base_inputs: list[torch.Tensor], n_samples_per_base: int = 100
) -> list[tuple[torch.Tensor, torch.Tensor, float, str]]:
    """Generate OOD inputs by mapping [0,1] -> [-1,1] (order-preserving and inverted)."""
    if not base_inputs or n_samples_per_base <= 0:
        return []
    stacked = torch.stack(base_inputs)
    n_bi = n_samples_per_base // 2
    n_inv = n_samples_per_base - n_bi
    parts_p, parts_b, parts_m, types = [], [], [], []
    if n_bi > 0:
        b = stacked.repeat_interleave(n_bi, dim=0)
        parts_p.append(2.0 * b - 1.0)
        parts_b.append(b)
        parts_m.append(torch.ones(b.shape[0], device=b.device, dtype=b.dtype))
        types.extend([SampleType.BIMODAL] * b.shape[0])
    if n_inv > 0:
        b = stacked.repeat_interleave(n_inv, dim=0)
        parts_p.append(1.0 - 2.0 * b)
        parts_b.append(b)
        parts_m.append(torch.full((b.shape[0],), -1.0, device=b.device, dtype=b.dtype))
        types.extend([SampleType.BIMODAL_INV] * b.shape[0])
    return _to_tuples(torch.cat(parts_p), torch.cat(parts_b), torch.cat(parts_m), types)


def make_canonical_base_inputs(n_inputs: int, device: str = "cpu") -> torch.Tensor:
    """Return tensor [2^n_inputs, n_inputs] of all binary corner inputs."""
    rows = [list(bits) for bits in itertools.product([0.0, 1.0], repeat=n_inputs)]
    return torch.tensor(rows, dtype=torch.float32, device=device)
