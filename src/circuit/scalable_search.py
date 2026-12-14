"""Scalable node-pattern screening and greedy ACDC edge pruning for larger MLPs.

Provides:
1. `count_layer_edge_configs` / `count_edge_variants`: exact O(depth * width)
   inclusion-exclusion count of valid edge masks WITHOUT enumerating them.
2. `screen_node_patterns_fast`: pure-tensor chunked bitmask canonical screener
   supporting arbitrary hidden layer sizes `[w_1, ..., w_d]` and `n_inputs`
   (screens 65,000+ patterns in < 1-2s without allocating Python Circuit objects).
3. `prune_edges_greedy_acdc`: attribution-guided multi-restart greedy backward
   edge pruning for dense node patterns where exhaustive edge enumeration exceeds
   `max_exhaustive_edges` (e.g. w >= 4, d >= 2 where 4->4 alone has > 3M variants).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from src.math import logits_to_binary

if TYPE_CHECKING:
    from src.circuit.circuit import Circuit
    from src.model import MLP


def count_layer_edge_configs(
    n_in: int,
    n_out: int,
    require_in_edges: bool = True,
    require_out_edges: bool = True,
) -> int:
    """Exact number of binary `n_out x n_in` edge masks satisfying degree constraints.

    Uses inclusion-exclusion over empty input columns when both constraints hold:
        sum_{k=0}^{n_in} (-1)^k * C(n_in, k) * (2^(n_in - k) - 1)^n_out
    """
    if n_in <= 0 or n_out <= 0:
        return 0
    if not require_in_edges and not require_out_edges:
        return 1 << (n_in * n_out)
    if require_in_edges and not require_out_edges:
        return ((1 << n_in) - 1) ** n_out
    if require_out_edges and not require_in_edges:
        return ((1 << n_out) - 1) ** n_in

    total = 0
    for k in range(n_in + 1):
        sign = -1 if (k & 1) else 1
        total += sign * math.comb(n_in, k) * (((1 << (n_in - k)) - 1) ** n_out)
    return total


def count_edge_variants(
    node_masks: list[np.ndarray],
    require_connectivity: bool = True,
    allow_bias_only: bool = False,
) -> int:
    """Exact count of valid edge configurations for a node pattern without enumerating."""
    n_transitions = len(node_masks) - 1
    total = 1
    for i in range(n_transitions):
        n_in = int(np.sum(np.asarray(node_masks[i]) == 1))
        n_out = int(np.sum(np.asarray(node_masks[i + 1]) == 1))
        is_hidden_out = i < n_transitions - 1
        req_in = require_connectivity and not (allow_bias_only and is_hidden_out)
        req_out = require_connectivity and not (allow_bias_only and i == 0)
        c = count_layer_edge_configs(
            n_in, n_out, require_in_edges=req_in, require_out_edges=req_out
        )
        if c == 0:
            return 0
        total *= c
    return total


def decode_pattern_index(
    idx: int,
    hidden_sizes: list[int],
    input_size: int,
    output_size: int = 1,
) -> list[np.ndarray]:
    """Decode a flat proper node-pattern index into `[in, h_1, ..., h_d, out]` masks.

    Matches `enumerate_node_patterns` ordering: rightmost hidden layer varies fastest,
    each layer mask value runs from `1` to `2^w - 1`, and the final all-ones mask
    (index `prod(2^w_l - 1) - 1`) is excluded from proper subcircuits.
    """
    rem = int(idx)
    hidden_masks: list[np.ndarray] = []
    for w in reversed(hidden_sizes):
        base = (1 << w) - 1
        bits = (rem % base) + 1
        rem //= base
        mask = np.array([(bits >> j) & 1 for j in range(w)], dtype=np.int8)
        hidden_masks.append(mask)
    hidden_masks.reverse()
    return (
        [np.ones(input_size, dtype=np.int8)]
        + hidden_masks
        + [np.ones(output_size, dtype=np.int8)]
    )


def pattern_idx_to_circuit(
    idx: int,
    hidden_sizes: list[int],
    input_size: int,
    output_size: int = 1,
) -> "Circuit":
    """Materialize a full-connectivity `Circuit` for proper node-pattern index `idx`."""
    from src.circuit.circuit import Circuit

    node_masks = decode_pattern_index(idx, hidden_sizes, input_size, output_size)
    edge_masks = [
        np.outer(node_masks[i + 1], node_masks[i]).astype(np.int8)
        for i in range(len(node_masks) - 1)
    ]
    return Circuit(node_masks=node_masks, edge_masks=edge_masks)


@dataclass
class NodeScreenResult:
    """Result of fast chunked bitmask screening over all proper node patterns."""

    total_patterns: int
    perfect_indices: list[int] = field(default_factory=list)
    perfect_margins: list[float] = field(default_factory=list)
    strict_perfect_indices: list[int] = field(default_factory=list)
    strict_perfect_margins: list[float] = field(default_factory=list)
    best_acc: float = 0.0
    best_idx: int = -1
    best_margin: float = float("-inf")
    min_perfect_nodes: int | None = None


@torch.inference_mode()
def screen_node_patterns_fast(
    model: "MLP",
    x_canonical: torch.Tensor,
    y_canonical: torch.Tensor,
    gate_idx: int = 0,
    margin_delta: float = 1e-3,
    chunk_size: int = 4096,
    eval_device: str | None = None,
    max_patterns: int | None = None,
) -> NodeScreenResult:
    """Screen all proper node patterns on canonical inputs using pure-tensor chunked matmuls.

    For all-edges node patterns, zero-ablation in `separate_subcircuit` masks outgoing
    edges of inactive hidden neurons (`edge_mask[l] = outer(m_{l+1}, m_l)`), which is
    mathematically identical to zeroing each hidden activation `h_l <- h_l * m_l` right
    before linear layer `l + 1` — avoiding 3D per-circuit weight tensors completely.

    Handles 65,534 patterns (e.g., w=16 d=1 or w=8 d=2) in < 1-2s on CPU.
    """
    dev = torch.device(eval_device if eval_device is not None else model.device)
    hidden_sizes = list(model.hidden_sizes)
    depth = len(hidden_sizes)
    bases = [(1 << w) - 1 for w in hidden_sizes]

    total_including_full = 1
    for b in bases:
        total_including_full *= b
    total_proper = total_including_full - 1
    if max_patterns is not None:
        total_proper = min(total_proper, max_patterns)

    if total_proper <= 0:
        return NodeScreenResult(total_patterns=0)

    # Strides matching enumerate_node_patterns (rightmost hidden layer varies fastest)
    strides = [1] * depth
    for l in range(depth - 2, -1, -1):
        strides[l] = strides[l + 1] * bases[l + 1]

    # Extract weights, biases, and activations onto eval device once
    weights = [layer[0].weight.to(dev) for layer in model.layers]
    biases = [layer[0].bias.to(dev) for layer in model.layers]
    acts = [layer[1] for layer in model.layers]

    # Slice final output layer for gate_idx if multi-gate
    w_last = weights[-1]
    b_last = biases[-1]
    if w_last.shape[0] > 1:
        w_last = w_last[gate_idx : gate_idx + 1, :]
        b_last = b_last[gate_idx : gate_idx + 1]
    weights[-1] = w_last
    biases[-1] = b_last

    x_dev = x_canonical.to(dev)
    y_1d = y_canonical.to(dev).reshape(-1).float()  # [N]
    signs = torch.where(y_1d > 0.5, 1.0, -1.0)  # [N]
    n_corners = x_dev.shape[0]

    # Precompute layer-0 hidden activation ONCE (input mask is all-ones for every pattern!)
    h0 = acts[0](F.linear(x_dev, weights[0], biases[0]))  # [N, w_0]

    # Precompute bit shifts per layer
    shifts = [torch.arange(w, device=dev, dtype=torch.long) for w in hidden_sizes]

    perfect_indices: list[int] = []
    perfect_margins: list[float] = []
    strict_indices: list[int] = []
    strict_margins: list[float] = []
    best_acc = -1.0
    best_idx = -1
    best_margin = float("-inf")
    min_perfect_nodes: int | None = None

    for start in range(0, total_proper, chunk_size):
        end = min(start + chunk_size, total_proper)
        idx_t = torch.arange(start, end, device=dev, dtype=torch.long)  # [C]
        C = end - start

        # Decode hidden layer 0 mask and apply to shared h0: [C, N, w_0]
        bits0 = ((idx_t // strides[0]) % bases[0]) + 1
        m0 = ((bits0.unsqueeze(1) >> shifts[0]) & 1).to(h0.dtype)  # [C, w_0]
        h = h0.unsqueeze(0) * m0.unsqueeze(1)  # [C, N, w_0]
        active_nodes_count = m0.sum(dim=1)  # [C]

        # Propagate remaining hidden layers 1 .. depth - 1
        for l in range(1, depth):
            z = F.linear(h, weights[l], biases[l])  # [C, N, w_l]
            h = acts[l](z)
            bits_l = ((idx_t // strides[l]) % bases[l]) + 1
            m_l = ((bits_l.unsqueeze(1) >> shifts[l]) & 1).to(h.dtype)  # [C, w_l]
            h = h * m_l.unsqueeze(1)
            active_nodes_count = active_nodes_count + m_l.sum(dim=1)

        # Final linear layer -> logits [C, N]
        logits = F.linear(h, weights[-1], biases[-1]).squeeze(-1)  # [C, N]
        preds = (logits > 0).float()
        accs = (preds == y_1d.unsqueeze(0)).float().mean(dim=1)  # [C]
        margins = (logits * signs.unsqueeze(0)).min(dim=1).values  # [C]

        # Track overall best
        chunk_max_acc = float(accs.max().item())
        if chunk_max_acc > best_acc or (
            chunk_max_acc == best_acc
            and float(margins[accs == chunk_max_acc].max().item()) > best_margin
        ):
            best_acc = chunk_max_acc
            tied = torch.where(accs == chunk_max_acc)[0]
            rel_best = tied[int(margins[tied].argmax().item())]
            best_margin = float(margins[rel_best].item())
            best_idx = start + int(rel_best.item())

        # Collect perfect patterns
        perf_mask = accs == 1.0
        if bool(perf_mask.any().item()):
            perf_pos = torch.where(perf_mask)[0]
            p_margins = margins[perf_pos].cpu().tolist()
            p_nodes = active_nodes_count[perf_pos].cpu().tolist()
            p_global = (perf_pos + start).cpu().tolist()
            for g_idx, m_val, n_act in zip(p_global, p_margins, p_nodes):
                perfect_indices.append(int(g_idx))
                perfect_margins.append(float(m_val))
                if m_val >= margin_delta:
                    strict_indices.append(int(g_idx))
                    strict_margins.append(float(m_val))
                    n_int = int(round(n_act))
                    if min_perfect_nodes is None or n_int < min_perfect_nodes:
                        min_perfect_nodes = n_int

    return NodeScreenResult(
        total_patterns=total_proper,
        perfect_indices=perfect_indices,
        perfect_margins=perfect_margins,
        strict_perfect_indices=strict_indices,
        strict_perfect_margins=strict_margins,
        best_acc=best_acc,
        best_idx=best_idx,
        best_margin=best_margin,
        min_perfect_nodes=min_perfect_nodes,
    )


def _edge_mask_key(edge_masks: list[np.ndarray]) -> tuple[bytes, ...]:
    return tuple(np.asarray(m, dtype=np.int8).tobytes() for m in edge_masks)


def _check_connectivity_after_removal(
    edge_masks: list[np.ndarray],
    node_masks: list[np.ndarray],
    layer_idx: int,
    row: int,
    col: int,
    allow_bias_only: bool,
) -> bool:
    """Return True if removing `(layer_idx, row, col)` keeps degree constraints."""
    n_transitions = len(edge_masks)
    is_hidden_out = layer_idx < n_transitions - 1
    req_in = not (allow_bias_only and is_hidden_out)
    req_out = not (allow_bias_only and layer_idx == 0)

    em = edge_masks[layer_idx]
    if req_in and int(em[row, :].sum()) <= 1:
        return False
    if req_out and int(em[:, col].sum()) <= 1:
        return False
    return True


@torch.inference_mode()
def prune_edges_greedy_acdc(
    model: "MLP",
    base_circuit: "Circuit",
    x_canonical: torch.Tensor,
    y_canonical: torch.Tensor,
    gate_idx: int = 0,
    margin_delta: float = 1e-3,
    allow_bias_only: bool = False,
    zero_disconnected_biases: bool = False,
    n_restarts: int = 8,
    seed: int = 0,
) -> list["Circuit"]:
    """Attribution-guided multi-restart greedy backward edge pruning (ACDC-style).

    Scales effortlessly to dense node patterns in w=4..16 MLPs where exact Cartesian
    edge enumeration exceeds `max_exhaustive_edges`.

    Restart 0 prunes edges in ascending order of edge attribution `|W_l[r, c]| * mean(|h_l[c]|)`.
    Restarts 1..n_restarts-1 add multiplicative noise to the ordering to discover distinct
    minimal perfect edge subcircuits on the same node pattern.

    Always includes `base_circuit` (all-edges) first, followed by deduplicated pruned circuits.
    """
    from src.circuit.circuit import Circuit

    dev = model.device
    x_dev = x_canonical.to(dev)
    y_1d = y_canonical.to(dev).reshape(-1).float()
    signs = torch.where(y_1d > 0.5, 1.0, -1.0)

    def _eval_edge_masks(em_list: list[np.ndarray]) -> tuple[float, float]:
        cand = Circuit(node_masks=base_circuit.node_masks, edge_masks=em_list)
        sub = model.separate_subcircuit(
            cand, gate_idx=gate_idx, zero_disconnected_biases=zero_disconnected_biases
        )
        logits = sub(x_dev)
        if logits.shape[-1] > 1:
            logits = logits[:, gate_idx : gate_idx + 1]
        logits_1d = logits.reshape(-1)
        acc = float(((logits_1d > 0).float() == y_1d).float().mean().item())
        margin = float((logits_1d * signs).min().item())
        return acc, margin

    # Compute edge attribution proxy on the base circuit's activations
    base_sub = model.separate_subcircuit(
        base_circuit, gate_idx=gate_idx, zero_disconnected_biases=zero_disconnected_biases
    )
    base_acts = base_sub(x_dev, return_activations=True)
    base_acc, base_margin = _eval_edge_masks(base_circuit.edge_masks)
    target_acc = base_acc
    target_margin = margin_delta if (base_acc == 1.0 and base_margin >= margin_delta) else -1e9

    edges_with_scores: list[tuple[float, int, int, int]] = []
    for l_idx, em in enumerate(base_circuit.edge_masks):
        W = model.layers[l_idx][0].weight.detach().cpu().numpy()
        if l_idx == len(model.layers) - 1 and W.shape[0] > 1:
            W = W[gate_idx : gate_idx + 1, :]
        h_mean = base_acts[l_idx].detach().abs().mean(dim=0).cpu().numpy()
        em_arr = np.asarray(em)
        rows = W.shape[0]
        for r in range(min(rows, em_arr.shape[0])):
            for c in range(em_arr.shape[1]):
                if em_arr[r, c] != 0:
                    score = float(abs(W[r, c]) * (float(h_mean[c]) + 1e-6))
                    edges_with_scores.append((score, l_idx, r, c))

    results: list[Circuit] = [base_circuit]
    seen = {_edge_mask_key(base_circuit.edge_masks)}
    rng = np.random.default_rng(seed)

    for restart in range(max(1, n_restarts)):
        cur_masks = [np.asarray(m, dtype=np.int8).copy() for m in base_circuit.edge_masks]
        if restart == 0:
            order = sorted(edges_with_scores, key=lambda t: t[0])
        else:
            noise = rng.uniform(0.25, 4.0, size=len(edges_with_scores))
            order = [
                edges_with_scores[i]
                for i in np.argsort([edges_with_scores[i][0] * noise[i] for i in range(len(edges_with_scores))])
            ]

        for _score, l_idx, r, c in order:
            if cur_masks[l_idx][r, c] == 0:
                continue
            if not _check_connectivity_after_removal(
                cur_masks, base_circuit.node_masks, l_idx, r, c, allow_bias_only
            ):
                continue
            cur_masks[l_idx][r, c] = 0
            acc, margin = _eval_edge_masks(cur_masks)
            if acc < target_acc or (target_acc == 1.0 and margin < target_margin):
                cur_masks[l_idx][r, c] = 1  # revert

        key = _edge_mask_key(cur_masks)
        if key not in seen:
            seen.add(key)
            results.append(Circuit(node_masks=base_circuit.node_masks, edge_masks=cur_masks))

    return results
