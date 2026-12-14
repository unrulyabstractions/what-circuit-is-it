"""
Batched evaluation of subcircuits using GPU parallelism.

Instead of running each subcircuit separately, we:
1. Run the full model once to get activations
2. Apply all circuit masks in parallel using batched tensor ops

Large batches are automatically chunked to avoid OOM errors.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from src.experiment_config import MIN_NON_SUBSET
from src.infra import profile_fn
from src.math import (
    calculate_best_match_rate_batched,
    calculate_logit_similarity_batched,
    calculate_match_rate_batched,
    logits_to_binary,
)

from .circuit import enumerate_edge_variants

if TYPE_CHECKING:
    from src.model import MLP

    from .circuit import Circuit

# Default max circuits per batch to avoid OOM
# 64 is very conservative for CPU; can be increased for GPU with more memory
DEFAULT_MAX_BATCH_SIZE = 128

# =============================================================================
# Memory estimation and adaptive batch sizing
# =============================================================================


def estimate_memory_per_circuit(
    batch_size: int,
    hidden_size: int,
    n_layers: int,
    bytes_per_element: int = 4,
    safety_factor: float = 2.0,
) -> int:
    """
    Estimate memory usage per circuit during batched evaluation.

    Args:
        batch_size: Number of input samples
        hidden_size: Maximum hidden layer size
        n_layers: Number of layers in the model
        bytes_per_element: Bytes per tensor element (4 for float32)
        safety_factor: Multiplier for conservative estimation

    Returns:
        Estimated bytes per circuit
    """
    # Memory for masks + activations + intermediate results
    # mask: [out, in] per layer, activation: [batch, hidden] per layer
    return int(batch_size * hidden_size * bytes_per_element * n_layers * safety_factor)


def calculate_adaptive_batch_size(
    bytes_per_circuit: int,
    max_memory_gb: float,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    min_batch_size: int = 1,
) -> int:
    """
    Calculate batch size to stay within memory budget.

    Args:
        bytes_per_circuit: Estimated memory per circuit
        max_memory_gb: Target maximum memory usage in GB
        max_batch_size: Upper bound on batch size
        min_batch_size: Lower bound on batch size

    Returns:
        Adaptive batch size within [min_batch_size, max_batch_size]
    """
    max_bytes = max_memory_gb * 1e9
    max_circuits_in_memory = int(max_bytes / bytes_per_circuit)
    return max(min_batch_size, min(max_batch_size, max_circuits_in_memory))


# =============================================================================
# Chunking utilities
# =============================================================================


def chunked_indices(
    total: int,
    chunk_size: int,
) -> Iterator[tuple[int, int]]:
    """
    Generate (start, end) index pairs for chunking.

    Args:
        total: Total number of items
        chunk_size: Size of each chunk

    Yields:
        (start_idx, end_idx) tuples
    """
    for start in range(0, total, chunk_size):
        yield start, min(start + chunk_size, total)


# =============================================================================
# Model weight extraction
# =============================================================================


def _get_model_weights(
    model: "MLP",
    device: str,
    gate_idx: int = 0,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """
    Extract model weights and biases, sliced for a specific gate.

    Args:
        model: The neural network model
        device: Target device
        gate_idx: Which output gate to slice for multi-gate models

    Returns:
        Tuple of (weights, biases) lists
    """
    weights = [layer[0].weight.to(device) for layer in model.layers]
    biases = [layer[0].bias.to(device) for layer in model.layers]

    # For multi-gate models, slice last layer to single output
    if model.output_size > 1:
        weights[-1] = weights[-1][gate_idx : gate_idx + 1, :]
        biases[-1] = biases[-1][gate_idx : gate_idx + 1]

    return weights, biases


# =============================================================================
# Subcircuit evaluation
# =============================================================================


def _get_activation_fn(activation: str):
    """Get the functional activation from name."""
    if activation == "leaky_relu":
        return torch.nn.functional.leaky_relu
    elif activation == "relu":
        return torch.nn.functional.relu
    elif activation == "tanh":
        return torch.tanh
    elif activation == "sigmoid":
        return torch.sigmoid
    else:
        return torch.nn.functional.relu  # Default fallback


def _evaluate_subcircuits_chunk(
    x: torch.Tensor,  # [n_samples, input_size]
    weights: list[torch.Tensor],  # each [out, in]
    biases: list[torch.Tensor],  # each [out]
    layer_masks_list: list[torch.Tensor],  # each [n_circuits, out, in]
    activation: str = "leaky_relu",  # Activation function name
) -> torch.Tensor:  # [n_circuits, n_samples, 1]
    """
    Evaluate a chunk of subcircuits (internal helper).

    Args:
        x: Input tensor [n_samples, input_size]
        weights: List of weight tensors per layer
        biases: List of bias tensors per layer
        layer_masks_list: List of mask tensors [n_circuits, out, in] per layer
        activation: Name of activation function to use

    Returns:
        Tensor [n_circuits, n_samples, 1]
    """
    n_circuits = layer_masks_list[0].shape[0]
    act_fn = _get_activation_fn(activation)

    h = x.unsqueeze(0).expand(n_circuits, -1, -1)  # [n_circuits, n_samples, input_size]

    for layer_idx in range(len(weights)):
        W = weights[layer_idx]  # [out, in]
        b = biases[layer_idx]  # [out]
        layer_masks = layer_masks_list[layer_idx]  # [n_circuits, out, in]

        W_masked = W.unsqueeze(0) * layer_masks  # [n_circuits, out, in]
        h = torch.bmm(h, W_masked.transpose(1, 2)) + b  # [n_circuits, n_samples, out]

        if layer_idx < len(weights) - 1:
            h = act_fn(h)  # [n_circuits, n_samples, hidden]

    return h  # [n_circuits, n_samples, 1]


def batch_evaluate_subcircuits(
    model: "MLP",
    circuits: list["Circuit"],
    x: torch.Tensor,
    gate_idx: int = 0,
    precomputed_masks: list[torch.Tensor] | None = None,
    eval_device: str | None = None,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
) -> torch.Tensor:
    """
    Evaluate all subcircuits, chunking if necessary to avoid OOM.

    Args:
        model: The full trained model
        circuits: List of Circuit objects to evaluate
        x: Input tensor [batch, input_size]
        gate_idx: Which output gate to evaluate (for multi-gate models)
        precomputed_masks: Optional pre-stacked masks per layer (from precompute_circuit_masks)
        eval_device: Device to run evaluation on (defaults to model.device).
        max_batch_size: Maximum circuits per batch to avoid OOM errors.

    Returns:
        Tensor of shape [n_circuits, batch, 1] with predictions for each circuit
    """
    device = eval_device if eval_device is not None else model.device
    n_circuits = len(circuits)
    n_layers = len(model.layers)
    activation = model.activation  # Get activation from model

    # Ensure input is on correct device
    if x.device.type != device:
        x = x.to(device)

    # Run batched forward pass with masked weights
    with torch.inference_mode():
        weights, biases = _get_model_weights(model, device, gate_idx)

        # If precomputed masks provided, use them
        if precomputed_masks is not None:
            layer_masks_list = precomputed_masks
            if layer_masks_list[0].device.type != device:
                layer_masks_list = [m.to(device) for m in layer_masks_list]

            # If small enough, process in one batch
            if n_circuits <= max_batch_size:
                return _evaluate_subcircuits_chunk(x, weights, biases, layer_masks_list, activation)

            # Chunk the precomputed masks
            results = []
            for start_idx, end_idx in chunked_indices(n_circuits, max_batch_size):
                chunk_masks = [m[start_idx:end_idx] for m in layer_masks_list]
                chunk_result = _evaluate_subcircuits_chunk(
                    x, weights, biases, chunk_masks, activation
                )
                results.append(chunk_result)
            return torch.cat(results, dim=0)

        # No precomputed masks - compute per-chunk to avoid OOM on large circuit lists
        # This is crucial for edge variant evaluation with millions of circuits
        if n_circuits <= max_batch_size:
            # Small enough to compute all masks at once
            layer_masks_list = precompute_circuit_masks(
                circuits, n_layers, gate_idx, device
            )
            return _evaluate_subcircuits_chunk(x, weights, biases, layer_masks_list, activation)

        # Large circuit list - compute masks incrementally per chunk
        results = []
        for start_idx, end_idx in chunked_indices(n_circuits, max_batch_size):
            chunk_circuits = circuits[start_idx:end_idx]

            # Compute masks only for this chunk
            chunk_masks = precompute_circuit_masks(
                chunk_circuits, n_layers, gate_idx, device
            )

            # Evaluate chunk
            chunk_result = _evaluate_subcircuits_chunk(x, weights, biases, chunk_masks, activation)
            results.append(chunk_result.cpu())  # Move to CPU to free GPU memory

            # Explicitly delete chunk masks to free memory
            del chunk_masks

        # Concatenate all chunks (on CPU, then move back if needed)
        result = torch.cat(results, dim=0)
        if device != "cpu":
            result = result.to(device)
        return result


# =============================================================================
# Mask computation
# =============================================================================


def precompute_circuit_masks_base(
    circuits: list["Circuit"],
    n_layers: int,
    device: str = "cpu",
) -> list[torch.Tensor]:
    """
    Pre-compute and stack all circuit edge masks WITHOUT output slicing.

    This is the optimized version that computes masks once for all gates.
    Use adapt_masks_for_gate to slice for a specific gate.

    Args:
        circuits: List of Circuit objects
        n_layers: Number of layers in the model
        device: Target device

    Returns:
        List of tensors, one per layer, each of shape [n_circuits, out, in]
    """
    # Build numpy arrays first (fast), then convert to tensor once
    layer_masks_np = [[] for _ in range(n_layers)]

    for circuit in circuits:
        for layer_idx, mask in enumerate(circuit.edge_masks):
            layer_masks_np[layer_idx].append(mask)

    # Stack and convert to tensors on device
    layer_masks_list = []
    for layer_idx in range(n_layers):
        stacked = np.stack(layer_masks_np[layer_idx])
        tensor = torch.tensor(stacked, dtype=torch.float32, device=device)
        layer_masks_list.append(tensor)

    return layer_masks_list


def adapt_masks_for_gate(
    base_masks: list[torch.Tensor],
    gate_idx: int,
    output_size: int,
    gate_n_inputs: int | None = None,
) -> list[torch.Tensor]:
    """
    Adapt base masks for a specific gate by slicing the last layer and masking unused inputs.

    This is a cheap operation (just slicing) compared to recomputing all masks.

    When gates have different n_inputs (e.g., XOR uses 2 inputs, MAJORITY uses 3),
    this function masks out the unused input columns in the first layer edge mask
    to ensure consistent comparison across gates.

    Args:
        base_masks: Pre-computed masks from precompute_circuit_masks_base
        gate_idx: Which output gate to slice
        output_size: Total number of output gates
        gate_n_inputs: Number of inputs this gate uses (if less than max_n_inputs,
            unused input columns in first layer are masked out)

    Returns:
        List of tensors with last layer sliced for gate_idx and unused inputs masked
    """
    result = list(base_masks)  # Shallow copy

    # Adapt output layer
    if output_size > 1:
        result[-1] = base_masks[-1][:, gate_idx : gate_idx + 1, :]

    # Adapt input layer for gates with fewer inputs than max_n_inputs
    if gate_n_inputs is not None:
        first_layer = result[0]  # Shape: [n_circuits, hidden_size, max_n_inputs]
        max_n_inputs = first_layer.shape[2]
        if gate_n_inputs < max_n_inputs:
            # Clone first layer and zero out unused input columns
            first_layer = first_layer.clone()
            first_layer[:, :, gate_n_inputs:] = 0
            result[0] = first_layer

    return result


def precompute_circuit_masks(
    circuits: list["Circuit"],
    n_layers: int,
    gate_idx: int = 0,
    device: str = "cpu",
) -> list[torch.Tensor]:
    """
    Pre-compute and stack all circuit edge masks for efficient batched evaluation.

    This function creates tensors on CPU first, stacks them, then moves to device
    in a single operation - much faster than creating many small device tensors.

    For multi-gate models, consider using precompute_circuit_masks_base once
    and adapt_masks_for_gate for each gate (more efficient).

    Args:
        circuits: List of Circuit objects
        n_layers: Number of layers in the model
        gate_idx: Which output gate (for slicing last layer)
        device: Target device

    Returns:
        List of tensors, one per layer, each of shape [n_circuits, out, in]
    """
    # Build numpy arrays first (fast), then convert to tensor once
    layer_masks_np = [[] for _ in range(n_layers)]

    for circuit in circuits:
        for layer_idx, mask in enumerate(circuit.edge_masks):
            # For last layer, slice to single output if multi-gate
            if layer_idx == n_layers - 1 and mask.shape[0] > 1:
                mask = mask[gate_idx : gate_idx + 1, :]
            layer_masks_np[layer_idx].append(mask)

    # Stack and convert to tensors on device
    layer_masks_list = []
    for layer_idx in range(n_layers):
        stacked = np.stack(layer_masks_np[layer_idx])
        tensor = torch.tensor(stacked, dtype=torch.float32, device=device)
        layer_masks_list.append(tensor)

    return layer_masks_list


# =============================================================================
# Metrics computation
# =============================================================================


def _compute_chunk_metrics(
    y_chunk: torch.Tensor,  # [n_circuits, n_samples, 1] - logits
    bit_target: torch.Tensor,  # [n_samples, 1] - binary ground truth
    bit_pred: torch.Tensor,  # [n_samples, 1] - binary model prediction
    y_pred: torch.Tensor,  # [n_samples, 1] - model logits
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # each [n_circuits]
    bit_chunk = logits_to_binary(y_chunk)  # [n_circuits, n_samples, 1]
    accuracies = calculate_match_rate_batched(bit_target, bit_chunk)  # [n_circuits]
    bit_sims = calculate_match_rate_batched(bit_pred, bit_chunk)  # [n_circuits]
    best_sims = calculate_best_match_rate_batched(y_pred, y_chunk)  # [n_circuits]
    logit_sims = calculate_logit_similarity_batched(y_pred, y_chunk)  # [n_circuits]
    return accuracies, logit_sims, bit_sims, best_sims


@profile_fn("Gate Metrics (Batched)")
def batch_compute_metrics(
    model: "MLP",
    circuits: list["Circuit"],
    x: torch.Tensor,
    y_target: torch.Tensor,
    y_pred: torch.Tensor,
    gate_idx: int = 0,
    precomputed_masks: list[torch.Tensor] | None = None,
    eval_device: str | None = None,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute accuracy, logit_similarity, bit_similarity, best_similarity for all circuits.

    Large circuit lists are automatically chunked to avoid OOM errors.
    Metrics are computed incrementally per chunk to avoid storing all outputs.

    Args:
        model: The full trained model
        circuits: List of circuits to evaluate
        x: Input tensor [batch, input_size]
        y_target: Ground truth [batch, 1]
        y_pred: Model predictions [batch, 1]
        gate_idx: Which output gate
        precomputed_masks: Optional pre-stacked masks (from precompute_circuit_masks)
        eval_device: Device to run evaluation on (defaults to model.device)
        max_batch_size: Maximum circuits per batch to avoid OOM errors.

    Returns:
        Tuple of (accuracies, logit_similarities, bit_similarities, best_similarities) arrays
    """
    device = eval_device if eval_device is not None else model.device
    n_circuits = len(circuits)
    n_layers = len(model.layers)

    # Ensure all inputs are on the same device
    if x.device.type != device:
        x = x.to(device)
    if y_target.device.type != device:
        y_target = y_target.to(device)
    if y_pred.device.type != device:
        y_pred = y_pred.to(device)

    # Precompute target values
    # y_target is already binary 0/1 (ground truth labels), y_pred is logits
    bit_target = y_target.float()  # [n_samples, 1] - already 0/1
    bit_pred = logits_to_binary(y_pred)  # [n_samples, 1] - threshold logits at 0

    # If small enough and precomputed masks available, use fast path
    if n_circuits <= max_batch_size:
        y_circuits = batch_evaluate_subcircuits(
            model,
            circuits,
            x,
            gate_idx,
            precomputed_masks=precomputed_masks,
            eval_device=device,
            max_batch_size=max_batch_size,
        )
        return _compute_chunk_metrics(y_circuits, bit_target, bit_pred, y_pred)

    # Large circuit list - compute metrics incrementally per chunk
    # This avoids storing all outputs at once
    all_accs = []
    all_logit_sims = []
    all_bit_sims = []
    all_best_sims = []

    activation = model.activation  # Get activation from model

    with torch.inference_mode():
        weights, biases = _get_model_weights(model, device, gate_idx)

        for start_idx, end_idx in chunked_indices(n_circuits, max_batch_size):
            chunk_circuits = circuits[start_idx:end_idx]

            # Compute masks for this chunk
            chunk_masks = precompute_circuit_masks(
                chunk_circuits, n_layers, gate_idx, device
            )

            # Evaluate chunk
            y_chunk = _evaluate_subcircuits_chunk(x, weights, biases, chunk_masks, activation)

            # Compute metrics for chunk
            accs, logit_sims, bit_sims, best_sims = _compute_chunk_metrics(
                y_chunk, bit_target, bit_pred, y_pred
            )

            all_accs.append(accs)
            all_logit_sims.append(logit_sims)
            all_bit_sims.append(bit_sims)
            all_best_sims.append(best_sims)

            # Free memory
            del chunk_masks, y_chunk

    return (
        np.concatenate(all_accs),
        np.concatenate(all_logit_sims),
        np.concatenate(all_bit_sims),
        np.concatenate(all_best_sims),
    )


def batch_compute_canonical_accuracy(
    model: "MLP",
    circuits: list["Circuit"],
    gate_idx: int = 0,
    n_inputs: int = 2,
    ground_truth_fn=None,
    eval_device: str | None = None,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    return_margins: bool = False,
):
    """
    Compute accuracy (and optionally minimum signed logit margin) on canonical inputs.

    Args:
        model: The full trained model
        circuits: List of circuits to evaluate
        gate_idx: Which output gate
        n_inputs: Number of input dimensions (determines canonical input count)
        ground_truth_fn: Function(input_tensor) -> expected_output (0 or 1)
        eval_device: Device to run evaluation on
        max_batch_size: Maximum circuits per batch
        return_margins: If True, return `(accuracies, min_margins)` where
            `min_margins[c] = min_x sign(g(x)) * logit_c(x)`.

    Returns:
        Array of accuracies (or tuple `(accuracies, min_margins)` if `return_margins=True`).
    """
    device = eval_device if eval_device is not None else model.device
    n_circuits = len(circuits)

    # Generate canonical inputs: all 2^n_inputs combinations
    canonical_x = []
    canonical_y = []
    for i in range(2**n_inputs):
        bits = [(i >> j) & 1 for j in range(n_inputs)]
        inp = torch.tensor([bits], dtype=torch.float32, device=device)
        canonical_x.append(inp)
        if ground_truth_fn is not None:
            canonical_y.append(ground_truth_fn(inp))
        else:
            canonical_y.append(0.0)  # Default if no ground truth

    x = torch.cat(canonical_x, dim=0)  # [4, n_inputs] for 2-input gates
    y_target = torch.tensor(canonical_y, dtype=torch.float32, device=device).unsqueeze(-1)  # [4, 1]

    # Evaluate all circuits on canonical inputs
    y_circuits = batch_evaluate_subcircuits(
        model,
        circuits,
        x,
        gate_idx,
        precomputed_masks=None,
        eval_device=device,
        max_batch_size=max_batch_size,
    )  # [n_circuits, 4, 1]

    # Compute accuracy: compare subcircuit binary output to ground truth
    bit_circuits = logits_to_binary(y_circuits)  # [n_circuits, 4, 1]
    bit_target = y_target.unsqueeze(0).expand(n_circuits, -1, -1)  # [n_circuits, 4, 1]

    # Accuracy per circuit
    matches = (bit_circuits == bit_target).float()  # [n_circuits, 4, 1]
    accuracies = matches.mean(dim=(1, 2)).cpu().numpy()  # [n_circuits]

    if return_margins:
        signs = torch.where(bit_target > 0.5, 1.0, -1.0)
        signed_margins = signs * y_circuits
        min_margins = signed_margins.amin(dim=(1, 2)).cpu().numpy()
        return accuracies, min_margins

    return accuracies


# =============================================================================
# Edge variant evaluation
# =============================================================================


@dataclass
class EdgeVariantResult:
    """Result for a single edge variant."""

    circuit: "Circuit"
    local_idx: int
    acc: float
    logit_sim: float
    bit_sim: float
    is_all_edges: bool = False  # True for the canonical all-edges variant


@dataclass
class EdgeVariantStats:
    """Statistics for edge variant evaluation of a node pattern."""

    top_variants: list[EdgeVariantResult]  # Top N variants sorted by quality
    worst_acc: float
    worst_bit_sim: float
    n_variants: int

    @property
    def best(self) -> EdgeVariantResult:
        """Get the best variant."""
        return self.top_variants[0] if self.top_variants else None


def _find_top_variants(
    edge_variants: list["Circuit"],
    accs: np.ndarray,
    bit_sims: np.ndarray,
    logit_sims: np.ndarray,
    start_idx: int,
    end_idx: int,
    min_variants: int = 1,
    max_variants: int = 1,
    min_non_subset: int = MIN_NON_SUBSET,
) -> EdgeVariantStats:
    """
    Find the top N edge variants in a range based on accuracy, bit similarity, and sparsity.

    The all-edges variant is always included as the canonical representation.
    Non-subset selection is applied only to pruned variants (excluding all-edges),
    since all pruned variants are subsets of the all-edges variant by definition.

    Args:
        edge_variants: List of edge variant circuits
        accs: Array of accuracies for all variants
        bit_sims: Array of bit similarities for all variants
        logit_sims: Array of logit similarities for all variants
        start_idx: Start index in the metrics arrays
        end_idx: End index in the metrics arrays
        min_variants: Minimum number of variants to return (if available)
        max_variants: Maximum number of top variants to return
        min_non_subset: Minimum number of non-subset variants to select (among pruned variants)

    Returns:
        EdgeVariantStats with top variants and worst metrics
    """
    n_variants = end_idx - start_idx

    # Precompute integer bitmasks & edge sparsities once (avoids O(V^2) numpy calls)
    total_edge_slots = sum(m.size for m in edge_variants[0].edge_masks) if edge_variants else 1
    edge_counts = [int(sum(m.sum() for m in c.edge_masks)) for c in edge_variants]
    edge_sparsities = [(total_edge_slots - cnt) / total_edge_slots for cnt in edge_counts]
    edge_bitmasks = []
    for c in edge_variants:
        bits = 0
        shift = 0
        for m in c.edge_masks:
            flat = m.reshape(-1)
            for v in flat:
                if v:
                    bits |= 1 << shift
                shift += 1
        edge_bitmasks.append(bits)

    # Find the all-edges variant (maximum edge count)
    all_edges_local_idx = int(np.argmax(edge_counts))
    all_edges_global_idx = start_idx + all_edges_local_idx

    # Build list of (score, global_idx, local_idx, is_all_edges) for sorting
    scored_variants = []
    scored_pruned = []  # Only non-all-edges variants
    for global_idx in range(start_idx, end_idx):
        local_idx = global_idx - start_idx
        is_all = (local_idx == all_edges_local_idx)
        score = (
            -bit_sims[global_idx],
            -accs[global_idx],
            -edge_sparsities[local_idx],
        )
        entry = (score, global_idx, local_idx, is_all)
        scored_variants.append(entry)
        if not is_all:
            scored_pruned.append(entry)

    # Sort by score (ascending, so best = lowest negated values = first)
    scored_variants.sort(key=lambda x: x[0])
    scored_pruned.sort(key=lambda x: x[0])

    def is_non_subset_idx(cand_idx: int, existing_indices: list[int]) -> bool:
        """O(1) bitwise check: no subset or superset edge relation with existing."""
        cb = edge_bitmasks[cand_idx]
        for oi in existing_indices:
            ob = edge_bitmasks[oi]
            if (cb & ob) == cb or (cb & ob) == ob:
                return False
        return True

    def count_subset_relations_among_pruned(local_idx: int) -> int:
        """Count how many other PRUNED variants this one has subset relations with."""
        cb = edge_bitmasks[local_idx]
        count = 0
        for other_local_idx, ob in enumerate(edge_bitmasks):
            if other_local_idx == local_idx or other_local_idx == all_edges_local_idx:
                continue
            inter = cb & ob
            if inter == cb or inter == ob:
                count += 1
        return count

    # Get top N variants (between min and max, respecting available count)
    # Note: all-edges is always included, so we need (min-1) pruned variants
    effective_min = max(1, min_variants)
    effective_max = max(effective_min, max_variants)

    # Always start with the all-edges variant
    all_edges_entry = (
        (-bit_sims[all_edges_global_idx], -accs[all_edges_global_idx], -edge_sparsities[all_edges_local_idx]),
        all_edges_global_idx,
        all_edges_local_idx,
        True,  # is_all_edges
    )

    # If we have pruned variants and need non-subset diversity among them
    if len(scored_pruned) >= 1 and min_non_subset > 1:
        # Score pruned variants by: (quality, -subset_relations) to prefer independent ones
        subset_counts = {sv[2]: count_subset_relations_among_pruned(sv[2]) for sv in scored_pruned[:effective_max * 2]}

        # Re-sort top candidates by (quality, independence)
        top_candidates = scored_pruned[:min(len(scored_pruned), effective_max * 2)]
        top_candidates.sort(key=lambda sv: (sv[0], subset_counts.get(sv[2], 0)))

        # First pass: select at least (min_non_subset - 1) non-subset pruned variants
        # (subtract 1 because all-edges is separate and always included)
        pruned_min_non_subset = min_non_subset - 1
        non_subset_indices: list[int] = []
        non_subset_variants = []

        for score, global_idx, local_idx, is_all in top_candidates:
            if len(non_subset_variants) >= pruned_min_non_subset:
                break

            if not non_subset_indices or is_non_subset_idx(local_idx, non_subset_indices):
                non_subset_indices.append(local_idx)
                non_subset_variants.append((score, global_idx, local_idx, is_all))

        # Warn (but don't crash) if we couldn't find enough non-subset pruned variants
        # This can legitimately happen if all pruned variants are nested
        if len(non_subset_variants) < pruned_min_non_subset and len(top_candidates) >= pruned_min_non_subset:
            print(f"  [EdgeVariants] Note: Found {len(non_subset_variants)} non-subset pruned variants (wanted {pruned_min_non_subset})")

        # Start with all-edges + non-subset pruned selections
        selected_variants = [all_edges_entry] + list(non_subset_variants)

        # Second pass: fill remaining slots from pruned variants
        if len(selected_variants) < effective_max:
            for score, global_idx, local_idx, is_all in scored_pruned:
                if any(sv[2] == local_idx for sv in selected_variants):
                    continue
                if len(selected_variants) >= effective_max:
                    break

                # Check if this circuit would bridge non-subset selections
                cb = edge_bitmasks[local_idx]
                superset_count = sum(
                    1 for nsi in non_subset_indices if (cb & edge_bitmasks[nsi]) == edge_bitmasks[nsi]
                )

                # Only add if it's not a superset of multiple non-subset circuits
                if superset_count <= 1:
                    selected_variants.append((score, global_idx, local_idx, is_all))

        scored_variants_to_use = selected_variants
    else:
        # Simple case: all-edges + top pruned variants
        top_n = min(effective_max - 1, len(scored_pruned))  # -1 for all-edges
        top_n = max(top_n, 0)
        scored_variants_to_use = [all_edges_entry] + scored_pruned[:top_n]

    # Build result
    top_variants = []
    for score, global_idx, local_idx, is_all in scored_variants_to_use:
        top_variants.append(EdgeVariantResult(
            circuit=edge_variants[local_idx],
            local_idx=local_idx,
            acc=float(accs[global_idx]),
            logit_sim=float(logit_sims[global_idx]),
            bit_sim=float(bit_sims[global_idx]),
            is_all_edges=is_all,
        ))

    # Get worst variant (last in original sorted list)
    _, worst_global_idx, _, _ = scored_variants[-1]

    return EdgeVariantStats(
        top_variants=top_variants,
        worst_acc=float(accs[worst_global_idx]),
        worst_bit_sim=float(bit_sims[worst_global_idx]),
        n_variants=n_variants,
    )


@profile_fn("Edge Variants")
def batch_evaluate_edge_variants(
    model: "MLP",
    base_circuits: list["Circuit"],
    x: torch.Tensor,
    y_target: torch.Tensor,
    y_pred: torch.Tensor,
    gate_idx: int = 0,
    eval_device: str | None = None,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    max_memory_gb: float = 16.0,
    min_edge_variations: int = 1,
    max_edge_variations: int = 1,
    allow_bias_only: bool = False,
    max_exhaustive_edges: int = 10000,
) -> list[tuple[int, list[EdgeVariantResult], EdgeVariantStats]]:
    """
    For each node pattern, enumerate edge variants and find the top N.

    This function explores edge configurations for promising node patterns.
    It returns the top edge configurations for each input circuit.

    Args:
        model: The full trained model
        base_circuits: List of circuits with good node patterns (from filter_subcircuits)
        x: Input tensor [batch, input_size]
        y_target: Ground truth [batch, 1]
        y_pred: Model predictions [batch, 1]
        gate_idx: Which output gate
        eval_device: Device for evaluation
        max_batch_size: Maximum circuits per batch to avoid OOM errors.
        max_memory_gb: Target max memory usage in GB. Batch size adapts to stay under this.
        min_edge_variations: Minimum number of edge variants to return per node pattern.
        max_edge_variations: Maximum number of top edge variants to return per node pattern.

    Returns:
        List of (original_idx, top_variants, stats) for each input circuit.
        Each top_variants is a list of EdgeVariantResult with the best edge configurations.
    """
    device = eval_device if eval_device is not None else model.device

    from src.circuit.scalable_search import count_edge_variants, prune_edges_greedy_acdc

    # Collect all edge variants with their source indices
    all_variants = []  # List of (orig_idx, variant_idx_in_orig, circuit)
    variant_ranges = []  # (start, end) for each original circuit

    for orig_idx, base_circuit in enumerate(base_circuits):
        n_possible = count_edge_variants(
            base_circuit.node_masks, allow_bias_only=allow_bias_only
        )
        if n_possible <= max_exhaustive_edges:
            edge_variants = enumerate_edge_variants(
                base_circuit, allow_bias_only=allow_bias_only
            )
        else:
            # Too many combinations for Cartesian enumeration (e.g. w>=4, d>=2 dense mask):
            # fall back to attribution-guided multi-restart greedy backward edge pruning.
            edge_variants = prune_edges_greedy_acdc(
                model=model,
                base_circuit=base_circuit,
                x_canonical=x[: min(len(x), 64)],
                y_canonical=y_target[: min(len(y_target), 64)],
                gate_idx=gate_idx,
                allow_bias_only=allow_bias_only,
                n_restarts=max(8, max_edge_variations * 3),
                seed=orig_idx,
            )
        start = len(all_variants)
        for var_idx, variant in enumerate(edge_variants):
            all_variants.append((orig_idx, var_idx, variant))
        end = len(all_variants)
        variant_ranges.append((start, end, edge_variants))

    if not all_variants:
        # No variants at all
        return [(i, c, 0.0, 0.0, 0.0) for i, c in enumerate(base_circuits)]

    # Extract just the circuits for batch evaluation
    circuits_to_eval = [v[2] for v in all_variants]
    n_variants = len(circuits_to_eval)

    # Estimate memory and adapt batch size
    sample_circuit = circuits_to_eval[0]
    hidden_size = max(mask.shape[0] for mask in sample_circuit.edge_masks)
    n_layers = len(sample_circuit.edge_masks)

    bytes_per_circuit = estimate_memory_per_circuit(
        batch_size=x.shape[0],
        hidden_size=hidden_size,
        n_layers=n_layers,
    )
    adaptive_batch_size = calculate_adaptive_batch_size(
        bytes_per_circuit=bytes_per_circuit,
        max_memory_gb=max_memory_gb,
        max_batch_size=max_batch_size,
    )

    print(
        f"    [EdgeVariants] {len(base_circuits)} base -> {n_variants} variants, batch_size={adaptive_batch_size} (est. {bytes_per_circuit / 1e6:.1f}MB/circuit)"
    )

    # Batch evaluate all variants at once (with adaptive chunking)
    accs, logit_sims, bit_sims, _ = batch_compute_metrics(
        model,
        circuits_to_eval,
        x,
        y_target,
        y_pred,
        gate_idx=gate_idx,
        eval_device=device,
        max_batch_size=adaptive_batch_size,
    )

    # Find top variants for each original circuit
    results = []
    print("    Edge Variant Results:")
    for orig_idx, (start, end, edge_variants) in enumerate(variant_ranges):
        if start == end:
            # No variants (shouldn't happen)
            empty_result = EdgeVariantResult(
                circuit=base_circuits[orig_idx],
                local_idx=0,
                acc=0.0,
                logit_sim=0.0,
                bit_sim=0.0,
            )
            empty_stats = EdgeVariantStats(
                top_variants=[empty_result],
                worst_acc=0.0,
                worst_bit_sim=0.0,
                n_variants=0,
            )
            results.append((orig_idx, [empty_result], empty_stats))
            continue

        stats = _find_top_variants(
            edge_variants, accs, bit_sims, logit_sims, start, end,
            min_variants=min_edge_variations,
            max_variants=max_edge_variations,
        )
        results.append((orig_idx, stats.top_variants, stats))

        # Log best vs worst for this subcircuit
        best = stats.best
        print(
            f"      Node #{orig_idx}: {stats.n_variants} edge variants, "
            f"keeping top {len(stats.top_variants)}  "
            f"best=(acc={best.acc:.2%}, sim={best.bit_sim:.2%})  "
            f"worst=(acc={stats.worst_acc:.2%}, sim={stats.worst_bit_sim:.2%})"
        )

    return results


def run_batched_node_interventions(*args, **kwargs):
    """Alias for batch_evaluate_subcircuits for compatibility."""
    return batch_evaluate_subcircuits(*args, **kwargs)
