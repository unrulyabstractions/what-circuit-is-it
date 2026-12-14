"""Subcircuit filtering and selection functions."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.experiment_config import MIN_NON_SUBSET

if TYPE_CHECKING:
    from src.circuit import Circuit, CircuitStructure
    from src.experiment_config import IdentifiabilityConstraints
    from src.schemas import SubcircuitMetrics


def _node_masks_key(circuit: "Circuit") -> tuple:
    """Convert node_masks to a hashable key for grouping by activation pattern."""
    return tuple(tuple(m.tolist()) for m in circuit.node_masks)


@dataclass
class FilterResult:
    """Result of subcircuit filtering with metadata."""

    indices: list[int]  # Selected subcircuit indices
    n_passing: int  # Number passing epsilon threshold
    n_total: int  # Total number of subcircuits
    best_metrics: "SubcircuitMetrics | None"  # Metrics of the best passing subcircuit
    best_failing: "SubcircuitMetrics | None"  # Metrics of the best failing subcircuit


def filter_subcircuits(
    constraints: "IdentifiabilityConstraints",
    subcircuit_metrics: list["SubcircuitMetrics"],
    subcircuits: list["Circuit"],
    subcircuit_structures: list["CircuitStructure"],
    min_subcircuits: int = 1,
    max_subcircuits: int = 1,
    min_non_subset: int = MIN_NON_SUBSET,
) -> FilterResult:
    """Filter subcircuits by epsilon thresholds, then select diverse top-k.

    Steps:
    1. Filter by bit_similarity and accuracy using epsilon threshold
    2. Sort by (accuracy DESC, bit_similarity DESC, node_sparsity DESC)
    3. Select between min_subcircuits and max_subcircuits, diversifying by jaccard distance
    4. Ensure at least min_non_subset subcircuits that are not subsets of each other
    5. If fewer than min pass threshold, include best non-passing ones

    Note: Edge masks are explored in a subsequent stage (`batch_evaluate_edge_variants`);
    this stage filters all-edges node patterns first. Different edge masks on the same
    node pattern are NOT functionally equivalent (cutting edges changes outputs).

    Args:
        constraints: Epsilon thresholds for filtering
        subcircuit_metrics: Per-subcircuit accuracy/similarity metrics
        subcircuits: Circuit objects (for jaccard calculation)
        subcircuit_structures: Circuit structure info (for sparsity)
        min_subcircuits: Minimum number of subcircuits to return (if available)
        max_subcircuits: Maximum number of subcircuits to return
        min_non_subset: Minimum number of non-subset subcircuits to select (default 2)

    Returns:
        FilterResult with selected indices and metadata
    """
    if not subcircuit_metrics:
        return FilterResult(indices=[], n_passing=0, n_total=0, best_metrics=None, best_failing=None)

    # Ensure at least min_subcircuits (default 1) and respect max
    # Also ensure we try to get min_non_subset diverse subcircuits
    effective_min = max(1, min_subcircuits, min_non_subset)
    effective_max = max(effective_min, max_subcircuits)

    metrics_by_idx = {m.idx: m for m in subcircuit_metrics}
    n_total = len(subcircuit_metrics)

    # First pass: filter by epsilon thresholds
    # Note: NaN comparisons return False, so we explicitly check for NaN to exclude them
    import math
    passing_indices = []
    for result in subcircuit_metrics:
        # Exclude NaN values (they shouldn't pass the filter)
        if math.isnan(result.bit_similarity) or math.isnan(result.accuracy):
            continue
        if 1.0 - result.bit_similarity > constraints.epsilon:
            continue
        if 1.0 - result.accuracy > constraints.epsilon:
            continue
        passing_indices.append(result.idx)

    n_passing = len(passing_indices)
    passing_set = set(passing_indices)

    # Sort ALL by quality for fallback (accuracy DESC, bit_similarity DESC, sparsity DESC)
    all_sorted = sorted(
        [m.idx for m in subcircuit_metrics],
        key=lambda idx: (
            metrics_by_idx[idx].accuracy,
            metrics_by_idx[idx].bit_similarity,
            subcircuit_structures[idx].node_sparsity,
        ),
        reverse=True,
    )

    # Find best failing subcircuit (first in all_sorted that's not in passing)
    best_failing = None
    for idx in all_sorted:
        if idx not in passing_set:
            best_failing = metrics_by_idx[idx]
            break

    # Sort passing by quality
    sorted_passing = sorted(
        passing_indices,
        key=lambda idx: (
            metrics_by_idx[idx].accuracy,
            metrics_by_idx[idx].bit_similarity,
            subcircuit_structures[idx].node_sparsity,
        ),
        reverse=True,
    )

    # Greedy selection from passing indices, ensuring diversity
    selected = []

    def is_non_subset(candidate_idx: int, existing: list[int]) -> bool:
        """Check if candidate has no subset relationship with any existing subcircuit.

        Uses NODE-ONLY comparison (ignores edges) since we're comparing node patterns.
        This ensures node pattern independence regardless of edge configurations.

        Returns False if:
        - candidate's nodes are a subset of any existing circuit's nodes, OR
        - any existing circuit's nodes are a subset of candidate's nodes
        This ensures we pick structurally independent node patterns.
        """
        if not existing:
            return True
        candidate = subcircuits[candidate_idx]
        for s in existing:
            other = subcircuits[s]
            # Use node_overlap_metrics for node pattern comparison (ignores edges)
            metrics = candidate.node_overlap_metrics(other)
            # Reject if either is a subset of the other
            if metrics["is_subset"] or metrics["is_superset"]:
                return False
        return True

    def count_subset_relations(idx: int) -> int:
        """Count how many other passing circuits this one has node-level subset relations with."""
        count = 0
        circuit = subcircuits[idx]
        for other_idx in sorted_passing:
            if other_idx == idx:
                continue
            # Use node_overlap_metrics for node pattern comparison
            metrics = circuit.node_overlap_metrics(subcircuits[other_idx])
            if metrics["is_subset"] or metrics["is_superset"]:
                count += 1
        return count

    # Pre-compute subset relation counts to prefer "independent" circuits
    # Circuits that are subsets of many others make poor first picks
    subset_counts = {idx: count_subset_relations(idx) for idx in sorted_passing}

    # Sort by: (quality DESC, subset_count ASC) - prefer high quality with few relations
    # This way we pick circuits that don't block other good choices
    sorted_by_independence = sorted(
        sorted_passing,
        key=lambda idx: (
            -metrics_by_idx[idx].accuracy,  # Higher accuracy first
            -metrics_by_idx[idx].bit_similarity,  # Higher similarity first
            subset_counts[idx],  # Fewer subset relations first (independent circuits)
            -subcircuit_structures[idx].node_sparsity,  # Less sparse first (larger circuits)
        ),
    )

    # First pass: select at least min_non_subset circuits that are NOT subsets of each other
    # These are the "best of their kind" - structurally independent circuits
    non_subset_selected = []
    for candidate_idx in sorted_by_independence:
        if len(non_subset_selected) >= min_non_subset:
            break

        if not non_subset_selected:
            non_subset_selected.append(candidate_idx)
            continue

        # Only add if it's NOT a subset of existing non-subset selections
        if is_non_subset(candidate_idx, non_subset_selected):
            non_subset_selected.append(candidate_idx)

    # ASSERT: we must have at least min_non_subset non-subset node patterns
    # Only assert if there were enough candidates to potentially have min_non_subset
    if len(non_subset_selected) < min_non_subset and len(sorted_by_independence) >= min_non_subset:
        # Build debug info
        debug_info = []
        if non_subset_selected:
            first_circuit = subcircuits[non_subset_selected[0]]
            for candidate_idx in sorted_by_independence[1:5]:
                if candidate_idx == non_subset_selected[0]:
                    continue
                candidate = subcircuits[candidate_idx]
                metrics = candidate.overlap_metrics(first_circuit)
                debug_info.append(f"Node {candidate_idx}: is_subset={metrics['is_subset']}, is_superset={metrics['is_superset']}, sizes=({metrics['self_size']}, {metrics['other_size']})")

        debug_str = "\n  ".join(debug_info) if debug_info else "No debug info"
        assert False, (
            f"Node pattern non-subset selection failed!\n"
            f"Only found {len(non_subset_selected)} non-subset node patterns out of {len(sorted_by_independence)} candidates (need {min_non_subset})\n"
            f"Debug:\n  {debug_str}"
        )

    # Start with the non-subset selections
    selected = list(non_subset_selected)

    # Build list of non-subset circuits for bridging check
    non_subset_circuits = [subcircuits[idx] for idx in non_subset_selected]

    # Second pass: add more subcircuits up to effective_max
    # IMPORTANT: Only add circuits that don't BRIDGE the non-subset selections
    # A circuit bridges if it's a superset of multiple non-subset circuits
    if len(selected) < effective_max:
        for candidate_idx in sorted_passing:
            if candidate_idx in selected:
                continue
            if len(selected) >= effective_max:
                break

            # Check if this circuit would bridge non-subset selections (node-level)
            # A circuit bridges if it has subset/superset relation with MULTIPLE non-subset circuits
            candidate = subcircuits[candidate_idx]
            relation_count = 0
            for ns_circuit in non_subset_circuits:
                # Use node_overlap_metrics for node pattern comparison
                metrics = candidate.node_overlap_metrics(ns_circuit)
                if metrics["is_superset"] or metrics["is_subset"]:
                    relation_count += 1

            # Only add if it doesn't bridge multiple non-subset circuits
            if relation_count <= 1:
                selected.append(candidate_idx)

    # If we have fewer than effective_min, add best non-passing ones
    if len(selected) < effective_min:
        for idx in all_sorted:
            if len(selected) >= effective_min:
                break
            if idx not in selected:
                selected.append(idx)

    # Handle empty selection (shouldn't happen but be safe)
    if not selected and all_sorted:
        selected = all_sorted[:effective_min]

    return FilterResult(
        indices=selected,
        n_passing=n_passing,
        n_total=n_total,
        best_metrics=metrics_by_idx[selected[0]] if selected else None,
        best_failing=best_failing,
    )
