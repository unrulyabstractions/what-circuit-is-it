"""Visualization for slice analysis.

Creates scatter plots and other visualizations for ObservationalSlice,
InterventionalSlice, and CounterfactualSlice.
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from .constants import get_dpi
from src.circuit import Circuit, compare_circuits, compare_node_patterns


def visualize_accuracy_vs_sparsity(
    ranking_result,
    output_dir: str,
    title_prefix: str = "",
) -> dict[str, str]:
    """Create scatter plots showing subcircuit scores vs edge sparsity for each node pattern.

    X-axis: Edge sparsity (fraction of edges pruned)
    Y-axis: Metric score
    Each point is labeled with its subcircuit_idx.

    Args:
        ranking_result: RankingResult with subcircuits data
        output_dir: Directory to save plots
        title_prefix: Prefix for plot titles

    Returns:
        Dict mapping node_pattern to file path
    """
    os.makedirs(output_dir, exist_ok=True)
    paths = {}

    # Group subcircuits by node pattern
    by_node = {}
    for sc in ranking_result.subcircuits:
        np_id = sc.node_pattern
        if np_id not in by_node:
            by_node[np_id] = []
        by_node[np_id].append(sc)

    for node_pattern, subcircuits in by_node.items():
        if len(subcircuits) < 2:
            continue  # Skip if only one point

        fig, ax = plt.subplots(figsize=(8, 5))

        # Sort by sparsity for consistent ordering
        subcircuits_sorted = sorted(subcircuits, key=lambda x: x.sparsity)

        sparsities = [sc.sparsity for sc in subcircuits_sorted]
        scores = [sc.score for sc in subcircuits_sorted]
        accuracies = [sc.accuracy for sc in subcircuits_sorted]

        # Color by accuracy with FIXED 0-1 range
        scatter = ax.scatter(
            sparsities, scores,
            c=accuracies, cmap='RdYlGn', s=150, alpha=0.85,
            edgecolors='black', linewidths=1,
            vmin=0, vmax=1  # Fixed colorbar range
        )

        # Add colorbar with fixed range
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label("Accuracy", fontsize=11)
        cbar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])

        # Label each point with edge variant rank (cleaner than full idx)
        for sc in subcircuits_sorted:
            ax.annotate(
                f"e{sc.edge_variant_rank}",
                (sc.sparsity, sc.score),
                textcoords="offset points",
                xytext=(0, -18),
                fontsize=9,
                ha='center',
                fontweight='bold',
                color='#333'
            )

        # Y-axis centered around data
        y_min, y_max = min(scores), max(scores)
        y_range = y_max - y_min
        if y_range < 0.1:
            # Data is clustered, center around it
            y_center = (y_min + y_max) / 2
            ax.set_ylim(max(0, y_center - 0.15), min(1.05, y_center + 0.15))
        else:
            # Data is spread, use full 0-1 range
            ax.set_ylim(0, 1.05)
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

        # X-axis with padding
        x_min, x_max = min(sparsities), max(sparsities)
        x_pad = (x_max - x_min) * 0.15 if x_max > x_min else 0.1
        ax.set_xlim(x_min - x_pad, x_max + x_pad)

        # Labels and title
        ax.set_xlabel("Edge Sparsity (fraction of edges pruned)", fontsize=11)
        ax.set_ylabel(ranking_result.metric_name.replace("_", " ").title(), fontsize=11)
        title = f"Node {node_pattern}: Score vs Edge Sparsity"
        if title_prefix:
            title = f"{title_prefix} - {title}"
        ax.set_title(title, fontsize=12, fontweight='bold')

        ax.grid(True, alpha=0.3, linestyle='--')
        plt.tight_layout()

        path = os.path.join(output_dir, f"{node_pattern}_scatter.png")
        plt.savefig(path, dpi=get_dpi(), bbox_inches='tight')
        plt.close(fig)
        paths[node_pattern] = path

    return paths


def visualize_score_vs_sparsity(
    ranking_result,
    output_dir: str,
    score_name: str,
    title_prefix: str = "",
) -> dict[str, str]:
    """Create scatter plots of score vs sparsity for each node pattern.

    Args:
        ranking_result: RankingResult with subcircuits data
        output_dir: Directory to save plots
        score_name: Name of the score being plotted
        title_prefix: Prefix for plot titles

    Returns:
        Dict mapping node_pattern to file path
    """
    os.makedirs(output_dir, exist_ok=True)
    paths = {}

    # Group subcircuits by node pattern
    by_node = {}
    for sc in ranking_result.subcircuits:
        np_id = sc.node_pattern
        if np_id not in by_node:
            by_node[np_id] = []
        by_node[np_id].append(sc)

    for node_pattern, subcircuits in by_node.items():
        if len(subcircuits) < 2:
            continue

        fig, ax = plt.subplots(figsize=(8, 6))

        sparsities = [sc.sparsity for sc in subcircuits]
        scores = [sc.score for sc in subcircuits]
        accuracies = [sc.accuracy for sc in subcircuits]

        # Color by accuracy
        scatter = ax.scatter(
            sparsities, scores,
            c=accuracies, cmap='RdYlGn', s=80, alpha=0.7,
            edgecolors='black', linewidths=0.5
        )

        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label("Accuracy", fontsize=10)

        ax.set_xlabel("Edge Sparsity", fontsize=12)
        ax.set_ylabel(score_name, fontsize=12)
        title = f"Node {node_pattern}: {score_name} vs Sparsity"
        if title_prefix:
            title = f"{title_prefix} - {title}"
        ax.set_title(title, fontsize=14, fontweight='bold')

        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        path = os.path.join(output_dir, f"{node_pattern}_{score_name.lower().replace(' ', '_')}.png")
        plt.savefig(path, dpi=get_dpi(), bbox_inches='tight')
        plt.close(fig)
        paths[node_pattern] = path

    return paths


def visualize_node_pattern_comparison(
    ranking_result,
    output_path: str,
    title: str = "Node Pattern Comparison",
    circuits: dict[int, Circuit] = None,
) -> str:
    """Create bar chart comparing node patterns (max score only).

    When circuits are provided, patterns with subset relationships are shown
    as stacked bars - the superset bar is drawn first (background), then
    the subset bar is drawn on top with a distinct pattern.

    Args:
        ranking_result: RankingResult with node_patterns data
        output_path: Path to save the plot
        title: Plot title
        circuits: Optional dict mapping node_pattern -> Circuit for subset detection

    Returns:
        Path to saved file
    """
    if not ranking_result.node_patterns:
        return None

    # Sort by max_score descending
    sorted_patterns = sorted(ranking_result.node_patterns, key=lambda p: p.max_score, reverse=True)
    patterns = [p.node_pattern for p in sorted_patterns]
    max_scores = [p.max_score for p in sorted_patterns]
    score_by_pattern = {p.node_pattern: p.max_score for p in sorted_patterns}

    # Build subset groups if circuits provided
    subset_groups = []  # List of lists, each inner list is a subset chain
    pattern_to_group = {}  # Maps pattern -> group index

    if circuits and len(circuits) >= 2:
        # Build subset relationships
        pattern_ids = list(circuits.keys())
        n = len(pattern_ids)

        # Find connected components via subset relationships
        visited = set()

        def find_related(start_pattern):
            """Find all patterns related to start_pattern via subset relationships."""
            related = set([start_pattern])
            queue = [start_pattern]
            while queue:
                current = queue.pop()
                if current not in circuits:
                    continue
                for other in pattern_ids:
                    if other in related or other not in circuits:
                        continue
                    metrics = circuits[current].overlap_metrics(circuits[other])
                    if metrics["is_subset"] or metrics["is_superset"]:
                        related.add(other)
                        queue.append(other)
            return related

        for pattern in pattern_ids:
            if pattern in visited:
                continue
            group = find_related(pattern)
            visited.update(group)
            if len(group) > 1:
                # Sort group by size (smallest/most sparse first)
                group_list = sorted(
                    [p for p in group if p in score_by_pattern],
                    key=lambda p: circuits[p].sparsity()[0] if p in circuits else 0,
                    reverse=True  # Most sparse (smallest) first
                )
                if len(group_list) > 1:
                    group_idx = len(subset_groups)
                    subset_groups.append(group_list)
                    for p in group_list:
                        pattern_to_group[p] = group_idx

    # Create figure - wider for more patterns
    n_patterns = len(patterns)
    fig_width = max(8, min(14, n_patterns * 0.8))
    fig, ax = plt.subplots(figsize=(fig_width, 5))

    # Use green color scheme for scores
    cmap = plt.cm.Greens

    # Simple side-by-side bars, no stacking
    # Each pattern gets its own bar, grouped patterns shown with visual indicator
    x = np.arange(n_patterns)
    width = 0.7

    # Draw bars
    for i, pattern in enumerate(patterns):
        score = score_by_pattern[pattern]
        # Color based on score (darker = higher)
        color = cmap(0.3 + 0.6 * score)

        # Check if pattern is in a subset group
        in_group = pattern in pattern_to_group

        bar = ax.bar(i, score, width,
                     color=color,
                     edgecolor='#2E7D32' if score > 0.8 else '#666',
                     linewidth=1.5 if score > 0.8 else 1.0)

        # Add score label on top of bar
        if score > 0.1:
            ax.text(i, score + 0.02, f'{score:.0%}',
                   ha='center', va='bottom', fontsize=9, fontweight='bold')

    # X-axis labels
    ax.set_xlabel("Node Pattern", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(patterns, fontsize=10)

    # Y-axis 0-1
    ax.set_ylim(0, 1.1)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))

    # Clean grid
    ax.grid(True, alpha=0.3, axis='y', linestyle='-', linewidth=0.5)
    ax.set_axisbelow(True)

    # Remove top and right spines for cleaner look
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=get_dpi(), bbox_inches='tight')
    plt.close(fig)

    return output_path


def visualize_edge_variant_jaccard(
    circuits: dict[int, Circuit],
    output_path: str,
    node_pattern: int,
    title_prefix: str = "",
) -> str:
    """Create Jaccard similarity heatmap for edge variants within a node pattern.

    Args:
        circuits: Dict mapping subcircuit_idx to Circuit object
        output_path: Path to save the plot
        node_pattern: Node pattern ID for title
        title_prefix: Prefix for title

    Returns:
        Path to saved file
    """
    if len(circuits) < 2:
        return None

    sc_ids = sorted(circuits.keys())
    n = len(sc_ids)

    # Build Jaccard matrix
    jaccard_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                jaccard_matrix[i][j] = 1.0
            else:
                comparison = compare_circuits(circuits[sc_ids[i]], circuits[sc_ids[j]])
                jaccard_matrix[i][j] = comparison["jaccard"]

    # Create figure
    fig, ax = plt.subplots(figsize=(8, 7))

    im = ax.imshow(jaccard_matrix, cmap='YlOrRd', vmin=0, vmax=1, aspect='auto')

    # Short labels
    short_labels = [str(sc_id)[-4:] for sc_id in sc_ids]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(short_labels, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(short_labels, fontsize=10)
    ax.set_xlabel("Subcircuit (last 4 digits)", fontsize=11)
    ax.set_ylabel("Subcircuit (last 4 digits)", fontsize=11)

    cbar = plt.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Jaccard Similarity", fontsize=11)

    # Annotate
    for i in range(n):
        for j in range(n):
            val = jaccard_matrix[i][j]
            color = 'white' if val > 0.55 else 'black'
            ax.text(j, i, f"{val:.2f}", ha='center', va='center',
                   fontsize=8, color=color, fontweight='bold' if i == j else 'normal')

    title = f"Node {node_pattern}: Edge Variant Jaccard Similarity"
    if title_prefix:
        title = f"{title_prefix} - {title}"
    ax.set_title(title, fontsize=13, fontweight='bold', pad=15)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    plt.savefig(output_path, dpi=get_dpi(), bbox_inches='tight')
    plt.close(fig)

    return output_path


def visualize_subset_relationships(
    circuits: dict[int, Circuit],
    output_path: str,
    node_pattern: int,
    title_prefix: str = "",
) -> str:
    """Create nested circles diagram showing subset relationships between edge variants.

    Shows concentric circles where inner circles are subsets of outer circles.
    Only draws nested circles for circuits that have actual subset relationships.
    Independent circuits are shown as separate groups.

    Args:
        circuits: Dict mapping subcircuit_idx to Circuit object
        output_path: Path to save the plot
        node_pattern: Node pattern ID for title
        title_prefix: Prefix for title

    Returns:
        Path to saved file
    """
    if len(circuits) < 2:
        return None

    sc_ids = sorted(circuits.keys())
    n = len(sc_ids)

    # Build subset matrix and get sizes
    # subset_matrix[i][j] = 1 means circuit i is a STRICT subset of circuit j
    subset_matrix = np.zeros((n, n), dtype=int)
    sparsities = []
    sizes = []

    for i in range(n):
        _, edge_sparsity, _ = circuits[sc_ids[i]].sparsity()
        sparsities.append(edge_sparsity)
        metrics_self = circuits[sc_ids[i]].overlap_metrics(circuits[sc_ids[i]])
        sizes.append(metrics_self["self_size"])
        for j in range(n):
            if i != j:
                comparison = compare_circuits(circuits[sc_ids[i]], circuits[sc_ids[j]])
                if comparison["a_subset_of_b"]:
                    metrics = circuits[sc_ids[i]].overlap_metrics(circuits[sc_ids[j]])
                    if metrics["self_size"] < metrics["other_size"]:
                        subset_matrix[i][j] = 1

    # Use same chain-finding algorithm as node pattern viz (uses full subset_matrix)
    # Find roots (circuits with no supersets)
    roots = [i for i in range(n) if not any(subset_matrix[i][j] for j in range(n))]

    def find_chain(start_idx, visited):
        """Find a chain starting from root, following largest subsets."""
        chain = [start_idx]
        visited.add(start_idx)
        subsets = [j for j in range(n) if subset_matrix[j][start_idx] and j not in visited]
        if subsets:
            next_idx = max(subsets, key=lambda j: sizes[j])
            chain.extend(find_chain(next_idx, visited))
        return chain

    visited_set = set()
    all_chains = []

    roots_sorted = sorted(roots, key=lambda r: -sizes[r])
    for root in roots_sorted:
        if root not in visited_set:
            chain = find_chain(root, visited_set)
            all_chains.append(chain)

    for i in range(n):
        if i not in visited_set:
            all_chains.append([i])
            visited_set.add(i)

    all_chains = sorted(all_chains, key=lambda c: (-len(c), -max(sizes[i] for i in c)))

    # Create figure
    n_chains = len(all_chains)
    fig_width = max(10, 2.5 * n_chains)
    fig, ax = plt.subplots(figsize=(fig_width, 7))

    chain_colors = plt.cm.Set3(np.linspace(0, 1, max(n_chains, 8)))

    # Position each chain
    chain_width = 2.0
    total_width = n_chains * chain_width
    start_x = -total_width / 2 + chain_width / 2

    circles_drawn = 0
    labels_drawn = 0

    for c_idx, chain in enumerate(all_chains):
        center_x = start_x + c_idx * chain_width
        center_y = 0

        n_in_chain = len(chain)
        base_radius = 0.85

        for depth, idx in enumerate(chain):
            sc_id = sc_ids[idx]
            sparsity = sparsities[idx]

            radius = base_radius * (1 - depth * 0.15)
            if radius < 0.12:
                radius = 0.12

            alpha = min(0.25 + 0.12 * depth, 0.9)
            color = chain_colors[c_idx % len(chain_colors)]

            circle = mpatches.Circle(
                (center_x, center_y),
                radius=radius,
                fill=True,
                facecolor=(color[0], color[1], color[2], alpha),
                edgecolor='darkblue',
                linewidth=2.0 if depth == 0 else 1.2,
            )
            ax.add_patch(circle)
            circles_drawn += 1

            # Label on ring edge with connecting line
            label_x = center_x + radius + 0.08
            label_y = center_y + (n_in_chain / 2 - depth) * 0.2

            ring_edge_x = center_x + radius
            ax.plot([ring_edge_x, label_x - 0.02], [center_y, label_y],
                   color='gray', linewidth=0.8, alpha=0.6)

            short_id = str(sc_id)[-4:]
            ax.text(label_x, label_y, short_id,
                   ha='left', va='center',
                   fontsize=10, fontweight='bold',
                   color='black',
                   bbox=dict(boxstyle='round,pad=0.12', facecolor='white',
                            edgecolor='gray', alpha=0.9, linewidth=0.5))
            labels_drawn += 1

    # ASSERTION: Every circle must have a label
    assert circles_drawn == labels_drawn, f"Drew {circles_drawn} circles but {labels_drawn} labels"
    assert circles_drawn == n, f"Drew {circles_drawn} circles but have {n} circuits"

    ax.set_xlim(start_x - 1.3, start_x + n_chains * chain_width + 0.8)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect('equal')
    ax.axis('off')

    title = f"Node {node_pattern}: Edge Variant Subsets"
    if title_prefix:
        title = f"{title_prefix} - {title}"
    ax.set_title(title, fontsize=13, fontweight='bold', pad=15)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    plt.savefig(output_path, dpi=get_dpi(), bbox_inches='tight')
    plt.close(fig)

    return output_path


def visualize_node_pattern_jaccard(
    node_circuits: dict[int, Circuit],
    output_path: str,
    title_prefix: str = "",
) -> str:
    """Create Jaccard similarity heatmap for node patterns.

    Args:
        node_circuits: Dict mapping node_pattern_idx to Circuit
        output_path: Path to save the plot
        title_prefix: Prefix for title

    Returns:
        Path to saved file
    """
    if len(node_circuits) < 2:
        return None

    node_ids = sorted(node_circuits.keys())
    n = len(node_ids)

    # Build Jaccard matrix (using node-only comparison for node patterns)
    jaccard_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                jaccard_matrix[i][j] = 1.0
            else:
                # Use node-only comparison for node pattern similarity
                comparison = compare_node_patterns(node_circuits[node_ids[i]], node_circuits[node_ids[j]])
                jaccard_matrix[i][j] = comparison["jaccard"]

    # Create figure
    fig, ax = plt.subplots(figsize=(8, 7))

    im = ax.imshow(jaccard_matrix, cmap='YlGnBu', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(node_ids, rotation=45, ha='right', fontsize=11)
    ax.set_yticklabels(node_ids, fontsize=11)
    ax.set_xlabel("Node Pattern", fontsize=12)
    ax.set_ylabel("Node Pattern", fontsize=12)

    cbar = plt.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Jaccard Similarity", fontsize=11)

    # Annotate all cells
    for i in range(n):
        for j in range(n):
            val = jaccard_matrix[i][j]
            color = 'white' if val > 0.55 else 'black'
            ax.text(j, i, f"{val:.2f}", ha='center', va='center',
                   fontsize=9, color=color, fontweight='bold' if i == j else 'normal')

    title = "Node Pattern Jaccard Similarity"
    if title_prefix:
        title = f"{title_prefix}: {title}"
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    plt.savefig(output_path, dpi=get_dpi(), bbox_inches='tight')
    plt.close(fig)

    return output_path


def visualize_node_pattern_subsets_circles(
    node_circuits: dict[int, Circuit],
    output_path: str,
    title_prefix: str = "",
) -> str:
    """Create nested circles diagram showing subset relationships between node patterns.

    Shows concentric circles where inner circles are subsets of outer circles.
    Independent patterns are shown as separate groups.

    Args:
        node_circuits: Dict mapping node_pattern_idx to Circuit
        output_path: Path to save the plot
        title_prefix: Prefix for title

    Returns:
        Path to saved file
    """
    if len(node_circuits) < 2:
        return None

    node_ids = sorted(node_circuits.keys())
    n = len(node_ids)

    # Build subset matrix and get sizes
    # Use node-only size for consistency with matrix viz
    subset_matrix = np.zeros((n, n), dtype=int)
    sparsities = []
    sizes = []  # Node-only size (same as matrix viz)

    for i in range(n):
        circuit_i = node_circuits[node_ids[i]]
        node_sparsity, edge_sparsity, _ = circuit_i.sparsity()
        sparsities.append(node_sparsity)
        # Use node-only size (same metric as matrix viz)
        metrics = circuit_i.node_overlap_metrics(circuit_i)
        sizes.append(metrics["self_size"])

    # Build subset relationships using node-only comparison
    for i in range(n):
        for j in range(n):
            if i != j:
                # Use node-only comparison for node pattern subset detection
                comparison = compare_node_patterns(node_circuits[node_ids[i]], node_circuits[node_ids[j]])
                # Mark as subset if i's nodes are proper subset of j's nodes
                if comparison["a_subset_of_b"] and comparison["a_size"] < comparison["b_size"]:
                    subset_matrix[i][j] = 1

    # Use same chain-finding algorithm as matrix viz (uses full subset_matrix)
    # Find roots (patterns with no supersets)
    roots = [i for i in range(n) if not any(subset_matrix[i][j] for j in range(n))]

    def find_chain(start_idx, visited):
        """Find a chain starting from root, following largest subsets."""
        chain = [start_idx]
        visited.add(start_idx)
        # Find all patterns that are subsets of current
        subsets = [j for j in range(n) if subset_matrix[j][start_idx] and j not in visited]
        if subsets:
            # Pick the largest subset to continue the chain
            next_idx = max(subsets, key=lambda j: sizes[j])
            chain.extend(find_chain(next_idx, visited))
        return chain

    visited_set = set()
    all_chains = []

    # Process roots in order of size (largest first)
    roots_sorted = sorted(roots, key=lambda r: -sizes[r])
    for root in roots_sorted:
        if root not in visited_set:
            chain = find_chain(root, visited_set)
            all_chains.append(chain)

    # Add any orphans (patterns not in any chain) as single-element chains
    for i in range(n):
        if i not in visited_set:
            all_chains.append([i])
            visited_set.add(i)

    # Sort chains by length (longest first), then by max size
    all_chains = sorted(all_chains, key=lambda c: (-len(c), -max(sizes[i] for i in c)))

    # Create figure
    n_chains = len(all_chains)
    fig_width = max(10, 2.5 * n_chains)
    fig, ax = plt.subplots(figsize=(fig_width, 7))

    group_colors = plt.cm.Set3(np.linspace(0, 1, max(n_chains, 8)))

    # Position each chain
    chain_width = 2.0
    total_width = n_chains * chain_width
    start_x = -total_width / 2 + chain_width / 2

    circles_drawn = 0
    labels_drawn = 0

    for c_idx, chain in enumerate(all_chains):
        center_x = start_x + c_idx * chain_width
        center_y = 0

        n_in_chain = len(chain)
        base_radius = 0.85

        # Draw circles from outermost (largest) to innermost (smallest)
        # Labels positioned on the RIGHT edge of each ring for clarity
        for depth, idx in enumerate(chain):
            node_id = node_ids[idx]
            sparsity = sparsities[idx]
            size = sizes[idx]

            radius = base_radius * (1 - depth * 0.15)
            if radius < 0.12:
                radius = 0.12

            # Gradient from light (outer) to saturated (inner)
            alpha = min(0.3 + 0.12 * depth, 0.85)
            color = group_colors[c_idx % len(group_colors)]

            circle = mpatches.Circle(
                (center_x, center_y),
                radius=radius,
                fill=True,
                facecolor=(color[0], color[1], color[2], alpha),
                edgecolor='darkblue',
                linewidth=2.5 if depth == 0 else 1.5,
            )
            ax.add_patch(circle)
            circles_drawn += 1

            # Position label on the RIGHT edge of the ring with connecting line
            label_x = center_x + radius + 0.08
            label_y = center_y + (n_in_chain / 2 - depth) * 0.22

            # Draw a small line from ring edge to label
            ring_edge_x = center_x + radius
            ax.plot([ring_edge_x, label_x - 0.02], [center_y, label_y],
                   color='gray', linewidth=0.8, alpha=0.6)

            ax.text(label_x, label_y, str(node_id),
                   ha='left', va='center',
                   fontsize=10, fontweight='bold',
                   color='black',
                   bbox=dict(boxstyle='round,pad=0.12', facecolor='white',
                            edgecolor='gray', alpha=0.9, linewidth=0.5))
            labels_drawn += 1

    # ASSERTION: Every circle must have a label
    assert circles_drawn == labels_drawn, f"Drew {circles_drawn} circles but {labels_drawn} labels"
    assert circles_drawn == n, f"Drew {circles_drawn} circles but have {n} node patterns"

    ax.set_xlim(start_x - 1.3, start_x + n_chains * chain_width + 0.8)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect('equal')
    ax.axis('off')

    title = "Node Pattern Subsets"
    if title_prefix:
        title = f"{title_prefix}: {title}"
    ax.set_title(title, fontsize=13, fontweight='bold', pad=15)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    plt.savefig(output_path, dpi=get_dpi(), bbox_inches='tight')
    plt.close(fig)

    return output_path


def visualize_node_pattern_subsets(
    node_circuits: dict[int, Circuit],
    output_path: str,
    title_prefix: str = "",
) -> str:
    """Create diagram showing subset relationships between node patterns.

    Shows a matrix representation of subset relationships.
    A cell marked with ⊂ means row circuit is a STRICT subset of column circuit.

    Args:
        node_circuits: Dict mapping node_pattern_idx to Circuit (full edges)
        output_path: Path to save the plot
        title_prefix: Prefix for title

    Returns:
        Path to saved file
    """
    if len(node_circuits) < 2:
        return None

    node_ids = sorted(node_circuits.keys())
    n = len(node_ids)

    # Build subset matrix and get sparsities
    # subset_matrix[i][j] = 1 means circuit i is a STRICT subset of circuit j
    subset_matrix = np.zeros((n, n), dtype=int)
    node_sparsities = []
    sizes = []

    for i in range(n):
        node_sparsity, _, _ = node_circuits[node_ids[i]].sparsity()
        node_sparsities.append(node_sparsity)
        for j in range(n):
            if i != j:
                # Use node-only comparison for node pattern subset detection
                comparison = compare_node_patterns(node_circuits[node_ids[i]], node_circuits[node_ids[j]])
                if comparison["a_subset_of_b"]:
                    # Check if it's a STRICT subset (different sizes)
                    metrics = node_circuits[node_ids[i]].node_overlap_metrics(node_circuits[node_ids[j]])
                    if metrics["self_size"] < metrics["other_size"]:
                        subset_matrix[i][j] = 1

    # Get sizes (using node-only metrics)
    for i in range(n):
        metrics = node_circuits[node_ids[i]].node_overlap_metrics(node_circuits[node_ids[i]])
        sizes.append(metrics["self_size"])

    # Create figure with two panels
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={'width_ratios': [2, 1]})

    # Panel 1: Subset relationship matrix
    im = ax1.imshow(subset_matrix, cmap='Greens', vmin=0, vmax=1, aspect='auto')

    # Labels
    ax1.set_xticks(range(n))
    ax1.set_yticks(range(n))
    ax1.set_xticklabels([str(nid) for nid in node_ids], rotation=45, ha='right', fontsize=10)
    ax1.set_yticklabels([str(nid) for nid in node_ids], fontsize=10)
    ax1.set_xlabel("Superset (larger pattern)", fontsize=11)
    ax1.set_ylabel("Subset (smaller pattern)", fontsize=11)

    # Annotate
    for i in range(n):
        for j in range(n):
            if subset_matrix[i][j]:
                ax1.text(j, i, "⊂", ha='center', va='center',
                        fontsize=14, color='darkgreen', fontweight='bold')
            elif i == j:
                ax1.text(j, i, "=", ha='center', va='center',
                        fontsize=12, color='gray')

    ax1.set_title("Subset Matrix (row ⊂ col)", fontsize=12, fontweight='bold')

    # Panel 2: Summary
    ax2.axis('off')

    # Count relationships
    n_subset_pairs = int(np.sum(subset_matrix))
    n_independent = 0
    for i in range(n):
        for j in range(i + 1, n):
            if not subset_matrix[i][j] and not subset_matrix[j][i]:
                n_independent += 1

    summary_lines = [
        f"Node Patterns: {n}",
        f"Subset pairs: {n_subset_pairs}",
        f"Independent pairs: {n_independent}",
        "",
        "Pattern Sizes:",
    ]

    sorted_by_size = sorted(range(n), key=lambda i: sizes[i], reverse=True)
    for idx in sorted_by_size:
        node_id = node_ids[idx]
        summary_lines.append(f"  {node_id}: {sizes[idx]} components ({node_sparsities[idx]:.0%} sparse)")

    # Find chains
    summary_lines.append("")
    summary_lines.append("Chains (A ⊂ B ⊂ ...):")

    roots = [i for i in range(n) if not any(subset_matrix[i][j] for j in range(n))]

    def find_chain(start_idx, visited):
        chain = [start_idx]
        visited.add(start_idx)
        subsets = [j for j in range(n) if subset_matrix[j][start_idx] and j not in visited]
        if subsets:
            next_idx = max(subsets, key=lambda j: sizes[j])
            chain.extend(find_chain(next_idx, visited))
        return chain

    visited_set = set()
    chains = []
    for root in roots:
        if root not in visited_set:
            chain = find_chain(root, visited_set)
            if len(chain) > 1:
                chains.append(chain)

    if chains:
        for chain in chains:
            chain_str = " ⊃ ".join(str(node_ids[i]) for i in chain)
            summary_lines.append(f"  {chain_str}")
    else:
        summary_lines.append("  (no chains found)")

    ax2.text(0.05, 0.95, "\n".join(summary_lines),
            transform=ax2.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))

    title = "Node Pattern Subset Relationships"
    if title_prefix:
        title = f"{title_prefix}: {title}"
    fig.suptitle(title, fontsize=13, fontweight='bold')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    plt.savefig(output_path, dpi=get_dpi(), bbox_inches='tight')
    plt.close(fig)

    return output_path


def visualize_slice(
    slice_obj,
    output_dir: str,
    gate_name: str = "",
    trial=None,
) -> dict[str, str]:
    """Visualize all rankings in a slice.

    Works with ObservationalSlice, InterventionalSlice, or CounterfactualSlice.

    Args:
        slice_obj: Slice object with ranking results
        output_dir: Base output directory
        gate_name: Gate name for title prefix
        trial: Optional trial object with circuit data for subset visualizations

    Returns:
        Dict of paths to generated visualizations
    """
    paths = {}

    # Determine slice type and get rankings
    if hasattr(slice_obj, 'rank_accuracy'):  # ObservationalSlice
        slice_dir = os.path.join(output_dir, "observational", "viz")
        rankings = [
            (slice_obj.rank_accuracy, "accuracy"),
            (slice_obj.rank_noise, "noise"),
            (slice_obj.rank_ood, "ood"),
        ]
    elif hasattr(slice_obj, 'rank_in_circuit_id'):  # InterventionalSlice
        slice_dir = os.path.join(output_dir, "interventional", "viz")
        rankings = [
            (slice_obj.rank_in_circuit_id, "in_circuit_id"),
            (slice_obj.rank_in_circuit_ood, "in_circuit_ood"),
            (slice_obj.rank_out_circuit_id, "out_circuit_id"),
            (slice_obj.rank_out_circuit_ood, "out_circuit_ood"),
            (slice_obj.rank_overall, "overall"),
        ]
    elif hasattr(slice_obj, 'rank_sufficiency'):  # CounterfactualSlice
        slice_dir = os.path.join(output_dir, "counterfactual", "viz")
        rankings = [
            (slice_obj.rank_sufficiency, "sufficiency"),
            (slice_obj.rank_completeness, "completeness"),
            (slice_obj.rank_necessity, "necessity"),
            (slice_obj.rank_independence, "independence"),
            (slice_obj.rank_overall, "overall"),
        ]
    else:
        return paths

    os.makedirs(slice_dir, exist_ok=True)

    # Build node representative circuits early (for subset detection in bar charts)
    node_representatives = None
    by_node = {}
    if trial is not None:
        per_gate_circuits = trial.metrics.per_gate_circuits.get(gate_name, {})
        if per_gate_circuits:
            from src.circuit import parse_subcircuit_idx
            width = trial.setup.model_params.width
            depth = trial.setup.model_params.depth

            for sc_idx, circuit_dict in per_gate_circuits.items():
                node_idx, _ = parse_subcircuit_idx(width, depth, sc_idx)
                if node_idx not in by_node:
                    by_node[node_idx] = {}
                by_node[node_idx][sc_idx] = Circuit.from_dict(circuit_dict)

            # Build representatives (least sparse circuit for each node pattern)
            if len(by_node) >= 2:
                node_representatives = {}
                for node_pattern, circuits in by_node.items():
                    best_circuit = min(
                        circuits.values(),
                        key=lambda c: c.sparsity()[1]  # edge sparsity
                    )
                    node_representatives[node_pattern] = best_circuit

    for ranking, name in rankings:
        if not ranking:
            continue

        # Accuracy vs sparsity scatter plots per node pattern
        scatter_dir = os.path.join(slice_dir, name)
        scatter_paths = visualize_accuracy_vs_sparsity(
            ranking, scatter_dir, title_prefix=gate_name
        )
        paths[f"{name}_scatter"] = scatter_paths

        # Node pattern comparison bar chart (with subset grouping if circuits available)
        comparison_path = os.path.join(slice_dir, f"{name}_comparison.png")
        visualize_node_pattern_comparison(
            ranking, comparison_path,
            title=f"{gate_name}: {ranking.metric_name} by Node Pattern",
            circuits=node_representatives,
        )
        paths[f"{name}_comparison"] = comparison_path

    # Generate subset relationship visualizations if trial data available
    if trial is not None and hasattr(slice_obj, 'rank_accuracy') and by_node:
        # Only do this for observational slice (once per gate)
        subset_dir = os.path.join(output_dir, "observational", "viz", "subsets")
        os.makedirs(subset_dir, exist_ok=True)

        # Generate subset visualization for each node pattern (edge variants)
        # Place these in the node{N}/ folder for that pattern
        for node_pattern, circuits in by_node.items():
            if len(circuits) >= 2:
                # Put edge variant visualizations in the node folder
                node_dir = os.path.join(output_dir, f"node{node_pattern}")
                os.makedirs(node_dir, exist_ok=True)

                # Jaccard heatmap
                jaccard_path = os.path.join(node_dir, "edge_variants_jaccard.png")
                visualize_edge_variant_jaccard(
                    circuits, jaccard_path, node_pattern, title_prefix=gate_name
                )
                paths[f"jaccard_{node_pattern}"] = jaccard_path

                # Subset circles
                subset_path = os.path.join(node_dir, "edge_variants_subsets.png")
                visualize_subset_relationships(
                    circuits, subset_path, node_pattern, title_prefix=gate_name
                )
                paths[f"subsets_{node_pattern}"] = subset_path

        # Generate node pattern comparison visualizations (already have node_representatives)
        # Place these directly in the gate folder (e.g., XOR/)
        if node_representatives and len(node_representatives) >= 2:
            # Jaccard heatmap (separate plot)
            jaccard_path = os.path.join(output_dir, "node_patterns_jaccard.png")
            visualize_node_pattern_jaccard(
                node_representatives, jaccard_path, title_prefix=gate_name
            )
            paths["node_pattern_jaccard"] = jaccard_path

            # Subset circles (concentric circles visualization)
            circles_path = os.path.join(output_dir, "node_patterns_subsets_circles.png")
            visualize_node_pattern_subsets_circles(
                node_representatives, circles_path, title_prefix=gate_name
            )
            paths["node_pattern_subsets_circles"] = circles_path

            # Subset matrix (detailed matrix with summary)
            subset_path = os.path.join(output_dir, "node_patterns_subsets.png")
            visualize_node_pattern_subsets(
                node_representatives, subset_path, title_prefix=gate_name
            )
            paths["node_pattern_subsets"] = subset_path

    return paths
