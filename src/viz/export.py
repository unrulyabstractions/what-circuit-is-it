"""Metrics computation and JSON export.

Contains functions for computing and exporting metrics:
- compute_observational_metrics: Compute observational metrics from observational data
- compute_interventional_metrics: Compute interventional metrics from faithfulness data
- compute_counterfactual_metrics: Compute counterfactual metrics from faithfulness data
- rank_subcircuits: Rank subcircuits by faithfulness scores (single source of truth)
- save_faithfulness_json: Save result.json files and summary.json
- save_gate_summary: Save summary.json for a specific gate (best per node pattern)
- save_node_pattern_summary: Save summary.json ranking edge variations within a node pattern
- save_summary: Save summary.json in leaf folders (aggregated stats)
- save_all_samples: Save samples.json in leaf folders (all raw sample data)
"""

import json
import os
from dataclasses import asdict
from typing import TYPE_CHECKING

from src.circuit import make_subcircuit_idx
from src.infra import parse_subcircuit_key

if TYPE_CHECKING:
    from src.schemas import FaithfulnessMetrics, Metrics, ObservationalMetrics

from src.schemas import FaithfulnessCategoryScore, FaithfulnessSummary


def _format_key_for_json(subcircuit_key) -> dict:
    """Format a subcircuit key for JSON output."""
    if isinstance(subcircuit_key, (tuple, list)):
        return {"node_pattern": subcircuit_key[0], "edge_variant_rank": subcircuit_key[1]}
    return {"index": subcircuit_key}


def rank_subcircuits(
    subcircuit_scores: list[dict],
    key: str = "overall",
    reverse: bool = True,
) -> list[dict]:
    """Rank subcircuits by a score field.

    This is the single source of truth for ranking logic.
    Change this function to change ranking everywhere.

    Args:
        subcircuit_scores: List of dicts with score fields
        key: Which score field to sort by (default: "overall")
        reverse: If True, higher scores rank first (default: True)

    Returns:
        Sorted list with "rank" field added (1-indexed)
    """
    sorted_list = sorted(subcircuit_scores, key=lambda x: x.get(key, 0), reverse=reverse)
    for i, item in enumerate(sorted_list):
        item["rank"] = i + 1
    return sorted_list


def compute_observational_metrics(observational: "ObservationalMetrics") -> dict:
    """Compute observational metrics dict from ObservationalMetrics with nested structure.

    Returns nested dict structure:
    {
        "noise_perturbations": {
            "n_samples": 100,
            "gate_accuracy": 0.95,
            "subcircuit_accuracy": 0.93,
            "agreement_bit": 0.98,
            "agreement_best": 0.99,
            "mse_mean": 0.001
        },
        "out_distribution_transformations": {
            "multiply": {
                "positive": {"n_samples": 50, "agreement": 0.92},
                "negative": {"n_samples": 50, "agreement": 0.88}
            },
            "add": {"n_samples": 100, "agreement": 0.95},
            ...
        },
        "overall_score": 0.91
    }
    """
    # Noise perturbation metrics (prefer stored aggregate n_samples when raw samples are omitted)
    noise = observational.noise
    noise_samples = noise.samples if noise else []
    noise_n = noise.n_samples if (noise and noise.n_samples) else len(noise_samples)
    noise_metrics = {
        "n_samples": noise_n,
        "gate_accuracy": noise.gate_accuracy if noise else 0,
        "subcircuit_accuracy": noise.subcircuit_accuracy if noise else 0,
        "agreement_bit": noise.similarity.bit if noise else 0,
        "agreement_best": noise.similarity.best if noise else 0,
        "mse_mean": 1.0 - noise.similarity.logit if noise else 0,
    }

    # OOD per-type metrics: use precomputed aggregates if raw sample list is empty
    ood = observational.ood
    ood_samples = ood.samples if ood else []
    if ood_samples:
        ood_by_type: dict[str, list] = {}
        for sample in ood_samples:
            st = getattr(sample, "sample_type", "multiply_positive")
            ood_by_type.setdefault(st, []).append(sample)

        def compute_ood_metrics(samples):
            n = len(samples)
            agreement = sum(s.agreement_bit for s in samples) / n if n > 0 else 0.0
            return {"n_samples": n, "agreement": agreement}

        multiply_pos = compute_ood_metrics(ood_by_type.get("multiply_positive", []))
        multiply_neg = compute_ood_metrics(ood_by_type.get("multiply_negative", []))
        add_metrics = compute_ood_metrics(ood_by_type.get("add", []))
        subtract_metrics = compute_ood_metrics(ood_by_type.get("subtract", []))
        bimodal_order = compute_ood_metrics(ood_by_type.get("bimodal", []))
        bimodal_inv = compute_ood_metrics(ood_by_type.get("bimodal_inv", []))
    elif ood:
        multiply_pos = {"n_samples": ood.multiply_positive_n_samples, "agreement": ood.multiply_positive_agreement}
        multiply_neg = {"n_samples": ood.multiply_negative_n_samples, "agreement": ood.multiply_negative_agreement}
        add_metrics = {"n_samples": ood.add_n_samples, "agreement": ood.add_agreement}
        subtract_metrics = {"n_samples": ood.subtract_n_samples, "agreement": ood.subtract_agreement}
        bimodal_order = {"n_samples": ood.bimodal_n_samples, "agreement": ood.bimodal_agreement}
        bimodal_inv = {"n_samples": ood.bimodal_inv_n_samples, "agreement": ood.bimodal_inv_agreement}
    else:
        empty = {"n_samples": 0, "agreement": 0.0}
        multiply_pos = multiply_neg = add_metrics = subtract_metrics = bimodal_order = bimodal_inv = empty

    ood_metrics = {
        "multiply": {
            "positive": multiply_pos,
            "negative": multiply_neg,
        },
        "add": add_metrics,
        "subtract": subtract_metrics,
        "bimodal": {
            "order_preserving": bimodal_order,
            "inverted": bimodal_inv,
        },
    }

    # Overall score: average of all agreements whose category has samples (preserving 0.0)
    category_pairs = [
        (noise_metrics["agreement_bit"], noise_metrics["n_samples"]),
        (multiply_pos["agreement"], multiply_pos["n_samples"]),
        (multiply_neg["agreement"], multiply_neg["n_samples"]),
        (add_metrics["agreement"], add_metrics["n_samples"]),
        (subtract_metrics["agreement"], subtract_metrics["n_samples"]),
        (bimodal_order["agreement"], bimodal_order["n_samples"]),
        (bimodal_inv["agreement"], bimodal_inv["n_samples"]),
    ]
    valid_agreements = [ag for ag, n in category_pairs if n > 0]
    overall = sum(valid_agreements) / len(valid_agreements) if valid_agreements else 0.0

    return {
        "noise_perturbations": noise_metrics,
        "out_distribution_transformations": ood_metrics,
        "overall_score": overall,
    }


def compute_interventional_metrics(faithfulness: "FaithfulnessMetrics") -> dict:
    """Compute InterventionalMetrics from FaithfulnessMetrics with nested structure.

    Returns nested dict structure:
    {
        "in_circuit": {
            "in_distribution": {"n_interventions": 10, "mean_bit_similarity": 0.95, "mean_logit_similarity": 0.92},
            "out_distribution": {"n_interventions": 10, "mean_bit_similarity": 0.88, "mean_logit_similarity": 0.85}
        },
        "out_circuit": {
            "in_distribution": {...},
            "out_distribution": {...}
        },
        "component_scores": {"in_circuit_id": 0.95, "out_circuit_id": 0.90, ...},
        "n_components_averaged": 2,
        "overall_score": 0.92
    }

    Uses availability-aware averaging: only components with n_interventions > 0 contribute to overall_score.
    """
    def compute_stats(stats_dict):
        if not stats_dict:
            return {"n_interventions": 0, "mean_bit_similarity": None, "mean_logit_similarity": None}
        bit_sims = [ps.mean.bit for ps in stats_dict.values()]
        logit_sims = [ps.mean.logit for ps in stats_dict.values()]
        return {
            "n_interventions": len(stats_dict),
            "mean_bit_similarity": sum(bit_sims) / len(bit_sims) if bit_sims else None,
            "mean_logit_similarity": sum(logit_sims) / len(logit_sims) if logit_sims else None,
        }

    interventional = faithfulness.interventional
    in_circuit_id = compute_stats(interventional.in_circuit_stats if interventional else {})
    in_circuit_ood = compute_stats(interventional.in_circuit_stats_ood if interventional else {})
    out_circuit_id = compute_stats(interventional.out_circuit_stats if interventional else {})
    out_circuit_ood = compute_stats(interventional.out_circuit_stats_ood if interventional else {})

    # Build component scores dict (None for unavailable components)
    component_scores = {
        "in_circuit_id": in_circuit_id["mean_bit_similarity"],
        "out_circuit_id": out_circuit_id["mean_bit_similarity"],
        "in_circuit_ood": in_circuit_ood["mean_bit_similarity"],
        "out_circuit_ood": out_circuit_ood["mean_bit_similarity"],
    }

    # Overall: average only available components (those with n_interventions > 0)
    available_scores = [s for s in component_scores.values() if s is not None]
    n_components_averaged = len(available_scores)
    overall = sum(available_scores) / n_components_averaged if available_scores else 0.0

    return {
        "in_circuit": {
            "in_distribution": in_circuit_id,
            "out_distribution": in_circuit_ood,
        },
        "out_circuit": {
            "in_distribution": out_circuit_id,
            "out_distribution": out_circuit_ood,
        },
        "component_scores": component_scores,
        "n_components_averaged": n_components_averaged,
        "overall_score": overall,
    }


def compute_counterfactual_metrics(faithfulness: "FaithfulnessMetrics") -> dict:
    """Compute CounterfactualMetrics from FaithfulnessMetrics with nested structure.

    Returns nested dict structure matching 2x2 matrix:
    {
        "denoising": {
            "in_circuit": {"score": 0.95, "label": "sufficiency"},
            "out_circuit": {"score": 0.92, "label": "completeness"},
            "n_pairs": 40
        },
        "noising": {
            "in_circuit": {"score": 0.88, "label": "necessity"},
            "out_circuit": {"score": 0.90, "label": "independence"},
            "n_pairs": 40
        },
        "overall_score": 0.91
    }
    """
    cf = faithfulness.counterfactual
    suff = cf.mean_sufficiency if cf else 0.0
    comp = cf.mean_completeness if cf else 0.0
    nec = cf.mean_necessity if cf else 0.0
    ind = cf.mean_independence if cf else 0.0

    n_denoising = (len(cf.sufficiency_effects) + len(cf.completeness_effects)) if cf else 0
    n_noising = (len(cf.necessity_effects) + len(cf.independence_effects)) if cf else 0

    # Use availability-aware overall score (respects legitimate 0.0 scores and skips empty patches)
    if cf and cf.component_scores:
        available = [s for s in cf.component_scores.values() if s is not None]
        overall = sum(available) / len(available) if available else 0.0
    elif cf:
        overall = cf.overall_counterfactual
    else:
        overall = 0.0

    return {
        "denoising": {
            "in_circuit": {
                "score": suff,
                "logit_score": cf.logit_sufficiency if cf else 0.0,
                "label": "sufficiency",
            },
            "out_circuit": {
                "score": comp,
                "logit_score": cf.logit_completeness if cf else 0.0,
                "label": "completeness",
            },
            "n_pairs": n_denoising,
        },
        "noising": {
            "in_circuit": {
                "score": nec,
                "logit_score": cf.logit_necessity if cf else 0.0,
                "label": "necessity",
            },
            "out_circuit": {
                "score": ind,
                "logit_score": cf.logit_independence if cf else 0.0,
                "label": "independence",
            },
            "n_pairs": n_noising,
        },
        "patching_mode": cf.patching_mode if cf else "node",
        "pair_mode": cf.pair_mode if cf else "asymmetric",
        "component_scores": cf.component_scores if cf else {},
        "n_components_averaged": cf.n_components_averaged if cf else 0,
        "overall_score": overall,
        "overall_logit_score": cf.overall_counterfactual_logit if cf else 0.0,
    }


def save_faithfulness_json(
    observational_dir: str | None,
    interventional_dir: str | None,
    counterfactual_dir: str | None,
    faithfulness_dir: str,
    faithfulness: "FaithfulnessMetrics | None",
) -> dict[str, str]:
    """Save summary.json in each faithfulness subfolder."""
    paths = {}
    obs_overall = 0.0
    int_overall = 0.0
    cf_overall = 0.0
    obs_metrics = None
    int_metrics = None
    cf_metrics = None

    # Observational summary.json (from faithfulness.observational)
    observational = faithfulness.observational if faithfulness else None
    # Check if observational has actual data (not just a default empty object)
    has_observational_data = observational and (observational.noise is not None or observational.ood is not None)
    if observational_dir and has_observational_data:
        obs_metrics = compute_observational_metrics(observational)
        obs_overall = obs_metrics.get("overall_score", 0.0)
        path = os.path.join(observational_dir, "summary.json")
        with open(path, "w") as f:
            json.dump(obs_metrics, f, indent=2)
        paths["observational/summary.json"] = path

    # Interventional summary.json
    if interventional_dir and faithfulness:
        int_metrics = compute_interventional_metrics(faithfulness)
        int_overall = int_metrics.get("overall_score", 0.0)
        path = os.path.join(interventional_dir, "summary.json")
        with open(path, "w") as f:
            json.dump(int_metrics, f, indent=2)
        paths["interventional/summary.json"] = path

    # Counterfactual summary.json
    if counterfactual_dir and faithfulness:
        cf_metrics = compute_counterfactual_metrics(faithfulness)
        cf_overall = cf_metrics.get("overall_score", 0.0)
        path = os.path.join(counterfactual_dir, "summary.json")
        with open(path, "w") as f:
            json.dump(cf_metrics, f, indent=2)
        paths["counterfactual/summary.json"] = path

    # Compute epsilon from the SAME component scores used for overall score
    # Epsilon = min distance from 1.0 across components (always positive magnitude)

    # Observational: epsilon from the 7 agreement rates that make up the overall
    obs_epsilon = 0.0
    if observational:
        obs_component_scores = []
        if observational.noise:
            obs_component_scores.append(observational.noise.similarity.bit)
        # Get per-type OOD agreements (fall back to stored aggregates if raw samples omitted)
        if observational.ood:
            ood_types = [
                ("multiply_positive", "multiply_positive_agreement", "multiply_positive_n_samples"),
                ("multiply_negative", "multiply_negative_agreement", "multiply_negative_n_samples"),
                ("add", "add_agreement", "add_n_samples"),
                ("subtract", "subtract_agreement", "subtract_n_samples"),
                ("bimodal", "bimodal_agreement", "bimodal_n_samples"),
                ("bimodal_inv", "bimodal_inv_agreement", "bimodal_inv_n_samples"),
            ]
            if observational.ood.samples:
                ood_by_type: dict[str, list] = {}
                for sample in observational.ood.samples:
                    st = getattr(sample, "sample_type", "multiply_positive")
                    ood_by_type.setdefault(st, []).append(sample)
                for st, _, _ in ood_types:
                    samples = ood_by_type.get(st, [])
                    if samples:
                        obs_component_scores.append(
                            sum(s.agreement_bit for s in samples) / len(samples)
                        )
            else:
                for _, ag_attr, n_attr in ood_types:
                    if getattr(observational.ood, n_attr, 0) > 0:
                        obs_component_scores.append(getattr(observational.ood, ag_attr, 0.0))
        if obs_component_scores:
            obs_epsilon = abs(min(1.0 - s for s in obs_component_scores))

    # Interventional: epsilon from the 4 mean bit similarities
    int_epsilon = 0.0
    if faithfulness and faithfulness.interventional:
        int_component_scores = []
        for stats_dict in [faithfulness.interventional.in_circuit_stats, faithfulness.interventional.out_circuit_stats,
                          faithfulness.interventional.in_circuit_stats_ood, faithfulness.interventional.out_circuit_stats_ood]:
            if stats_dict:
                bit_sims = [ps.mean.bit for ps in stats_dict.values()]
                if bit_sims:
                    int_component_scores.append(sum(bit_sims) / len(bit_sims))
        if int_component_scores:
            int_epsilon = abs(min(1.0 - s for s in int_component_scores))

    # Counterfactual: epsilon from availability-aware component scores (preserving 0.0)
    cf_epsilon = 0.0
    if faithfulness and faithfulness.counterfactual:
        cf_obj = faithfulness.counterfactual
        if cf_obj.component_scores:
            cf_valid_scores = [s for s in cf_obj.component_scores.values() if s is not None]
        else:
            cf_valid_scores = [
                cf_obj.mean_sufficiency,
                cf_obj.mean_completeness,
                cf_obj.mean_necessity,
                cf_obj.mean_independence,
            ]
        if cf_valid_scores:
            cf_epsilon = abs(min(1.0 - s for s in cf_valid_scores))

    # Summary.json in faithfulness/ with detailed nested structure
    overall_score = (obs_overall + int_overall + cf_overall) / 3.0 if (obs_overall + int_overall + cf_overall) > 0 else 0.0

    # Build detailed summary with all metrics
    detailed_summary = {
        "observational": {
            "score": obs_overall,
            "epsilon": obs_epsilon,
            "details": obs_metrics,  # Will be None if observational was skipped
        },
        "interventional": {
            "score": int_overall,
            "epsilon": int_epsilon,
            "details": int_metrics,  # Will be None if interventional was skipped
        },
        "counterfactual": {
            "score": cf_overall,
            "epsilon": cf_epsilon,
            "details": cf_metrics,  # Will be None if counterfactual was skipped
        },
        "overall": overall_score,
    }

    summary_path = os.path.join(faithfulness_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(detailed_summary, f, indent=2)
    paths["summary.json"] = summary_path

    # Generate explanation.md
    explanation_content = """# Faithfulness Metrics Explanation

## Overview

This folder contains faithfulness analysis results for a neural network subcircuit.
Faithfulness measures how well the identified subcircuit captures the behavior of the full network.

## Score Categories

### 1. Observational (Robustness)

Tests how well the subcircuit agrees with the full network under various input perturbations.

**Noise Perturbations:**
- Gaussian noise added to inputs
- Measures stability under small input changes

**Out-of-Distribution Transformations:**
- **Multiply**: Scale inputs by factors (positive and negative)
- **Add/Subtract**: Add or subtract values from inputs
- **Bimodal**: Map inputs to [-1, 1] range (order-preserving and inverted)

**Aggregation:** Average of agreement rates across all perturbation types.

### 2. Interventional

Tests how the subcircuit responds to internal activation interventions.

**In-Circuit Interventions:**
- Patch activations within the identified subcircuit
- High similarity = subcircuit responds consistently to internal changes

**Out-Circuit Interventions:**
- Patch activations outside the subcircuit
- High similarity = subcircuit is independent of non-circuit components

**Distribution Types:**
- In-distribution: Normal activation values
- Out-of-distribution: Extreme or unusual activation values

**Aggregation:** Average of bit similarities across all patch types and distributions.

### 3. Counterfactual (2x2 Matrix)

Tests causal faithfulness using the activation patching paradigm.

```
                | IN-Circuit Patch    | OUT-Circuit Patch
----------------|---------------------|--------------------
DENOISING       | Sufficiency         | Completeness
(corrupt->clean) | (recovery -> 1)      | (disruption -> 1)
----------------|---------------------|--------------------
NOISING         | Necessity           | Independence
(clean->corrupt) | (disruption -> 1)    | (recovery -> 1)
```

**Denoising Experiments** (run corrupted input, patch with clean activations):
- **Sufficiency**: Patching clean in-circuit -> behavior recovers to clean output
- **Completeness**: Patching clean out-circuit -> behavior stays corrupted (circuit is complete)

**Noising Experiments** (run clean input, patch with corrupted activations):
- **Necessity**: Patching corrupted in-circuit -> behavior changes to corrupted output
- **Independence**: Patching corrupted out-circuit -> behavior stays clean (circuit is self-contained)

**Aggregation:** Average of all four counterfactual scores.

## Epsilon Values

Epsilon represents the minimum margin by which any individual score falls short of 1.0:

```
epsilon = min(1.0 - individual_scores)
```

A lower epsilon means all individual scores are closer to perfect (1.0).
Epsilon = 0 would mean all tests achieved perfect faithfulness.

## File Structure

```
faithfulness/
|- summary.json          # Overall scores and epsilons
|- explanation.md        # This file
|- observational/
|   |-- result.json       # Detailed observational metrics
|- interventional/
|   |-- result.json       # Detailed intervention metrics
|-- counterfactual/
    |-- result.json       # Detailed counterfactual metrics
```

## Interpretation

| Score Range | Interpretation |
|------------|----------------|
| 0.95 - 1.0 | Excellent faithfulness |
| 0.85 - 0.95 | Good faithfulness |
| 0.70 - 0.85 | Moderate faithfulness |
| < 0.70 | Poor faithfulness |

A faithful circuit should score high (>0.85) on all three categories.
"""

    explanation_path = os.path.join(faithfulness_dir, "explanation.md")
    with open(explanation_path, "w") as f:
        f.write(explanation_content)
    paths["explanation.md"] = explanation_path

    return paths


def _compute_subcircuit_scores(
    faithfulness: "FaithfulnessMetrics | None",
) -> dict:
    """Compute observational, interventional, counterfactual scores and epsilons for a subcircuit."""
    # Observational score and epsilon (from faithfulness.observational)
    obs_score = 0.0
    obs_epsilon = 0.0
    observational = faithfulness.observational if faithfulness else None
    if observational:
        obs_component_scores = []
        # Noise agreement
        if observational.noise:
            obs_component_scores.append(observational.noise.similarity.bit)
        # OOD agreement by type (fall back to stored aggregates when raw samples omitted)
        if observational.ood:
            ood_types = [
                ("multiply_positive", "multiply_positive_agreement", "multiply_positive_n_samples"),
                ("multiply_negative", "multiply_negative_agreement", "multiply_negative_n_samples"),
                ("add", "add_agreement", "add_n_samples"),
                ("subtract", "subtract_agreement", "subtract_n_samples"),
                ("bimodal", "bimodal_agreement", "bimodal_n_samples"),
                ("bimodal_inv", "bimodal_inv_agreement", "bimodal_inv_n_samples"),
            ]
            if observational.ood.samples:
                ood_by_type: dict[str, list] = {}
                for sample in observational.ood.samples:
                    st = getattr(sample, "sample_type", "multiply_positive")
                    ood_by_type.setdefault(st, []).append(sample)
                for st, _, _ in ood_types:
                    samples = ood_by_type.get(st, [])
                    if samples:
                        obs_component_scores.append(
                            sum(s.agreement_bit for s in samples) / len(samples)
                        )
            else:
                for _, ag_attr, n_attr in ood_types:
                    if getattr(observational.ood, n_attr, 0) > 0:
                        obs_component_scores.append(getattr(observational.ood, ag_attr, 0.0))
        if obs_component_scores:
            obs_score = sum(obs_component_scores) / len(obs_component_scores)
            obs_epsilon = abs(min(1.0 - s for s in obs_component_scores))

    # Interventional score and epsilon (from faithfulness.interventional)
    # Use availability-aware averaging: only components with data contribute
    int_score = 0.0
    int_epsilon = 0.0
    interventional = faithfulness.interventional if faithfulness else None
    if interventional:
        int_component_scores = []
        stats_dicts = [
            ("in_circuit_id", interventional.in_circuit_stats),
            ("out_circuit_id", interventional.out_circuit_stats),
            ("in_circuit_ood", interventional.in_circuit_stats_ood),
            ("out_circuit_ood", interventional.out_circuit_stats_ood),
        ]
        for name, stats_dict in stats_dicts:
            if stats_dict:
                bit_sims = [ps.mean.bit for ps in stats_dict.values()]
                if bit_sims:
                    int_component_scores.append(sum(bit_sims) / len(bit_sims))
        # Only average components that have data (no artificial 0.0s)
        if int_component_scores:
            int_score = sum(int_component_scores) / len(int_component_scores)
            int_epsilon = abs(min(1.0 - s for s in int_component_scores))

    # Counterfactual score and epsilon (availability-aware, preserving legitimate 0.0 scores)
    cf_score = 0.0
    cf_epsilon = 0.0
    counterfactual = faithfulness.counterfactual if faithfulness else None
    if counterfactual:
        if counterfactual.component_scores:
            cf_valid_scores = [
                s for s in counterfactual.component_scores.values() if s is not None
            ]
        else:
            cf_valid_scores = [
                counterfactual.mean_sufficiency,
                counterfactual.mean_completeness,
                counterfactual.mean_necessity,
                counterfactual.mean_independence,
            ]
        if cf_valid_scores:
            cf_score = sum(cf_valid_scores) / len(cf_valid_scores)
            cf_epsilon = abs(min(1.0 - s for s in cf_valid_scores))

    # Overall score (average only categories that were computed)
    category_scores = []
    if observational is not None and (observational.noise is not None or observational.ood is not None):
        category_scores.append(obs_score)
    if interventional is not None and (
        interventional.in_circuit_stats
        or interventional.out_circuit_stats
        or interventional.in_circuit_stats_ood
        or interventional.out_circuit_stats_ood
    ):
        category_scores.append(int_score)
    if counterfactual is not None and (
        counterfactual.n_components_averaged > 0
        or counterfactual.sufficiency_effects
        or counterfactual.completeness_effects
        or counterfactual.necessity_effects
        or counterfactual.independence_effects
    ):
        category_scores.append(cf_score)
    overall = sum(category_scores) / len(category_scores) if category_scores else 0.0

    return {
        "observational": {"score": obs_score, "epsilon": obs_epsilon},
        "interventional": {"score": int_score, "epsilon": int_epsilon},
        "counterfactual": {"score": cf_score, "epsilon": cf_epsilon},
        "overall": overall,
    }


def save_gate_summary(
    gate_name: str,
    gate_dir: str,
    metrics: "Metrics",
    width: int,
    depth: int,
) -> str:
    """Save summary.json for a specific gate.

    Shows ONLY the best edge variation per node pattern for readability.
    For full edge variation details, see each node pattern's summary.json.

    Creates a clean, readable summary with:
    - Gate name and accuracy
    - Number of node patterns analyzed
    - Best subcircuit per node pattern (ranked by overall score)
    """
    best_keys = metrics.per_gate_bests.get(gate_name, [])
    bests_faith = metrics.per_gate_bests_faith.get(gate_name, [])
    gate_metrics = metrics.per_gate_metrics.get(gate_name)

    # Group by node pattern and find best edge variation per pattern
    node_pattern_best: dict[int, tuple[int, dict, "FaithfulnessMetrics | None"]] = {}

    for i, key in enumerate(best_keys):
        faith = bests_faith[i] if i < len(bests_faith) else None
        scores = _compute_subcircuit_scores(faith)

        node_mask_idx, edge_variant_rank = parse_subcircuit_key(key, width, depth)

        # Keep only the best edge variant per node pattern
        if node_mask_idx not in node_pattern_best:
            node_pattern_best[node_mask_idx] = (edge_variant_rank, scores, faith)
        else:
            _, existing_scores, _ = node_pattern_best[node_mask_idx]
            if scores["overall"] > existing_scores["overall"]:
                node_pattern_best[node_mask_idx] = (edge_variant_rank, scores, faith)

    # Build summaries for best per node pattern
    node_summaries = []
    for node_mask_idx, (edge_variant_rank, scores, _) in node_pattern_best.items():
        subcircuit_idx = make_subcircuit_idx(width, depth, node_mask_idx, edge_variant_rank)
        node_summaries.append({
            "node_pattern": node_mask_idx,
            "best_edge_variant_rank": edge_variant_rank,
            "subcircuit_idx": subcircuit_idx,
            "observational": round(scores["observational"]["score"], 3),
            "interventional": round(scores["interventional"]["score"], 3),
            "counterfactual": round(scores["counterfactual"]["score"], 3),
            "overall": round(scores["overall"], 3),
        })

    # Rank using the standard ranking function
    ranked_summaries = rank_subcircuits(node_summaries, key="overall")

    summary = {
        "gate": gate_name,
        "accuracy": round(gate_metrics.test_acc, 4) if gate_metrics else None,
        "n_node_patterns": len(node_pattern_best),
        "subcircuits": ranked_summaries,
    }

    path = os.path.join(gate_dir, "summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)

    return path


def save_node_pattern_summary(
    node_mask_idx: int,
    node_dir: str,
    edge_variations: list[tuple[int, "FaithfulnessMetrics | None"]],
) -> str:
    """Save summary.json for a node pattern, ranking its edge variants.

    Args:
        node_mask_idx: The node pattern index
        node_dir: Directory for this node pattern (e.g., XOR/node46/)
        edge_variations: List of (edge_variant_rank, faithfulness_metrics) tuples

    Returns:
        Path to the saved summary.json
    """
    # Build edge variant summaries
    edge_summaries = []
    for edge_variant_rank, faith in edge_variations:
        scores = _compute_subcircuit_scores(faith)
        edge_summaries.append({
            "edge_variant_rank": edge_variant_rank,
            "observational": round(scores["observational"]["score"], 3),
            "interventional": round(scores["interventional"]["score"], 3),
            "counterfactual": round(scores["counterfactual"]["score"], 3),
            "overall": round(scores["overall"], 3),
        })

    # Rank using the standard ranking function
    ranked_edges = rank_subcircuits(edge_summaries, key="overall")

    summary = {
        "node_pattern": node_mask_idx,
        "n_edge_variations": len(edge_variations),
        "edge_variations": ranked_edges,
    }

    os.makedirs(node_dir, exist_ok=True)
    path = os.path.join(node_dir, "summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)

    return path


def save_summary(
    output_dir: str,
    faithfulness: "FaithfulnessMetrics | None",
    subcircuit_key: int | tuple[int, int],
) -> str:
    """Save summary.json with aggregated faithfulness metrics.

    This file contains aggregated stats and is saved in leaf folders only.

    Args:
        output_dir: Directory to save to (e.g., XOR/46/0/)
        faithfulness: Full faithfulness metrics
        subcircuit_key: The subcircuit key (int or tuple)

    Returns:
        Path to the saved summary.json
    """
    if faithfulness is None:
        return ""

    key_info = _format_key_for_json(subcircuit_key)

    # Compute all scores
    scores = _compute_subcircuit_scores(faithfulness)

    # Build summary with aggregated breakdowns
    summary = {
        "subcircuit": key_info,
        "scores": scores,
        "observational": compute_observational_metrics(faithfulness.observational) if faithfulness.observational else None,
        "interventional": compute_interventional_metrics(faithfulness) if faithfulness.interventional else None,
        "counterfactual": compute_counterfactual_metrics(faithfulness) if faithfulness.counterfactual else None,
    }

    path = os.path.join(output_dir, "summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)

    return path


def save_all_samples(
    output_dir: str,
    faithfulness: "FaithfulnessMetrics | None",
    subcircuit_key: int | tuple[int, int],
) -> dict[str, str]:
    """Save samples.json files in structured nested folders inside faithfulness/.

    Creates inside output_dir (the faithfulness directory):
        observational/
            noise_perturbations/samples.json
            out_distribution_transformations/samples.json
        interventional/
            in_circuit/in_distribution/samples.json
            in_circuit/out_distribution/samples.json
            out_circuit/in_distribution/samples.json
            out_circuit/out_distribution/samples.json
        counterfactual/
            sufficiency/samples.json
            completeness/samples.json
            necessity/samples.json
            independence/samples.json

    Args:
        output_dir: Faithfulness directory (e.g., XOR/46/0/faithfulness/)
        faithfulness: Full faithfulness metrics
        subcircuit_key: The subcircuit key (int or tuple)

    Returns:
        Dict mapping category paths to saved file paths
    """
    if faithfulness is None:
        return {}

    key_info = _format_key_for_json(subcircuit_key)
    paths = {}

    def sample_to_dict(sample) -> dict:
        """Convert a sample dataclass to dict, handling nested fields.

        Uses to_dict() if available (for lazy tensor->list conversion),
        otherwise falls back to asdict().
        """
        if hasattr(sample, 'to_dict'):
            return sample.to_dict()
        return asdict(sample)

    def save_samples_file(subdir: str, samples: list[dict]) -> str:
        """Save samples list to a specific subfolder."""
        folder = os.path.join(output_dir, subdir)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "samples.json")
        data = {"subcircuit": key_info, "samples": samples}
        with open(path, "w") as f:
            json.dump(data, f, separators=(",", ":"))
        return path

    # Observational samples - noise perturbations
    if faithfulness.observational:
        if faithfulness.observational.noise and faithfulness.observational.noise.samples:
            noise_samples = [sample_to_dict(s) for s in faithfulness.observational.noise.samples]
            paths["observational/noise_perturbations"] = save_samples_file(
                "observational/noise_perturbations", noise_samples
            )

        # OOD transformations
        if faithfulness.observational.ood and faithfulness.observational.ood.samples:
            ood_samples = [sample_to_dict(s) for s in faithfulness.observational.ood.samples]
            paths["observational/out_distribution_transformations"] = save_samples_file(
                "observational/out_distribution_transformations", ood_samples
            )

    # Interventional samples - nested by circuit location and distribution
    if faithfulness.interventional:
        # in_circuit / in_distribution
        in_circuit_id = []
        for patch_key, stats in faithfulness.interventional.in_circuit_stats.items():
            if stats.samples:
                for s in stats.samples:
                    d = sample_to_dict(s)
                    d["patch_key"] = patch_key
                    in_circuit_id.append(d)
        if in_circuit_id:
            paths["interventional/in_circuit/in_distribution"] = save_samples_file(
                "interventional/in_circuit/in_distribution", in_circuit_id
            )

        # in_circuit / out_distribution
        in_circuit_ood = []
        for patch_key, stats in faithfulness.interventional.in_circuit_stats_ood.items():
            if stats.samples:
                for s in stats.samples:
                    d = sample_to_dict(s)
                    d["patch_key"] = patch_key
                    in_circuit_ood.append(d)
        if in_circuit_ood:
            paths["interventional/in_circuit/out_distribution"] = save_samples_file(
                "interventional/in_circuit/out_distribution", in_circuit_ood
            )

        # out_circuit / in_distribution
        out_circuit_id = []
        for patch_key, stats in faithfulness.interventional.out_circuit_stats.items():
            if stats.samples:
                for s in stats.samples:
                    d = sample_to_dict(s)
                    d["patch_key"] = patch_key
                    out_circuit_id.append(d)
        if out_circuit_id:
            paths["interventional/out_circuit/in_distribution"] = save_samples_file(
                "interventional/out_circuit/in_distribution", out_circuit_id
            )

        # out_circuit / out_distribution
        out_circuit_ood = []
        for patch_key, stats in faithfulness.interventional.out_circuit_stats_ood.items():
            if stats.samples:
                for s in stats.samples:
                    d = sample_to_dict(s)
                    d["patch_key"] = patch_key
                    out_circuit_ood.append(d)
        if out_circuit_ood:
            paths["interventional/out_circuit/out_distribution"] = save_samples_file(
                "interventional/out_circuit/out_distribution", out_circuit_ood
            )

    # Counterfactual samples - by effect type
    if faithfulness.counterfactual:
        if faithfulness.counterfactual.sufficiency_effects:
            suff_samples = [sample_to_dict(s) for s in faithfulness.counterfactual.sufficiency_effects]
            paths["counterfactual/sufficiency"] = save_samples_file(
                "counterfactual/sufficiency", suff_samples
            )

        if faithfulness.counterfactual.completeness_effects:
            comp_samples = [sample_to_dict(s) for s in faithfulness.counterfactual.completeness_effects]
            paths["counterfactual/completeness"] = save_samples_file(
                "counterfactual/completeness", comp_samples
            )

        if faithfulness.counterfactual.necessity_effects:
            nec_samples = [sample_to_dict(s) for s in faithfulness.counterfactual.necessity_effects]
            paths["counterfactual/necessity"] = save_samples_file(
                "counterfactual/necessity", nec_samples
            )

        if faithfulness.counterfactual.independence_effects:
            ind_samples = [sample_to_dict(s) for s in faithfulness.counterfactual.independence_effects]
            paths["counterfactual/independence"] = save_samples_file(
                "counterfactual/independence", ind_samples
            )

    return paths
