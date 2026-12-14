"""
Save functions for experiment results.

Changes to this module should be reflected in README.md.

Structure:
    runs/run_{timestamp}/
        summary.json          - Ranked results across all trials and gates
        explanation.md        - How to read this folder
        config.json           - ExperimentConfig only
        trial_org.json        - Maps sweep parameters (width, depth, etc.) to trial IDs
        circuits.json         - Subcircuit masks and structure analysis (run-level)
        training_data/
            train.pt          - Training data tensors (x, y)
            val.pt            - Validation data tensors (x, y)
            test.pt           - Test data tensors (x, y)
            metadata.json     - Data shapes and gate names
        profiling/
            profiling.json    - Timing data (events, phase durations)
        trials/
            {trial_id}/
                summary.json      - Trial-level ranked results
                explanation.md    - How to read this folder
                config.json       - Full effective config (device, debug, + all trial params)
                setup.json        - TrialSetup (legacy, subset of config.json)
                metrics.json      - Metrics (training, per-gate, robustness, faithfulness)
                tensors.pt        - Test data, activations, weights
                all_gates/
                    model.pt
                gates/
                    {gate_name}/
                        summary.json      - Gate-level ranked subcircuits
                        explanation.md    - How to read this folder
                        full/
                            decomposed_model.pt
                        {subcircuit_idx}/
                            decomposed_model.pt
                spd/                    - SPD decomposition outputs
                    config.json         - SPD configuration used
                    decomposed_model.pt - Trained decomposed model
                    estimate.json       - Subcircuit clustering results
                    component_importance.npy - Per-component importance scores
                    coactivation_matrix.npy  - Component coactivation matrix
                    clustering/
                        assignments.json    - Full clustering data
                        importance_matrix.npy
                        coactivation_matrix.npy
                    visualizations/
                        importance_heatmap.png
                        coactivation_matrix.png
                        components_as_circuits.png
                        uv_matrices.png
                        summary.png
                    clusters/
                        {cluster_idx}/
                            analysis.json
"""

import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from src.analysis.subcircuit_ranking import (
    ALL_SUBCIRCUIT_METRICS,
    DEFAULT_SUBCIRCUIT_METRICS,
    SUBCIRCUIT_METRICS_RANKING,
    extract_all_metrics,
    filter_and_rank_subcircuit_metrics,
    get_ranking_dict,
    get_ranking_tuple,
)
from src.circuit.enumeration import parse_subcircuit_idx
from src.circuit.precompute import compute_edge_mask_idx
from src.schemas import ExperimentResult
from src.serialization import filter_non_serializable
from src.persistence.summary import build_run_summary

# =============================================================================
# Explanation Templates
# =============================================================================


def _save_json(data: dict, path: Path):
    """Save dict as formatted JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def _save_json_compact(data: dict, path: Path):
    """Save large dict as compact JSON (no whitespace indentation) for faster I/O."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"), default=str)


def _save_gates_registry(result, run_dir: Path):
    """Save gates.json with gate name to base gate function mapping.

    This documents which gate function each gate name uses, supporting
    repeated gates like ["XOR", "XOR"] -> ["XOR", "XOR_2"].
    """
    from src.domain import build_gate_registry, get_max_n_inputs, resolve_gate

    # Get gate names from first trial
    first_trial = next(iter(result.trials.values()), None)
    if first_trial is None:
        return

    gate_names = first_trial.setup.model_params.logic_gates

    # Build registry
    registry = build_gate_registry(gate_names)
    max_n_inputs = get_max_n_inputs(gate_names)

    gates_data = {
        "description": "Mapping from gate name to base gate function. Supports repeated gates and mixed input sizes.",
        "max_n_inputs": max_n_inputs,
        "gates": [
            {
                "name": name,
                "base_gate": base,
                "n_inputs": resolve_gate(name).n_inputs,
                "index": idx,
            }
            for idx, (name, base) in enumerate(registry.items())
        ],
        "registry": registry,
    }
    _save_json(gates_data, run_dir / "gates.json")


def _save_summary_by_gate(result, run_dir: Path):
    """Save summary_by_gate.json with per-gate aggregated metrics across all trials."""
    from src.circuit import parse_subcircuit_idx
    from src.domain import get_base_gate_name

    gate_summaries = {}

    for trial_id, trial in result.trials.items():
        # Get architecture for parsing flat indices
        width = trial.setup.model_params.width
        depth = trial.setup.model_params.depth

        for gate_name, gate_metrics in trial.metrics.per_gate_metrics.items():
            if gate_name not in gate_summaries:
                gate_summaries[gate_name] = {
                    "gate_name": gate_name,
                    "base_gate": get_base_gate_name(gate_name),
                    "n_trials": 0,
                    "per_trial": [],
                }

            summary = gate_summaries[gate_name]
            summary["n_trials"] += 1

            # Get test accuracy for this gate
            gate_test_acc = getattr(gate_metrics, "test_acc", None)

            # Get best subcircuit by accuracy
            sc_metrics = getattr(gate_metrics, "subcircuit_metrics", [])
            sorted_by_acc = sorted(
                sc_metrics, key=lambda x: getattr(x, "accuracy", 0) or 0, reverse=True
            )

            # Get faithfulness metrics and their flat indices
            bests_indices = trial.metrics.per_gate_bests.get(gate_name, [])
            faith_list = trial.metrics.per_gate_bests_faith.get(gate_name, [])

            # Build mapping from node_mask_idx to (edge_variant_rank, faithfulness)
            faith_by_node_idx = {}
            for flat_idx, faith in zip(bests_indices, faith_list):
                node_mask_idx, edge_variant_rank = parse_subcircuit_idx(width, depth, flat_idx)
                # Store by node_mask_idx (prefer edge_variant_rank 0 if multiple)
                if node_mask_idx not in faith_by_node_idx or edge_variant_rank == 0:
                    faith_by_node_idx[node_mask_idx] = (edge_variant_rank, faith)

            if sorted_by_acc:
                best = sorted_by_acc[0]

                # Get edge_variant_rank for this node_mask_idx
                edge_info = faith_by_node_idx.get(best.idx)
                edge_variant_rank = edge_info[0] if edge_info else 0

                trial_entry = {
                    "trial_id": trial_id,
                    "gate_test_acc": gate_test_acc,
                    "top_subcircuit": {
                        "_description": "Subcircuit with highest accuracy for this gate",
                        "node_mask_idx": best.idx,
                        "edge_variant_rank": edge_variant_rank,
                        "accuracy": best.accuracy,
                        "bit_similarity": best.bit_similarity,
                    },
                }

                # Add faithfulness if available for this subcircuit
                if edge_info:
                    _, top_ranked_faith = edge_info
                    trial_entry["top_subcircuit"]["faithfulness"] = {
                        "_description": "Faithfulness scores for the top-ranked subcircuit",
                        "observational": (
                            top_ranked_faith.observational.overall_observational
                            if top_ranked_faith.observational else None
                        ),
                        "interventional": (
                            top_ranked_faith.interventional.overall_interventional
                            if top_ranked_faith.interventional else None
                        ),
                        "counterfactual": (
                            top_ranked_faith.counterfactual.overall_counterfactual
                            if top_ranked_faith.counterfactual else None
                        ),
                        "overall": top_ranked_faith.overall_faithfulness,
                    }

                summary["per_trial"].append(trial_entry)

    # Helper to safely compute mean
    def safe_mean(lst):
        valid = [x for x in lst if x is not None and not (isinstance(x, float) and x != x)]
        return sum(valid) / len(valid) if valid else None

    # Compute aggregate statistics
    for gate_name, summary in gate_summaries.items():
        # Extract values from per_trial for aggregation
        test_accs = [t["gate_test_acc"] for t in summary["per_trial"] if t.get("gate_test_acc") is not None]
        sc_accs = [t["top_subcircuit"]["accuracy"] for t in summary["per_trial"] if t.get("top_subcircuit", {}).get("accuracy") is not None]

        obs_scores = []
        int_scores = []
        cf_scores = []
        overall_scores = []
        for t in summary["per_trial"]:
            faith = t.get("top_subcircuit", {}).get("faithfulness", {})
            if faith.get("observational") is not None:
                obs_scores.append(faith["observational"])
            if faith.get("interventional") is not None:
                int_scores.append(faith["interventional"])
            if faith.get("counterfactual") is not None:
                cf_scores.append(faith["counterfactual"])
            if faith.get("overall") is not None:
                overall_scores.append(faith["overall"])

        summary["aggregated"] = {
            "_description": "Statistics aggregated across all trials for this gate",
            "avg_gate_test_acc": safe_mean(test_accs),
            "avg_top_subcircuit_acc": safe_mean(sc_accs),
            "min_top_subcircuit_acc": min(sc_accs) if sc_accs else None,
            "max_top_subcircuit_acc": max(sc_accs) if sc_accs else None,
            "avg_observational": safe_mean(obs_scores),
            "avg_interventional": safe_mean(int_scores),
            "avg_counterfactual": safe_mean(cf_scores),
            "avg_overall_faithfulness": safe_mean(overall_scores),
        }

    _save_json(
        {
            "_description": (
                "Per-gate summary aggregated across all trials. "
                "For each gate, shows the top subcircuit (ranked by accuracy) from each trial, "
                "along with its faithfulness scores if available."
            ),
            "gates": gate_summaries,
        },
        run_dir / "summary_by_gate.json",
    )


def _build_trial_organization(result: ExperimentResult) -> dict:
    """Build trial organization dict mapping sweep parameters to trial IDs.

    Structure:
        sweep_axes: Lists all unique values for each sweep parameter
        trials: List of trial configs with their IDs
        by_axis: Grouped trial IDs by each axis value
    """
    from collections import defaultdict

    # Collect all unique sweep values and trial configs
    widths = set()
    depths = set()
    activations = set()
    learning_rates = set()
    gate_combos = set()
    seeds = set()

    trials_list = []
    by_width = defaultdict(list)
    by_depth = defaultdict(list)
    by_activation = defaultdict(list)
    by_lr = defaultdict(list)
    by_gates = defaultdict(list)
    by_seed = defaultdict(list)

    for trial_id, trial in result.trials.items():
        setup = trial.setup
        mp = setup.model_params
        tp = setup.train_params

        # Extract sweep values
        width = mp.width
        depth = mp.depth
        activation = mp.activation
        lr = tp.learning_rate
        gates = tuple(mp.logic_gates)
        seed = setup.seed

        # Track unique values
        widths.add(width)
        depths.add(depth)
        activations.add(activation)
        learning_rates.add(lr)
        gate_combos.add(gates)
        seeds.add(seed)

        # Build trial entry
        trial_entry = {
            "trial_id": trial_id,
            "width": width,
            "depth": depth,
            "activation": activation,
            "learning_rate": lr,
            "gates": list(gates),
            "seed": seed,
        }
        trials_list.append(trial_entry)

        # Group by axis
        by_width[width].append(trial_id)
        by_depth[depth].append(trial_id)
        by_activation[activation].append(trial_id)
        by_lr[lr].append(trial_id)
        by_gates[",".join(gates)].append(trial_id)
        by_seed[seed].append(trial_id)

    # Build output structure
    trial_org = {
        "description": "Maps sweep parameters to trial IDs for easy lookup",
        "n_trials": len(result.trials),
        "sweep_axes": {
            "width": sorted(widths),
            "depth": sorted(depths),
            "activation": sorted(activations),
            "learning_rate": sorted(learning_rates),
            "gates": [list(g) for g in sorted(gate_combos, key=lambda x: (len(x), x))],
            "seed": sorted(seeds),
        },
        "trials": sorted(
            trials_list,
            key=lambda t: (
                t["width"],
                t["depth"],
                t["activation"],
                t["learning_rate"],
                len(t["gates"]),
                tuple(t["gates"]),
                t["seed"],
            ),
        ),
        "by_axis": {
            "width": {str(k): v for k, v in sorted(by_width.items())},
            "depth": {str(k): v for k, v in sorted(by_depth.items())},
            "activation": dict(sorted(by_activation.items())),
            "learning_rate": {str(k): v for k, v in sorted(by_lr.items())},
            "gates": dict(sorted(by_gates.items())),
            "seed": {str(k): v for k, v in sorted(by_seed.items())},
        },
    }

    return trial_org


def _save_trial_organization(result: ExperimentResult, run_dir: Path) -> dict:
    """Save trial_org.json mapping sweep parameters to trial IDs.

    Returns the trial_org dict for use by enhanced summaries.
    """
    trial_org = _build_trial_organization(result)
    _save_json(trial_org, run_dir / "trial_org.json")
    return trial_org


def _save_enhanced_summaries(result: ExperimentResult, run_dir: Path, trial_org: dict):
    """Save enhanced analysis summaries.

    Creates:
        analysis/
            gate_comparison.json    - Training context comparison
            faithfulness_analysis.json  - Faith-error correlation
        summary.txt               - Human-readable summary
    """
    # Build comprehensive summary
    summary = build_run_summary(result, trial_org)

    # Create analysis directory
    analysis_dir = run_dir / "analysis"
    analysis_dir.mkdir(exist_ok=True)

    # Save gate comparison
    if summary.gate_comparisons:
        gate_comp_data = {
            "_description": (
                "Compare gate performance across training contexts. "
                "Shows how each logic gate (XOR, AND, OR, etc.) performs when trained "
                "alone vs when trained together with other gates in the same network."
            ),
            "_field_definitions": {
                "context": "Which gates were trained together (e.g., 'XOR' = alone, 'XOR,OR' = together)",
                "n_gates": "Number of gates in this training context",
                "n_trials": "Number of experiment trials with this configuration",
                "avg_gate_acc": "Average test accuracy of the full network on this gate (0-1)",
                "avg_subcircuit_acc": "Average accuracy of the best-found subcircuit (0-1)",
                "avg_faithfulness": "Average faithfulness score of the best subcircuit (0-1)",
                "best_context": "Training context that achieved highest accuracy",
                "delta_vs_alone": "Accuracy improvement when training with other gates vs alone",
            },
            "gate_comparisons": {g: c.to_dict() for g, c in summary.gate_comparisons.items()},
        }
        _save_json(gate_comp_data, analysis_dir / "gate_comparison.json")

    # Save faithfulness analysis
    if summary.faithfulness_analysis:
        _save_json(
            summary.faithfulness_analysis.to_dict(),
            analysis_dir / "faithfulness_analysis.json",
        )

    # Save subcircuit mapping
    if summary.subcircuit_mapping:
        mapping_data = {
            "_description": "Track which trials found which subcircuits",
            "subcircuit_mapping": {
                g: [m.to_dict() for m in mappings]
                for g, mappings in summary.subcircuit_mapping.items()
            },
        }
        _save_json(mapping_data, analysis_dir / "subcircuit_mapping.json")

    # Save human-readable summary
    text = summary.to_text()
    (run_dir / "summary.txt").write_text(text)

    # Print summary to stdout
    print(text)


def _save_decision_boundary_visualizations(
    result: ExperimentResult, run_dir: Path, logger=None
):
    """Save decision boundary visualizations for each gate using pre-computed data.

    Uses pre-computed data from trial.decision_boundary_data (computed during trial execution).
    NO model inference happens here - only visualization from pre-computed data.

    Creates:
        visualizations/
            decision_boundaries/
                {gate_name}_decision_boundary.png (for 1D/2D)
                {gate_name}_decision_boundary_3d.png (for 3D)
                {gate_name}_decision_boundary_proj_*.png (2D projections for 3D+)
    """
    from src.visualization.decision_boundary import visualize_all_gates_from_data

    # Get first trial with pre-computed decision boundary data
    first_trial = next(
        (t for t in result.trials.values() if t.decision_boundary_data is not None),
        None,
    )
    if first_trial is None:
        logger and logger.debug(
            "No pre-computed decision boundary data found, skipping visualization"
        )
        return

    gate_data = first_trial.decision_boundary_data
    if not gate_data:
        return

    viz_dir = run_dir / "visualizations" / "decision_boundaries"
    viz_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Save visualizations from pre-computed data
        # Pass loss for full circuit decision boundary plots
        loss = first_trial.metrics.avg_loss if first_trial.metrics else None
        visualize_all_gates_from_data(
            gate_data=gate_data,
            output_dir=str(viz_dir),
            loss=loss,
        )
        logger and logger.info(f"Saved decision boundary visualizations to {viz_dir}")
    except Exception as e:
        logger and logger.warning(
            f"Failed to save decision boundary visualizations: {e}"
        )


def _save_subcircuit_decision_boundaries(
    result: ExperimentResult, run_dir: Path, logger=None
):
    """Save decision boundary visualizations for each analyzed subcircuit.

    Uses pre-computed data from trial.subcircuit_decision_boundary_data.
    NO model inference happens here - only visualization from pre-computed data.

    Creates:
        visualizations/
            subcircuit_boundaries/
                {gate_name}/
                    subcircuit_n{node_mask_idx}_e{edge_idx}_decision_boundary.png
    """
    from src.circuit import parse_subcircuit_idx
    from src.domain import resolve_gate
    from src.visualization.decision_boundary import plot_decision_boundary_from_data

    # Get first trial with pre-computed subcircuit decision boundary data
    first_trial = next(
        (
            t
            for t in result.trials.values()
            if t.subcircuit_decision_boundary_data is not None
        ),
        None,
    )
    if first_trial is None:
        logger and logger.debug(
            "No pre-computed subcircuit decision boundary data found, skipping visualization"
        )
        return

    subcircuit_db_data = first_trial.subcircuit_decision_boundary_data
    if not subcircuit_db_data:
        return

    # Get architecture params for subcircuit index parsing
    width = first_trial.setup.model_params.width
    depth = first_trial.setup.model_params.depth

    viz_dir = run_dir / "visualizations" / "subcircuit_boundaries"

    try:
        for gate_name, subcircuit_data in subcircuit_db_data.items():
            gate_dir = viz_dir / gate_name
            gate_dir.mkdir(parents=True, exist_ok=True)

            gate_n_inputs = resolve_gate(gate_name).n_inputs

            for key, data in subcircuit_data.items():
                # Parse flat subcircuit index
                node_mask_idx, edge_variant_rank = parse_subcircuit_idx(width, depth, key)
                subcircuit_name = f"subcircuit_n{node_mask_idx}_e{edge_variant_rank}"

                try:
                    # Save visualization from pre-computed data
                    output_path = str(gate_dir / f"{subcircuit_name}_decision_boundary")
                    if gate_n_inputs <= 2:
                        output_path += ".png"
                    plot_decision_boundary_from_data(
                        data=data,
                        gate_name=f"{gate_name} ({subcircuit_name})",
                        output_path=output_path,
                    )
                except Exception as e:
                    logger and logger.debug(
                        f"Failed to save subcircuit boundary for {gate_name}/{subcircuit_name}: {e}"
                    )

        logger and logger.info(
            f"Saved subcircuit decision boundary visualizations to {viz_dir}"
        )
    except Exception as e:
        logger and logger.warning(
            f"Failed to save subcircuit decision boundary visualizations: {e}"
        )


def save_results(result: ExperimentResult, run_dir: str | Path, logger=None):
    """
    Save experiment results to disk with clean folder structure.

    Creates:
        config.json           - Experiment configuration
        circuits.json         - Circuit masks and structures (run-level)
        profiling/profiling.json - Profiling data (run-level)
        trials/
            {trial_id}/
                config.json       - Full effective config (device, debug, + trial params)
                setup.json        - Trial setup parameters (legacy)
                metrics.json      - All metrics and analysis results
                tensors.pt        - Tensor data (test samples, activations, weights)
                all_gates/model.pt
                gates/{gate}/full/decomposed_model.pt
                gates/{gate}/{sc_idx}/decomposed_model.pt
    """
    os.makedirs(run_dir, exist_ok=True)
    run_dir = Path(run_dir)

    # Save experiment config
    config_data = filter_non_serializable(asdict(result.config))
    _save_json(config_data, run_dir / "config.json")

    # Save run-level summary and explanation
    run_summary = _generate_run_summary(result)
    _save_json(run_summary, run_dir / "summary.json")
    _save_explanation(run_dir / "explanation.md", RUN_EXPLANATION)

    # Save gates.json with gate name -> base gate function mapping
    _save_gates_registry(result, run_dir)

    # Save circuits at run level (from first trial - all trials share same circuit enumeration)
    _save_run_level_circuits(result, run_dir)

    # Save profiling at run level (aggregate from all trials)
    _save_run_level_profiling(result, run_dir)

    # Save subcircuits folder with rankings
    _save_subcircuits_folder(result, run_dir)

    # Save summary_by_gate.json with per-gate aggregated metrics
    _save_summary_by_gate(result, run_dir)

    # Save trial_org.json mapping sweep parameters to trial IDs
    trial_org = _save_trial_organization(result, run_dir)

    # Save enhanced analysis summaries (gate_comparison, faithfulness_analysis, summary.txt)
    _save_enhanced_summaries(result, run_dir, trial_org)

    # Create trials directory
    trials_dir = run_dir / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)

    # Save decision boundary visualizations (once for first trial's model)
    _save_decision_boundary_visualizations(result, run_dir, logger)

    # Save subcircuit-level decision boundary visualizations
    _save_subcircuit_decision_boundaries(result, run_dir, logger)

    # Save each trial
    for trial_id, trial in result.trials.items():
        trial_dir = trials_dir / trial_id
        trial_dir.mkdir(parents=True, exist_ok=True)

        # 1. Trial-level summary and explanation
        trial_summary = _generate_trial_summary(trial)
        _save_json(trial_summary, trial_dir / "summary.json")
        _save_explanation(trial_dir / "explanation.md", TRIAL_EXPLANATION)

        # 2. Setup JSON - trial parameters
        setup_data = filter_non_serializable(asdict(trial.setup))
        _save_json(setup_data, trial_dir / "setup.json")

        # 3. Config JSON - full effective config (experiment-level + trial-level)
        effective_config = {
            "device": result.config.device,
            "debug": result.config.debug,
            "trial_id": trial_id,
            **setup_data,
        }
        _save_json(effective_config, trial_dir / "config.json")

        # 4. Metrics JSON - training and analysis results
        # Don't call asdict() first - let filter_non_serializable call to_dict()
        # on sample objects so tensors are converted to lists properly
        metrics_data = filter_non_serializable(trial.metrics)
        metrics_data["status"] = trial.status
        metrics_data["trial_id"] = trial.trial_id
        _save_json_compact(metrics_data, trial_dir / "metrics.json")

        # 5. Tensors PT - all tensor data
        _save_tensors(trial, trial_dir, logger)

        # 6. Models
        _save_models(trial, trial_dir, logger)

    # Validate all subfolders have explanation.md
    _validate_explanations(run_dir, logger)


def save_run_summaries_only(result: ExperimentResult, run_dir: str | Path, logger=None):
    """Save ONLY run-level summaries without re-saving trial data.

    Use this when trials are already saved individually via save_single_trial().
    Generates: summary.json, trial_org.json, gates.json, circuits.json,
    summary_by_gate.json, analysis/, profiling/, subcircuits/, etc.

    This is faster than save_results() because it skips per-trial re-saves.
    """
    os.makedirs(run_dir, exist_ok=True)
    run_dir = Path(run_dir)

    # Save experiment config
    config_data = filter_non_serializable(asdict(result.config))
    _save_json(config_data, run_dir / "config.json")

    # Save run-level summary and explanation
    run_summary = _generate_run_summary(result)
    _save_json(run_summary, run_dir / "summary.json")
    _save_explanation(run_dir / "explanation.md", RUN_EXPLANATION)

    # Save gates.json with gate name -> base gate function mapping
    _save_gates_registry(result, run_dir)

    # Save circuits at run level
    _save_run_level_circuits(result, run_dir)

    # Save profiling at run level
    _save_run_level_profiling(result, run_dir)

    # Save subcircuits folder with rankings
    _save_subcircuits_folder(result, run_dir)

    # Save summary_by_gate.json
    _save_summary_by_gate(result, run_dir)

    # Save trial_org.json and get the dict for enhanced summaries
    trial_org = _save_trial_organization(result, run_dir)

    # Save enhanced analysis summaries
    _save_enhanced_summaries(result, run_dir, trial_org)

    # Save decision boundary visualizations
    _save_decision_boundary_visualizations(result, run_dir, logger)

    # Save subcircuit-level decision boundary visualizations
    _save_subcircuit_decision_boundaries(result, run_dir, logger)

    # Validate all subfolders have explanation.md
    _validate_explanations(run_dir, logger)

    logger and logger.info(f"Saved run-level summaries to {run_dir}")

    logger and logger.info(f"Saved results to {run_dir}")


def save_single_trial(trial, run_dir: str | Path, cfg, logger=None):
    """Save a single trial without loading all previous trials.

    OPTIMIZED: Avoids O(n^2) memory/IO by not reloading all previous trials.
    Only saves this trial's folder. Run-level summaries are regenerated
    at experiment end by save_results().

    Args:
        trial: TrialResult to save
        run_dir: Run directory path
        cfg: ExperimentConfig for this run
        logger: Optional logger
    """
    run_dir = Path(run_dir)
    os.makedirs(run_dir, exist_ok=True)

    # Save experiment config (idempotent - same for all trials)
    config_data = filter_non_serializable(asdict(cfg))
    _save_json(config_data, run_dir / "config.json")

    # Create trials directory
    trials_dir = run_dir / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)

    # Save this trial
    trial_dir = trials_dir / trial.trial_id
    trial_dir.mkdir(parents=True, exist_ok=True)

    # 1. Trial-level summary and explanation
    trial_summary = _generate_trial_summary(trial)
    _save_json(trial_summary, trial_dir / "summary.json")
    _save_explanation(trial_dir / "explanation.md", TRIAL_EXPLANATION)

    # 2. Setup JSON - trial parameters
    setup_data = filter_non_serializable(asdict(trial.setup))
    _save_json(setup_data, trial_dir / "setup.json")

    # 3. Config JSON - full effective config (experiment-level + trial-level)
    effective_config = {
        "device": cfg.device,
        "debug": cfg.debug,
        "trial_id": trial.trial_id,
        **setup_data,
    }
    _save_json(effective_config, trial_dir / "config.json")

    # 4. Metrics JSON - training and analysis results
    metrics_data = filter_non_serializable(trial.metrics)
    metrics_data["status"] = trial.status
    metrics_data["trial_id"] = trial.trial_id
    _save_json_compact(metrics_data, trial_dir / "metrics.json")

    # 5. Tensors PT - all tensor data
    _save_tensors(trial, trial_dir, logger)

    # 6. Models
    _save_models(trial, trial_dir, logger)

    logger and logger.info(f"Saved trial {trial.trial_id} to {trial_dir}")


def save_training_data(data, run_dir: str | Path, gate_names: list[str] = None):
    """Save training data to disk.

    Args:
        data: TrialData object with train/val/test datasets
        run_dir: Run directory path
        gate_names: Optional list of gate names for metadata

    Creates:
        training_data/
            train.pt   - {x: tensor, y: tensor}
            val.pt     - {x: tensor, y: tensor}
            test.pt    - {x: tensor, y: tensor}
            metadata.json - shapes and gate info
    """
    run_dir = Path(run_dir)
    data_dir = run_dir / "training_data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Save tensors
    torch.save({"x": data.train.x, "y": data.train.y}, data_dir / "train.pt")
    torch.save({"x": data.val.x, "y": data.val.y}, data_dir / "val.pt")
    torch.save({"x": data.test.x, "y": data.test.y}, data_dir / "test.pt")

    # Save metadata
    metadata = {
        "train_shape": {"x": list(data.train.x.shape), "y": list(data.train.y.shape)},
        "val_shape": {"x": list(data.val.x.shape), "y": list(data.val.y.shape)},
        "test_shape": {"x": list(data.test.x.shape), "y": list(data.test.y.shape)},
        "gate_names": gate_names,
    }
    _save_json(metadata, data_dir / "metadata.json")


def _simplify_circuit_masks(subcircuit: dict) -> dict:
    """Simplify circuit masks for storage per T1.d.2.

    Per spec:
    - node_masks: Only include middle layers (input is never masked,
      output is always 1 for single gate)
    - edge_masks: Organize as if we have 1 output (since we always
      do separate_into_k_mlps)

    Args:
        subcircuit: Dict with 'node_masks' and 'edge_masks' keys

    Returns:
        Simplified subcircuit dict with only middle layer masks
    """
    node_masks = subcircuit.get("node_masks", [])
    edge_masks = subcircuit.get("edge_masks", [])

    # node_masks: exclude input (index 0) and output (last index)
    # Middle layers are indices 1 to n-2 inclusive
    simplified_node_masks = node_masks[1:-1] if len(node_masks) > 2 else []

    # edge_masks: keep as-is since each gate will use adapted version
    # but we could simplify to single output if needed
    # For now, keep edge_masks but note they apply to full architecture
    simplified_edge_masks = edge_masks

    return {
        "idx": subcircuit.get("idx"),
        "node_masks": simplified_node_masks,
        "edge_masks": simplified_edge_masks,
    }


def _save_run_level_circuits(result: ExperimentResult, run_dir: Path):
    """Save circuits.json at run level from first trial.

    Saves simplified circuit masks per T1.d.2:
    - node_masks: Only middle layers (not input/output)
    - edge_masks: Full connections (used with adapt_masks_for_gate)
    - subcircuit_idx, node_mask_idx, edge_mask_idx: Index mappings
    """
    # Get circuits from first trial (all trials share the same circuit enumeration)
    first_trial = next(iter(result.trials.values()), None)
    if first_trial is None:
        return

    # Track unique node patterns to assign node_mask_idx
    seen_node_patterns = {}  # tuple(hidden_masks) -> node_mask_idx
    node_mask_counter = 0
    edge_mask_counts = {}  # node_mask_idx -> count (for edge_mask_idx)

    simplified_subcircuits = []
    for sc in first_trial.subcircuits:
        subcircuit_idx = sc.get("idx", len(simplified_subcircuits))
        node_masks = sc.get("node_masks", [])
        edge_masks = sc.get("edge_masks", [])

        # Simplify node_masks: exclude input (index 0) and output (last index)
        simplified_node_masks = node_masks[1:-1] if len(node_masks) > 2 else []

        # Extract hidden layer pattern for node_mask_idx assignment
        hidden_pattern = tuple(tuple(m) for m in simplified_node_masks)

        # Assign node_mask_idx
        if hidden_pattern not in seen_node_patterns:
            seen_node_patterns[hidden_pattern] = node_mask_counter
            edge_mask_counts[node_mask_counter] = 0
            node_mask_counter += 1
        node_mask_idx = seen_node_patterns[hidden_pattern]

        # Assign edge_mask_idx (increments for each subcircuit with same node pattern)
        edge_mask_idx = edge_mask_counts[node_mask_idx]
        edge_mask_counts[node_mask_idx] += 1

        simplified_subcircuits.append(
            {
                "subcircuit_idx": subcircuit_idx,
                "node_mask_idx": node_mask_idx,
                "edge_mask_idx": edge_mask_idx,
                "node_masks": simplified_node_masks,
                "edge_masks": edge_masks,
            }
        )

    circuits_data = {
        "_description": (
            "Subcircuit masks for all enumerated node patterns. "
            "subcircuit_idx is the flat index, node_mask_idx identifies the node pattern, "
            "edge_mask_idx identifies the edge variant within a node pattern."
        ),
        "subcircuits": simplified_subcircuits,
    }
    _save_json(circuits_data, run_dir / "circuits.json")

    # Save structure analysis separately with clear naming
    structure_data = {
        "_description": (
            "Structural analysis of each node pattern (indexed by node_mask_idx). "
            "Includes sparsity metrics, connectivity, and intervention patch shapes."
        ),
        "structures": first_trial.subcircuit_structure_analysis,
    }
    _save_json(structure_data, run_dir / "structure_analysis.json")


def _save_run_level_profiling(result: ExperimentResult, run_dir: Path):
    """Save profiling data at run level (aggregated from all trials)."""
    profiling_dir = run_dir / "profiling"
    profiling_dir.mkdir(parents=True, exist_ok=True)

    # Aggregate profiling from all trials
    all_profiling = {}
    for trial_id, trial in result.trials.items():
        profiling_data = filter_non_serializable(asdict(trial.profiling))
        all_profiling[trial_id] = profiling_data

    _save_json(all_profiling, profiling_dir / "profiling.json")


def _save_tensors(trial, trial_dir: Path, logger=None):
    """Save trial tensors to tensors.pt."""
    tensors_path = trial_dir / "tensors.pt"
    data = {}

    if trial.test_x is not None:
        data["test_x"] = trial.test_x.cpu()
    if trial.test_y is not None:
        data["test_y"] = trial.test_y.cpu()
    if trial.test_y_pred is not None:
        data["test_y_pred"] = trial.test_y_pred.cpu()
    if trial.activations is not None:
        data["activations"] = [a.cpu() for a in trial.activations]
    if trial.canonical_activations is not None:
        data["canonical_activations"] = {
            label: [a.cpu() for a in acts]
            for label, acts in trial.canonical_activations.items()
        }
    if trial.mean_activations_by_range is not None:
        data["mean_activations_by_range"] = {
            label: [a.cpu() for a in acts]
            for label, acts in trial.mean_activations_by_range.items()
        }
    if trial.layer_weights is not None:
        data["layer_weights"] = [w.cpu() for w in trial.layer_weights]
    if trial.layer_biases is not None:
        data["layer_biases"] = [b.cpu() for b in trial.layer_biases]

    if data:
        torch.save(data, tensors_path)
        logger and logger.info(f"Saved tensors to {tensors_path}")


def _save_models(trial, trial_dir: Path, logger=None):
    """Save model files."""
    # All gates model
    all_gates_dir = trial_dir / "all_gates"
    all_gates_dir.mkdir(parents=True, exist_ok=True)

    if trial.model is not None:
        model_path = all_gates_dir / "model.pt"
        trial.model.save_to_file(str(model_path))


def _generate_run_summary(result: ExperimentResult) -> dict:
    """Generate run-level summary with ranked results across all trials and gates."""
    # Get epsilon from config (default 0.2)
    epsilon = 0.2
    if hasattr(result.config, "base_trial") and hasattr(
        result.config.base_trial, "constraints"
    ):
        epsilon = getattr(result.config.base_trial.constraints, "epsilon", 0.2)

    # Get normalized gate names from first trial (handles repeated gates like XOR, XOR_2)
    first_trial = next(iter(result.trials.values()), None)
    normalized_gates = (
        first_trial.setup.model_params.logic_gates
        if first_trial
        else list(result.config.target_logic_gates)
    )

    summary = {
        "_description": (
            "Run-level summary aggregating results across all trials. "
            "top_subcircuits_by_gate shows top 10 subcircuits per gate ranked by accuracy. "
            "ranked_metrics contains all metrics used for ranking (accuracy first)."
        ),
        "experiment_id": result.experiment_id,
        "n_trials": len(result.trials),
        "gates": normalized_gates,
        "architecture": {
            "width": result.config.base_trial.model_params.width,
            "depth": result.config.base_trial.model_params.depth,
        },
        "epsilon": epsilon,
        "top_subcircuits_by_gate": {},
        "trial_summaries": [],
    }

    # Aggregate results by gate across all trials
    gate_results = {}  # gate -> list of subcircuit result dicts
    for trial_id, trial in result.trials.items():
        trial_summary = {
            "trial_id": trial_id,
            "test_acc": trial.metrics.test_acc,
            "val_acc": trial.metrics.val_acc,
            "gates": {},
        }

        # Get faithfulness data for this trial
        bests_keys = trial.metrics.per_gate_bests or {}
        bests_faith = trial.metrics.per_gate_bests_faith or {}

        for gate, gate_metrics in trial.metrics.per_gate_metrics.items():
            if gate not in gate_results:
                gate_results[gate] = []

            # Build idx -> faithfulness mapping
            gate_best_keys = bests_keys.get(gate, [])
            gate_faith_list = bests_faith.get(gate, [])
            idx_to_faith = {}
            for k, faith in zip(gate_best_keys, gate_faith_list):
                idx = k[0] if isinstance(k, (tuple, list)) else k
                if idx not in idx_to_faith:
                    idx_to_faith[idx] = faith

            # Get subcircuit metrics and find best ones
            sc_metrics = getattr(gate_metrics, "subcircuit_metrics", [])
            sorted_by_acc = sorted(
                sc_metrics, key=lambda x: getattr(x, "accuracy", 0) or 0, reverse=True
            )

            for sm in sorted_by_acc[:5]:  # Top 5 per gate
                acc = sm.accuracy or 0
                faith_data = idx_to_faith.get(sm.idx)
                ranked = filter_and_rank_subcircuit_metrics(
                    sm, faithfulness_data=faith_data
                )
                gate_results[gate].append(
                    {
                        "trial_id": trial_id,
                        "subcircuit_idx": sm.idx,
                        "passes_epsilon": acc >= (1 - epsilon),
                        "ranked_metrics": ranked,
                    }
                )

            trial_summary["gates"][gate] = {
                "top_subcircuit_idx": sorted_by_acc[0].idx if sorted_by_acc else None,
                "top_subcircuit_acc": sorted_by_acc[0].accuracy if sorted_by_acc else None,
            }

        summary["trial_summaries"].append(trial_summary)

    # Rank and store top subcircuits per gate (by first metric value = accuracy)
    for gate, results in gate_results.items():

        def get_first_metric(r):
            vals = r.get("ranked_metrics", {}).get("metric_value", [])
            return vals[0] if vals else 0

        sorted_results = sorted(results, key=get_first_metric, reverse=True)
        summary["top_subcircuits_by_gate"][gate] = sorted_results[:10]

    return summary


def _generate_trial_summary(trial) -> dict:
    """Generate trial-level summary with ranked results per gate."""
    from src.circuit import parse_subcircuit_idx

    # Get epsilon from trial setup
    epsilon = 0.2
    if hasattr(trial, "setup") and hasattr(trial.setup, "constraints"):
        epsilon = getattr(trial.setup.constraints, "epsilon", 0.2)

    # Get architecture for parsing flat indices
    width = trial.setup.model_params.width
    depth = trial.setup.model_params.depth

    gates_summary = {}
    for gate, gate_metrics in trial.metrics.per_gate_metrics.items():
        sc_metrics = getattr(gate_metrics, "subcircuit_metrics", [])
        sorted_by_acc = sorted(
            sc_metrics, key=lambda x: getattr(x, "accuracy", 0) or 0, reverse=True
        )

        # Build mapping from node_mask_idx to (edge_variant_rank, faithfulness)
        # per_gate_bests contains flat indices, per_gate_bests_faith has corresponding metrics
        faith_by_node_idx = {}
        bests_indices = trial.metrics.per_gate_bests.get(gate, [])
        bests_faith = trial.metrics.per_gate_bests_faith.get(gate, [])
        for flat_idx, faith in zip(bests_indices, bests_faith):
            # Parse flat index to get node_mask_idx
            node_mask_idx, edge_variant_rank = parse_subcircuit_idx(width, depth, flat_idx)
            # Store by node_mask_idx (prefer edge_variant_rank 0 if multiple)
            if node_mask_idx not in faith_by_node_idx or edge_variant_rank == 0:
                faith_by_node_idx[node_mask_idx] = (edge_variant_rank, faith)

        top_subcircuits = []
        for rank, sm in enumerate(sorted_by_acc[:5], start=1):
            # Get edge_variant_rank for this node_mask_idx
            faith_info = faith_by_node_idx.get(sm.idx)
            edge_variant_rank = faith_info[0] if faith_info else 0

            entry = {
                "rank": rank,
                "node_mask_idx": sm.idx,
                "edge_variant_rank": edge_variant_rank,
                "accuracy": sm.accuracy,
                "bit_similarity": sm.bit_similarity,
                "passes_epsilon": (sm.accuracy or 0) >= (1 - epsilon),
            }

            # Add faithfulness metrics if available (sm.idx is node_mask_idx)
            # Note: Only subcircuits that passed initial filtering have faithfulness analysis
            if faith_info:
                _, faith = faith_info
                # Build detailed interventional breakdown
                int_detail = None
                if faith.interventional:
                    int_metrics = faith.interventional
                    int_detail = {
                        "overall": int_metrics.overall_interventional,
                        "in_circuit_id": int_metrics.component_scores.get("in_circuit_id"),
                        "out_circuit_id": int_metrics.component_scores.get("out_circuit_id"),
                        "in_circuit_ood": int_metrics.component_scores.get("in_circuit_ood"),
                        "out_circuit_ood": int_metrics.component_scores.get("out_circuit_ood"),
                        "n_components": int_metrics.n_components_averaged,
                    }
                entry["faithfulness"] = {
                    "observational": (
                        faith.observational.overall_observational
                        if faith.observational else None
                    ),
                    "interventional": int_detail,
                    "counterfactual": (
                        faith.counterfactual.overall_counterfactual
                        if faith.counterfactual else None
                    ),
                    "overall": faith.overall_faithfulness,
                }

            top_subcircuits.append(entry)

        gates_summary[gate] = {
            "gate_accuracy": getattr(gate_metrics, "test_acc", None),
            "top_5_subcircuits_by_accuracy": top_subcircuits,
            "_note": "Faithfulness metrics only available for subcircuits that passed epsilon filtering",
        }

    return {
        "_description": (
            "Trial summary showing top 5 subcircuits per gate, ranked by accuracy. "
            "Subcircuits that passed epsilon threshold have faithfulness analysis."
        ),
        "trial_id": trial.trial_id,
        "status": trial.status,
        "model_accuracy": {
            "test": trial.metrics.test_acc,
            "val": trial.metrics.val_acc,
        },
        "training": {
            "avg_loss": trial.metrics.avg_loss,
        },
        "epsilon": epsilon,
        "gates": gates_summary,
    }


RUN_EXPLANATION = """# Run Summary

## Structure

- `summary.json`: Ranked results across all trials and gates
- `config.json`: Experiment configuration
- `trial_org.json`: Maps sweep parameters (width, depth, activation, etc.) to trial IDs
- `circuits.json`: All enumerated subcircuits (shared across trials)
- `profiling/`: Timing information
- `trials/`: Per-trial results

## Key Metrics

Let M = trained MLP, G_k = gate k's subnetwork, S_i = subcircuit i.

- **accuracy**: Pr[S_i(x) = G_k(x)] over test set
- **bit_similarity**: mean(1 - |S_i(x) - G_k(x)|) for binary outputs
- **faithfulness**: Combined metric from observational, interventional, counterfactual tests

## Reading summary.json

`best_subcircuits_by_gate[gate]` lists top subcircuits ranked by accuracy.
Each entry has: subcircuit_idx, accuracy, bit_similarity, faithfulness.
"""


TRIAL_EXPLANATION = """# Trial Summary

## Structure

- `summary.json`: Trial-level ranked results
- `config.json`: Full effective config (device, debug, + all trial parameters)
- `setup.json`: Trial hyperparameters (legacy, subset of config.json)
- `metrics.json`: Full metrics data
- `tensors.pt`: Test data, activations, weights
- `all_gates/model.pt`: Trained MLP
- `gates/{name}/`: Per-gate subcircuit analysis

## Key Metrics

- **test_acc**: Accuracy on test set
- **val_acc**: Accuracy on validation set
- **gates.{name}.best_subcircuits**: Top subcircuits for each gate
"""


def _save_explanation(path: Path, content: str):
    """Save explanation markdown file."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def _validate_explanations(run_dir: Path, logger=None):
    """Validate that all core subfolders have explanation.md files.

    Only checks folders created by save.py (not optional visualization folders).

    Raises:
        AssertionError: If any required folder is missing explanation.md
    """
    missing_explanations = []

    # Check run-level (always required)
    if (run_dir / "summary.json").exists() and not (run_dir / "explanation.md").exists():
        missing_explanations.append(str(run_dir))

    # Check subcircuits folder (created by save.py)
    subcircuits_dir = run_dir / "subcircuits"
    if subcircuits_dir.exists():
        if not (subcircuits_dir / "explanation.md").exists():
            missing_explanations.append(str(subcircuits_dir))

    # Check trials (created by save.py)
    trials_dir = run_dir / "trials"
    if trials_dir.exists():
        for trial_dir in trials_dir.iterdir():
            if trial_dir.is_dir():
                # Check trial folder
                if (trial_dir / "summary.json").exists() and not (trial_dir / "explanation.md").exists():
                    missing_explanations.append(str(trial_dir))

    if missing_explanations:
        error_msg = (
            f"Missing explanation.md files in {len(missing_explanations)} folders:\n"
            + "\n".join(f"  - {path}" for path in missing_explanations[:10])
        )
        if len(missing_explanations) > 10:
            error_msg += f"\n  ... and {len(missing_explanations) - 10} more"
        logger and logger.error(error_msg)
        raise AssertionError(error_msg)

    logger and logger.info("All required folders have explanation.md files")


def _save_subcircuits_folder(result: ExperimentResult, run_dir: Path):
    """Save subcircuits/ folder with score rankings and mappings.

    Creates:
        subcircuits/
            subcircuit_score_ranking.json      - Rankings by gate with all faithfulness scores
            subcircuit_score_ranking_per_trial.json - Per-trial rankings
            mask_idx_map.json                  - Mapping (node_mask_idx, edge_mask_idx) -> subcircuit_idx
            explanation.md                     - How to read these files
    """
    subcircuits_dir = run_dir / "subcircuits"
    subcircuits_dir.mkdir(parents=True, exist_ok=True)

    # Get epsilon and architecture from config
    epsilon = 0.2
    width = 3
    depth = 2
    if hasattr(result.config, "base_trial"):
        if hasattr(result.config.base_trial, "constraints"):
            epsilon = getattr(result.config.base_trial.constraints, "epsilon", 0.2)
        if hasattr(result.config.base_trial, "model_params"):
            width = getattr(result.config.base_trial.model_params, "width", 3)
            depth = getattr(result.config.base_trial.model_params, "depth", 2)

    # Aggregate scores by (gate, subcircuit_idx) across all trials
    # Now including faithfulness scores (observational, interventional, counterfactual)
    gate_subcircuit_data = {}  # gate -> subcircuit_idx -> list of score dicts

    per_trial_rankings = {}  # trial_id -> gate -> rankings

    for trial_id, trial in result.trials.items():
        per_trial_rankings[trial_id] = {}
        bests_keys = trial.metrics.per_gate_bests or {}
        bests_faith = trial.metrics.per_gate_bests_faith or {}

        for gate, gate_metrics in trial.metrics.per_gate_metrics.items():
            if gate not in gate_subcircuit_data:
                gate_subcircuit_data[gate] = {}

            # Build node_mask_idx -> first faithfulness mapping for this gate
            # Keys are (node_mask_idx, edge_mask_idx) tuples, we want to map by node_mask_idx
            gate_best_keys = bests_keys.get(gate, [])
            gate_faith_list = bests_faith.get(gate, [])
            node_mask_idx_to_faith = {}  # node_mask_idx -> first FaithfulnessMetrics
            for k, faith in zip(gate_best_keys, gate_faith_list):
                if isinstance(k, (tuple, list)):
                    node_mask_idx = k[0]
                else:
                    node_mask_idx = k
                # Only keep first faithfulness per node_mask_idx (best edge variant)
                if node_mask_idx not in node_mask_idx_to_faith:
                    node_mask_idx_to_faith[node_mask_idx] = faith

            sc_metrics = getattr(gate_metrics, "subcircuit_metrics", [])
            trial_ranking = []

            for sm in sc_metrics:
                idx = sm.idx
                acc = sm.accuracy or 0

                # Get faithfulness data for this subcircuit by node_mask_idx
                faith_data = node_mask_idx_to_faith.get(idx)

                # Extract faithfulness scores
                obs_score = None
                int_score = None
                cf_score = None
                if faith_data:
                    if (
                        hasattr(faith_data, "observational")
                        and faith_data.observational
                    ):
                        obs = faith_data.observational
                        obs_score = getattr(obs, "overall_observational", None)
                    if (
                        hasattr(faith_data, "interventional")
                        and faith_data.interventional
                    ):
                        int_data = faith_data.interventional
                        int_score = getattr(int_data, "overall_interventional", None)
                    if (
                        hasattr(faith_data, "counterfactual")
                        and faith_data.counterfactual
                    ):
                        cf_data = faith_data.counterfactual
                        cf_score = getattr(cf_data, "overall_counterfactual", None)

                if idx not in gate_subcircuit_data[gate]:
                    gate_subcircuit_data[gate][idx] = []

                gate_subcircuit_data[gate][idx].append(
                    {
                        "accuracy": acc,
                        "bit_similarity": sm.bit_similarity,
                        "observational": obs_score,
                        "interventional": int_score,
                        "counterfactual": cf_score,
                    }
                )

                trial_ranking.append(
                    {
                        "subcircuit_idx": idx,
                        "accuracy": acc,
                        "bit_similarity": sm.bit_similarity,
                        "observational": obs_score,
                        "interventional": int_score,
                        "counterfactual": cf_score,
                    }
                )

            trial_ranking.sort(key=lambda x: x.get("accuracy", 0), reverse=True)
            per_trial_rankings[trial_id][gate] = trial_ranking

    # Compute averaged rankings per gate with all scores
    averaged_rankings = {}
    for gate, subcircuit_data in gate_subcircuit_data.items():
        gate_rankings = []
        for idx, data_list in subcircuit_data.items():
            n = len(data_list)
            accs = [d["accuracy"] for d in data_list]
            avg_acc = sum(accs) / n if n > 0 else 0

            # Average faithfulness scores (ignoring None)
            obs_scores = [
                d["observational"] for d in data_list if d["observational"] is not None
            ]
            int_scores = [
                d["interventional"]
                for d in data_list
                if d["interventional"] is not None
            ]
            cf_scores = [
                d["counterfactual"]
                for d in data_list
                if d["counterfactual"] is not None
            ]

            gate_rankings.append(
                {
                    "subcircuit_idx": idx,
                    "avg_accuracy": avg_acc,
                    "n_trials": n,
                    "min_accuracy": min(accs) if accs else 0,
                    "max_accuracy": max(accs) if accs else 0,
                    "passes_epsilon": avg_acc >= (1 - epsilon),
                    "observational": {
                        "avg": sum(obs_scores) / len(obs_scores)
                        if obs_scores
                        else None,
                        "n": len(obs_scores),
                    },
                    "interventional": {
                        "avg": sum(int_scores) / len(int_scores)
                        if int_scores
                        else None,
                        "n": len(int_scores),
                    },
                    "counterfactual": {
                        "avg": sum(cf_scores) / len(cf_scores) if cf_scores else None,
                        "n": len(cf_scores),
                    },
                }
            )
        gate_rankings.sort(key=lambda x: x.get("avg_accuracy", 0), reverse=True)
        averaged_rankings[gate] = gate_rankings

    # Save averaged rankings
    _save_json(
        {
            "epsilon": epsilon,
            "n_trials": len(result.trials),
            "rankings_by_gate": averaged_rankings,
        },
        subcircuits_dir / "subcircuit_score_ranking.json",
    )

    # Save per-trial rankings
    _save_json(
        {
            "epsilon": epsilon,
            "per_trial": per_trial_rankings,
        },
        subcircuits_dir / "subcircuit_score_ranking_per_trial.json",
    )

    # Create mask_idx_map with node_mask_idx, edge_mask_idx -> subcircuit_idx mapping
    first_trial = next(iter(result.trials.values()), None)
    if first_trial and first_trial.subcircuits:
        # Get architecture params for edge_mask_idx computation
        width = first_trial.setup.model_params.width
        depth = first_trial.setup.model_params.depth
        first_sc = first_trial.subcircuits[0] if first_trial.subcircuits else {}
        sample_node_masks = first_sc.get("node_masks", [[1, 1]])
        input_size = len(sample_node_masks[0]) if sample_node_masks else 2

        # Track unique patterns to assign sequential indices
        seen_node_patterns = {}  # tuple(hidden_masks) -> node_mask_idx
        seen_edge_bitmasks = {}  # edge_bitmask -> edge_mask_idx
        node_mask_counter = 0
        edge_mask_counter = 0

        mask_idx_entries = []
        idx_mapping = {}  # (node_mask_idx, edge_mask_idx) -> subcircuit_idx

        for sc in first_trial.subcircuits:
            subcircuit_idx = sc.get("idx", len(mask_idx_entries))
            node_masks = sc.get("node_masks", [])
            edge_masks = sc.get("edge_masks", [])

            # Extract hidden layer masks only (exclude input/output)
            hidden_masks = (
                tuple(tuple(m) for m in node_masks[1:-1]) if len(node_masks) > 2 else ()
            )

            # Assign node_mask_idx (sequential)
            if hidden_masks not in seen_node_patterns:
                seen_node_patterns[hidden_masks] = node_mask_counter
                node_mask_counter += 1
            node_mask_idx = seen_node_patterns[hidden_masks]

            # Compute edge pattern bitmask and assign sequential edge_mask_idx
            edge_bitmask = compute_edge_mask_idx(edge_masks, width, depth, input_size)
            if edge_bitmask not in seen_edge_bitmasks:
                seen_edge_bitmasks[edge_bitmask] = edge_mask_counter
                edge_mask_counter += 1
            edge_mask_idx = seen_edge_bitmasks[edge_bitmask]

            # Compute structural metrics
            hidden_nodes = node_masks[1:-1] if len(node_masks) > 2 else node_masks
            total_hidden = sum(len(m) for m in hidden_nodes)
            active_hidden = sum(sum(m) for m in hidden_nodes)
            node_sparsity = active_hidden / total_hidden if total_hidden > 0 else 0

            total_edges = sum(len(e) * len(e[0]) for e in edge_masks if e and e[0])
            active_edges = sum(sum(sum(row) for row in e) for e in edge_masks if e)
            edge_sparsity = active_edges / total_edges if total_edges > 0 else 0

            # Compute additional topological metrics
            n_active_nodes_per_layer = [sum(m) for m in hidden_nodes]
            connectivity_density = edge_sparsity  # Same as edge_sparsity for now

            mask_idx_entries.append(
                {
                    "subcircuit_idx": subcircuit_idx,
                    "node_mask_idx": node_mask_idx,
                    "edge_mask_idx": edge_mask_idx,
                    "node_sparsity": round(node_sparsity, 4),
                    "edge_sparsity": round(edge_sparsity, 4),
                    "n_hidden_layers": len(hidden_nodes),
                    "active_nodes_per_layer": n_active_nodes_per_layer,
                    "connectivity_density": round(connectivity_density, 4),
                }
            )

            idx_mapping[(node_mask_idx, edge_mask_idx)] = subcircuit_idx

        # Create readable mapping table
        mapping_table = [
            {"node_mask_idx": k[0], "edge_mask_idx": k[1], "subcircuit_idx": v}
            for k, v in sorted(idx_mapping.items())
        ]

        _save_json(
            {
                "description": "Mapping (node_mask_idx, edge_mask_idx) -> subcircuit_idx with structural metrics",
                "architecture": {"width": width, "depth": depth},
                "n_unique_node_patterns": node_mask_counter,
                "mapping": mapping_table,
                "subcircuits": mask_idx_entries,
            },
            subcircuits_dir / "mask_idx_map.json",
        )

    # Save summary.json with key statistics
    n_subcircuits = (
        len(first_trial.subcircuits) if first_trial and first_trial.subcircuits else 0
    )
    summary = {
        "n_subcircuits": n_subcircuits,
        "n_trials": len(result.trials),
        "epsilon": epsilon,
        "gates": list(gate_subcircuit_data.keys()),
        "best_by_gate": {
            gate: rankings[0] if rankings else None
            for gate, rankings in averaged_rankings.items()
        },
        "n_passing_by_gate": {
            gate: sum(1 for r in rankings if r.get("passes_epsilon", False))
            for gate, rankings in averaged_rankings.items()
        },
    }
    _save_json(summary, subcircuits_dir / "summary.json")

    # Compute rankings by node_mask_idx and edge_mask_idx for diagram naming
    # Uses SUBCIRCUIT_METRICS_RANKING for tuple-based sorting (all metrics considered)
    node_mask_metrics = {}  # node_mask_idx -> {metric_name -> list of values}
    edge_mask_metrics = {}  # edge_mask_idx -> {metric_name -> list of values}

    if first_trial and first_trial.subcircuits:
        # Build comprehensive metrics for each subcircuit from trial data
        # Sources: SubcircuitMetrics, FaithfulnessMetrics, structure analysis
        subcircuit_all_metrics = {}  # sc_idx -> {metric_name -> value}

        # 1. Get basic metrics from SubcircuitMetrics (per_gate_metrics)
        for gate_name, gate_metrics in first_trial.metrics.per_gate_metrics.items():
            for sm in gate_metrics.subcircuit_metrics:
                sc_idx = sm.idx
                if sc_idx not in subcircuit_all_metrics:
                    subcircuit_all_metrics[sc_idx] = {m: None for m in SUBCIRCUIT_METRICS_RANKING}
                subcircuit_all_metrics[sc_idx]["accuracy"] = sm.accuracy
                subcircuit_all_metrics[sc_idx]["bit_similarity"] = sm.bit_similarity
                subcircuit_all_metrics[sc_idx]["logit_similarity"] = sm.logit_similarity
                subcircuit_all_metrics[sc_idx]["best_similarity"] = sm.best_similarity

        # 2. Get structure metrics from subcircuit_structure_analysis
        for struct in first_trial.subcircuit_structure_analysis:
            sc_idx = struct.get("node_mask_idx")
            if sc_idx is not None and sc_idx in subcircuit_all_metrics:
                subcircuit_all_metrics[sc_idx]["edge_sparsity"] = struct.get("edge_sparsity")
                subcircuit_all_metrics[sc_idx]["node_sparsity"] = struct.get("node_sparsity")
                subcircuit_all_metrics[sc_idx]["connectivity_density"] = struct.get("connectivity_density")

        # 3. Get faithfulness metrics from per_gate_bests_faith
        # per_gate_bests contains flat indices from make_subcircuit_idx(node_mask_idx, edge_variant_rank)
        # We need to parse them to get node_mask_idx, which is the position in subcircuits list
        for gate_name, faith_list in first_trial.metrics.per_gate_bests_faith.items():
            best_keys = first_trial.metrics.per_gate_bests.get(gate_name, [])
            for i, faith in enumerate(faith_list):
                if i >= len(best_keys):
                    break
                key = best_keys[i]
                # Parse flat index to get node_mask_idx (position in subcircuits list)
                if isinstance(key, (tuple, list)):
                    # Legacy format: (node_mask_idx, edge_variant_rank)
                    sc_idx = key[0]
                else:
                    # Flat index from make_subcircuit_idx - parse to get node_mask_idx
                    node_mask_idx, _edge_rank = parse_subcircuit_idx(width, depth, key)
                    sc_idx = node_mask_idx  # node_mask_idx IS the position index

                if sc_idx not in subcircuit_all_metrics:
                    subcircuit_all_metrics[sc_idx] = {m: None for m in SUBCIRCUIT_METRICS_RANKING}

                # Observational metrics
                if faith.observational:
                    subcircuit_all_metrics[sc_idx]["overall_observational"] = faith.observational.overall_observational
                    if faith.observational.noise:
                        subcircuit_all_metrics[sc_idx]["noise_perturbations_agreement_bit"] = faith.observational.noise.similarity.bit
                        subcircuit_all_metrics[sc_idx]["noise_perturbations_agreement_logit"] = faith.observational.noise.similarity.logit
                    if faith.observational.ood:
                        # Average the OOD agreements
                        ood = faith.observational.ood
                        ood_vals = [
                            ood.multiply_positive_agreement if ood.multiply_positive_n_samples > 0 else None,
                            ood.multiply_negative_agreement if ood.multiply_negative_n_samples > 0 else None,
                            ood.add_agreement if ood.add_n_samples > 0 else None,
                            ood.subtract_agreement if ood.subtract_n_samples > 0 else None,
                        ]
                        valid_ood = [v for v in ood_vals if v is not None]
                        if valid_ood:
                            subcircuit_all_metrics[sc_idx]["out_distribution_transformations_agreement"] = sum(valid_ood) / len(valid_ood)
                        subcircuit_all_metrics[sc_idx]["out_distribution_multiply_agreement"] = (
                            (ood.multiply_positive_agreement + ood.multiply_negative_agreement) / 2
                            if ood.multiply_positive_n_samples > 0 and ood.multiply_negative_n_samples > 0
                            else None
                        )
                        subcircuit_all_metrics[sc_idx]["out_distribution_bimodal_agreement"] = ood.bimodal_agreement if ood.bimodal_n_samples > 0 else None

                # Interventional metrics
                if faith.interventional:
                    subcircuit_all_metrics[sc_idx]["overall_interventional"] = faith.interventional.overall_interventional
                    subcircuit_all_metrics[sc_idx]["mean_in_circuit_effect"] = faith.interventional.mean_in_circuit_similarity
                    subcircuit_all_metrics[sc_idx]["mean_out_circuit_effect"] = faith.interventional.mean_out_circuit_similarity

                # Counterfactual metrics
                if faith.counterfactual:
                    subcircuit_all_metrics[sc_idx]["overall_counterfactual"] = faith.counterfactual.overall_counterfactual
                    subcircuit_all_metrics[sc_idx]["sufficiency"] = faith.counterfactual.mean_sufficiency
                    subcircuit_all_metrics[sc_idx]["completeness"] = faith.counterfactual.mean_completeness
                    subcircuit_all_metrics[sc_idx]["necessity"] = faith.counterfactual.mean_necessity
                    subcircuit_all_metrics[sc_idx]["independence"] = faith.counterfactual.mean_independence

                # Overall faithfulness
                subcircuit_all_metrics[sc_idx]["overall_faithfulness"] = faith.overall_faithfulness

        # Map to node_mask_idx and edge_mask_idx, collecting metrics
        for entry in mask_idx_entries:
            sc_idx = entry["subcircuit_idx"]
            nm_idx = entry["node_mask_idx"]
            em_idx = entry["edge_mask_idx"]
            metrics = subcircuit_all_metrics.get(sc_idx, {})

            if nm_idx not in node_mask_metrics:
                node_mask_metrics[nm_idx] = {m: [] for m in SUBCIRCUIT_METRICS_RANKING}
            for name in SUBCIRCUIT_METRICS_RANKING:
                val = metrics.get(name)
                if val is not None:
                    node_mask_metrics[nm_idx][name].append(val)

            if em_idx not in edge_mask_metrics:
                edge_mask_metrics[em_idx] = {m: [] for m in SUBCIRCUIT_METRICS_RANKING}
            for name in SUBCIRCUIT_METRICS_RANKING:
                val = metrics.get(name)
                if val is not None:
                    edge_mask_metrics[em_idx][name].append(val)

        # Build NodeMaskRanking objects
        from src.schemas import NodeMaskRanking, EdgeMaskRanking

        node_mask_rankings: list[NodeMaskRanking] = []
        for nm_idx, metrics_dict in node_mask_metrics.items():
            # Compute best/avg for each metric
            values_map = {}
            for name in SUBCIRCUIT_METRICS_RANKING:
                values = metrics_dict.get(name, [])
                valid = [v for v in values if v is not None]
                if valid:
                    values_map[f"best_{name}"] = max(valid)
                    values_map[f"avg_{name}"] = sum(valid) / len(valid)

            ranking = NodeMaskRanking(
                node_mask_idx=nm_idx,
                avg_accuracy=values_map.get("avg_accuracy"),
                avg_bit_similarity=values_map.get("avg_bit_similarity"),
                avg_faithfulness=values_map.get("avg_overall_faithfulness"),
                n_edge_variants=len(metrics_dict.get("accuracy", [])),
            )
            node_mask_rankings.append(ranking)

        # Sort by (accuracy, bit_similarity, faithfulness) descending
        def _node_sort_key(r: NodeMaskRanking):
            return (
                r.avg_accuracy or float("-inf"),
                r.avg_bit_similarity or float("-inf"),
                r.avg_faithfulness or float("-inf"),
            )
        node_mask_rankings.sort(key=_node_sort_key, reverse=True)

        # Assign ranks
        for i, ranking in enumerate(node_mask_rankings):
            ranking.rank = i

        # Build EdgeMaskRanking objects
        edge_mask_rankings: list[EdgeMaskRanking] = []
        for em_idx, metrics_dict in edge_mask_metrics.items():
            values_map = {}
            n_patterns = 0
            for name in SUBCIRCUIT_METRICS_RANKING:
                values = metrics_dict.get(name, [])
                valid = [v for v in values if v is not None]
                if valid:
                    values_map[f"avg_{name}"] = sum(valid) / len(valid)
                    n_patterns = max(n_patterns, len(valid))

            ranking = EdgeMaskRanking(
                edge_mask_idx=em_idx,
                avg_accuracy=values_map.get("avg_accuracy"),
                avg_bit_similarity=values_map.get("avg_bit_similarity"),
                avg_faithfulness=values_map.get("avg_overall_faithfulness"),
                n_compatible_nodes=n_patterns,
            )
            edge_mask_rankings.append(ranking)

        # Sort by (accuracy, bit_similarity, faithfulness) descending
        def _edge_sort_key(r: EdgeMaskRanking):
            return (
                r.avg_accuracy or float("-inf"),
                r.avg_bit_similarity or float("-inf"),
                r.avg_faithfulness or float("-inf"),
            )
        edge_mask_rankings.sort(key=_edge_sort_key, reverse=True)
        # Assign ranks
        for i, ranking in enumerate(edge_mask_rankings):
            ranking.rank = i
    else:
        node_mask_rankings = []
        edge_mask_rankings = []

    # Generate circuit diagrams (T1.h)
    _generate_circuit_diagrams(
        first_trial, subcircuits_dir, node_mask_rankings, edge_mask_rankings
    )

    # Save explanation
    _save_explanation(subcircuits_dir / "explanation.md", SUBCIRCUITS_EXPLANATION)


def _generate_circuit_diagrams(
    trial,
    subcircuits_dir: Path,
    node_mask_rankings: list["NodeMaskRanking"] = None,
    edge_mask_rankings: list["EdgeMaskRanking"] = None,
):
    """Generate circuit diagrams for all subcircuits with rankings in filenames.

    Creates:
        circuit_diagrams/
            node_masks/{node_mask_idx}.png                    - unique node patterns
            edge_masks/{edge_mask_idx}.png                    - unique edge patterns
            ranked_node_masks/rank{N:02d}_node{idx}.png       - ranked by best metrics
            ranked_edge_masks/rank{N:02d}_edge{idx}.png       - ranked by avg metrics
            ranked_subcircuit_masks/rank{N:02d}_sc{idx}.png   - all subcircuits ranked
            metadata.json                                      - all rankings and compatibility
    """
    from dataclasses import asdict

    from src.circuit import Circuit
    from src.schemas import (
        CircuitDiagramsMetadata,
        CompatibilityPair,
        EdgeMaskRanking,
        NodeMaskRanking,
    )

    if not trial or not trial.subcircuits:
        return

    diagrams_dir = subcircuits_dir / "circuit_diagrams"
    node_masks_dir = diagrams_dir / "node_masks"
    edge_masks_dir = diagrams_dir / "edge_masks"
    ranked_node_masks_dir = diagrams_dir / "ranked_node_masks"
    ranked_edge_masks_dir = diagrams_dir / "ranked_edge_masks"
    ranked_subcircuit_masks_dir = diagrams_dir / "ranked_subcircuit_masks"

    node_masks_dir.mkdir(parents=True, exist_ok=True)
    edge_masks_dir.mkdir(parents=True, exist_ok=True)
    ranked_node_masks_dir.mkdir(parents=True, exist_ok=True)
    ranked_edge_masks_dir.mkdir(parents=True, exist_ok=True)
    ranked_subcircuit_masks_dir.mkdir(parents=True, exist_ok=True)

    # Get architecture params
    width = trial.setup.model_params.width
    depth = trial.setup.model_params.depth
    first_sc = trial.subcircuits[0] if trial.subcircuits else {}
    node_masks_sample = first_sc.get("node_masks", [[1, 1]])
    input_size = len(node_masks_sample[0]) if node_masks_sample else 2

    # Build ranking lookups from schema objects
    node_mask_rank = {}
    if node_mask_rankings:
        for ranking in node_mask_rankings:
            node_mask_rank[ranking.node_mask_idx] = ranking.rank

    edge_mask_rank = {}
    if edge_mask_rankings:
        for ranking in edge_mask_rankings:
            edge_mask_rank[ranking.edge_mask_idx] = ranking.rank

    # Track unique patterns
    seen_node_patterns = {}  # hidden_pattern_tuple -> (node_mask_idx, circuit)
    seen_edge_patterns = {}  # edge_bitmask -> (edge_mask_idx, circuit)
    edge_bitmask_to_idx = {}  # edge_bitmask -> sequential edge_mask_idx
    node_mask_idx_counter = 0
    edge_mask_idx_counter = 0
    subcircuit_info = []  # [(subcircuit_idx, node_mask_idx, edge_mask_idx, circuit)]
    compatibility_pairs: list[CompatibilityPair] = []

    max_diagrams = min(48, len(trial.subcircuits))

    for sc_data in trial.subcircuits[:max_diagrams]:
        subcircuit_idx = sc_data.get("idx", 0)
        try:
            circuit = Circuit.from_dict(sc_data)
            node_masks = sc_data.get("node_masks", [])
            edge_masks = sc_data.get("edge_masks", [])

            # Compute node_mask_idx from hidden layers
            hidden_masks = (
                tuple(tuple(m) for m in node_masks[1:-1]) if len(node_masks) > 2 else ()
            )
            if hidden_masks not in seen_node_patterns:
                seen_node_patterns[hidden_masks] = (node_mask_idx_counter, circuit)
                node_mask_idx_counter += 1
            nm_idx = seen_node_patterns[hidden_masks][0]

            # Compute edge pattern bitmask and assign sequential index
            edge_bitmask = compute_edge_mask_idx(edge_masks, width, depth, input_size)
            if edge_bitmask not in edge_bitmask_to_idx:
                edge_bitmask_to_idx[edge_bitmask] = edge_mask_idx_counter
                seen_edge_patterns[edge_bitmask] = (edge_mask_idx_counter, circuit)
                edge_mask_idx_counter += 1
            em_idx = edge_bitmask_to_idx[edge_bitmask]

            # Record compatibility using schema class
            existing_pairs = [(p.node_mask_idx, p.edge_mask_idx) for p in compatibility_pairs]
            if (nm_idx, em_idx) not in existing_pairs:
                compatibility_pairs.append(
                    CompatibilityPair(
                        node_mask_idx=nm_idx,
                        edge_mask_idx=em_idx,
                        subcircuit_idx=subcircuit_idx,
                    )
                )

            subcircuit_info.append((subcircuit_idx, nm_idx, em_idx, circuit))
        except Exception:
            pass

    # Generate node_masks/{idx}.png
    for hidden_pattern, (nm_idx, circuit) in seen_node_patterns.items():
        nm_path = node_masks_dir / f"{nm_idx}.png"
        try:
            circuit.visualize(file_path=str(nm_path), node_size="small")
        except Exception:
            pass

    # Generate edge_masks/{idx}.png
    for edge_bitmask, (em_idx, circuit) in seen_edge_patterns.items():
        em_path = edge_masks_dir / f"{em_idx}.png"
        try:
            circuit.visualize(file_path=str(em_path), node_size="small")
        except Exception:
            pass

    # Generate ranked_node_masks with ranking prefix
    for hidden_pattern, (nm_idx, circuit) in seen_node_patterns.items():
        rank = node_mask_rank.get(nm_idx, 99)
        nm_path = ranked_node_masks_dir / f"rank{rank:02d}_node{nm_idx}.png"
        try:
            circuit.visualize(file_path=str(nm_path), node_size="small")
        except Exception:
            pass

    # Generate ranked_edge_masks with ranking prefix
    for edge_bitmask, (em_idx, circuit) in seen_edge_patterns.items():
        rank = edge_mask_rank.get(em_idx, 99)
        em_path = ranked_edge_masks_dir / f"rank{rank:02d}_edge{em_idx}.png"
        try:
            circuit.visualize(file_path=str(em_path), node_size="small")
        except Exception:
            pass

    # Generate ranked_subcircuit_masks (based on node rank)
    for subcircuit_idx, nm_idx, em_idx, circuit in subcircuit_info:
        rank = node_mask_rank.get(nm_idx, 99)
        sc_path = ranked_subcircuit_masks_dir / f"rank{rank:02d}_sc{subcircuit_idx}.png"
        try:
            circuit.visualize(file_path=str(sc_path), node_size="small")
        except Exception:
            pass

    # Build metadata using schema class
    metadata = CircuitDiagramsMetadata(
        node_rankings=node_mask_rankings or [],
        edge_rankings=edge_mask_rankings or [],
        compatibility_pairs=sorted(compatibility_pairs, key=lambda p: (p.node_mask_idx, p.edge_mask_idx)),
        ranking_metrics=list(SUBCIRCUIT_METRICS_RANKING),
        description="Circuit diagram metadata with rankings and compatibility",
    )

    # Save as JSON
    _save_json(asdict(metadata), diagrams_dir / "metadata.json")


SUBCIRCUITS_EXPLANATION = """# Subcircuits Analysis

## Structure

- `subcircuit_score_ranking.json`: Rankings by gate with faithfulness scores
- `subcircuit_score_ranking_per_trial.json`: Per-trial granular rankings
- `mask_idx_map.json`: (node_mask_idx, edge_mask_idx) → subcircuit_idx mapping
- `circuit_diagrams/`: Visual diagrams and analysis
  - `ranking_metrics.json`: Metrics used for ranking (in priority order)
  - `node_rankings.json`: Node pattern rankings with all metrics
  - `edge_rankings.json`: Edge variation rankings with all metrics
  - `ranked_node_masks/rank{N}_node{idx}.png`: Node pattern diagrams
  - `ranked_edge_masks/rank{N}_edge{idx}.png`: Edge variation diagrams
  - `ranked_subcircuit_masks/rank{N}_sc{idx}.png`: Full subcircuit diagrams

## Index Mapping

subcircuit_idx = f(node_mask_idx, edge_mask_idx)

- **node_mask_idx**: Unique index identifying which hidden nodes are active
- **edge_mask_idx**: Unique index identifying edge connectivity pattern
- A (node_mask_idx, edge_mask_idx) pair uniquely identifies a subcircuit
- Not all edge patterns are compatible with all node patterns (edges require active nodes)

## Key Metrics

For subcircuit S_i and gate G:

- **accuracy**: Pr[S_i(x) = G(x)] — behavioral match
- **observational**: Robustness under input perturbations
- **interventional**: Faithfulness under activation patching
- **counterfactual**: Necessity/sufficiency scores
- **node_sparsity**: |active hidden nodes| / |total hidden nodes|
- **edge_sparsity**: |active edges| / |total possible edges|
- **passes_epsilon**: accuracy ≥ 1 - ε

## Reading Files

`rankings_by_gate[gate]` in `subcircuit_score_ranking.json` lists
subcircuits sorted by avg_accuracy. Each entry includes all faithfulness
scores averaged across trials.
"""


