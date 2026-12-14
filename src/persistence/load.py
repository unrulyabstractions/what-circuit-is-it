"""
Load functions for experiment results.

Changes to this module should be reflected in README.md.
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.circuit import Circuit
from src.model import DecomposedMLP, MLP
from src.experiment_config import ExperimentConfig, TrialSetup
from src.schemas import (
    CounterfactualEffect,
    CounterfactualMetrics,
    ExperimentResult,
    FaithfulnessMetrics,
    GateMetrics,
    InterventionalMetrics,
    InterventionalSample,
    NoiseRobustnessMetrics,
    ObservationalMetrics,
    ObservationalSample,
    OutOfDistributionMetrics,
    PatchStatistics,
    Similarity,
    SubcircuitMetrics,
    TrialResult,
)


def _reconstruct_full_subcircuit(sc: dict) -> dict:
    """Reconstruct full node_masks from simplified (hidden-only) masks.

    The saved circuits.json has node_masks for hidden layers only (per T1.d.1).
    This function reconstructs full node_masks including input and output layers.

    Args:
        sc: Subcircuit dict with simplified node_masks and edge_masks

    Returns:
        Subcircuit dict with full node_masks for visualization
    """
    node_masks = sc.get("node_masks", [])
    edge_masks = sc.get("edge_masks", [])

    if not edge_masks:
        return sc

    # Infer input size from first edge_mask columns
    input_size = len(edge_masks[0][0]) if edge_masks[0] and edge_masks[0][0] else 2

    # Infer output size from last edge_mask rows
    output_size = len(edge_masks[-1]) if edge_masks[-1] else 1

    # Input layer: all nodes active (not masked)
    input_mask = [1] * input_size

    # Output layer: all nodes active (single gate output)
    output_mask = [1] * output_size

    # Reconstruct full node_masks: [input, hidden..., output]
    full_node_masks = [input_mask] + node_masks + [output_mask]

    return {
        **sc,
        "node_masks": full_node_masks,
    }


def get_all_runs(output_dir: str | Path) -> list[Path]:
    """Get all run directories in output_dir, sorted by name (newest first)."""
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return []
    runs = [d for d in output_dir.iterdir() if d.is_dir() and d.name.startswith("run_")]
    return sorted(runs, reverse=True)


def get_trial_dirs(run_dir: str | Path) -> list[Path]:
    """Get all trial directories in a run directory.

    Supports both new structure (trials/) and legacy structure (direct under run).
    """
    run_dir = Path(run_dir)

    # New structure: trials/ subfolder
    trials_dir = run_dir / "trials"
    if trials_dir.exists():
        return [
            d
            for d in trials_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        ]

    # Legacy structure: trial dirs directly under run
    # Exclude known non-trial directories
    excluded = {"profiling", "trials"}
    return [
        d
        for d in run_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".") and d.name not in excluded
    ]


def load_config(run_dir: str | Path) -> dict:
    """Load config.json from run directory."""
    run_dir = Path(run_dir)
    config_path = run_dir / "config.json"
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_trial_setup(trial_dir: str | Path) -> dict:
    """Load setup.json from trial directory."""
    trial_dir = Path(trial_dir)
    setup_path = trial_dir / "setup.json"
    if setup_path.exists():
        with open(setup_path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_trial_metrics(trial_dir: str | Path) -> dict:
    """Load metrics.json from trial directory."""
    trial_dir = Path(trial_dir)
    metrics_path = trial_dir / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_run_circuits(run_dir: str | Path) -> dict:
    """Load circuits.json from run directory (new structure)."""
    run_dir = Path(run_dir)
    circuits_path = run_dir / "circuits.json"
    if circuits_path.exists():
        with open(circuits_path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_run_structure_analysis(run_dir: str | Path) -> list:
    """Load structure_analysis.json from run directory.

    Returns list of structure dicts, each with node_mask_idx and metrics.
    Falls back to circuits.json for legacy format.
    """
    run_dir = Path(run_dir)

    # Try new format first
    structure_path = run_dir / "structure_analysis.json"
    if structure_path.exists():
        with open(structure_path, encoding="utf-8") as f:
            data = json.load(f)
            return data.get("structures", [])

    # Fall back to legacy format in circuits.json
    circuits_path = run_dir / "circuits.json"
    if circuits_path.exists():
        with open(circuits_path, encoding="utf-8") as f:
            data = json.load(f)
            return data.get("subcircuit_structure_analysis", [])

    return []


def load_trial_circuits(trial_dir: str | Path) -> dict:
    """Load circuits.json from trial directory (legacy structure).

    Also checks run-level for new structure.
    """
    trial_dir = Path(trial_dir)
    circuits_path = trial_dir / "circuits.json"
    if circuits_path.exists():
        with open(circuits_path, encoding="utf-8") as f:
            return json.load(f)

    # Try run-level for new structure
    # trial_dir is either runs/run_X/trials/trial_id or runs/run_X/trial_id
    run_dir = trial_dir.parent
    if run_dir.name == "trials":
        run_dir = run_dir.parent
    return load_run_circuits(run_dir)


def load_run_profiling(run_dir: str | Path, trial_id: str | None = None) -> dict:
    """Load profiling.json from run-level profiling/ folder (new structure).

    If trial_id is provided, returns just that trial's profiling data.
    """
    run_dir = Path(run_dir)
    profiling_path = run_dir / "profiling" / "profiling.json"
    if profiling_path.exists():
        with open(profiling_path, encoding="utf-8") as f:
            data = json.load(f)
            if trial_id and isinstance(data, dict):
                return data.get(trial_id, {})
            return data
    return {}


def load_trial_profiling(trial_dir: str | Path) -> dict:
    """Load profiling.json from trial's profiling/ folder (legacy) or run-level (new)."""
    trial_dir = Path(trial_dir)

    # Legacy: profiling in trial dir
    profiling_path = trial_dir / "profiling" / "profiling.json"
    if profiling_path.exists():
        with open(profiling_path, encoding="utf-8") as f:
            return json.load(f)

    # New structure: profiling at run level
    trial_id = trial_dir.name
    run_dir = trial_dir.parent
    if run_dir.name == "trials":
        run_dir = run_dir.parent
    return load_run_profiling(run_dir, trial_id)


def load_model(trial_dir: str | Path, device: str = "cpu") -> Optional[MLP]:
    """Load trained MLP model from trial directory."""
    trial_dir = Path(trial_dir)
    model_path = trial_dir / "all_gates" / "model.pt"
    if model_path.exists():
        return MLP.load_from_file(str(model_path), device=device)
    return None


def load_decomposed_model(
    trial_dir: str | Path,
    target_model: Optional[MLP] = None,
    device: str = "cpu",
) -> Optional[DecomposedMLP]:
    """Load decomposed model from trial directory.

    Tries new spd/ location first, then falls back to old all_gates/ location.
    """
    trial_dir = Path(trial_dir)

    # Try new spd/ location first
    spd_path = trial_dir / "spd" / "decomposed_model.pt"
    if spd_path.exists():
        return DecomposedMLP.load(str(spd_path), target_model=target_model, device=device)

    # Fall back to old location
    decomposed_path = trial_dir / "all_gates" / "decomposed_model.pt"
    if decomposed_path.exists():
        return DecomposedMLP.load(str(decomposed_path), target_model=target_model, device=device)

    return None


def load_spd_analysis(trial_dir: str | Path) -> dict:
    """Load SPD analysis data from trial directory.

    Returns dict with:
        - clustering: Cluster assignments and labels
        - importance_matrix: Per-input component importances (numpy array)
        - coactivation_matrix: Component coactivation matrix (numpy array)
        - visualization_paths: Paths to visualization files
    """
    trial_dir = Path(trial_dir)
    spd_dir = trial_dir / "spd"
    result = {}

    if not spd_dir.exists():
        return result

    # Load clustering data
    clustering_path = spd_dir / "clustering" / "assignments.json"
    if clustering_path.exists():
        with open(clustering_path, encoding="utf-8") as f:
            result["clustering"] = json.load(f)

    # Load importance matrix
    imp_path = spd_dir / "clustering" / "importance_matrix.npy"
    if imp_path.exists():
        result["importance_matrix"] = np.load(imp_path)

    # Load coactivation matrix
    coact_path = spd_dir / "clustering" / "coactivation_matrix.npy"
    if coact_path.exists():
        result["coactivation_matrix"] = np.load(coact_path)

    # Find visualization paths
    viz_dir = spd_dir / "visualizations"
    if viz_dir.exists():
        result["visualization_paths"] = {
            f.stem: str(f.relative_to(trial_dir))
            for f in viz_dir.glob("*.png")
        }

    return result


def load_tensors(trial_dir: str | Path, device: str = "cpu") -> dict:
    """
    Load trial tensors from tensors.pt.

    Returns dict with keys:
        - test_x, test_y, test_y_pred: Test data
        - activations: List of per-layer activation tensors
        - canonical_activations: Dict of activations for binary inputs
        - layer_weights: Weight matrices per layer
    """
    trial_dir = Path(trial_dir)
    tensors_path = trial_dir / "tensors.pt"

    if not tensors_path.exists():
        return {}

    data = torch.load(tensors_path, map_location=device, weights_only=True)

    result = {}
    for key in ["test_x", "test_y", "test_y_pred"]:
        if key in data:
            result[key] = data[key].to(device)

    if "activations" in data:
        result["activations"] = [a.to(device) for a in data["activations"]]

    if "canonical_activations" in data:
        result["canonical_activations"] = {
            label: [a.to(device) for a in acts]
            for label, acts in data["canonical_activations"].items()
        }

    if "mean_activations_by_range" in data:
        result["mean_activations_by_range"] = {
            label: [a.to(device) for a in acts]
            for label, acts in data["mean_activations_by_range"].items()
        }

    if "layer_weights" in data:
        result["layer_weights"] = [w.to(device) for w in data["layer_weights"]]

    if "layer_biases" in data:
        result["layer_biases"] = [b.to(device) for b in data["layer_biases"]]

    return result


def load_results(run_dir: str | Path, device: str = "cpu"):
    """Load ExperimentResult from run directory for re-visualization."""
    run_dir = Path(run_dir)
    config_data = load_config(run_dir)

    # Create minimal config
    config = ExperimentConfig(
        device=device,
    )

    result = ExperimentResult(config=config)

    for trial_dir in get_trial_dirs(run_dir):
        trial_id = trial_dir.name
        setup_data = load_trial_setup(trial_dir)
        metrics_data = load_trial_metrics(trial_dir)
        circuits_data = load_trial_circuits(trial_dir)
        tensors = load_tensors(trial_dir, device=device)

        # Create TrialSetup from saved data
        from src.experiment_config import FaithfulnessConfig, ModelParams

        model_params_data = setup_data.get("model_params", {})
        model_params = ModelParams(
            logic_gates=model_params_data.get("logic_gates", ["XOR"]),
            width=model_params_data.get("width", 3),
            depth=model_params_data.get("depth", 2),
        )

        faith_config_data = setup_data.get("faithfulness_config", {})
        faith_config = FaithfulnessConfig(
            n_interventions_per_patch=faith_config_data.get("n_interventions_per_patch", 100),
            counterfactual_pair_mode=faith_config_data.get("counterfactual_pair_mode", "asymmetric"),
            counterfactual_patching_mode=faith_config_data.get("counterfactual_patching_mode", "edge"),
            strict_margin=faith_config_data.get("strict_margin", 1e-3),
            allow_bias_only_edges=faith_config_data.get("allow_bias_only_edges", False),
            zero_disconnected_biases=faith_config_data.get("zero_disconnected_biases", False),
            store_raw_samples=faith_config_data.get("store_raw_samples", True),
        )

        setup = TrialSetup(
            seed=setup_data.get("seed", 0),
            model_params=model_params,
            faithfulness_config=faith_config,
        )

        # Create TrialResult
        trial = TrialResult(setup=setup)
        trial.trial_id = trial_id
        trial.status = metrics_data.get("status", "LOADED")

        # Load model
        trial.model = load_model(trial_dir, device=device)

        # Load tensors
        trial.test_x = tensors.get("test_x")
        trial.test_y = tensors.get("test_y")
        trial.test_y_pred = tensors.get("test_y_pred")
        trial.activations = tensors.get("activations")
        trial.canonical_activations = tensors.get("canonical_activations")
        trial.mean_activations_by_range = tensors.get("mean_activations_by_range")
        trial.layer_weights = tensors.get("layer_weights")
        trial.layer_biases = tensors.get("layer_biases")

        # Load circuits (reconstruct full node_masks from simplified storage)
        raw_subcircuits = circuits_data.get("subcircuits", [])
        trial.subcircuits = [_reconstruct_full_subcircuit(sc) for sc in raw_subcircuits]

        # Load structure analysis (try new format first, fall back to legacy in circuits_data)
        trial.subcircuit_structure_analysis = load_run_structure_analysis(run_dir)
        if not trial.subcircuit_structure_analysis:
            # Legacy fallback: check circuits_data
            trial.subcircuit_structure_analysis = circuits_data.get("subcircuit_structure_analysis", [])

        # Load metrics (reconstruct nested structures)
        trial.metrics.avg_loss = metrics_data.get("avg_loss", 0)
        trial.metrics.val_acc = metrics_data.get("val_acc", 0)
        trial.metrics.test_acc = metrics_data.get("test_acc", 0)

        # Load per-gate metrics
        per_gate = metrics_data.get("per_gate_metrics", {})
        for gate_name, gate_data in per_gate.items():
            sc_metrics = [
                SubcircuitMetrics(**sm) for sm in gate_data.get("subcircuit_metrics", [])
            ]
            trial.metrics.per_gate_metrics[gate_name] = GateMetrics(
                test_acc=gate_data.get("test_acc", 0),
                subcircuit_metrics=sc_metrics,
                contribution_equivalence_groups=gate_data.get(
                    "contribution_equivalence_groups", []
                ),
            )

        # Load bests
        trial.metrics.per_gate_bests = metrics_data.get("per_gate_bests", {})

        # Load all-edges variant keys (convert lists back to sets)
        all_edges_data = metrics_data.get("per_gate_all_edges_keys", {})
        for gate_name, keys_list in all_edges_data.items():
            trial.metrics.per_gate_all_edges_keys[gate_name] = set(keys_list)

        # Load faithfulness (includes observational, interventional, counterfactual)
        bests_faith = metrics_data.get("per_gate_bests_faith", {})
        for gate_name, faith_list in bests_faith.items():
            trial.metrics.per_gate_bests_faith[gate_name] = []
            for f in faith_list:
                # Load observational metrics
                obs_data = f.get("observational")
                observational = None
                if obs_data:
                    # Load noise metrics
                    noise_data = obs_data.get("noise", {})
                    noise_metrics = None
                    if noise_data:
                        noise_samples = [ObservationalSample(**s) for s in noise_data.get("samples", [])]
                        sim_data = noise_data.get("similarity", {})
                        similarity = Similarity(
                            bit=sim_data.get("bit", 0.0),
                            logit=sim_data.get("logit", 0.0),
                            best=sim_data.get("best", 0.0),
                        )
                        noise_metrics = NoiseRobustnessMetrics(
                            samples=noise_samples,
                            gate_accuracy=noise_data.get("gate_accuracy", 0),
                            subcircuit_accuracy=noise_data.get("subcircuit_accuracy", 0),
                            similarity=similarity,
                            n_samples=noise_data.get("n_samples", 0),
                        )
                    # Load OOD metrics
                    ood_data = obs_data.get("ood", {})
                    ood_metrics = None
                    if ood_data:
                        ood_samples = [ObservationalSample(**s) for s in ood_data.get("samples", [])]
                        sim_data = ood_data.get("similarity", {})
                        similarity = Similarity(
                            bit=sim_data.get("bit", 0.0),
                            logit=sim_data.get("logit", 0.0),
                            best=sim_data.get("best", 0.0),
                        )
                        ood_metrics = OutOfDistributionMetrics(
                            samples=ood_samples,
                            gate_accuracy=ood_data.get("gate_accuracy", 0),
                            subcircuit_accuracy=ood_data.get("subcircuit_accuracy", 0),
                            similarity=similarity,
                            # Per-type agreement metrics
                            multiply_positive_agreement=ood_data.get("multiply_positive_agreement", 0),
                            multiply_positive_n_samples=ood_data.get("multiply_positive_n_samples", 0),
                            multiply_negative_agreement=ood_data.get("multiply_negative_agreement", 0),
                            multiply_negative_n_samples=ood_data.get("multiply_negative_n_samples", 0),
                            add_agreement=ood_data.get("add_agreement", 0),
                            add_n_samples=ood_data.get("add_n_samples", 0),
                            subtract_agreement=ood_data.get("subtract_agreement", 0),
                            subtract_n_samples=ood_data.get("subtract_n_samples", 0),
                            bimodal_agreement=ood_data.get("bimodal_agreement", 0),
                            bimodal_n_samples=ood_data.get("bimodal_n_samples", 0),
                            bimodal_inv_agreement=ood_data.get("bimodal_inv_agreement", 0),
                            bimodal_inv_n_samples=ood_data.get("bimodal_inv_n_samples", 0),
                        )
                    observational = ObservationalMetrics(
                        noise=noise_metrics,
                        ood=ood_metrics,
                        overall_observational=obs_data.get("overall_observational", 0),
                    )

                # Load interventional metrics
                interv_data = f.get("interventional", {})
                interventional = None
                if interv_data:
                    # Helper to load PatchStatistics with Similarity
                    def _load_patch_stats(ps_data):
                        samples = [InterventionalSample(**s) for s in ps_data.get("samples", [])]
                        mean_data = ps_data.get("mean", {})
                        std_data = ps_data.get("std", {})
                        mean = Similarity(
                            bit=mean_data.get("bit", 0.0),
                            logit=mean_data.get("logit", 0.0),
                            best=mean_data.get("best", 0.0),
                        )
                        std = Similarity(
                            bit=std_data.get("bit", 0.0),
                            logit=std_data.get("logit", 0.0),
                            best=std_data.get("best", 0.0),
                        )
                        return PatchStatistics(
                            mean=mean,
                            std=std,
                            n_samples=ps_data.get("n_samples", 0),
                            samples=samples,
                        )

                    # Reconstruct PatchStatistics with samples
                    in_stats = {}
                    for pk, ps in interv_data.get("in_circuit_stats", {}).items():
                        in_stats[pk] = _load_patch_stats(ps)
                    out_stats = {}
                    for pk, ps in interv_data.get("out_circuit_stats", {}).items():
                        out_stats[pk] = _load_patch_stats(ps)
                    in_stats_ood = {}
                    for pk, ps in interv_data.get("in_circuit_stats_ood", {}).items():
                        in_stats_ood[pk] = _load_patch_stats(ps)
                    out_stats_ood = {}
                    for pk, ps in interv_data.get("out_circuit_stats_ood", {}).items():
                        out_stats_ood[pk] = _load_patch_stats(ps)
                    interventional = InterventionalMetrics(
                        in_circuit_stats=in_stats,
                        out_circuit_stats=out_stats,
                        in_circuit_stats_ood=in_stats_ood,
                        out_circuit_stats_ood=out_stats_ood,
                        mean_in_circuit_similarity=interv_data.get("mean_in_circuit_similarity", 0),
                        mean_out_circuit_similarity=interv_data.get("mean_out_circuit_similarity", 0),
                        mean_in_circuit_similarity_ood=interv_data.get("mean_in_circuit_similarity_ood", 0),
                        mean_out_circuit_similarity_ood=interv_data.get("mean_out_circuit_similarity_ood", 0),
                        overall_interventional=interv_data.get("overall_interventional", 0),
                        component_scores=interv_data.get("component_scores", {}),
                        component_n=interv_data.get("component_n", {}),
                        n_components_averaged=interv_data.get("n_components_averaged", 0),
                    )

                # Load counterfactual metrics
                cf_data = f.get("counterfactual", {})
                counterfactual = None
                if cf_data:
                    # Load effects lists
                    suff_effects = [
                        CounterfactualEffect(**e) for e in cf_data.get("sufficiency_effects", [])
                    ]
                    comp_effects = [
                        CounterfactualEffect(**e) for e in cf_data.get("completeness_effects", [])
                    ]
                    nec_effects = [
                        CounterfactualEffect(**e) for e in cf_data.get("necessity_effects", [])
                    ]
                    ind_effects = [
                        CounterfactualEffect(**e) for e in cf_data.get("independence_effects", [])
                    ]
                    counterfactual = CounterfactualMetrics(
                        sufficiency_effects=suff_effects,
                        completeness_effects=comp_effects,
                        necessity_effects=nec_effects,
                        independence_effects=ind_effects,
                        mean_sufficiency=cf_data.get("mean_sufficiency", 0),
                        mean_completeness=cf_data.get("mean_completeness", 0),
                        mean_necessity=cf_data.get("mean_necessity", 0),
                        mean_independence=cf_data.get("mean_independence", 0),
                        overall_counterfactual=cf_data.get("overall_counterfactual", 0),
                        logit_sufficiency=cf_data.get("logit_sufficiency", 0.0),
                        logit_completeness=cf_data.get("logit_completeness", 0.0),
                        logit_necessity=cf_data.get("logit_necessity", 0.0),
                        logit_independence=cf_data.get("logit_independence", 0.0),
                        overall_counterfactual_logit=cf_data.get("overall_counterfactual_logit", 0.0),
                        patching_mode=cf_data.get("patching_mode", "edge"),
                        pair_mode=cf_data.get("pair_mode", "asymmetric"),
                        component_scores=cf_data.get("component_scores", {}),
                        n_components_averaged=cf_data.get("n_components_averaged", 0),
                    )

                trial.metrics.per_gate_bests_faith[gate_name].append(
                    FaithfulnessMetrics(
                        observational=observational,
                        interventional=interventional,
                        counterfactual=counterfactual,
                        overall_faithfulness=f.get("overall_faithfulness", 0),
                    )
                )

        result.trials[trial_id] = trial

    return result


def load_experiment(run_dir: str | Path, device: str = "cpu") -> dict:
    """
    Load complete experiment data.

    Returns dict with:
        - config: Experiment configuration
        - trials: Dict of trial_id -> trial data including:
            - setup: Trial setup parameters
            - metrics: Training and analysis metrics
            - circuits: Subcircuit data
            - profiling: Timing data
            - tensors: Tensor data
            - model: Loaded MLP (if available)
    """
    run_dir = Path(run_dir)

    config = load_config(run_dir)
    trials = {}

    for trial_dir in get_trial_dirs(run_dir):
        trial_id = trial_dir.name
        model = load_model(trial_dir, device=device)

        trials[trial_id] = {
            "setup": load_trial_setup(trial_dir),
            "metrics": load_trial_metrics(trial_dir),
            "circuits": load_trial_circuits(trial_dir),
            "profiling": load_trial_profiling(trial_dir),
            "tensors": load_tensors(trial_dir, device=device),
            "model": model,
        }

    return {"config": config, "trials": trials}
