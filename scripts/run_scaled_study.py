"""Scaled identifiability study driver across 5 experimental axes.

Suites:
  - multiseed:      20 seeds x Scenario A (noise=0.2) & Scenario B (noise=0.001) on 2->3->3->1 tanh XOR
  - width_depth:    Larger MLPs on XOR: d=1 (w=3..16), d=2 (w=3..8), d=3 (w=3..5), Scenario A & B
  - activations_l1: Activations (tanh, relu, leaky_relu, sigmoid) & L1 sweep (0, 1e-4, 1e-3, 5e-3)
  - gates3:         3-input Boolean gates (MAJORITY, PARITY, FA_SUM, FA_CARRY) on w=4,6 d=2
  - multigate:      Multi-gate superposition (XOR+AND, XOR+OR, XOR+XOR, XOR+MAJORITY) on w=4,6 d=2

Outputs clean JSON reports to `runs/scaled_study/<suite>.json` plus selected checkpoints
under `runs/scaled_study/models/` for downstream VPD decomposition.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.analysis.counterfactual import create_canonical_counterfactual_pairs
from src.analysis.faithfulness import calculate_faithfulness_metrics
from src.analysis.identifiability import (
    check_strong_non_degeneracy,
    compute_canonical_margin,
    group_contribution_equivalence,
)
from src.circuit import Circuit, enumerate_edge_variants
from src.circuit.scalable_search import (
    count_edge_variants,
    pattern_idx_to_circuit,
    prune_edges_greedy_acdc,
    screen_node_patterns_fast,
)
from src.domain import get_max_n_inputs, normalize_gate_names, resolve_gate
from src.experiment_config import DataParams, FaithfulnessConfig
from src.math import calculate_match_rate, logits_to_binary
from src.model import MLP
from src.training import generate_trial_data
from src.training.train_loop import train_mlp


OUT_DIR = Path("runs/scaled_study")
MODELS_DIR = OUT_DIR / "models"


def make_canonical(n_inputs: int, gate_name: str, total_inputs: int | None = None):
    """Return canonical input tensor [2^n, total_inputs] and binary target [2^n, 1]."""
    gate = resolve_gate(gate_name)
    d = total_inputs if total_inputs is not None else n_inputs
    rows = []
    for i in range(1 << n_inputs):
        bits = [(i >> j) & 1 for j in range(n_inputs)]
        if d > n_inputs:
            bits = bits + [0] * (d - n_inputs)
        rows.append(bits)
    x = torch.tensor(rows, dtype=torch.float32)
    y_np = gate.gate_fn(x[:, :n_inputs].numpy())
    y = torch.tensor(y_np, dtype=torch.float32).reshape(-1, 1)
    return x, y


def hidden_node_jaccard(c1: Circuit, c2: Circuit) -> float:
    inter = union = 0
    for m1, m2 in zip(c1.node_masks[1:-1], c2.node_masks[1:-1]):
        b1, b2 = np.asarray(m1).astype(bool), np.asarray(m2).astype(bool)
        inter += int((b1 & b2).sum())
        union += int((b1 | b2).sum())
    return inter / union if union else 1.0


def evaluate_gate_identifiability(
    model: MLP,
    gate_name: str,
    gate_idx: int,
    test_x: torch.Tensor,
    test_y_col: torch.Tensor,
    margin_delta: float = 1e-3,
    max_ident_circuits: int = 24,
    check_bias_only: bool = False,
    run_cf: bool = False,
    max_exhaustive_edges: int = 5000,
) -> dict[str, Any]:
    """Run exhaustive node screening + identifiability + edge search on one gate."""
    gate = resolve_gate(gate_name)
    n_inputs = gate.n_inputs
    total_inputs = model.input_size
    x_can, y_can = make_canonical(n_inputs, gate_name, total_inputs=total_inputs)

    with torch.inference_mode():
        full_test_logits = model(test_x)[:, gate_idx : gate_idx + 1]
        test_acc = float(
            calculate_match_rate(test_y_col.float(), logits_to_binary(full_test_logits)).item()
        )
        full_can_logits = model(x_can)[:, gate_idx : gate_idx + 1]
    full_can_acc, full_margin, full_strict = compute_canonical_margin(
        full_can_logits, y_can, margin_delta=margin_delta
    )

    t0 = time.perf_counter()
    screen = screen_node_patterns_fast(
        model, x_can, y_can, gate_idx=gate_idx, margin_delta=margin_delta, chunk_size=4096
    )
    screen_ms = (time.perf_counter() - t0) * 1000.0

    # Select representative strict-perfect circuits for non-degeneracy & contribution equivalence:
    # take sparsest first, breaking ties by highest margin
    strict_pairs = list(zip(screen.strict_perfect_indices, screen.strict_perfect_margins))
    strict_circuits_info = []
    for idx, marg in strict_pairs:
        c = pattern_idx_to_circuit(idx, model.hidden_sizes, total_inputs, model.output_size)
        n_act = int(sum(int(np.sum(m)) for m in c.node_masks[1:-1]))
        strict_circuits_info.append((n_act, -marg, idx, marg, c))
    strict_circuits_info.sort(key=lambda t: (t[0], t[1]))

    sample_info = strict_circuits_info[:max_ident_circuits]
    n_snd = 0
    n_inert_full = 0
    snd_circuits: dict[int, Circuit] = {}
    all_sample_circuits: dict[int, Circuit] = {}
    for _n_act, _neg_m, idx, _marg, c in sample_info:
        all_sample_circuits[idx] = c
        rep = check_strong_non_degeneracy(model, c, x_can, gate_idx=gate_idx)
        if rep.is_strongly_non_degenerate:
            n_snd += 1
            snd_circuits[idx] = c
        if rep.inert_full_neurons:
            n_inert_full = len(rep.inert_full_neurons)

    # Contribution equivalence among sampled strict-perfect circuits
    exact_groups = (
        group_contribution_equivalence(model, all_sample_circuits, x_can, gate_idx=gate_idx, scaled=False)
        if all_sample_circuits
        else []
    )
    scaled_groups = (
        group_contribution_equivalence(model, all_sample_circuits, x_can, gate_idx=gate_idx, scaled=True)
        if all_sample_circuits
        else []
    )
    snd_scaled_groups = (
        group_contribution_equivalence(model, snd_circuits, x_can, gate_idx=gate_idx, scaled=True)
        if snd_circuits
        else []
    )

    # Edge search on best (sparsest, highest-margin) strict-perfect node pattern
    edge_summary: dict[str, Any] = {}
    cf_summary: dict[str, Any] = {}
    best_circuit = sample_info[0][4] if sample_info else None
    best_node_idx = sample_info[0][2] if sample_info else None

    if best_circuit is not None:
        n_conn_total = count_edge_variants(best_circuit.node_masks, allow_bias_only=False)
        max_edges = int(sum(int(np.sum(m)) for m in best_circuit.edge_masks))
        edge_summary["best_node_idx"] = best_node_idx
        edge_summary["best_node_active_nodes"] = sample_info[0][0]
        edge_summary["best_node_margin"] = round(sample_info[0][3], 5)
        edge_summary["best_node_max_edges"] = max_edges
        edge_summary["n_connected_edge_space"] = n_conn_total

        if n_conn_total <= max_exhaustive_edges:
            edge_summary["edge_search_mode"] = "exhaustive"
            conn_variants = enumerate_edge_variants(best_circuit, allow_bias_only=False)
            perf_conn = []
            for v in conn_variants:
                sub = model.separate_subcircuit(v, gate_idx=gate_idx)
                with torch.inference_mode():
                    lg = sub(x_can)
                    if lg.shape[-1] > 1:
                        lg = lg[:, gate_idx : gate_idx + 1]
                acc, marg, sp = compute_canonical_margin(lg, y_can, margin_delta=margin_delta)
                if sp:
                    n_e = int(sum(int(np.sum(m)) for m in v.edge_masks))
                    perf_conn.append((n_e, -marg, v))
            perf_conn.sort(key=lambda t: (t[0], t[1]))
            edge_summary["n_perfect_connected_edges"] = len(perf_conn)
            edge_summary["min_connected_edges"] = perf_conn[0][0] if perf_conn else None
            sparsest_edge_circuit = perf_conn[0][2] if perf_conn else best_circuit

            if check_bias_only:
                n_bo_total = count_edge_variants(best_circuit.node_masks, allow_bias_only=True)
                if n_bo_total <= max_exhaustive_edges:
                    bo_variants = enumerate_edge_variants(best_circuit, allow_bias_only=True)
                    min_bo_e = None
                    n_bo_perf = 0
                    n_bo_broken_by_zdb = 0
                    for v in bo_variants:
                        # Check if bias-only (some kept hidden node has 0 incoming edges)
                        is_bo = False
                        for l_i in range(len(v.edge_masks) - 1):
                            h_mask = np.asarray(v.node_masks[l_i + 1])
                            in_deg = np.asarray(v.edge_masks[l_i]).sum(axis=1)
                            if np.any((h_mask == 1) & (in_deg == 0)):
                                is_bo = True
                                break
                        if not is_bo:
                            continue
                        sub = model.separate_subcircuit(v, gate_idx=gate_idx, zero_disconnected_biases=False)
                        with torch.inference_mode():
                            lg = sub(x_can)
                            if lg.shape[-1] > 1:
                                lg = lg[:, gate_idx : gate_idx + 1]
                        _, _, sp = compute_canonical_margin(lg, y_can, margin_delta=margin_delta)
                        if sp:
                            n_bo_perf += 1
                            n_e = int(sum(int(np.sum(m)) for m in v.edge_masks))
                            if min_bo_e is None or n_e < min_bo_e:
                                min_bo_e = n_e
                            sub_z = model.separate_subcircuit(v, gate_idx=gate_idx, zero_disconnected_biases=True)
                            with torch.inference_mode():
                                lgz = sub_z(x_can)
                                if lgz.shape[-1] > 1:
                                    lgz = lgz[:, gate_idx : gate_idx + 1]
                            _, _, spz = compute_canonical_margin(lgz, y_can, margin_delta=margin_delta)
                            if not spz:
                                n_bo_broken_by_zdb += 1
                    edge_summary["n_bias_only_perfect"] = n_bo_perf
                    edge_summary["min_bias_only_edges"] = min_bo_e
                    edge_summary["bias_only_strictly_sparser"] = bool(
                        min_bo_e is not None
                        and edge_summary["min_connected_edges"] is not None
                        and min_bo_e < edge_summary["min_connected_edges"]
                    )
                    edge_summary["n_bias_only_broken_by_zdb"] = n_bo_broken_by_zdb
        else:
            edge_summary["edge_search_mode"] = "greedy_acdc"
            pruned_list = prune_edges_greedy_acdc(
                model, best_circuit, x_can, y_can, gate_idx=gate_idx,
                margin_delta=margin_delta, allow_bias_only=False, n_restarts=8, seed=0,
            )
            edge_counts = [int(sum(int(np.sum(m)) for m in c.edge_masks)) for c in pruned_list]
            min_idx = int(np.argmin(edge_counts))
            edge_summary["n_distinct_greedy_minimal"] = len(pruned_list) - 1
            edge_summary["min_connected_edges"] = edge_counts[min_idx]
            sparsest_edge_circuit = pruned_list[min_idx]

        # Counterfactual comparison (asym+edge vs legacy swap_closed+node) on all_edges vs sparsest
        if run_cf and full_can_acc == 1.0 and total_inputs == n_inputs:
            gate_model = model.separate_into_k_mlps()[gate_idx]
            with torch.inference_mode():
                acts = gate_model(x_can, return_activations=True)
            asym_pairs = create_canonical_counterfactual_pairs(
                gate_model, gate_idx=0, n_inputs=n_inputs, pair_mode="asymmetric"
            )
            swap_pairs = create_canonical_counterfactual_pairs(
                gate_model, gate_idx=0, n_inputs=n_inputs, pair_mode="swap_closed"
            )
            for tag, circ in [("all_edges", best_circuit), ("sparsest_edge", sparsest_edge_circuit)]:
                struct = circ.analyze_structure()
                sub = gate_model.separate_subcircuit(circ, gate_idx=0)
                f_edge = calculate_faithfulness_metrics(
                    x=x_can, y=y_can, model=gate_model, activations=acts,
                    subcircuit=sub, structure=struct, counterfactual_pairs=asym_pairs,
                    config=FaithfulnessConfig(
                        skip_observational=True, skip_interventional=True,
                        counterfactual_pair_mode="asymmetric", counterfactual_patching_mode="edge",
                        store_raw_samples=False,
                    ),
                    circuit=circ,
                ).counterfactual
                f_node_swap = calculate_faithfulness_metrics(
                    x=x_can, y=y_can, model=gate_model, activations=acts,
                    subcircuit=sub, structure=struct, counterfactual_pairs=swap_pairs,
                    config=FaithfulnessConfig(
                        skip_observational=True, skip_interventional=True,
                        counterfactual_pair_mode="swap_closed", counterfactual_patching_mode="node",
                        store_raw_samples=False,
                    ),
                    circuit=circ,
                ).counterfactual
                cf_summary[tag] = {
                    "asym_edge_bit": [
                        round(f_edge.mean_sufficiency, 4),
                        round(f_edge.mean_completeness, 4),
                        round(f_edge.mean_necessity, 4),
                        round(f_edge.mean_independence, 4),
                        round(f_edge.overall_counterfactual, 4),
                    ],
                    "asym_edge_logit": [
                        round(f_edge.logit_sufficiency, 4),
                        round(f_edge.logit_completeness, 4),
                        round(f_edge.logit_necessity, 4),
                        round(f_edge.logit_independence, 4),
                        round(f_edge.overall_counterfactual_logit, 4),
                    ],
                    "swap_node_bit": [
                        round(f_node_swap.mean_sufficiency, 4),
                        round(f_node_swap.mean_completeness, 4),
                        round(f_node_swap.mean_necessity, 4),
                        round(f_node_swap.mean_independence, 4),
                        round(f_node_swap.overall_counterfactual, 4),
                    ],
                }
            cf_summary["edge_distinguishes_variants"] = (
                cf_summary["all_edges"]["asym_edge_logit"] != cf_summary["sparsest_edge"]["asym_edge_logit"]
            )
            cf_summary["nec_differs_from_suff"] = any(
                abs(cf_summary[t]["asym_edge_logit"][0] - cf_summary[t]["asym_edge_logit"][2]) > 1e-3
                for t in ("all_edges", "sparsest_edge")
            )

    return {
        "gate": gate_name,
        "test_acc": round(test_acc, 5),
        "full_can_acc": round(full_can_acc, 4),
        "full_margin": round(full_margin, 5),
        "full_strict_perfect": full_strict,
        "total_proper_patterns": screen.total_patterns,
        "screen_ms": round(screen_ms, 2),
        "n_perfect_nodes": len(screen.perfect_indices),
        "n_strict_perfect_nodes": len(screen.strict_perfect_indices),
        "min_perfect_nodes": screen.min_perfect_nodes,
        "n_sampled_for_ident": len(sample_info),
        "n_strongly_non_degenerate": n_snd,
        "n_inert_full_neurons": n_inert_full,
        "n_exact_contrib_classes": len(exact_groups),
        "n_scaled_contrib_classes": len(scaled_groups),
        "n_snd_scaled_contrib_classes": len(snd_scaled_groups),
        "edge_summary": edge_summary,
        "cf_summary": cf_summary,
        "_best_circuit": best_circuit,  # stripped before JSON dump
    }


def train_and_eval_one(
    gates: list[str],
    width: int,
    depth: int,
    activation: str = "tanh",
    noise_std: float = 0.2,
    l1_lambda: float = -1.0,
    seed: int = 0,
    epochs: int = 1200,
    lr: float = 0.01,
    n_train: int = 16384,
    check_bias_only: bool = False,
    run_cf: bool = False,
    save_model_name: str | None = None,
) -> dict[str, Any]:
    """Train one MLP deterministically and run full scalable identifiability evaluation."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    norm_gates = normalize_gate_names(gates)
    input_size = get_max_n_inputs(norm_gates)
    output_size = len(norm_gates)

    data_params = DataParams(
        n_samples_train=n_train,
        n_samples_val=2048,
        n_samples_test=2048,
        noise_std=noise_std,
    )
    data = generate_trial_data(data_params, norm_gates, device="cpu")

    model = MLP(
        hidden_sizes=[width] * depth,
        input_size=input_size,
        output_size=output_size,
        activation=activation,
        device="cpu",
        gate_names=norm_gates,
        verbose=False,
    )

    t0 = time.perf_counter()
    tr = train_mlp(
        model=model,
        x=data.train.x,
        y=data.train.y,
        x_val=data.val.x,
        y_val=data.val.y,
        batch_size=2048,
        learning_rate=lr,
        epochs=epochs,
        loss_target=0.02,
        val_frequency=epochs + 1,  # silent fast training
        early_stopping_steps=20,
        logger=None,
        record_training=False,
        l1_lambda=l1_lambda,
    )
    train_ms = (time.perf_counter() - t0) * 1000.0

    if save_model_name:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model.save_to_file(str(MODELS_DIR / f"{save_model_name}.pt"))

    gate_reports = {}
    best_circuits = {}
    for g_idx, g_name in enumerate(norm_gates):
        rep = evaluate_gate_identifiability(
            model=model,
            gate_name=g_name,
            gate_idx=g_idx,
            test_x=data.test.x,
            test_y_col=data.test.y[:, g_idx : g_idx + 1],
            check_bias_only=check_bias_only,
            run_cf=run_cf,
        )
        best_circuits[g_name] = rep.pop("_best_circuit")
        gate_reports[g_name] = rep

    # Cross-gate overlap for multi-gate superposition
    cross_gate_jaccard = None
    if len(norm_gates) == 2:
        c0, c1 = best_circuits[norm_gates[0]], best_circuits[norm_gates[1]]
        if c0 is not None and c1 is not None:
            cross_gate_jaccard = round(hidden_node_jaccard(c0, c1), 4)

    return {
        "gates": norm_gates,
        "width": width,
        "depth": depth,
        "activation": activation,
        "noise_std": noise_std,
        "l1_lambda": l1_lambda,
        "seed": seed,
        "train_ms": round(train_ms, 1),
        "avg_loss": round(float(tr.avg_loss), 5),
        "per_gate": gate_reports,
        "cross_gate_jaccard": cross_gate_jaccard,
    }


def run_multiseed() -> dict[str, Any]:
    """20 seeds x Scenario A (noise=0.2) and Scenario B (noise=0.001) on 2->3->3->1 tanh XOR."""
    rows = []
    for scenario, noise in [("Scenario_A", 0.2), ("Scenario_B", 0.001)]:
        for seed in range(20):
            r = train_and_eval_one(
                gates=["XOR"], width=3, depth=2, activation="tanh",
                noise_std=noise, seed=seed, check_bias_only=True, run_cf=True,
            )
            r["scenario"] = scenario
            rows.append(r)
            g = r["per_gate"]["XOR"]
            es = g["edge_summary"]
            print(
                f"[multiseed] {scenario} s={seed:2d}: acc={g['test_acc']:.3f} full_ok={g['full_strict_perfect']} "
                f"perf_nodes={g['n_strict_perfect_nodes']:2d} snd={g['n_strongly_non_degenerate']:2d} "
                f"scaled_cls={g['n_snd_scaled_contrib_classes']:2d} bo_sparser={es.get('bias_only_strictly_sparser')}"
            )
    return {"suite": "multiseed", "n_trials": len(rows), "trials": rows}


def run_width_depth() -> dict[str, Any]:
    """Scale width (w=3..16) and depth (d=1..3) on XOR under Scenario A & B."""
    configs = [
        # Depth 1 (wide)
        (3, 1), (4, 1), (6, 1), (8, 1), (12, 1), (16, 1),
        # Depth 2 (wider)
        (3, 2), (4, 2), (5, 2), (6, 2), (8, 2),
        # Depth 3 (deeper)
        (3, 3), (4, 3), (5, 3),
    ]
    rows = []
    for w, d in configs:
        for scenario, noise in [("Scenario_A", 0.2), ("Scenario_B", 0.001)]:
            for seed in range(3):
                save_name = f"xor_w{w}_d{d}_{scenario}_s{seed}" if (w == 4 and d == 2 and seed == 0) else None
                r = train_and_eval_one(
                    gates=["XOR"], width=w, depth=d, activation="tanh",
                    noise_std=noise, seed=seed, check_bias_only=(w <= 3 and d <= 2),
                    run_cf=(seed == 0), save_model_name=save_name,
                )
                r["scenario"] = scenario
                rows.append(r)
                g = r["per_gate"]["XOR"]
                print(
                    f"[width_depth] w={w:2d} d={d} {scenario} s={seed}: "
                    f"screen={g['screen_ms']:6.1f}ms/{g['total_proper_patterns']:5d} "
                    f"perf={g['n_strict_perfect_nodes']:5d} min_n={g['min_perfect_nodes']} "
                    f"snd={g['n_strongly_non_degenerate']:2d}/{g['n_sampled_for_ident']:2d} "
                    f"cls={g['n_scaled_contrib_classes']:2d}"
                )
    return {"suite": "width_depth", "n_trials": len(rows), "trials": rows}


def run_activations_l1() -> dict[str, Any]:
    """Activation sweep (tanh, relu, leaky_relu, sigmoid) + L1 sparsity sweep."""
    rows = []
    # Part A: 4 activations x w in {3, 4}, d=2, noise=0.2 & 0.001, 5 seeds
    for act in ["tanh", "relu", "leaky_relu", "sigmoid"]:
        for w in [3, 4]:
            for noise in [0.2, 0.001]:
                for seed in range(5):
                    r = train_and_eval_one(
                        gates=["XOR"], width=w, depth=2, activation=act,
                        noise_std=noise, seed=seed, epochs=1500, lr=0.015 if act == "sigmoid" else 0.01,
                    )
                    r["sub_experiment"] = "activation_sweep"
                    rows.append(r)
                    g = r["per_gate"]["XOR"]
                    print(
                        f"[act] {act:10s} w={w} n={noise:<5} s={seed}: "
                        f"can_ok={g['full_strict_perfect']} perf={g['n_strict_perfect_nodes']:3d} "
                        f"snd={g['n_strongly_non_degenerate']:2d} cls={g['n_scaled_contrib_classes']:2d}"
                    )
    # Part B: L1 regularization sweep on w=4, d=2 (tanh & relu, noise=0.2, 5 seeds)
    for act in ["tanh", "relu"]:
        for l1 in [0.0, 1e-4, 5e-4, 2e-3, 5e-3]:
            for seed in range(5):
                r = train_and_eval_one(
                    gates=["XOR"], width=4, depth=2, activation=act,
                    noise_std=0.2, l1_lambda=(l1 if l1 > 0 else -1.0), seed=seed,
                )
                r["sub_experiment"] = "l1_sweep"
                r["l1_value"] = l1
                rows.append(r)
                g = r["per_gate"]["XOR"]
                print(
                    f"[l1]  {act:4s} l1={l1:<6g} s={seed}: "
                    f"can_ok={g['full_strict_perfect']} acc={g['test_acc']:.3f} "
                    f"perf={g['n_strict_perfect_nodes']:3d} min_n={g['min_perfect_nodes']} "
                    f"inert={g['n_inert_full_neurons']} cls={g['n_scaled_contrib_classes']:2d}"
                )
    return {"suite": "activations_l1", "n_trials": len(rows), "trials": rows}


def run_gates3() -> dict[str, Any]:
    """3-input Boolean gates (MAJORITY, PARITY, FA_SUM, FA_CARRY) on w=4,6 d=2."""
    rows = []
    for gate in ["MAJORITY", "PARITY", "FA_SUM", "FA_CARRY"]:
        for w in [4, 6]:
            for noise in [0.2, 0.001]:
                for seed in range(5):
                    save_name = f"{gate.lower()}_w{w}_d2_n{noise}_s{seed}" if (gate == "PARITY" and w == 4 and noise == 0.2 and seed == 0) else None
                    r = train_and_eval_one(
                        gates=[gate], width=w, depth=2, activation="tanh",
                        noise_std=noise, seed=seed, epochs=2000, run_cf=(seed == 0),
                        save_model_name=save_name,
                    )
                    rows.append(r)
                    g = r["per_gate"][gate]
                    print(
                        f"[gates3] {gate:8s} w={w} n={noise:<5} s={seed}: "
                        f"can_ok={g['full_strict_perfect']} acc={g['test_acc']:.3f} "
                        f"perf={g['n_strict_perfect_nodes']:4d} min_n={g['min_perfect_nodes']} "
                        f"snd={g['n_strongly_non_degenerate']:2d} cls={g['n_scaled_contrib_classes']:2d}"
                    )
    return {"suite": "gates3", "n_trials": len(rows), "trials": rows}


def run_multigate() -> dict[str, Any]:
    """Multi-gate superposition in shared MLPs (w=4, 6; d=2)."""
    gate_pairs = [
        ["XOR", "AND"],
        ["XOR", "OR"],
        ["XOR", "XOR"],
        ["XOR", "MAJORITY"],
    ]
    rows = []
    for gp in gate_pairs:
        for w in [4, 6]:
            for noise in [0.2, 0.001]:
                for seed in range(5):
                    r = train_and_eval_one(
                        gates=gp, width=w, depth=2, activation="tanh",
                        noise_std=noise, seed=seed, epochs=1800,
                    )
                    rows.append(r)
                    g0, g1 = r["gates"][0], r["gates"][1]
                    r0, r1 = r["per_gate"][g0], r["per_gate"][g1]
                    print(
                        f"[multi] {'+'.join(gp):12s} w={w} n={noise:<5} s={seed}: "
                        f"ok=({r0['full_strict_perfect']},{r1['full_strict_perfect']}) "
                        f"perf=({r0['n_strict_perfect_nodes']},{r1['n_strict_perfect_nodes']}) "
                        f"J={r['cross_gate_jaccard']}"
                    )
    return {"suite": "multigate", "n_trials": len(rows), "trials": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        required=True,
        choices=["multiseed", "width_depth", "activations_l1", "gates3", "multigate", "all"],
    )
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dispatch = {
        "multiseed": run_multiseed,
        "width_depth": run_width_depth,
        "activations_l1": run_activations_l1,
        "gates3": run_gates3,
        "multigate": run_multigate,
    }
    suites = list(dispatch.keys()) if args.suite == "all" else [args.suite]
    for name in suites:
        t0 = time.perf_counter()
        result = dispatch[name]()
        result["elapsed_s"] = round(time.perf_counter() - t0, 2)
        out_path = OUT_DIR / f"{name}.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\n=== Saved {out_path} ({result['n_trials']} trials in {result['elapsed_s']}s) ===\n")


if __name__ == "__main__":
    main()
