"""Which enumerated subcircuit does VPD recover?

Runs VPD on a trained trial model, projects the causally-important components
onto the node/edge mask vocabulary of the exhaustive enumeration, and compares
the recovered mask against every enumerated node pattern (e.g. #34 vs #44 from
the "Which Circuit is it?" posts).

Projection: a hidden neuron is recovered as in-circuit if causally-important
components both WRITE to it (|U_c[j]| * ||V_c|| from the layer below) and READ
from it (|V_c[i]| * ||U_c|| from the layer above) with strength above a
relative threshold. Edges are recovered from the reconstructed weight
|sum_active U_c V_c^T| with the same relative threshold.

Usage:
    uv run python scripts/vpd_recovery.py --run runs/lw_scenarioA \
        [--seeds 0,1,2] [--steps 3000] [--imp 3e-3] [--ppgd 1.0] [--ci-thresh 0.3]
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from src.circuit.precompute import precompute_circuits_for_architecture
from src.model import MLP
from src.spd.decomposition import decompose_mlp
from src.spd.importance import compute_importance_matrix
from src.spd.types import VPDConfig

REL_THRESHOLD = 0.2  # relative strength below which a neuron/edge is out-of-circuit


def canonical_inputs(n_inputs: int) -> torch.Tensor:
    n = 2**n_inputs
    x = torch.zeros(n, n_inputs)
    for i in range(n):
        for j in range(n_inputs):
            x[i, j] = (i >> j) & 1
    return x


def _project(
    cm, model: MLP, active: dict[str, list[int]]
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Project a set of active components per module onto node + edge masks."""
    modules = sorted(cm.components.keys())

    # Per-neuron write strength (from below) and read strength (from above)
    sizes = model.layer_sizes
    write_strength = {i: np.zeros(sizes[i + 1]) for i in range(len(modules))}
    read_strength = {i: np.zeros(sizes[i]) for i in range(len(modules))}
    recon_weights = []
    for i, name in enumerate(modules):
        comp = cm.components[name]
        V = comp.V.detach().cpu().numpy()  # [d_in, C]
        U = comp.U.detach().cpu().numpy()  # [C, d_out]
        W = np.zeros((U.shape[1], V.shape[0]))  # [d_out, d_in]
        for c in active[name]:
            v_norm = np.linalg.norm(V[:, c])
            u_norm = np.linalg.norm(U[c, :])
            write_strength[i] = np.maximum(write_strength[i], np.abs(U[c, :]) * v_norm)
            read_strength[i] = np.maximum(read_strength[i], np.abs(V[:, c]) * u_norm)
            W += np.outer(U[c, :], V[:, c])
        recon_weights.append(W)

    node_masks: list[np.ndarray] = []
    for layer in range(len(sizes)):
        if layer == 0 or layer == len(sizes) - 1:
            node_masks.append(np.ones(sizes[layer], dtype=int))
            continue
        w = write_strength[layer - 1]
        r = read_strength[layer]
        w_act = w > REL_THRESHOLD * w.max() if w.max() > 0 else np.zeros_like(w, bool)
        r_act = r > REL_THRESHOLD * r.max() if r.max() > 0 else np.zeros_like(r, bool)
        node_masks.append((w_act & r_act).astype(int))

    edge_masks = []
    for i, W in enumerate(recon_weights):
        thresh = REL_THRESHOLD * np.abs(W).max() if np.abs(W).max() > 0 else 0
        edge = (np.abs(W) > thresh).astype(int)
        # an edge only exists between in-circuit endpoints
        edge *= np.outer(node_masks[i + 1], node_masks[i]).astype(int)
        edge_masks.append(edge)

    return node_masks, edge_masks


def recover_masks(
    dec, model: MLP, ci_thresh: float
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, list[dict]]:
    """Project causally-important VPD components onto node and edge masks.

    Returns (node_masks, edge_masks, importance_matrix, per_input) where the
    union masks aggregate components active on ANY canonical input, and
    `per_input` holds one {input, active, node_masks} dict per canonical input.
    """
    imp, _labels = compute_importance_matrix(dec, n_inputs=model.input_size)
    cm = dec.component_model
    modules = sorted(cm.components.keys())

    def active_at(row) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        offset = 0
        for name in modules:
            C = cm.components[name].C
            cols = imp[:, offset : offset + C]
            sel = cols[row] if row is not None else cols.max(axis=0)
            out[name] = [c for c in range(C) if sel[c] > ci_thresh]
            offset += C
        return out

    node_masks, edge_masks = _project(cm, model, active_at(None))

    corners = canonical_inputs(model.input_size).numpy().astype(int).tolist()
    per_input = []
    for row, corner in enumerate(corners):
        act = active_at(row)
        nm, _em = _project(cm, model, act)
        per_input.append(
            {
                "input": corner,
                "active": act,
                "hidden_masks": [m.tolist() for m in nm[1:-1]],
            }
        )

    return node_masks, edge_masks, imp, per_input


def hidden_jaccard(a: list[np.ndarray], b: list[np.ndarray]) -> float:
    """Jaccard over hidden-layer nodes (input/output are always active)."""
    inter = union = 0
    for ma, mb in zip(a[1:-1], b[1:-1]):
        ma, mb = ma.astype(bool), mb.astype(bool)
        inter += int((ma & mb).sum())
        union += int((ma | mb).sum())
    return inter / union if union else 1.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Run dir (e.g. runs/lw_scenarioA)")
    parser.add_argument("--model-path", default=None, help="Optional explicit model.pt path")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--imp", type=float, default=3e-3)
    parser.add_argument("--ppgd", type=float, default=1.0)
    parser.add_argument("--n-components", type=int, default=8)
    parser.add_argument("--ci-thresh", type=float, default=0.3)
    parser.add_argument("--noise", type=float, default=0.2, help="decomposition input noise")
    parser.add_argument("--normalize-recon", action="store_true", help="Normalize recon MSE by Var(target_logits)")
    parser.add_argument("--tag", default=None, help="output subfolder tag")
    args = parser.parse_args()

    if args.model_path:
        model_path = args.model_path
    else:
        model_paths = sorted(glob.glob(f"{args.run}/trials/*/all_gates/model.pt"))
        assert model_paths, f"no trial models under {args.run}"
        model_path = model_paths[0]
    model = MLP.load_from_file(model_path)
    print(f"model: {model_path} sizes={model.layer_sizes} act={model.activation}")

    width = model.layer_sizes[1]
    depth = len(model.layer_sizes) - 2
    total_proper = ((1 << width) - 1) ** depth - 1
    if total_proper <= 1000:
        circuits, _ = precompute_circuits_for_architecture(
            width=width, depth=depth, input_size=model.input_size
        )
        print(f"enumerated {len(circuits)} node patterns")
    else:
        circuits = []
        print(f"skipping full circuit object enumeration ({total_proper} proper patterns; direct bitmask matching)")

    corners = canonical_inputs(model.input_size)
    torch.manual_seed(0)
    x = corners.repeat(1024, 1)
    x = x + torch.randn_like(x) * args.noise

    tag = args.tag or f"imp{args.imp:g}_ppgd{args.ppgd:g}_s{args.steps}"
    out_dir = Path(args.run) / "vpd_recovery" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        cfg = VPDConfig(
            seed=seed,
            steps=args.steps,
            importance_coeff=args.imp,
            coeff_ppgd=args.ppgd,
            n_components=args.n_components,
            normalize_recon=args.normalize_recon,
            log_every=max(args.steps // 3, 1),
        )
        print(f"\n=== seed {seed} ({cfg.get_config_id()}) ===")
        dec = decompose_mlp(x, None, model, "cpu", cfg)
        node_masks, edge_masks, imp, per_input = recover_masks(dec, model, args.ci_thresh)

        def match_pattern(hidden_masks: list[list[int]]) -> int | None:
            if circuits:
                for i, c in enumerate(circuits):
                    if all(
                        np.array_equal(np.asarray(m).astype(int), np.asarray(n).astype(int))
                        for m, n in zip(c.node_masks[1:-1], hidden_masks)
                    ):
                        return i
                return None
            # Direct O(depth) bitmask index encoding for large MLPs
            base = (1 << width) - 1
            idx_val = 0
            all_ones = True
            for hm in hidden_masks:
                bits = sum(int(b) << j for j, b in enumerate(hm))
                if bits == 0:
                    return None
                if bits != base:
                    all_ones = False
                idx_val = idx_val * base + (bits - 1)
            return None if all_ones else idx_val

        for p in per_input:
            p["node_pattern"] = match_pattern(p["hidden_masks"])

        if circuits:
            scored = sorted(
                ((i, hidden_jaccard(node_masks, c.node_masks)) for i, c in enumerate(circuits)),
                key=lambda t: -t[1],
            )
            exact = [i for i, j in scored if j == 1.0]
            exact = [
                i
                for i in exact
                if all(
                    np.array_equal(np.asarray(m).astype(int), np.asarray(n).astype(int))
                    for m, n in zip(circuits[i].node_masks[1:-1], node_masks[1:-1])
                )
            ]
            exact_idx = exact[0] if exact else None
            top5 = [(i, round(j, 3)) for i, j in scored[:5]]
            j34 = round(dict(scored)[34], 3) if len(circuits) > 34 else None
            j44 = round(dict(scored)[44], 3) if len(circuits) > 44 else None
        else:
            exact_idx = match_pattern([m.tolist() for m in node_masks[1:-1]])
            top5, j34, j44 = [], None, None

        result = {
            "seed": seed,
            "config_id": cfg.get_config_id(),
            "recovered_hidden_masks": [m.tolist() for m in node_masks[1:-1]],
            "recovered_edge_masks": [e.tolist() for e in edge_masks],
            "exact_node_pattern": exact_idx,
            "per_input": per_input,
            "top5_jaccard": top5,
            "jaccard_vs_34": j34,
            "jaccard_vs_44": j44,
            "eval_metrics": {k: round(v, 6) for k, v in dec.eval_metrics.items()},
            "importance_matrix": np.round(imp, 3).tolist(),
        }
        all_results.append(result)
        print(f"recovered hidden masks (union): {result['recovered_hidden_masks']}")
        print(f"exact node pattern (union): {result['exact_node_pattern']}")
        print(f"top5 by node-Jaccard: {result['top5_jaccard']}")
        print(f"vs #34: {result['jaccard_vs_34']}  vs #44: {result['jaccard_vs_44']}")
        for p in per_input:
            print(
                f"  input {p['input']}: hidden={p['hidden_masks']} "
                f"-> node pattern {p['node_pattern']}"
            )

    with open(out_dir / "recovery.json", "w") as f:
        json.dump(
            {
                "model_path": model_path,
                "args": vars(args),
                "rel_threshold": REL_THRESHOLD,
                "results": all_results,
            },
            f,
            indent=2,
        )
    print(f"\nsaved {out_dir / 'recovery.json'}")


if __name__ == "__main__":
    main()
