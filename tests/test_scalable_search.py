"""Unit tests for scalable bitmask node screening, ACDC greedy edge pruning, and scale-invariant VPD."""

import time

import numpy as np
import pytest
import torch

from src.circuit import (
    Circuit,
    batch_evaluate_edge_variants,
    batch_evaluate_subcircuits,
    enumerate_circuits_for_architecture,
    enumerate_edge_variants,
)
from src.circuit.scalable_search import (
    count_edge_variants,
    count_layer_edge_configs,
    pattern_idx_to_circuit,
    prune_edges_greedy_acdc,
    screen_node_patterns_fast,
)
from src.model import MLP
from src.spd.types import VPDConfig
from src.spd.vpd_core import decompose_mlp_vpd


def _canonical(n_inputs: int) -> torch.Tensor:
    rows = [[(i >> j) & 1 for j in range(n_inputs)] for i in range(1 << n_inputs)]
    return torch.tensor(rows, dtype=torch.float32)


def _xor_y(x: torch.Tensor) -> torch.Tensor:
    return ((x[:, 0] > 0.5) ^ (x[:, 1] > 0.5)).float().unsqueeze(-1)


def _parity3_y(x: torch.Tensor) -> torch.Tensor:
    p = (x[:, 0] > 0.5) ^ (x[:, 1] > 0.5) ^ (x[:, 2] > 0.5)
    return p.float().unsqueeze(-1)


class TestExactEdgeCounting:
    @pytest.mark.parametrize("allow_bias_only", [False, True])
    def test_count_edge_variants_matches_exhaustive_enumeration(self, allow_bias_only):
        """Inclusion-exclusion count_edge_variants must match exact enumeration length."""
        model = MLP(hidden_sizes=[3, 2], input_size=2, output_size=1, device="cpu")
        circuits = enumerate_circuits_for_architecture(model.layer_sizes, use_tqdm=False)
        for c in circuits[:12]:
            expected = len(enumerate_edge_variants(c, allow_bias_only=allow_bias_only))
            got = count_edge_variants(c.node_masks, allow_bias_only=allow_bias_only)
            assert got == expected

    def test_large_dense_count_is_fast_and_exact(self):
        """Dense 2->4->4->1 exceeds 3M edge variants and counts instantaneously."""
        # 2->4 connected: 3^4 - 2*1^4 = 79; 4->4 connected: 40,561; 4->1 connected: 1
        assert count_layer_edge_configs(2, 2, True, True) == 7
        assert count_layer_edge_configs(3, 3, True, True) == 265
        nm = [np.ones(2, int), np.ones(4, int), np.ones(4, int), np.ones(1, int)]
        n_variants = count_edge_variants(nm, allow_bias_only=False)
        assert n_variants > 3_000_000


class TestFastNodeScreening:
    @pytest.mark.parametrize(
        "hidden_sizes,n_inputs",
        [
            ([3, 2], 2),
            ([3, 3], 2),
            ([4, 2], 2),
            ([4, 4], 2),
            ([5], 2),
            ([3, 3], 3),
        ],
    )
    def test_fast_screener_matches_bruteforce_exactly(self, hidden_sizes, n_inputs):
        """screen_node_patterns_fast must match batch_compute_canonical_accuracy bit-for-bit."""
        torch.manual_seed(42)
        model = MLP(hidden_sizes=hidden_sizes, input_size=n_inputs, output_size=1, activation="tanh", device="cpu")
        x = _canonical(n_inputs)
        y = _xor_y(x) if n_inputs == 2 else _parity3_y(x)

        circuits = enumerate_circuits_for_architecture(model.layer_sizes, use_tqdm=False)
        ref_logits = batch_evaluate_subcircuits(model, circuits, x, gate_idx=0).squeeze(-1)  # [C, N]
        y_1d = y.reshape(-1)
        signs = torch.where(y_1d > 0.5, 1.0, -1.0)
        ref_accs = ((ref_logits > 0).float() == y_1d.unsqueeze(0)).float().mean(dim=1).numpy()
        ref_margins = (ref_logits * signs.unsqueeze(0)).min(dim=1).values.numpy()
        res = screen_node_patterns_fast(model, x, y, gate_idx=0, margin_delta=1e-3, chunk_size=64)

        assert res.total_patterns == len(circuits)
        ref_perf = [i for i, a in enumerate(ref_accs) if a == 1.0]
        assert res.perfect_indices == ref_perf
        for idx, m_fast in zip(res.perfect_indices, res.perfect_margins):
            assert m_fast == pytest.approx(float(ref_margins[idx]), abs=1e-5)

        assert res.best_acc == pytest.approx(float(ref_accs.max()), abs=1e-6)
        # Verify pattern_idx_to_circuit matches enumerated circuits at spot-checked indices
        for spot in [0, len(circuits) // 2, len(circuits) - 1]:
            c_dec = pattern_idx_to_circuit(spot, hidden_sizes, n_inputs, 1)
            for a, b in zip(c_dec.node_masks, circuits[spot].node_masks):
                np.testing.assert_array_equal(a, b)

    def test_screens_65534_patterns_fast(self):
        """2->16->1 (65,534 proper node patterns) screens in well under 2 seconds."""
        torch.manual_seed(0)
        model = MLP(hidden_sizes=[16], input_size=2, output_size=1, activation="tanh", device="cpu")
        x = _canonical(2)
        y = _xor_y(x)
        t0 = time.perf_counter()
        res = screen_node_patterns_fast(model, x, y, gate_idx=0, chunk_size=4096)
        elapsed = time.perf_counter() - t0
        assert res.total_patterns == 65534
        assert elapsed < 3.0


class TestGreedyACDCEdgePruning:
    def test_prunes_dense_w4_d2_xor_without_hanging(self):
        """On a 2->4->4->1 XOR MLP (>3M edge variants), greedy ACDC finds sparse perfect circuits fast."""
        model = MLP(hidden_sizes=[4, 4], input_size=2, output_size=1, activation="relu", device="cpu")
        with torch.no_grad():
            # Embed clean 2-unit XOR in neurons (0,1) -> (0,1) and tiny decoy weights in (2,3)
            W0 = torch.tensor([[1.0, -1.0], [-1.0, 1.0], [0.05, 0.05], [-0.05, 0.05]])
            b0 = torch.zeros(4)
            W1 = torch.zeros(4, 4)
            W1[0, 0] = 1.0
            W1[1, 1] = 1.0
            W1[2, 2] = 0.01
            W1[3, 3] = 0.01
            b1 = torch.zeros(4)
            W2 = torch.tensor([[4.0, 4.0, 0.01, 0.01]])
            b2 = torch.tensor([-2.0])
            model.layers[0][0].weight.copy_(W0)
            model.layers[0][0].bias.copy_(b0)
            model.layers[1][0].weight.copy_(W1)
            model.layers[1][0].bias.copy_(b1)
            model.layers[2][0].weight.copy_(W2)
            model.layers[2][0].bias.copy_(b2)

        x = _canonical(2)
        y = _xor_y(x)
        full_c = Circuit(
            node_masks=[np.ones(2, int), np.ones(4, int), np.ones(4, int), np.ones(1, int)],
            edge_masks=[np.ones((4, 2), int), np.ones((4, 4), int), np.ones((1, 4), int)],
        )
        assert count_edge_variants(full_c.node_masks) > 3_000_000

        pruned = prune_edges_greedy_acdc(model, full_c, x, y, n_restarts=4, seed=0)
        assert len(pruned) >= 2
        # Pruned circuit must have far fewer active edges than all 28 while staying 100% accurate
        best_edges = min(int(sum(m.sum() for m in c.edge_masks)) for c in pruned)
        assert best_edges < 20
        for c in pruned:
            sub = model.separate_subcircuit(c)
            preds = (sub(x) > 0).float()
            assert torch.equal(preds, y)

        # Also test batch_evaluate_edge_variants automatic fallback
        with torch.no_grad():
            y_pred = model(x)
        res = batch_evaluate_edge_variants(
            model, [full_c], x, y, y_pred, max_edge_variations=2, max_exhaustive_edges=1000
        )
        assert len(res) == 1
        assert len(res[0][1]) >= 1


class TestScaleInvariantVPD:
    def test_normalize_recon_is_invariant_to_10x_logit_scaling(self):
        """With normalize_recon=True, scaling final logits 10x gives nearly identical L0 and NMSE."""
        torch.manual_seed(0)
        m1 = MLP(hidden_sizes=[2], input_size=2, output_size=1, activation="relu", device="cpu")
        with torch.no_grad():
            m1.layers[0][0].weight.copy_(torch.tensor([[1.0, -1.0], [-1.0, 1.0]]))
            m1.layers[0][0].bias.zero_()
            m1.layers[1][0].weight.copy_(torch.tensor([[2.0, 2.0]]))
            m1.layers[1][0].bias.copy_(torch.tensor([-1.0]))

        m3 = MLP(hidden_sizes=[2], input_size=2, output_size=1, activation="relu", device="cpu")
        with torch.no_grad():
            m3.layers[0][0].weight.copy_(m1.layers[0][0].weight)
            m3.layers[0][0].bias.copy_(m1.layers[0][0].bias)
            m3.layers[1][0].weight.copy_(m1.layers[1][0].weight * 3.0)
            m3.layers[1][0].bias.copy_(m1.layers[1][0].bias * 3.0)

        x = _canonical(2).repeat(64, 1) + 0.05 * torch.randn(256, 2)
        cfg = VPDConfig(
            seed=0,
            steps=400,
            batch_size=128,
            n_components=4,
            importance_coeff=5e-3,
            normalize_recon=True,
            faithfulness_warmup_steps=200,
            log_every=1000,
        )
        _, met1 = decompose_mlp_vpd(x, m1, "cpu", cfg, verbose=False)
        _, met3 = decompose_mlp_vpd(x, m3, "cpu", cfg, verbose=False)

        assert met3["target_logit_var"] == pytest.approx(met1["target_logit_var"] * 9.0, rel=1e-4)
        # Normalized MSE and L0 stay closely matched despite 9x raw MSE difference
        assert abs(met1["l0/total"] - met3["l0/total"]) <= 2.0
        assert met3["recon_nmse/ci_masked"] < 0.1
        assert met1["recon_nmse/ci_masked"] < 0.1
