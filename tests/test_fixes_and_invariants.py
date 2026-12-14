"""Regression tests for identifiability, patching, counterfactual, margin, and optimization fixes."""

import warnings

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.analysis.counterfactual import create_canonical_counterfactual_pairs
from src.analysis.faithfulness import calculate_faithfulness_metrics
from src.analysis.identifiability import (
    are_contribution_equivalent,
    check_strong_non_degeneracy,
    compute_canonical_margin,
    compute_last_layer_contributions,
    group_contribution_equivalence,
)
from src.analysis.interventional import (
    _compute_patch_statistics,
    calculate_patches_causal_effect,
)
from src.analysis.observational import (
    calculate_observational_metrics,
    precompute_observational_batch,
)
from src.circuit import Circuit, enumerate_edge_variants
from src.circuit.enumeration import enumerate_edge_configs
from src.experiment_config import FaithfulnessConfig
from src.model import Intervention, MLP, PatchShape
from src.serialization import deterministic_id_from_dataclass, filter_non_serializable
from src.training_analysis.epiplexity import phase2_evaluate_final
from src.training_analysis.types import StepRecord, TrainingRecord
from src.viz.export import compute_counterfactual_metrics, compute_observational_metrics


# =============================================================================
# Helper constructors for deterministic Boolean MLPs
# =============================================================================


def _canonical_2d() -> torch.Tensor:
    return torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])


def _xor_gt(x: torch.Tensor) -> torch.Tensor:
    return ((x[:, 0] > 0.5) ^ (x[:, 1] > 0.5)).float().unsqueeze(-1)


def _and_gt(x: torch.Tensor) -> torch.Tensor:
    return ((x[:, 0] > 0.5) & (x[:, 1] > 0.5)).float().unsqueeze(-1)


def _make_clean_1h_xor_mlp(scale_h0: float = 1.0, scale_h1: float = 1.0) -> MLP:
    """1-hidden-layer ReLU XOR: h0 = ReLU(x1 - x2), h1 = ReLU(x2 - x1), y = 4*(h0 + h1) - 2."""
    model = MLP(hidden_sizes=[2], input_size=2, output_size=1, activation="relu", device="cpu")
    with torch.no_grad():
        model.layers[0][0].weight.copy_(torch.tensor([[1.0, -1.0], [-1.0, 1.0]]))
        model.layers[0][0].bias.copy_(torch.tensor([0.0, 0.0]))
        model.layers[1][0].weight.copy_(torch.tensor([[4.0 * scale_h0, 4.0 * scale_h1]]))
        model.layers[1][0].bias.copy_(torch.tensor([-2.0]))
    return model


def _make_1h_and_mlp() -> MLP:
    """1-hidden-layer ReLU AND using 2 additive hidden neurons:
    h0 = ReLU(x0), h1 = ReLU(x1), y = 4*h0 + 4*h1 - 6.
    On canonical {0,1}^2:
      (0,0) -> -6 (0), (0,1) -> -2 (0), (1,0) -> -2 (0), (1,1) -> +2 (1).
    """
    model = MLP(hidden_sizes=[2], input_size=2, output_size=1, activation="relu", device="cpu")
    with torch.no_grad():
        model.layers[0][0].weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        model.layers[0][0].bias.copy_(torch.tensor([0.0, 0.0]))
        model.layers[1][0].weight.copy_(torch.tensor([[4.0, 4.0]]))
        model.layers[1][0].bias.copy_(torch.tensor([-6.0]))
    return model


def _make_2h_cross_edge_xor_mlp() -> MLP:
    """2-hidden-layer ReLU XOR where cross-edges between layer 1 and layer 2 carry the signal:
    Layer 1: h1_0 = ReLU(x0 - x1), h1_1 = ReLU(x1 - x0)
    Layer 2: h2_0 = ReLU(0.1*h1_0 + 2.0*h1_1), h2_1 = ReLU(2.0*h1_0 + 0.1*h1_1)
    Output:  y = 4*(h2_0 + h2_1) - 3.
    - Full edges: (0,0)->-3, (0,1)->+5.4, (1,0)->+5.4, (1,1)->-3 (XOR, 100%)
    - Diagonal-only edges (keep all nodes active, cut the 2.0 cross edges):
      (0,0)->-3, (0,1)->-2.6, (1,0)->-2.6, (1,1)->-3 (constant 0!)
    """
    model = MLP(hidden_sizes=[2, 2], input_size=2, output_size=1, activation="relu", device="cpu")
    with torch.no_grad():
        model.layers[0][0].weight.copy_(torch.tensor([[1.0, -1.0], [-1.0, 1.0]]))
        model.layers[0][0].bias.copy_(torch.tensor([0.0, 0.0]))
        model.layers[1][0].weight.copy_(torch.tensor([[0.1, 2.0], [2.0, 0.1]]))
        model.layers[1][0].bias.copy_(torch.tensor([0.0, 0.0]))
        model.layers[2][0].weight.copy_(torch.tensor([[4.0, 4.0]]))
        model.layers[2][0].bias.copy_(torch.tensor([-3.0]))
    return model


# =============================================================================
# 1. MLP Forward, Final-Layer Logit Bug, Patching Bug, Edge Patching
# =============================================================================


class TestMLPForwardAndPatching:
    @pytest.mark.parametrize("activation", ["tanh", "relu", "leaky_relu", "sigmoid"])
    def test_fast_path_matches_return_activations(self, activation):
        """model(x) must equal model(x, return_activations=True)[-1] with NO final-layer activation."""
        torch.manual_seed(0)
        model = MLP(hidden_sizes=[3, 3], input_size=2, output_size=1, activation=activation, device="cpu")
        x = torch.randn(12, 2)
        with torch.no_grad():
            y_fast = model(x)
            acts = model(x, return_activations=True)
            y_acts = acts[-1]
        torch.testing.assert_close(y_fast, y_acts, rtol=1e-6, atol=1e-6)

    def test_output_logits_unbounded_with_tanh(self):
        """Final layer of tanh MLP outputs raw logits (not squashed into [-1, 1])."""
        model = MLP(hidden_sizes=[2], input_size=2, output_size=1, activation="tanh", device="cpu")
        with torch.no_grad():
            model.layers[0][0].weight.fill_(2.0)
            model.layers[0][0].bias.zero_()
            model.layers[1][0].weight.fill_(5.0)
            model.layers[1][0].bias.zero_()
            y = model(torch.tensor([[1.0, 1.0]]))
        assert y.item() > 5.0

    def test_add_patch_applied_once_not_twice_and_no_input_mutation(self):
        """Neuron 'add' patch must add +v once (not +2v) and must not mutate caller input x."""
        model = MLP(hidden_sizes=[2], input_size=2, output_size=1, activation="relu", device="cpu")
        with torch.no_grad():
            model.layers[0][0].weight.copy_(torch.eye(2))
            model.layers[0][0].bias.zero_()
            model.layers[1][0].weight.copy_(torch.tensor([[1.0, 1.0]]))
            model.layers[1][0].bias.zero_()

        x = torch.tensor([[1.0, 2.0]])
        x_orig = x.clone()

        # Patch input layer (layer 0) neuron 0 by +5.0
        iv0 = Intervention(patches={PatchShape(layers=(0,), indices=(0,)): ("add", torch.tensor([[5.0]]))})
        acts0 = model(x, intervention=iv0, return_activations=True)
        torch.testing.assert_close(x, x_orig)  # caller tensor unmutated
        torch.testing.assert_close(acts0[0], torch.tensor([[6.0, 2.0]]))
        torch.testing.assert_close(acts0[1], torch.tensor([[6.0, 2.0]]))
        torch.testing.assert_close(acts0[2], torch.tensor([[8.0]]))

        # Patch hidden layer (layer 1) neuron 1 by +3.0
        iv1 = Intervention(patches={PatchShape(layers=(1,), indices=(1,)): ("add", torch.tensor([[3.0]]))})
        acts1 = model(x, intervention=iv1, return_activations=True)
        torch.testing.assert_close(acts1[1], torch.tensor([[1.0, 5.0]]))
        torch.testing.assert_close(acts1[2], torch.tensor([[6.0]]))  # 1 + 5, NOT 1 + 8

    def test_mul_patch_applied_once_not_squared(self):
        """Neuron 'mul' patch must multiply by v once (not v^2)."""
        model = MLP(hidden_sizes=[2], input_size=2, output_size=1, activation="relu", device="cpu")
        with torch.no_grad():
            model.layers[0][0].weight.copy_(torch.eye(2))
            model.layers[0][0].bias.zero_()
            model.layers[1][0].weight.copy_(torch.tensor([[1.0, 1.0]]))
            model.layers[1][0].bias.zero_()

        x = torch.tensor([[2.0, 3.0]])
        iv = Intervention(patches={PatchShape(layers=(1,), indices=(0,)): ("mul", torch.tensor([[3.0]]))})
        y = model(x, intervention=iv)
        # h = [2*3, 3] = [6, 3] => y = 9 (if squared, would be 2*9 + 3 = 21)
        torch.testing.assert_close(y, torch.tensor([[9.0]]))

    def test_zero_disconnected_biases(self):
        """separate_subcircuit(..., zero_disconnected_biases=True) zeroes cut-input hidden biases."""
        model = MLP(hidden_sizes=[2], input_size=2, output_size=1, activation="relu", device="cpu")
        with torch.no_grad():
            model.layers[0][0].weight.copy_(torch.tensor([[1.0, 1.0], [1.0, 1.0]]))
            model.layers[0][0].bias.copy_(torch.tensor([2.0, 5.0]))
            model.layers[1][0].weight.copy_(torch.tensor([[1.0, 1.0]]))
            model.layers[1][0].bias.copy_(torch.tensor([0.0]))

        # Neuron 1 has NO incoming edges, but keeps its outgoing edge
        node_masks = [np.array([1, 1]), np.array([1, 1]), np.array([1])]
        edge_masks = [
            np.array([[1, 1], [0, 0]]),  # neuron 1 disconnected from inputs
            np.array([[1, 1]]),
        ]
        c = Circuit(node_masks=node_masks, edge_masks=edge_masks)

        sub_keep_bias = model.separate_subcircuit(c, zero_disconnected_biases=False)
        sub_zero_bias = model.separate_subcircuit(c, zero_disconnected_biases=True)

        assert sub_keep_bias.layers[0][0].bias[1].item() == pytest.approx(5.0)
        assert sub_zero_bias.layers[0][0].bias[1].item() == pytest.approx(0.0)
        assert sub_zero_bias.layers[0][0].bias[0].item() == pytest.approx(2.0)


# =============================================================================
# 2. Counterfactual Pairs, Edge Patching, Availability-Aware Averaging, Margins
# =============================================================================


class TestCounterfactualFixes:
    def test_asymmetric_separates_necessity_and_sufficiency_on_AND(self):
        """On AND with a single-branch subcircuit {h0}, asymmetric pairs separate nec != suff,
        whereas legacy swap_closed forces nec == suff."""
        model = _make_1h_and_mlp()
        # Subcircuit keeps only hidden unit h0 (needs BOTH h0 and h1 to fire AND!)
        node_masks = [np.array([1, 1]), np.array([1, 0]), np.array([1])]
        edge_masks = [np.array([[1, 0], [0, 0]]), np.array([[1, 0]])]
        circuit = Circuit(node_masks=node_masks, edge_masks=edge_masks)
        structure = circuit.analyze_structure()
        submodel = model.separate_subcircuit(circuit)
        x = _canonical_2d()
        y = _and_gt(x)
        acts = model(x, return_activations=True)

        # Asymmetric mode: clean = (1,1) [y=1], corrupted in {(0,0), (0,1), (1,0)} [y=0]
        # - Denoising in-circuit (patch h0=1 into corrupted):
        #     (0,0) -> h0=1, h1=0 -> logit -2 (0) -> no recovery
        #     (0,1) -> h0=1, h1=1 -> logit +2 (1) -> recovers!
        #     (1,0) -> h0=1, h1=0 -> logit -2 (0) -> no recovery
        #   => sufficiency = 1/3
        # - Noising in-circuit (patch h0_corrupt into clean (1,1)):
        #     from (0,0): h0=0, h1=1 -> -2 (0) -> disrupts!
        #     from (0,1): h0=0, h1=1 -> -2 (0) -> disrupts!
        #     from (1,0): h0=1, h1=1 -> +2 (1) -> does not disrupt
        #   => necessity = 2/3
        asym_pairs = create_canonical_counterfactual_pairs(
            model, gate_idx=0, n_inputs=2, ground_truth_fn=_and_gt, pair_mode="asymmetric"
        )
        assert len(asym_pairs) == 3
        faith_asym = calculate_faithfulness_metrics(
            x=x,
            y=y,
            model=model,
            activations=acts,
            subcircuit=submodel,
            structure=structure,
            counterfactual_pairs=asym_pairs,
            config=FaithfulnessConfig(
                skip_observational=True,
                skip_interventional=True,
                counterfactual_pair_mode="asymmetric",
                counterfactual_patching_mode="node",
            ),
            circuit=circuit,
        )
        assert faith_asym.counterfactual.mean_sufficiency == pytest.approx(1.0 / 3.0)
        assert faith_asym.counterfactual.mean_necessity == pytest.approx(2.0 / 3.0)
        assert faith_asym.counterfactual.mean_sufficiency != faith_asym.counterfactual.mean_necessity

        # Legacy swap_closed mode collapses nec == suff and comp == indep
        swap_pairs = create_canonical_counterfactual_pairs(
            model, gate_idx=0, n_inputs=2, ground_truth_fn=_and_gt, pair_mode="swap_closed"
        )
        assert len(swap_pairs) == 6
        faith_swap = calculate_faithfulness_metrics(
            x=x,
            y=y,
            model=model,
            activations=acts,
            subcircuit=submodel,
            structure=structure,
            counterfactual_pairs=swap_pairs,
            config=FaithfulnessConfig(
                skip_observational=True,
                skip_interventional=True,
                counterfactual_pair_mode="swap_closed",
                counterfactual_patching_mode="node",
            ),
            circuit=circuit,
        )
        assert faith_swap.counterfactual.mean_sufficiency == pytest.approx(
            faith_swap.counterfactual.mean_necessity
        )
        assert faith_swap.counterfactual.mean_completeness == pytest.approx(
            faith_swap.counterfactual.mean_independence
        )

    def test_edge_cf_separates_edge_variants_with_same_node_mask(self):
        """Edge-level counterfactual patching distinguishes good vs broken edge variants
        sharing the exact same node mask, whereas node-level patching gives identical scores."""
        model = _make_2h_cross_edge_xor_mlp()
        x = _canonical_2d()
        y = _xor_gt(x)
        acts = model(x, return_activations=True)
        pairs = create_canonical_counterfactual_pairs(
            model, gate_idx=0, n_inputs=2, ground_truth_fn=_xor_gt, pair_mode="asymmetric"
        )

        # Same full node mask [1,1], [1,1], [1,1], [1], but two different layer-1->2 edge masks:
        # Variant A (good): keeps the 2.0 cross-edges [[0,1],[1,0]]
        # Variant B (broken): keeps only the 0.1 diagonal edges [[1,0],[0,1]]
        nm = [np.array([1, 1]), np.array([1, 1]), np.array([1, 1]), np.array([1])]
        c_good = Circuit(
            node_masks=nm,
            edge_masks=[
                np.array([[1, 1], [1, 1]]),
                np.array([[0, 1], [1, 0]]),
                np.array([[1, 1]]),
            ],
        )
        c_bad = Circuit(
            node_masks=nm,
            edge_masks=[
                np.array([[1, 1], [1, 1]]),
                np.array([[1, 0], [0, 1]]),
                np.array([[1, 1]]),
            ],
        )

        # Edge mode MUST strictly separate them
        f_good_edge = calculate_faithfulness_metrics(
            x=x, y=y, model=model, activations=acts,
            subcircuit=model.separate_subcircuit(c_good),
            structure=c_good.analyze_structure(),
            counterfactual_pairs=pairs,
            config=FaithfulnessConfig(
                skip_observational=True, skip_interventional=True, counterfactual_patching_mode="edge"
            ),
            circuit=c_good,
        )
        f_bad_edge = calculate_faithfulness_metrics(
            x=x, y=y, model=model, activations=acts,
            subcircuit=model.separate_subcircuit(c_bad),
            structure=c_bad.analyze_structure(),
            counterfactual_pairs=pairs,
            config=FaithfulnessConfig(
                skip_observational=True, skip_interventional=True, counterfactual_patching_mode="edge"
            ),
            circuit=c_bad,
        )
        assert f_good_edge.counterfactual.patching_mode == "edge"
        assert f_good_edge.counterfactual.overall_counterfactual == pytest.approx(1.0)
        assert f_bad_edge.counterfactual.overall_counterfactual == pytest.approx(0.0)
        assert (
            f_good_edge.counterfactual.overall_counterfactual
            > f_bad_edge.counterfactual.overall_counterfactual
        )

        # Legacy node mode collapses them to the exact same scores
        f_good_node = calculate_faithfulness_metrics(
            x=x, y=y, model=model, activations=acts,
            subcircuit=model.separate_subcircuit(c_good),
            structure=c_good.analyze_structure(),
            counterfactual_pairs=pairs,
            config=FaithfulnessConfig(
                skip_observational=True, skip_interventional=True, counterfactual_patching_mode="node"
            ),
            circuit=c_good,
        )
        f_bad_node = calculate_faithfulness_metrics(
            x=x, y=y, model=model, activations=acts,
            subcircuit=model.separate_subcircuit(c_bad),
            structure=c_bad.analyze_structure(),
            counterfactual_pairs=pairs,
            config=FaithfulnessConfig(
                skip_observational=True, skip_interventional=True, counterfactual_patching_mode="node"
            ),
            circuit=c_bad,
        )
        assert f_good_node.counterfactual.overall_counterfactual == pytest.approx(
            f_bad_node.counterfactual.overall_counterfactual
        )

    def test_full_model_empty_out_circuit_availability_aware_and_preserves_zero(self):
        """Empty out_circuit sets completeness/independence to None and averages 2 cells (not 4);
        meanwhile a legitimate 0.0 score IS included in overall_counterfactual."""
        model = _make_clean_1h_xor_mlp()
        x = _canonical_2d()
        y = _xor_gt(x)
        acts = model(x, return_activations=True)
        pairs = create_canonical_counterfactual_pairs(
            model, gate_idx=0, n_inputs=2, ground_truth_fn=_xor_gt, pair_mode="asymmetric"
        )

        # Full model circuit: all nodes and edges active -> empty out_circuit
        c_full = Circuit(
            node_masks=[np.array([1, 1]), np.array([1, 1]), np.array([1])],
            edge_masks=[np.array([[1, 1], [1, 1]]), np.array([[1, 1]])],
        )
        faith_full = calculate_faithfulness_metrics(
            x=x, y=y, model=model, activations=acts,
            subcircuit=model.separate_subcircuit(c_full),
            structure=c_full.analyze_structure(),
            counterfactual_pairs=pairs,
            config=FaithfulnessConfig(
                skip_observational=True, skip_interventional=True, counterfactual_patching_mode="edge"
            ),
            circuit=c_full,
        )
        cf = faith_full.counterfactual
        assert cf.component_scores["completeness"] is None
        assert cf.component_scores["independence"] is None
        assert cf.n_components_averaged == 2
        assert cf.overall_counterfactual == pytest.approx(1.0)
        exported = compute_counterfactual_metrics(faith_full)
        assert exported["overall_score"] == pytest.approx(1.0)

        # Broken circuit where a score is legitimately 0.0: verify export does NOT drop 0.0!
        c_zero_edges = Circuit(
            node_masks=[np.array([1, 1]), np.array([1, 0]), np.array([1])],
            edge_masks=[np.array([[0, 0], [0, 0]]), np.array([[1, 0]])],
        )
        faith_broken = calculate_faithfulness_metrics(
            x=x, y=y, model=model, activations=acts,
            subcircuit=model.separate_subcircuit(c_zero_edges),
            structure=c_zero_edges.analyze_structure(),
            counterfactual_pairs=pairs,
            config=FaithfulnessConfig(
                skip_observational=True, skip_interventional=True, counterfactual_patching_mode="edge"
            ),
            circuit=c_zero_edges,
        )
        cf_b = faith_broken.counterfactual
        assert cf_b.n_components_averaged == 4
        # Sufficiency and necessity on an input-disconnected edge mask are 0.0;
        # completeness and independence are 0.0 too (patching outside edges recovers/disrupts)
        assert cf_b.mean_sufficiency == pytest.approx(0.0)
        assert cf_b.overall_counterfactual == pytest.approx(0.0)
        exported_b = compute_counterfactual_metrics(faith_broken)
        assert exported_b["overall_score"] == pytest.approx(cf_b.overall_counterfactual)

    def test_ground_truth_mismatch_warns_or_raises(self):
        """create_canonical_counterfactual_pairs validates predictions against ground_truth_fn."""
        model = _make_1h_and_mlp()  # implements AND, NOT XOR!
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            create_canonical_counterfactual_pairs(
                model, gate_idx=0, n_inputs=2, ground_truth_fn=_xor_gt, require_gt_match=False
            )
            assert any("disagrees with ground_truth_fn" in str(msg.message) for msg in w)

        with pytest.raises(ValueError, match="disagrees with ground_truth_fn"):
            create_canonical_counterfactual_pairs(
                model, gate_idx=0, n_inputs=2, ground_truth_fn=_xor_gt, require_gt_match=True
            )

    def test_continuous_logit_score_distinguishes_partial_recovery(self):
        """Continuous clamped logit_score separates partial recovery when bit score is 0."""
        model = _make_1h_and_mlp()
        x = _canonical_2d()
        y = _and_gt(x)
        acts = model(x, return_activations=True)
        pairs = create_canonical_counterfactual_pairs(
            model, gate_idx=0, n_inputs=2, ground_truth_fn=_and_gt, pair_mode="asymmetric"
        )
        # Keep only h0: on (0,0) clean=(1,1)[+2] corrupt=(0,0)[-6], patching h0=1 moves logit -6 -> -2
        # Bit score = 0 (still < 0), but logit recovery = (-2 - (-6)) / (2 - (-6)) = 4/8 = 0.5!
        c = Circuit(
            node_masks=[np.array([1, 1]), np.array([1, 0]), np.array([1])],
            edge_masks=[np.array([[1, 0], [0, 0]]), np.array([[1, 0]])],
        )
        faith = calculate_faithfulness_metrics(
            x=x, y=y, model=model, activations=acts,
            subcircuit=model.separate_subcircuit(c),
            structure=c.analyze_structure(),
            counterfactual_pairs=pairs,
            config=FaithfulnessConfig(
                skip_observational=True, skip_interventional=True, counterfactual_patching_mode="node"
            ),
            circuit=c,
        )
        # On (0,0) pair specifically: bit=0.0, logit_score=0.5
        pair_00 = [e for e in faith.counterfactual.sufficiency_effects if e.corrupted_input.tolist() == [0.0, 0.0]][0]
        assert pair_00.faithfulness_score == pytest.approx(0.0)
        assert pair_00.logit_score == pytest.approx(0.5)


# =============================================================================
# 3. Margins, Bias-Only Edge Enumeration, Non-Degeneracy, Contribution Equivalence
# =============================================================================


class TestMarginsEnumerationAndIdentifiability:
    def test_zero_logit_net_rejected_by_strict_margin(self):
        """zeroLogitNet (all-zero logits) has min_margin == 0 and strict_perfect == False."""
        zero_net = MLP(hidden_sizes=[2], input_size=2, output_size=1, activation="relu", device="cpu")
        with torch.no_grad():
            for p in zero_net.parameters():
                p.zero_()
        x = _canonical_2d()
        y_all_zero = torch.zeros(4, 1)
        with torch.no_grad():
            zero_logits = zero_net(x)
        acc_z, margin, strict_ok = compute_canonical_margin(zero_logits, y_all_zero, margin_delta=1e-3)
        assert acc_z == pytest.approx(1.0)
        assert margin == pytest.approx(0.0)
        assert strict_ok is False

        # Positive-margin XOR net passes strict_perfect
        xor_net = _make_clean_1h_xor_mlp()
        with torch.no_grad():
            xor_logits = xor_net(x)
        acc_x, margin_xor, strict_xor = compute_canonical_margin(xor_logits, _xor_gt(x), margin_delta=1e-3)
        assert acc_x == pytest.approx(1.0)
        assert margin_xor == pytest.approx(2.0)
        assert strict_xor is True

    def test_allow_bias_only_edge_enumeration(self):
        """allow_bias_only=True discovers zero-indegree bias-only hidden neurons missed by default."""
        base_circuit = Circuit(
            node_masks=[np.array([1, 1]), np.array([1, 1]), np.array([1])],
            edge_masks=[np.ones((2, 2), dtype=int), np.ones((1, 2), dtype=int)],
        )
        default_variants = enumerate_edge_variants(base_circuit, allow_bias_only=False)
        bias_variants = enumerate_edge_variants(base_circuit, allow_bias_only=True)

        assert len(bias_variants) > len(default_variants)

        # Check that a mask where hidden unit 1 has all-zero incoming edges [0, 0]
        # and active outgoing edge [1, 1] is absent from default and present with allow_bias_only=True
        def _has_zero_in_kept_hidden(circuit):
            in_row = circuit.edge_masks[0][1]
            out_w = circuit.edge_masks[1][0, 1]
            return np.sum(in_row) == 0 and out_w == 1

        assert not any(_has_zero_in_kept_hidden(c) for c in default_variants)
        assert any(_has_zero_in_kept_hidden(c) for c in bias_variants)

    def test_strong_non_degeneracy_catches_all_four_degeneracies(self):
        """check_strong_non_degeneracy flags constant, duplicate, zero-outgoing, and inert neurons."""
        x = _canonical_2d()

        # 1. Clean non-degenerate XOR circuit passes
        clean = _make_clean_1h_xor_mlp()
        c_full = Circuit(
            node_masks=[np.array([1, 1]), np.array([1, 1]), np.array([1])],
            edge_masks=[np.array([[1, 1], [1, 1]]), np.array([[1, 1]])],
        )
        rep_clean = check_strong_non_degeneracy(clean, c_full, x)
        assert rep_clean.is_strongly_non_degenerate is True

        # 2. Duplicate neurons (dupNet): h0 == h1
        dup = MLP(hidden_sizes=[2], input_size=2, output_size=1, activation="relu", device="cpu")
        with torch.no_grad():
            dup.layers[0][0].weight.copy_(torch.tensor([[1.0, -1.0], [1.0, -1.0]]))
            dup.layers[0][0].bias.zero_()
            dup.layers[1][0].weight.copy_(torch.tensor([[2.0, 2.0]]))
            dup.layers[1][0].bias.copy_(torch.tensor([-1.0]))
        rep_dup = check_strong_non_degeneracy(dup, c_full, x)
        assert rep_dup.is_strongly_non_degenerate is False
        assert (1, 0, 1) in rep_dup.duplicate_pairs

        # 3. Constant neuron (always 0) + zero outgoing weight
        const_net = MLP(hidden_sizes=[2], input_size=2, output_size=1, activation="relu", device="cpu")
        with torch.no_grad():
            const_net.layers[0][0].weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 0.0]]))
            const_net.layers[0][0].bias.copy_(torch.tensor([0.0, -5.0]))
            const_net.layers[1][0].weight.copy_(torch.tensor([[2.0, 0.0]]))
            const_net.layers[1][0].bias.zero_()
        rep_const = check_strong_non_degeneracy(const_net, c_full, x)
        assert rep_const.is_strongly_non_degenerate is False
        assert (1, 1) in rep_const.constant_neurons
        assert (1, 1) in rep_const.zero_outgoing_neurons

        # 4. Inert neuron in full model (outside the kept circuit)
        inert_net = MLP(hidden_sizes=[3], input_size=2, output_size=1, activation="relu", device="cpu")
        with torch.no_grad():
            inert_net.layers[0][0].weight.copy_(torch.tensor([[1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]]))
            inert_net.layers[0][0].bias.zero_()
            inert_net.layers[1][0].weight.copy_(torch.tensor([[4.0, 4.0, 0.0]]))
            inert_net.layers[1][0].bias.copy_(torch.tensor([-2.0]))
        c_two = Circuit(
            node_masks=[np.array([1, 1]), np.array([1, 1, 0]), np.array([1])],
            edge_masks=[np.array([[1, 1], [1, 1], [0, 0]]), np.array([[1, 1, 0]])],
        )
        rep_inert = check_strong_non_degeneracy(inert_net, c_two, x)
        assert rep_inert.is_strongly_non_degenerate is False
        assert (1, 2) in rep_inert.inert_full_neurons

    def test_contribution_equivalence_dup_rescaled_and_disjoint(self):
        """group_contribution_equivalence distinguishes dupNet (exact), rescaledDupNet (scaled),
        and disjointDualXorNet (separate classes)."""
        x = _canonical_2d()

        # Model with 4 hidden neurons:
        # h0 = ReLU(x0 - x1), h1 = ReLU(x1 - x0)  [XOR copy A]
        # h2 = ReLU(x0 - x1), h3 = ReLU(x1 - x0)  [XOR copy B, exact duplicate of A]
        dup_xor = MLP(hidden_sizes=[4], input_size=2, output_size=1, activation="relu", device="cpu")
        with torch.no_grad():
            dup_xor.layers[0][0].weight.copy_(
                torch.tensor([[1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, 1.0]])
            )
            dup_xor.layers[0][0].bias.zero_()
            dup_xor.layers[1][0].weight.copy_(torch.tensor([[4.0, 4.0, 4.0, 4.0]]))
            dup_xor.layers[1][0].bias.copy_(torch.tensor([-2.0]))

        c_a = Circuit(
            node_masks=[np.array([1, 1]), np.array([1, 1, 0, 0]), np.array([1])],
            edge_masks=[np.array([[1, 1], [1, 1], [0, 0], [0, 0]]), np.array([[1, 1, 0, 0]])],
        )
        c_b = Circuit(
            node_masks=[np.array([1, 1]), np.array([0, 0, 1, 1]), np.array([1])],
            edge_masks=[np.array([[0, 0], [0, 0], [1, 1], [1, 1]]), np.array([[0, 0, 1, 1]])],
        )
        ca_dup = compute_last_layer_contributions(dup_xor, c_a, x)
        cb_dup = compute_last_layer_contributions(dup_xor, c_b, x)
        assert are_contribution_equivalent(ca_dup, cb_dup, scaled=False) is True
        groups_dup = group_contribution_equivalence(dup_xor, {0: c_a, 1: c_b}, x, scaled=False)
        assert groups_dup == [[0, 1]]

        # Rescaled duplicate (2x outgoing weight on copy B): scaled=True, exact=False
        with torch.no_grad():
            dup_xor.layers[1][0].weight.copy_(torch.tensor([[4.0, 4.0, 8.0, 8.0]]))
        ca_res = compute_last_layer_contributions(dup_xor, c_a, x)
        cb_res = compute_last_layer_contributions(dup_xor, c_b, x)
        assert are_contribution_equivalent(ca_res, cb_res, scaled=False) is False
        assert are_contribution_equivalent(ca_res, cb_res, scaled=True) is True
        groups_exact = group_contribution_equivalence(dup_xor, {0: c_a, 1: c_b}, x, scaled=False)
        groups_scaled = group_contribution_equivalence(dup_xor, {0: c_a, 1: c_b}, x, scaled=True)
        assert len(groups_exact) == 2
        assert groups_scaled == [[0, 1]]

        # Genuinely distinct disjoint XOR circuits (disjointDualXorNet):
        # Copy A uses {ReLU(x0-x1), ReLU(x1-x0)} (fires on 01, 10)
        # Copy B uses {ReLU(x0+x1-0.5), ReLU(x0+x1-1.5)} with weights +4, -8 (different contribution profiles!)
        disjoint = MLP(hidden_sizes=[4], input_size=2, output_size=1, activation="relu", device="cpu")
        with torch.no_grad():
            disjoint.layers[0][0].weight.copy_(
                torch.tensor([[1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
            )
            disjoint.layers[0][0].bias.copy_(torch.tensor([0.0, 0.0, -0.5, -1.5]))
            disjoint.layers[1][0].weight.copy_(torch.tensor([[4.0, 4.0, 4.0, -8.0]]))
            disjoint.layers[1][0].bias.copy_(torch.tensor([-1.0]))
        ca_dis = compute_last_layer_contributions(disjoint, c_a, x)
        cb_dis = compute_last_layer_contributions(disjoint, c_b, x)
        assert are_contribution_equivalent(ca_dis, cb_dis, scaled=True) is False
        groups_disjoint = group_contribution_equivalence(disjoint, {0: c_a, 1: c_b}, x, scaled=True)
        assert len(groups_disjoint) == 2


# =============================================================================
# 4. Optimization Equivalence Tests
# =============================================================================


class TestOptimizationsEquivalence:
    def test_epiplexity_single_pass_matches_naive_replay(self):
        """Fast single-pass phase2_evaluate_final must match naive per-batch forward replay."""
        torch.manual_seed(7)
        model = MLP(hidden_sizes=[3, 3], input_size=2, output_size=1, activation="tanh", device="cpu")
        x = torch.randn(100, 2)
        y = torch.randint(0, 2, (100, 1)).float()

        rng = np.random.default_rng(7)
        records_fast = []
        records_naive = []
        for step in range(25):
            idx = rng.choice(100, size=16, replace=False)
            records_fast.append(StepRecord(step=step, batch_indices=idx, loss_pre_bits=10.0))
            records_naive.append(StepRecord(step=step, batch_indices=idx.tolist(), loss_pre_bits=10.0))

        tr_fast = TrainingRecord(batch_size=16, step_records=records_fast)
        phase2_evaluate_final(model, x, y, tr_fast, device="cpu")

        # Naive reference loop
        nat_to_bits = 1.0 / np.log(2.0)
        with torch.no_grad():
            for rec in records_naive:
                idx_t = torch.tensor(rec.batch_indices, dtype=torch.long)
                logits = model(x[idx_t])
                loss_nats = F.binary_cross_entropy_with_logits(logits, y[idx_t], reduction="sum").item()
                rec.loss_final_bits = loss_nats * nat_to_bits

        for rf, rn in zip(tr_fast.step_records, records_naive):
            assert rf.loss_final_bits == pytest.approx(rn.loss_final_bits, rel=1e-5, abs=1e-5)

    def test_precomputed_obs_fast_matches_full_and_exports_cleanly(self):
        """Precomputed observational batch yields identical aggregates with store_activations=False vs True."""
        torch.manual_seed(42)
        model = _make_clean_1h_xor_mlp()
        c = Circuit(
            node_masks=[np.array([1, 1]), np.array([1, 0]), np.array([1])],
            edge_masks=[np.array([[1, 1], [0, 0]]), np.array([[1, 0]])],
        )
        sub = model.separate_subcircuit(c)

        pre = precompute_observational_batch(model, n_samples_per_base=20, device="cpu")
        obs_full = calculate_observational_metrics(
            sub, model, n_samples_per_base=20, device="cpu", precomputed=pre, store_activations=True
        )
        obs_fast = calculate_observational_metrics(
            sub, model, n_samples_per_base=20, device="cpu", precomputed=pre, store_activations=False
        )

        assert obs_fast.noise.samples == []
        assert obs_fast.ood.samples == []
        assert obs_fast.noise.n_samples == obs_full.noise.n_samples == 80
        assert obs_fast.noise.similarity.bit == pytest.approx(obs_full.noise.similarity.bit)
        assert obs_fast.noise.similarity.logit == pytest.approx(obs_full.noise.similarity.logit)
        assert obs_fast.overall_observational == pytest.approx(obs_full.overall_observational)
        assert obs_fast.ood.multiply_positive_agreement == pytest.approx(
            obs_full.ood.multiply_positive_agreement
        )
        assert obs_fast.ood.bimodal_inv_agreement == pytest.approx(obs_full.ood.bimodal_inv_agreement)

        # Export must give identical summary numbers even when samples=[]
        exp_full = compute_observational_metrics(obs_full)
        exp_fast = compute_observational_metrics(obs_fast)
        assert exp_fast["overall_score"] == pytest.approx(exp_full["overall_score"])
        assert exp_fast["noise_perturbations"]["n_samples"] == exp_full["noise_perturbations"]["n_samples"]
        assert exp_fast["out_distribution_transformations"] == exp_full[
            "out_distribution_transformations"
        ]

    def test_interventional_fast_matches_full_statistics(self):
        """store_activations=False gives identical interventional mean/std statistics to True."""
        model = _make_clean_1h_xor_mlp()
        c = Circuit(
            node_masks=[np.array([1, 1]), np.array([1, 0]), np.array([1])],
            edge_masks=[np.array([[1, 1], [0, 0]]), np.array([[1, 0]])],
        )
        sub = model.separate_subcircuit(c)
        structure = c.analyze_structure()
        x = _canonical_2d()

        torch.manual_seed(123)
        eff_full = calculate_patches_causal_effect(
            structure.in_patches, x, model, sub, n_interventions_per_patch=15,
            out_circuit=False, device="cpu", value_range=[-0.25, 0.25], store_activations=True
        )
        stats_full, _ = _compute_patch_statistics(eff_full, x=x, store_samples=True)

        torch.manual_seed(123)
        eff_fast = calculate_patches_causal_effect(
            structure.in_patches, x, model, sub, n_interventions_per_patch=15,
            out_circuit=False, device="cpu", value_range=[-0.25, 0.25], store_activations=False
        )
        stats_fast, _ = _compute_patch_statistics(eff_fast, x=x, store_samples=False)

        assert set(stats_fast.keys()) == set(stats_full.keys())
        for k in stats_full:
            assert stats_fast[k].samples == []
            assert stats_fast[k].n_samples == stats_full[k].n_samples
            assert stats_fast[k].mean.bit == pytest.approx(stats_full[k].mean.bit)
            assert stats_fast[k].mean.logit == pytest.approx(stats_full[k].mean.logit)
            assert stats_fast[k].std.bit == pytest.approx(stats_full[k].std.bit)

    def test_serialization_handles_numpy_batch_indices(self):
        """filter_non_serializable and deterministic_id_from_dataclass handle np.ndarray cleanly."""
        rec = StepRecord(step=3, batch_indices=np.array([1, 4, 9], dtype=np.int64), loss_pre_bits=2.5)
        filtered = filter_non_serializable(rec)
        assert filtered["batch_indices"] == [1, 4, 9]
        assert isinstance(filtered["batch_indices"], list)
        assert all(isinstance(v, int) for v in filtered["batch_indices"])
        hid = deterministic_id_from_dataclass(rec)
        assert isinstance(hid, str) and len(hid) == 32
