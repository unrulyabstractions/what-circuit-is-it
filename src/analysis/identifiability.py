"""Mechanistic identifiability checks: margins, strong non-degeneracy, and contribution equivalence.

Implements the finite-network checks formalized in `LeanInterp/BooleanCircuits`:
- `StrictPerfect`: positive logit margin `delta > 0` on all canonical inputs
  (rules out fragile `y = 0` boundary realizations like `zeroLogitNet`).
- `StronglyNonDegenerate`: inside the kept mask, no constant neurons, no
  duplicate neuron activation vectors in a layer, nonzero outgoing weights,
  and every neuron in the full model is causally active under zero ablation.
- `ContributionEquiv` & `ScaledContributionEquiv`: mechanistic subcircuit
  equivalence matching neurons one-to-one by their contribution vectors
  (separates duplicate copies, rescaled copies, and disjoint mechanisms).
"""

from dataclasses import dataclass, field
from itertools import permutations
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from src.math import logits_to_binary

if TYPE_CHECKING:
    from src.circuit import Circuit
    from src.model import MLP


@dataclass
class NonDegeneracyReport:
    """Result of checking strong non-degeneracy of a subcircuit inside a model."""

    is_strongly_non_degenerate: bool
    constant_neurons: list[tuple[int, int]] = field(default_factory=list)
    duplicate_pairs: list[tuple[int, int, int]] = field(default_factory=list)
    zero_outgoing_neurons: list[tuple[int, int]] = field(default_factory=list)
    inert_full_neurons: list[tuple[int, int]] = field(default_factory=list)
    matches_full_logits: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_strongly_non_degenerate": self.is_strongly_non_degenerate,
            "constant_neurons": self.constant_neurons,
            "duplicate_pairs": self.duplicate_pairs,
            "zero_outgoing_neurons": self.zero_outgoing_neurons,
            "inert_full_neurons": self.inert_full_neurons,
            "matches_full_logits": self.matches_full_logits,
        }


def compute_canonical_margin(
    logits: torch.Tensor,
    target_bits: torch.Tensor,
    margin_delta: float = 1e-3,
) -> tuple[float, float, bool]:
    """Compute canonical accuracy, minimum signed margin, and strict perfection.

    Signed margin on corner x is `+logit(x)` where target=1 and `-logit(x)`
    where target=0. A mask is strictly perfect with margin `margin_delta > 0`
    iff `min_margin >= margin_delta`.
    """
    logits_1d = logits.detach().reshape(-1).float()
    target_1d = target_bits.detach().reshape(-1).float()
    preds = logits_to_binary(logits_1d)
    acc = float((preds == target_1d).float().mean().item())
    signs = torch.where(target_1d > 0.5, 1.0, -1.0)
    signed_margins = signs * logits_1d
    min_margin = float(signed_margins.min().item()) if signed_margins.numel() > 0 else 0.0
    strict_perfect = (acc == 1.0) and (min_margin >= margin_delta)
    return acc, min_margin, strict_perfect


def check_strong_non_degeneracy(
    full_model: "MLP",
    circuit: "Circuit",
    x_canonical: torch.Tensor,
    gate_idx: int = 0,
    tol: float = 1e-6,
) -> NonDegeneracyReport:
    """Check `StronglyNonDegenerate` conditions for a subcircuit inside `full_model`.

    Verifies on `x_canonical`:
    1. Every active hidden neuron (under the subcircuit's own masked activations)
       is non-constant across canonical corners.
    2. Within each hidden layer, no two active neurons have identical activation
       vectors on canonical corners (raw pointwise inequality).
    3. Every active hidden neuron has at least one nonzero outgoing weight in the
       subcircuit's masked weight matrix.
    4. Every hidden neuron in `full_model` is individually causally active (zero-
       ablating it changes the full model's canonical logits by more than `tol`).
    """
    submodel = full_model.separate_subcircuit(circuit, gate_idx=gate_idx)
    with torch.inference_mode():
        full_acts = full_model(x_canonical, return_activations=True)
        sub_acts = submodel(x_canonical, return_activations=True)
        full_logits = full_acts[-1]
        sub_logits = sub_acts[-1]
        if full_logits.shape[-1] > 1:
            full_logits = full_logits[:, gate_idx : gate_idx + 1]
        if sub_logits.shape[-1] > 1:
            sub_logits = sub_logits[:, gate_idx : gate_idx + 1]

    matches_full = bool((full_logits - sub_logits).abs().max().item() <= tol)

    constant_neurons: list[tuple[int, int]] = []
    duplicate_pairs: list[tuple[int, int, int]] = []
    zero_outgoing_neurons: list[tuple[int, int]] = []
    inert_full_neurons: list[tuple[int, int]] = []

    n_hidden = len(circuit.node_masks) - 2
    for h_idx in range(n_hidden):
        layer_idx = h_idx + 1  # 1-indexed activation layer
        node_mask = np.asarray(circuit.node_masks[layer_idx])
        active_nodes = [int(i) for i in np.where(node_mask == 1)[0]]
        acts = sub_acts[layer_idx]  # [N, width]

        # 1. Non-constant active neurons inside kept mask
        for n in active_nodes:
            col = acts[:, n]
            if float((col.max() - col.min()).item()) <= tol:
                constant_neurons.append((layer_idx, n))

        # 2. Pairwise distinct active neurons inside kept mask
        for a_pos in range(len(active_nodes)):
            for b_pos in range(a_pos + 1, len(active_nodes)):
                n1, n2 = active_nodes[a_pos], active_nodes[b_pos]
                if float((acts[:, n1] - acts[:, n2]).abs().max().item()) <= tol:
                    duplicate_pairs.append((layer_idx, n1, n2))

        # 3. Nonzero outgoing weight in subcircuit
        out_w = submodel.layers[layer_idx][0].weight.detach()  # [next, width]
        if layer_idx == len(submodel.layers) - 1 and out_w.shape[0] > 1:
            out_w = out_w[gate_idx : gate_idx + 1, :]
        for n in active_nodes:
            if float(out_w[:, n].abs().max().item()) <= tol:
                zero_outgoing_neurons.append((layer_idx, n))

        # 4. Individual full-model causal activity of every hidden neuron
        from src.model import Intervention, PatchShape

        width = len(node_mask)
        zero_val = torch.zeros((x_canonical.shape[0], 1), device=x_canonical.device, dtype=x_canonical.dtype)
        with torch.inference_mode():
            for n in range(width):
                iv = Intervention(
                    patches={PatchShape(layers=(layer_idx,), indices=(n,), axis="neuron"): ("set", zero_val)}
                )
                abl_logits = full_model(x_canonical, intervention=iv)
                if abl_logits.shape[-1] > 1:
                    abl_logits = abl_logits[:, gate_idx : gate_idx + 1]
                if float((abl_logits - full_logits).abs().max().item()) <= tol:
                    inert_full_neurons.append((layer_idx, n))

    ok = (
        not constant_neurons
        and not duplicate_pairs
        and not zero_outgoing_neurons
        and not inert_full_neurons
    )
    return NonDegeneracyReport(
        is_strongly_non_degenerate=ok,
        constant_neurons=constant_neurons,
        duplicate_pairs=duplicate_pairs,
        zero_outgoing_neurons=zero_outgoing_neurons,
        inert_full_neurons=inert_full_neurons,
        matches_full_logits=matches_full,
    )


def compute_last_layer_contributions(
    model: "MLP",
    circuit: "Circuit",
    x_canonical: torch.Tensor,
    gate_idx: int = 0,
) -> list[np.ndarray]:
    """Return the active last-hidden-layer neuron contribution vectors `[v_i(x)]`.

    For each active neuron `i` in the last hidden layer, `v_i(x) = u_i * h_i(x)`
    evaluated on all rows of `x_canonical`.
    """
    submodel = model.separate_subcircuit(circuit, gate_idx=gate_idx)
    with torch.inference_mode():
        acts = submodel(x_canonical, return_activations=True)
    last_hidden_idx = len(circuit.node_masks) - 2
    h = acts[last_hidden_idx].detach().cpu().numpy()  # [N, width]
    w_out = submodel.layers[-1][0].weight.detach().cpu().numpy()  # [out, width]
    u = w_out[gate_idx] if w_out.shape[0] > 1 else w_out[0]
    active = np.where(np.asarray(circuit.node_masks[last_hidden_idx]) == 1)[0]
    return [u[int(i)] * h[:, int(i)] for i in active]


def are_contribution_equivalent(
    contribs_a: list[np.ndarray],
    contribs_b: list[np.ndarray],
    scaled: bool = False,
    tol: float = 1e-5,
) -> bool:
    """Check whether two lists of neuron contribution vectors match up to bijection.

    - `scaled=False` (`ContributionEquiv`): there exists a bijection `e` such that
      `||a[i] - b[e(i)]||_inf <= tol` for all `i`.
    - `scaled=True` (`ScaledContributionEquiv`): there exists a bijection `e` and
      independent positive scalars `c_i > 0` such that `||b[e(i)] - c_i * a[i]||_inf <= tol`.
    """
    k = len(contribs_a)
    if k != len(contribs_b):
        return False
    if k == 0:
        return True

    def pair_match(va: np.ndarray, vb: np.ndarray) -> bool:
        if not scaled:
            return bool(np.max(np.abs(va - vb)) <= tol)
        na = float(np.dot(va, va))
        nb = float(np.dot(vb, vb))
        if na <= tol * tol and nb <= tol * tol:
            return True
        if na <= tol * tol or nb <= tol * tol:
            return False
        c = float(np.dot(va, vb)) / na
        if c <= 0.0:
            return False
        return bool(np.max(np.abs(vb - c * va)) <= tol * max(1.0, float(np.max(np.abs(vb)))))

    # Exact bipartite matching (small k <= 8 -> direct permutations; larger -> backtracking)
    adj = [[pair_match(contribs_a[i], contribs_b[j]) for j in range(k)] for i in range(k)]
    if k <= 7:
        return any(all(adj[i][perm[i]] for i in range(k)) for perm in permutations(range(k)))

    used = [False] * k

    def backtrack(i: int) -> bool:
        if i == k:
            return True
        for j in range(k):
            if not used[j] and adj[i][j]:
                used[j] = True
                if backtrack(i + 1):
                    return True
                used[j] = False
        return False

    return backtrack(0)


def group_contribution_equivalence(
    model: "MLP",
    circuits: dict[Any, "Circuit"],
    x_canonical: torch.Tensor,
    gate_idx: int = 0,
    scaled: bool = False,
    tol: float = 1e-5,
) -> list[list[Any]]:
    """Partition circuit keys into mechanistic contribution-equivalence classes."""
    contribs = {
        key: compute_last_layer_contributions(model, circ, x_canonical, gate_idx=gate_idx)
        for key, circ in circuits.items()
    }
    groups: list[list[Any]] = []
    for key, c_vec in contribs.items():
        placed = False
        for grp in groups:
            if are_contribution_equivalent(contribs[grp[0]], c_vec, scaled=scaled, tol=tol):
                grp.append(key)
                placed = True
                break
        if not placed:
            groups.append([key])
    return groups
