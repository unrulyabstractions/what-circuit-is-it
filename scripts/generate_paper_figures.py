"""Generate publication-quality 300-DPI figures for the revised paper & LessWrong writeup.

Outputs all 6 figures into paper/figures_new/:
  1. fig1_boundaries_old_vs_new.png  — Old tanh-clamped vs. fixed unbounded XOR boundaries
  2. fig2_cf_edge_vs_node.png        — 625 edge-variant separation + 2x2 counterfactual table split
  3. fig3_multiseed_and_l1.png       — 20-seed Scenario A vs. B + L1 dead-unit trap
  4. fig4_scaling_laws.png           — Width/depth explosion, activations, 3-input gates, superposition
  5. fig5_vpd_scale_invariant.png    — Scale-invariant VPD vs. SPD causal importance heatmaps
  6. fig6_benchmark_speedup.png      — Runtime, memory, and disk speedup benchmarks
"""

from __future__ import annotations

import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.analysis.counterfactual import create_canonical_counterfactual_pairs
from src.analysis.faithfulness import calculate_faithfulness_metrics
from src.analysis.identifiability import compute_canonical_margin
from src.circuit import enumerate_circuits_for_architecture, enumerate_edge_variants
from src.domain import resolve_gate
from src.experiment_config import FaithfulnessConfig
from src.model import MLP

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "runs"
FIG_OLD = REPO / "paper" / "figures_old"
FIG_NEW = REPO / "paper" / "figures_new"
FIG_NEW.mkdir(parents=True, exist_ok=True)

# Consistent publication style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.titlesize": 12,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_OLD = "#B91C1C"      # Crimson (legacy / bug)
C_OLD_LT = "#FCA5A5"
C_NEW = "#047857"      # Emerald (fixed / VPD)
C_NEW_LT = "#6EE7B7"
C_BLUE = "#1D4ED8"     # Royal blue (Scenario A / scaled)
C_BLUE_LT = "#93C5FD"
C_AMBER = "#D97706"    # Amber (Scenario B / accent)
C_AMBER_LT = "#FCD34D"
C_PURPLE = "#7C3AED"   # Purple (3rd series)
C_SLATE = "#475569"    # Slate (neutral)
C_GRAY = "#CBD5E1"


def _find_model(run_name: str) -> Path:
    return next((RUNS / run_name / "trials").glob("*/all_gates/model.pt"))


# ---------------------------------------------------------------------------
# Figure 1: Old tanh-clamped vs. New fixed XOR decision boundaries
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    print("Generating fig1_boundaries_old_vs_new.png ...")
    model_a = MLP.load_from_file(str(_find_model("lw_scenarioA_fixed")), device="cpu").eval()
    model_b = MLP.load_from_file(str(_find_model("lw_scenarioB_fixed")), device="cpu").eval()

    img_old_a = mpimg.imread(str(FIG_OLD / "boundary_scenarioA.png"))
    img_old_b = mpimg.imread(str(FIG_OLD / "boundary_scenarioB.png"))

    # Grid on [-3, 3]^2 matching the original boundary plots
    xs = np.linspace(-3.0, 3.0, 300)
    ys = np.linspace(-3.0, 3.0, 300)
    XX, YY = np.meshgrid(xs, ys)
    grid = torch.tensor(np.stack([XX.ravel(), YY.ravel()], axis=1), dtype=torch.float32)

    corners = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    corner_y = [0, 1, 1, 0]
    corner_t = torch.tensor(corners)

    fig = plt.figure(figsize=(11.0, 8.8))
    gs = gridspec.GridSpec(2, 3, width_ratios=[1, 1, 0.052], height_ratios=[1.02, 1.0],
                           wspace=0.24, hspace=0.30)

    # Top row: archived pre-fix PNGs (showing real 0.26–0.73 colorbar!)
    ax_oa = fig.add_subplot(gs[0, 0])
    ax_oa.imshow(img_old_a)
    ax_oa.axis("off")
    ax_oa.set_title("OLD Scenario A ($\\sigma=0.2$)\n[C1] tanh-clamped logits $\\Rightarrow$ $P \\in [0.27, 0.73]$",
                    color=C_OLD, fontsize=9.2, pad=6)

    ax_ob = fig.add_subplot(gs[0, 1])
    ax_ob.imshow(img_old_b)
    ax_ob.axis("off")
    ax_ob.set_title("OLD Scenario B ($\\sigma=0.001$)\n[C1] tanh-clamped logits $\\Rightarrow$ $P \\in [0.27, 0.73]$",
                    color=C_OLD, fontsize=9.2, pad=6)

    # Bottom row: freshly rendered fixed models with unified [0, 1] colorbar
    levels = np.linspace(0.0, 1.0, 41)
    cf_mappable = None
    specs = [
        (gs[1, 0], model_a, "NEW Scenario A ($\\sigma=0.2$, fixed)\nUnbounded logits: $P \\in [0.00, 1.00]$, BCE $0.036$ ($9.1\\times\\downarrow$)"),
        (gs[1, 1], model_b, "NEW Scenario B ($\\sigma=0.001$, fixed)\nUnbounded logits: $P \\in [0.02, 1.00]$, 5 perfect masks"),
    ]
    for slot, mdl, title in specs:
        ax = fig.add_subplot(slot)
        with torch.inference_mode():
            probs = torch.sigmoid(mdl(grid)).numpy().reshape(XX.shape)
            c_logits = mdl(corner_t).squeeze(-1).numpy()
            c_probs = 1.0 / (1.0 + np.exp(-c_logits))
        cf_mappable = ax.contourf(XX, YY, probs, levels=levels, cmap="RdYlBu_r", vmin=0.0, vmax=1.0)
        ax.contour(XX, YY, probs, levels=[0.5], colors="black", linewidths=1.0, linestyles="--", alpha=0.75)

        offsets = [(-0.88, -0.58), (-0.88, 0.36), (0.28, -0.58), (0.28, 0.36)]
        for (cx, cy), yt, cp, cl, (dx, dy) in zip(corners, corner_y, c_probs, c_logits, offsets):
            face = "#DC2626" if yt == 1 else "#2563EB"
            ax.scatter([cx], [cy], s=95, marker="s", facecolor=face, edgecolor="black", linewidth=1.2, zorder=5)
            ax.text(
                cx + dx, cy + dy,
                f"({int(cx)},{int(cy)})\nP={cp:.2f} (z={cl:+.1f})",
                fontsize=7.2, fontweight="bold", color="#111827",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#94A3B8", alpha=0.88),
                zorder=6,
            )
        ax.set_xlim(-3.0, 3.0)
        ax.set_ylim(-3.0, 3.0)
        ax.set_aspect("equal")
        ax.set_xlabel("Input $x_1$")
        ax.set_ylabel("Input $x_2$")
        ax.set_title(title, color=C_NEW, fontsize=8.8, pad=6)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)

    cax = fig.add_subplot(gs[1, 2])
    cb = fig.colorbar(cf_mappable, cax=cax, ticks=[0.0, 0.25, 0.5, 0.75, 1.0])
    cb.set_label("$P(y = 1)$ (fixed models)", fontsize=9)

    fig.suptitle("Fix [C1]: Removing Off-by-One Final-Layer tanh Unclamps XOR Decision Boundaries", y=0.98)
    fig.savefig(FIG_NEW / "fig1_boundaries_old_vs_new.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Counterfactual edge-variant separation + 2x2 table split
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    print("Generating fig2_cf_edge_vs_node.png ...")
    model_a = MLP.load_from_file(str(_find_model("lw_scenarioA_fixed")), device="cpu").eval()
    logic_gate = resolve_gate("XOR")
    gt_fn = lambda inp: float(logic_gate.gate_fn(inp.cpu().numpy())[0])

    x_canon = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.float32)
    y_xor = torch.tensor([[0.0], [1.0], [1.0], [0.0]], dtype=torch.float32)

    all_node_circuits = enumerate_circuits_for_architecture([2, 3, 3, 1])
    c44 = all_node_circuits[44]
    edge_variants = enumerate_edge_variants(c44)  # 625 connected edge variants

    with torch.inference_mode():
        acts = model_a(x_canon, return_activations=True)
        y_canon = acts[-1]

    pairs_asym = create_canonical_counterfactual_pairs(
        model=model_a, gate_idx=0, n_inputs=2, ground_truth_fn=gt_fn, device="cpu", pair_mode="asymmetric"
    )
    pairs_swap = create_canonical_counterfactual_pairs(
        model=model_a, gate_idx=0, n_inputs=2, ground_truth_fn=gt_fn, device="cpu", pair_mode="swap_closed"
    )

    cfg_new = FaithfulnessConfig(
        skip_observational=True, skip_interventional=True, skip_counterfactual=False,
        counterfactual_pair_mode="asymmetric", counterfactual_patching_mode="edge",
        store_raw_samples=False,
    )
    cfg_old = FaithfulnessConfig(
        skip_observational=True, skip_interventional=True, skip_counterfactual=False,
        counterfactual_pair_mode="swap_closed", counterfactual_patching_mode="node",
        store_raw_samples=False,
    )

    # Legacy score (identical for all 625 variants)
    with contextlib.redirect_stdout(io.StringIO()):
        fm_old = calculate_faithfulness_metrics(
            x=x_canon, y=y_canon, model=model_a, activations=acts,
            subcircuit=model_a.separate_subcircuit(c44, gate_idx=0),
            structure=c44.analyze_structure(), counterfactual_pairs=pairs_swap,
            config=cfg_old, device="cpu", circuit=c44,
        )
    old_logit = fm_old.counterfactual.overall_counterfactual_logit
    old_bit = fm_old.counterfactual.overall_counterfactual

    margins, accs, new_logits, new_bits, n_edges = [], [], [], [], []
    with contextlib.redirect_stdout(io.StringIO()):
        for ev in edge_variants:
            sub = model_a.separate_subcircuit(ev, gate_idx=0)
            with torch.inference_mode():
                sub_logits = sub(x_canon)
            acc, mmin, _ = compute_canonical_margin(sub_logits, y_xor)
            fm = calculate_faithfulness_metrics(
                x=x_canon, y=y_canon, model=model_a, activations=acts,
                subcircuit=sub, structure=ev.analyze_structure(),
                counterfactual_pairs=pairs_asym, config=cfg_new, device="cpu", circuit=ev,
            )
            margins.append(mmin)
            accs.append(acc)
            new_logits.append(fm.counterfactual.overall_counterfactual_logit)
            new_bits.append(fm.counterfactual.overall_counterfactual)
            n_edges.append(int(sum(int(np.asarray(m).sum()) for m in ev.edge_masks)))

    margins = np.array(margins)
    accs = np.array(accs)
    new_logits = np.array(new_logits)
    new_bits = np.array(new_bits)
    n_edges = np.array(n_edges)

    perf_mask = accs >= 0.999
    n_unique_logit = len({round(v, 6) for v in new_logits})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: 625 edge variants scatter
    ax1.axhline(old_logit, color=C_OLD, linestyle="--", linewidth=1.8,
                label=f"Legacy swap_closed+node (flat {old_logit:.3f} for ALL 625)")
    ax1.axhline(old_bit, color=C_OLD, linestyle=":", linewidth=1.3, alpha=0.8,
                label=f"Legacy BIT score (flat {old_bit:.2f} for ALL 625)")
    ax1.axvline(0.0, color=C_SLATE, linestyle="-.", linewidth=1.0, alpha=0.6)

    ax1.scatter(margins[~perf_mask], new_logits[~perf_mask], s=18, alpha=0.50,
                color=C_SLATE, marker="x", linewidths=0.9, label=f"Fixed asym+edge: broken variants (n={(~perf_mask).sum()})")
    ax1.scatter(margins[perf_mask], new_logits[perf_mask], s=28, alpha=0.82,
                color=C_NEW, edgecolor="white", linewidth=0.35, label=f"Fixed asym+edge: 100%-acc variants (n={perf_mask.sum()})")

    # Highlight 'all' (max edges) and best sparse variant
    idx_all = int(np.argmax(n_edges))
    perf_indices = np.where(perf_mask)[0]
    idx_best = perf_indices[int(np.argmax(new_logits[perf_indices]))]
    ax1.scatter([margins[idx_all]], [new_logits[idx_all]], s=90, color=C_BLUE, edgecolor="black", zorder=6)
    ax1.annotate(
        f"all ({n_edges[idx_all]} edges)\nbit={new_bits[idx_all]:.2f}, logit={new_logits[idx_all]:.3f}",
        xy=(margins[idx_all], new_logits[idx_all]),
        xytext=(margins[idx_all] - 4.3, new_logits[idx_all] - 0.24),
        fontsize=7.6, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor=C_BLUE, lw=0.8),
    )
    ax1.scatter([margins[idx_best]], [new_logits[idx_best]], s=95, color=C_AMBER, marker="*", edgecolor="black", zorder=7)
    ax1.annotate(
        f"best sparse ({n_edges[idx_best]} edges)\nbit={new_bits[idx_best]:.2f}, logit={new_logits[idx_best]:.3f}",
        xy=(margins[idx_best], new_logits[idx_best]),
        xytext=(margins[idx_best] - 5.2, new_logits[idx_best] + 0.16),
        fontsize=7.6, fontweight="bold", color="#92400E",
        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFBEB", edgecolor=C_AMBER, lw=0.8),
    )

    ax1.text(0.02, 0.03,
             f"Fixed asym+edge splits 625 variants\ninto {n_unique_logit} distinct logit scores (vs. 1 legacy)",
             transform=ax1.transAxes, fontsize=7.8, fontweight="bold", color=C_NEW,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#ECFDF5", edgecolor=C_NEW, lw=0.85))

    ax1.set_xlabel("Subcircuit Canonical Min Margin ($>0 \\Leftrightarrow$ 100% XOR accuracy)")
    ax1.set_ylabel("Counterfactual Score (Overall Logit / Bit)")
    ax1.set_ylim(-0.04, 1.18)
    ax1.set_title("(a) Fix [C3, C5]: Edge-Variant Separation (Scen. A #44)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.2)
    ax1.grid(alpha=0.22, linestyle="--")

    # Panel B: 2x2 table comparison showing Suff != Nec under asymmetric edge patching
    categories = ["Sufficiency\n(denoise in)", "Necessity\n(noise in)", "Completeness\n(denoise out)", "Independence\n(noise out)"]
    legacy_44 = [1.00, 1.00, 0.50, 0.50]
    scenA_44_pruned = [0.50, 1.00, 1.00, 0.50]
    scenB_18_all = [1.00, 0.50, 0.50, 1.00]
    scenB_20_all = [1.00, 0.75, 0.75, 1.00]

    x = np.arange(len(categories))
    w = 0.20
    b1 = ax2.bar(x - 1.5 * w, legacy_44, w, color=C_OLD, alpha=0.85, label="OLD #44 (swap_closed: Suff=Nec)")
    b2 = ax2.bar(x - 0.5 * w, scenA_44_pruned, w, color=C_NEW, alpha=0.90, label="NEW ScenA #44/2_22529 (Nec > Suff)")
    b3 = ax2.bar(x + 0.5 * w, scenB_18_all, w, color=C_AMBER, alpha=0.90, label="NEW ScenB #18/all (Suff > Nec)")
    b4 = ax2.bar(x + 1.5 * w, scenB_20_all, w, color=C_BLUE, alpha=0.90, label="NEW ScenB #20/all (Rank 1)")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=6.4, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=8.3)
    ax2.set_ylabel("Counterfactual Bit Score")
    ax2.set_ylim(0.0, 1.38)
    ax2.set_title("(b) Fix [C4]: Asymmetric Pairs Separate Suff $\\neq$ Nec")
    ax2.legend(loc="upper center", ncol=1, frameon=True, framealpha=0.95, fontsize=7.3)
    ax2.grid(axis="y", alpha=0.22, linestyle="--")

    fig.tight_layout()
    fig.savefig(FIG_NEW / "fig2_cf_edge_vs_node.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: 20-Seed Scenario A vs. B + L1 Regularization Dead-Unit Trap
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    print("Generating fig3_multiseed_and_l1.png ...")
    ms = json.load(open(RUNS / "scaled_study" / "multiseed.json"))["trials"]
    act_l1 = json.load(open(RUNS / "scaled_study" / "activations_l1.json"))["trials"]

    vals_a = [t["per_gate"]["XOR"]["n_snd_scaled_contrib_classes"]
              for t in ms if t["scenario"] == "Scenario_A" and t["per_gate"]["XOR"]["full_strict_perfect"]]
    vals_b = [t["per_gate"]["XOR"]["n_snd_scaled_contrib_classes"]
              for t in ms if t["scenario"] == "Scenario_B" and t["per_gate"]["XOR"]["full_strict_perfect"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))

    # Panel A: 20-seed distribution
    rng = np.random.default_rng(42)
    bp = ax1.boxplot([vals_a, vals_b], positions=[0, 1], widths=0.42, patch_artist=True,
                     showfliers=False,
                     medianprops=dict(color="black", linewidth=2.0),
                     whiskerprops=dict(color=C_SLATE, linewidth=1.2),
                     capprops=dict(color=C_SLATE, linewidth=1.2))
    bp["boxes"][0].set(facecolor="#DBEAFE", edgecolor=C_BLUE, linewidth=1.4)
    bp["boxes"][1].set(facecolor="#FEF3C7", edgecolor=C_AMBER, linewidth=1.4)

    ja = rng.normal(0.0, 0.065, size=len(vals_a))
    jb = rng.normal(1.0, 0.065, size=len(vals_b))
    ax1.scatter(ja, vals_a, s=36, color=C_BLUE, alpha=0.82, edgecolor="white", lw=0.5, zorder=4)
    ax1.scatter(jb, vals_b, s=36, color=C_AMBER, alpha=0.82, edgecolor="white", lw=0.5, zorder=4)

    # Mark seed=0 from main.py fixed runs (1 in Scen A, 5 in Scen B)
    ax1.scatter([0.0], [1], s=105, marker="D", color=C_OLD, edgecolor="black", zorder=6,
                label="main.py seed=0 (Scen A=1, Scen B=5)")
    ax1.scatter([1.0], [5], s=105, marker="D", color=C_OLD, edgecolor="black", zorder=6)

    mean_a, mean_b = np.mean(vals_a), np.mean(vals_b)
    pct_a = 100.0 * sum(v >= 2 for v in vals_a) / len(vals_a)
    pct_b = 100.0 * sum(v >= 2 for v in vals_b) / len(vals_b)
    ax1.annotate(f"mean = {mean_a:.2f}\n{pct_a:.0f}% have $\\geq 2$",
                 xy=(0, mean_a), xytext=(0.24, 9.0),
                 fontsize=8.1, fontweight="bold", color=C_BLUE,
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor=C_BLUE, lw=0.8))
    ax1.annotate(f"mean = {mean_b:.2f} ($1.9\\times$)\n{pct_b:.0f}% have $\\geq 3$",
                 xy=(1, mean_b), xytext=(0.26, 12.2),
                 fontsize=8.1, fontweight="bold", color="#92400E",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor=C_AMBER, lw=0.8))

    ax1.set_xticks([0, 1])
    ax1.set_xticklabels([f"Scenario A ($\\sigma=0.2$)\n$n={len(vals_a)}$/20 converged",
                         f"Scenario B ($\\sigma=0.001$)\n$n={len(vals_b)}$/20 converged"])
    ax1.set_ylabel("Distinct Strongly Non-Degenerate\nXOR Mechanisms (of 48 masks)")
    ax1.set_ylim(-0.6, 15.6)
    ax1.set_title("(a) [S1] 20-Seed Identifiability ($2\\to 3\\to 3\\to 1$ tanh)")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.6)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: L1 regularization trap on w=4, d=2 tanh
    l1_rows = [t for t in act_l1
               if t["sub_experiment"] == "l1_sweep" and t["activation"] == "tanh"
               and t["per_gate"]["XOR"]["full_strict_perfect"]]
    by_lam = defaultdict(list)
    for t in l1_rows:
        by_lam[t["l1_lambda"]].append(t["per_gate"]["XOR"])

    lams = sorted(by_lam.keys())
    x_idx = np.arange(len(lams))
    lam_labels = ["0", "1e-4", "5e-4", "2e-3", "5e-3"]

    raw_perf = [np.mean([r["n_strict_perfect_nodes"] for r in by_lam[l]]) for l in lams]
    raw_se = [np.std([r["n_strict_perfect_nodes"] for r in by_lam[l]]) / np.sqrt(len(by_lam[l])) for l in lams]
    cls_mean = [np.mean([r["n_scaled_contrib_classes"] for r in by_lam[l]]) for l in lams]
    cls_se = [np.std([r["n_scaled_contrib_classes"] for r in by_lam[l]]) / np.sqrt(len(by_lam[l])) for l in lams]
    inert_mean = [np.mean([r["n_inert_full_neurons"] for r in by_lam[l]]) for l in lams]

    ax2.errorbar(x_idx, raw_perf, yerr=raw_se, marker="o", lw=2.2, capsize=3, color=C_OLD,
                 label="Raw strict-perfect masks (misleading!)")
    ax2.errorbar(x_idx, cls_mean, yerr=cls_se, marker="s", lw=2.2, capsize=3, color=C_NEW,
                 label="Distinct scaled contribution classes")

    ax2_r = ax2.twinx()
    ax2_r.bar(x_idx, inert_mean, width=0.38, color=C_SLATE, alpha=0.24, label="Inert (dead) full-model neurons")
    ax2_r.set_ylabel("Mean Inert Neurons (of 8 hidden)", color=C_SLATE, fontsize=8.8)
    ax2_r.set_ylim(0, 4.0)
    ax2_r.spines["top"].set_visible(False)

    ax2.annotate("Stuck at $15 = 2^4 - 1$\n(4 dead neurons toggled!)",
                 xy=(3, raw_perf[3]), xytext=(2.42, 24.5),
                 fontsize=7.6, fontweight="bold", color=C_OLD,
                 arrowprops=dict(arrowstyle="->", color=C_OLD, lw=1.1),
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor=C_OLD, lw=0.8))
    ax2.annotate("True classes drop $3.1\\times$\n($13.8 \\to 4.4$)",
                 xy=(3, cls_mean[3]), xytext=(2.25, 1.0),
                 fontsize=7.6, fontweight="bold", color=C_NEW,
                 arrowprops=dict(arrowstyle="->", color=C_NEW, lw=1.1),
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor=C_NEW, lw=0.8))

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(lam_labels)
    ax2.set_xlabel("$L_1$ Weight Penalty $\\lambda_1$ ($2\\to 4\\to 4\\to 1$ tanh, $\\sigma=0.2$)")
    ax2.set_ylabel("Count (mean $\\pm$ SE over 5 seeds)")
    ax2.set_ylim(0, 39.5)
    ax2.set_title("(b) [S3, C6] The $L_1$ Dead-Neuron Mask-Counting Trap")

    h1, l1_lbl = ax2.get_legend_handles_labels()
    h2, l2_lbl = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1_lbl + l2_lbl, loc="upper left", frameon=True, fontsize=7.4)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout()
    fig.savefig(FIG_NEW / "fig3_multiseed_and_l1.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: 4-Panel Scaling Laws (Width/Depth, Activations, 3-Input, Multi-Gate)
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    print("Generating fig4_scaling_laws.png ...")
    wd = json.load(open(RUNS / "scaled_study" / "width_depth.json"))["trials"]
    act = json.load(open(RUNS / "scaled_study" / "activations_l1.json"))["trials"]
    g3 = json.load(open(RUNS / "scaled_study" / "gates3.json"))["trials"]
    mg = json.load(open(RUNS / "scaled_study" / "multigate.json"))["trials"]

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.2))

    # --- (a) Width & Depth log-scale explosion ---
    ax = axes[0, 0]
    depth_styles = {
        1: (C_BLUE, "o", "$d=1$ ($w=3\\dots 16$, up to 65.5k masks)"),
        2: (C_NEW, "s", "$d=2$ ($w=3\\dots 8$, up to 65.0k masks)"),
        3: (C_PURPLE, "^", "$d=3$ ($w=3\\dots 5$, up to 29.8k masks)"),
    }
    for d, (col, mk, lbl) in depth_styles.items():
        for scen, ls, alpha in [("Scenario_A", "-", 0.95), ("Scenario_B", "--", 0.72)]:
            by_w = defaultdict(list)
            for t in wd:
                if t["depth"] == d and t["scenario"] == scen and t["per_gate"]["XOR"]["full_strict_perfect"]:
                    by_w[t["width"]].append(t["per_gate"]["XOR"]["n_strict_perfect_nodes"])
            ws = sorted(by_w.keys())
            ys = [max(0.3, float(np.mean(by_w[w]))) for w in ws]
            ax.plot(ws, ys, color=col, marker=mk, linestyle=ls, linewidth=1.9, markersize=5.5, alpha=alpha,
                    label=lbl if scen == "Scenario_A" else None)

    # Extra legend entries for solid vs dashed
    ax.plot([], [], color=C_SLATE, ls="-", lw=1.8, label="Solid: Scenario A ($\\sigma=0.2$)")
    ax.plot([], [], color=C_SLATE, ls="--", lw=1.8, label="Dashed: Scenario B ($\\sigma=0.001$)")

    ax.annotate("38,160 / 65,534\n(58.2% of all masks!)\nscreened in 28 ms",
                xy=(16, 38160), xytext=(10.2, 16000),
                fontsize=7.6, fontweight="bold", color=C_BLUE,
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1),
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor=C_BLUE, lw=0.8))
    ax.annotate("11,008 / 65,024\n(16.9%)",
                xy=(8, 11008), xytext=(9.3, 1800),
                fontsize=7.6, fontweight="bold", color=C_NEW,
                arrowprops=dict(arrowstyle="->", color=C_NEW, lw=1.0),
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#ECFDF5", edgecolor=C_NEW, lw=0.8))

    ax.set_yscale("log")
    ax.set_xlabel("Hidden Layer Width $w$")
    ax.set_ylabel("Mean Strict-Perfect Node Patterns (log)")
    ax.set_ylim(0.25, 1.2e5)
    ax.set_xticks([3, 4, 5, 6, 8, 12, 16])
    ax.set_title("(a) [S2] Exponential Non-Identifiability Across Width & Depth")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)
    ax.grid(alpha=0.25, linestyle="--")

    # --- (b) Activation comparison at w=4, d=2, noise=0.001 ---
    ax = axes[0, 1]
    acts_order = ["tanh", "leaky_relu", "sigmoid", "relu"]
    act_labels = ["tanh\n(5/5 conv)", "leaky_relu\n(5/5 conv)", "sigmoid\n(4/5 conv)", "relu\n(3/5 conv)"]
    raw_v, snd_v, cls_v = [], [], []
    for a in acts_order:
        rows = [t["per_gate"]["XOR"] for t in act
                if t["sub_experiment"] == "activation_sweep" and t["activation"] == a
                and t["width"] == 4 and abs(t["noise_std"] - 0.001) < 1e-6
                and t["per_gate"]["XOR"]["full_strict_perfect"]]
        raw_v.append(np.mean([r["n_strict_perfect_nodes"] for r in rows]))
        snd_v.append(np.mean([r["n_strongly_non_degenerate"] for r in rows]))
        cls_v.append(np.mean([r["n_scaled_contrib_classes"] for r in rows]))

    x = np.arange(len(acts_order))
    w = 0.25
    b1 = ax.bar(x - w, raw_v, w, color=C_BLUE, alpha=0.85, label="Raw strict-perfect masks")
    b2 = ax.bar(x, snd_v, w, color=C_NEW, alpha=0.90, label="Strongly non-degenerate (of ≤24 sampled)")
    b3 = ax.bar(x + w, cls_v, w, color=C_AMBER, alpha=0.90, label="Distinct scaled contrib classes (of ≤24)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=7.2)

    ax.annotate(f"Dead-unit degeneracy:\n{raw_v[3]:.1f} raw $\\to$ {snd_v[3]:.1f} SND!",
                xy=(3.0, snd_v[3] + 1.5), xytext=(2.42, 26.8),
                fontsize=7.6, fontweight="bold", color=C_OLD,
                arrowprops=dict(arrowstyle="->", color=C_OLD, lw=1.1),
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor=C_OLD, lw=0.8))

    ax.set_xticks(x)
    ax.set_xticklabels(act_labels)
    ax.set_ylabel("Mean Count ($2\\to 4\\to 4\\to 1$, $\\sigma=0.001$)")
    ax.set_ylim(0, 41.5)
    ax.set_title("(b) [S3] Activations: ReLU Dead-Unit Degeneracy")
    ax.legend(loc="upper left", frameon=True, fontsize=7.2)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # --- (c) 3-input Boolean gates: MAJORITY-3 vs PARITY-3 ---
    ax = axes[1, 0]
    g3_groups = [
        ("MAJORITY-3\n$w=4$", "MAJORITY", 4),
        ("MAJORITY-3\n$w=6$", "MAJORITY", 6),
        ("PARITY-3\n$w=4$", "PARITY", 4),
        ("PARITY-3\n$w=6$", "PARITY", 6),
    ]
    g3_a, g3_b = [], []
    for _, gname, width in g3_groups:
        ra = [t["per_gate"][gname]["n_strict_perfect_nodes"] for t in g3
              if t["gates"] == [gname] and t["width"] == width and abs(t["noise_std"] - 0.2) < 1e-6
              and t["per_gate"][gname]["full_strict_perfect"]]
        rb = [t["per_gate"][gname]["n_strict_perfect_nodes"] for t in g3
              if t["gates"] == [gname] and t["width"] == width and abs(t["noise_std"] - 0.001) < 1e-6
              and t["per_gate"][gname]["full_strict_perfect"]]
        g3_a.append(np.mean(ra))
        g3_b.append(np.mean(rb))

    xg = np.arange(len(g3_groups))
    wg = 0.34
    ba = ax.bar(xg - wg / 2, g3_a, wg, color=C_BLUE, alpha=0.88, label="Scenario A ($\\sigma=0.2$)")
    bb = ax.bar(xg + wg / 2, g3_b, wg, color=C_AMBER, alpha=0.88, label="Scenario B ($\\sigma=0.001$)")
    for bars in (ba, bb):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.12, f"{h:.0f}",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_yscale("log")
    ax.set_xticks(xg)
    ax.set_xticklabels([g[0] for g in g3_groups])
    ax.set_ylabel("Mean Strict-Perfect Node Patterns (log)")
    ax.set_ylim(4, 3500)
    ax.set_title("(c) [S4] 3-Input Gates (8 Corners, $d=2$ tanh)")
    ax.legend(loc="upper right", frameon=True, fontsize=7.6)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # --- (d) Multi-gate superposition: Jaccard overlap dropping from w=4 to w=6 ---
    ax = axes[1, 1]
    mg_pairs = [
        ("XOR +\nMAJORITY", ("XOR", "MAJORITY")),
        ("XOR +\nAND", ("XOR", "AND")),
        ("XOR +\nOR", ("XOR", "OR")),
        ("XOR +\nXOR$_2$", ("XOR", "XOR_2")),
    ]
    j_w4, j_w6, disj_w6 = [], [], []
    for _, pair in mg_pairs:
        r4 = [t["cross_gate_jaccard"] for t in mg
              if tuple(t["gates"]) == pair and t["width"] == 4 and abs(t["noise_std"] - 0.2) < 1e-6
              and t["cross_gate_jaccard"] is not None]
        r6 = [t["cross_gate_jaccard"] for t in mg
              if tuple(t["gates"]) == pair and t["width"] == 6 and abs(t["noise_std"] - 0.2) < 1e-6
              and t["cross_gate_jaccard"] is not None]
        j_w4.append(np.mean(r4))
        j_w6.append(np.mean(r6))
        disj_w6.append(f"{sum(v == 0.0 for v in r6)}/{len(r6)}")

    xm = np.arange(len(mg_pairs))
    wm = 0.34
    b4 = ax.bar(xm - wm / 2, j_w4, wm, color=C_PURPLE, alpha=0.85, label="Tight capacity ($w=4$, superposed)")
    b6 = ax.bar(xm + wm / 2, j_w6, wm, color=C_NEW, alpha=0.88, label="Wider capacity ($w=6$, decoupled)")
    for i, bar in enumerate(b4):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6)
    for i, bar in enumerate(b6):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}\n({disj_w6[i]} $J=0$)",
                ha="center", va="bottom", fontsize=6.9, color=C_NEW, fontweight="bold")

    ax.set_xticks(xm)
    ax.set_xticklabels([p[0] for p in mg_pairs])
    ax.set_ylabel("Mean Min-Mask Jaccard Overlap ($\\sigma=0.2$)")
    ax.set_ylim(0, 1.05)
    ax.set_title("(d) [S5] Multi-Gate Superposition $\\to$ Decoupling")
    ax.legend(loc="upper left", frameon=True, fontsize=7.4)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout()
    fig.savefig(FIG_NEW / "fig4_scaling_laws.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Scale-Invariant VPD vs. No-Adversary SPD Heatmaps (3 architectures)
# ---------------------------------------------------------------------------
def make_fig5() -> None:
    print("Generating fig5_vpd_scale_invariant.png ...")
    rows_spec = [
        (
            "Scen. A XOR\n$2\\to 3\\to 3\\to 1$\nVar=41.6, $C$=8",
            RUNS / "lw_scenarioA_fixed/vpd_recovery/vpd_norm/recovery.json",
            RUNS / "lw_scenarioA_fixed/vpd_recovery/spd_ablation_norm/recovery.json",
            ["(0,0)", "(1,0)", "(0,1)", "(1,1)"],
            8,
        ),
        (
            "Scaled XOR\n$2\\to 4\\to 4\\to 1$\nVar=68.1, $C$=12",
            RUNS / "scaled_study/vpd_xor_w4_d2/vpd_recovery/vpd_norm/recovery.json",
            RUNS / "scaled_study/vpd_xor_w4_d2/vpd_recovery/spd_ablation_norm/recovery.json",
            ["(0,0)", "(1,0)", "(0,1)", "(1,1)"],
            12,
        ),
        (
            "PARITY-3\n$3\\to 4\\to 4\\to 1$\nVar=40.3, $C$=12",
            RUNS / "scaled_study/vpd_parity3_w4_d2/vpd_recovery/vpd_norm/recovery.json",
            RUNS / "scaled_study/vpd_parity3_w4_d2/vpd_recovery/spd_ablation_norm/recovery.json",
            ["000", "100", "010", "110", "001", "101", "011", "111"],
            12,
        ),
    ]

    fig = plt.figure(figsize=(12.2, 8.2))
    gs = gridspec.GridSpec(3, 3, width_ratios=[1, 1, 0.032], height_ratios=[1, 1, 1.42],
                           wspace=0.22, hspace=0.52)

    im = None
    for r_idx, (row_title, p_vpd, p_spd, ylabels, c_per_layer) in enumerate(rows_spec):
        d_vpd = json.load(open(p_vpd))["results"][0]
        d_spd = json.load(open(p_spd))["results"][0]

        for c_idx, (rec, tag, col) in enumerate([
            (d_vpd, "VPD (norm)", C_NEW),
            (d_spd, "SPD (ppgd=0)", C_OLD),
        ]):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            ci = np.array(rec["importance_matrix"], dtype=float)
            em = rec["eval_metrics"]
            im = ax.imshow(ci, aspect="auto", cmap="Blues", vmin=0.0, vmax=1.0, interpolation="nearest")

            # Layer boundaries
            for b in (c_per_layer - 0.5, 2 * c_per_layer - 0.5):
                ax.axvline(b, color="white", linewidth=2.4)
                ax.axvline(b, color="#64748B", linewidth=0.7, linestyle="--", alpha=0.6)

            ax.set_yticks(np.arange(len(ylabels)))
            ax.set_yticklabels(ylabels, fontsize=7.6 if len(ylabels) == 8 else 8.2)
            ax.set_xticks([c_per_layer / 2 - 0.5, 1.5 * c_per_layer - 0.5, 2.5 * c_per_layer - 0.5])
            ax.set_xticklabels(["Layer 0", "Layer 1", "Layer 2"], fontsize=8.2)
            ax.tick_params(length=0)

            pgd_nmse = em["recon_nmse/pgd"]
            ci_nmse = em["recon_nmse/ci_masked"]
            l0_tot = em["l0/total"]
            tot_c = 3 * c_per_layer
            ax.set_title(
                f"{tag}: PGD NMSE={pgd_nmse:.3f} | CI={ci_nmse:.3f} | $L_0$={l0_tot:.1f}/{tot_c}",
                fontsize=8.3, color=col, pad=6,
            )
            if c_idx == 0:
                ax.set_ylabel(row_title, fontsize=8.3, fontweight="bold", color="#1E293B", labelpad=10)

            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(0.8)

    cax = fig.add_subplot(gs[:, 2])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Causal Importance (CI)", fontsize=9.2)

    fig.suptitle("Fix [C9] & [S6]: Scale-Invariant VPD Preserves 9$\\times$–19$\\times$ Adversarial Robustness Gap Across Scales",
                 y=0.97)
    fig.savefig(FIG_NEW / "fig5_vpd_scale_invariant.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6: Runtime, Memory & Disk Speedups
# ---------------------------------------------------------------------------
def make_fig6() -> None:
    print("Generating fig6_benchmark_speedup.png ...")
    metrics = [
        ("metrics.json size\n(125.6 → 0.99 MiB)", 127.1, "Disk / I/O"),
        ("Total disk footprint\n(214 → 3.7 MiB)", 57.5, "Disk / I/O"),
        ("Post-trial save + reload\n(5.96 s → 0.145 s)", 41.1, "Disk / I/O"),
        ("Faithfulness evaluation\n(1.53 s → 0.068 s)", 22.5, "Compute"),
        ("Epiplexity phase 2\n(0.779 s → 0.051 s)", 15.3, "Compute"),
        ("Training per epoch\n(172.4 → 19.2 ms/ep)", 8.96, "Compute"),
        ("Full trial wall clock\n(17.72 s → 3.57 s)", 4.97, "End-to-End"),
        ("Peak RAM usage\n(1,155 → 498 MB)", 2.32, "Memory"),
    ]
    metrics = list(reversed(metrics))
    labels = [m[0] for m in metrics]
    vals = [m[1] for m in metrics]
    cats = [m[2] for m in metrics]

    cat_colors = {
        "Disk / I/O": C_BLUE,
        "Compute": C_NEW,
        "End-to-End": C_AMBER,
        "Memory": C_PURPLE,
    }
    colors = [cat_colors[c] for c in cats]

    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, color=colors, alpha=0.88, height=0.64, edgecolor="white")
    ax.set_xscale("log")
    ax.set_xlim(1.0, 260.0)
    ax.axvline(1.0, color=C_SLATE, lw=0.8)

    for bar, v in zip(bars, vals):
        ax.text(v * 1.12, bar.get_y() + bar.get_height() / 2, f"{v:.1f}×",
                va="center", ha="left", fontsize=9.0, fontweight="bold", color="#111827")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.4)
    ax.set_xlabel("Speedup / Footprint Reduction Factor (log scale, apples-to-apples before vs. after)")
    ax.set_title("Vectorization, Compact I/O & Tensor-Bitmask Screening Speedups")
    ax.grid(axis="x", which="both", alpha=0.22, linestyle="--")

    # Legend for categories
    handles = [plt.Rectangle((0, 0), 1, 1, color=col, alpha=0.88, label=cat) for cat, col in cat_colors.items()]
    ax.legend(handles=handles, loc="lower right", frameon=True, fontsize=8.0)

    ax.text(
        0.985, 0.36,
        "Fast tensor screener (new):\n• 65,534 masks ($2\\to 16\\to 1$): 28 ms\n• 65,024 masks ($2\\to 8\\to 8\\to 1$): 20 ms\n• 414-MLP scaled study: ~26 min",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor=C_NEW, lw=0.9),
    )

    fig.tight_layout()
    fig.savefig(FIG_NEW / "fig6_benchmark_speedup.png")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print(f"All 6 figures written to {FIG_NEW}")
