# Verification Log

## 2026-08-11 — commits, HF dataset, paper

- **Git commits (4)**: da46e58 (in-flight analysis changes), 9d7ca5c (VPD
  engine), 19370fe (replication tooling + logs), 0072400 (ignore paper/).
  Verified via `git log --oneline` after each commit. Local only, not pushed.
  RESULT: VERIFIED.

- **paper/main.pdf (4 pages)**: compiled with pdflatex (two passes, no errors);
  every page viewed with image tokens after the final build (pages 1–2 from the
  first build, unchanged by the later float pinning; pages 3–4 re-viewed after
  pinning). All 5 tables and 3 figures render; numbers in tables cross-checked
  against the verified run JSONs. Prose checked against the writing-voice
  checklist; the two flagged double-hyphens are numeric ranges in a table body,
  which the checklist exempts. RESULT: VERIFIED.

- **HF dataset upload (unrulyabstractions/which-circuit-is-it)**: the initial
  `hf upload` stalled inside Scenario A's monolithic commit (hung LFS sockets;
  network itself healthy). Switched to `hf upload-large-folder` over a
  hardlink-staged tree; it wedged twice more and resumed cleanly from its cache
  each time; final resume exited 0. Verified by (1) remote listing via
  `HfApi.list_repo_files`: 3466 files under runs/ (lw_scenarioA 1748,
  lw_scenarioB 1550, run_20260811-221049-393085 168) plus README and
  .gitattributes, and (2) a full byte-size sweep comparing every local file
  against `list_repo_tree` sizes: 3466 checked, 0 missing, 0 size mismatches.
  RESULT: VERIFIED (per-file byte sizes, not counts).

Running log of output verification. Every entry: WHAT, HOW verified, RESULT
(VERIFIED / UNVERIFIED / BROKEN). Nothing is "done" without an entry here.

## 2026-08-11 — LessWrong sequence replication + VPD integration session

- **Original LW run data**: searched `runs/` (empty), git history (`runs/` never
  tracked, gitignored at `.gitignore:170`), stashes/branches (none), `~/.Trash`
  (empty), external volumes (none), and `find`/`mdfind` across home for
  `subcircuit_score_ranking*.json` / `trial_org.json` / `run_*` dirs (no hits
  outside unrelated projects). RESULT: **CONFIRMED LOST** — replication required.

- **`--train-noise` CLI flag (main.py)**: verified by re-opening
  `runs/lw_scenarioA/config.json` (noise_std=0.2) and
  `runs/lw_scenarioB/config.json` (noise_std=0.001) after the runs launched —
  the override hit the intended field in both. RESULT: VERIFIED.

- **Scenario A run (`runs/lw_scenarioA`, XOR, width3/depth2 tanh, noise 0.2)**:
  verified by opening `trials/*/XOR/summary.json` (10 node patterns ranked;
  #34 rank 1 overall 0.861, #44 rank 2 overall 0.841), `trials/*/metrics.json`
  (48 node patterns scored; exactly {34, 44} at canonical accuracy 1.0;
  test_acc 0.9874), and all `node*/all/faithfulness/counterfactual/summary.json`
  (sufficiency=necessity=1.0 for 6 patterns; completeness=independence=0.75
  uniquely maximal for #34; #34 edge variants all identical at 0.875).
  JSON numbers read directly. PNG figures NOT yet viewed. RESULT: JSON outputs
  VERIFIED; figures UNVERIFIED (pending verifier pass).

- **VPD engine unit test (src/spd/vpd_core.py)**: ran decomposition on the
  smoke-run XOR model (500 steps): losses converged (faith→0.0, stoch 0.75→0.003),
  importance matrix [4, 24] produced, save/load roundtrip max output diff 0.0.
  Observed poor sparsity at default hypers (L0 ≈ 6.9/8 per layer) → sweep
  launched. RESULT: engine mechanics VERIFIED; hyperparameters UNVERIFIED
  (tuning in progress).

- **Scenario B run (`runs/lw_scenarioB`, noise 0.001)**: verified by opening
  `trials/*/metrics.json` (perfect canonical masks = {43, 44, 47}; test_acc 1.0)
  and `trials/*/XOR/summary.json` (#47 rank 1, #43 rank 2; #44 also perfect but
  selected out by the diversity filter into rank list). Matches post 2's
  Scenario B storyline (#44 vs #47, more perfect candidates without noise).
  JSON numbers read directly. RESULT: JSON outputs VERIFIED; figures UNVERIFIED.

- **VPD recovery analysis (`runs/lw_scenarioA/vpd_recovery/{vpd,spd_ablation}/recovery.json`)**:
  verified by re-opening both JSONs and reading eval metrics per seed. VPD
  (adversary on): union node mask = full circuit in 3/3 seeds; per-input hidden
  masks are sparse and match enumerated patterns (seed 0: (1,0)→#47, (0,1)→#46,
  (1,1)→#34); recon_mse/pgd 0.004–0.009. Adversary-off ablation:
  recon_mse/pgd 1.38–1.78, recon_mse/ci_masked 0.25–0.54 (decomposition not
  ablation-robust; per-input masks degenerate). RESULT: VERIFIED (JSON read
  directly; independent verifier pass also requested).

- **End-to-end `--spd-only` pipeline with VPD engine**: first run crashed in
  pre-existing bitrot (`create_full_circuit_structure` used a stale
  CircuitStructure signature; success-print used removed `counterfactual.sufficiency`).
  Both fixed. Final rerun log shows no traceback and
  "XOR: 10 components, sufficiency=1.000, necessity=1.000"; artifacts present
  under `runs/run_20260811-221049-393085/trials/*/spd/` (validation.json:
  mmcs 0.933, ml2r 1.000, faith 7e-10; estimate.json: 13 clusters, 4 mapped to
  XOR (0.50)); `spd/visualizations/importance_heatmap.png` viewed with image
  tokens (renders, banded per-input structure, dead columns visible).
  RESULT: VERIFIED.

- **Independent verifier pass (10 items)**: spawned the global verifier agent
  over all session claims. All 10 VERIFIED, zero BROKEN/UNVERIFIED: Scenario A
  perfect masks exactly {34,44} + rankings; all 10 counterfactual summaries
  (completeness/independence 0.75 uniquely for #34, others ≤0.625); Scenario B
  perfect masks exactly {43,44,47}; recovery.json VPD (per-input 47/46/34,
  pgd<0.01) and ablation (pgd>1.0, ci_masked>0.2); pipeline validation.json +
  estimate.json; node44 circuit.png and Scenario B decision_boundary.png viewed
  with image tokens (B's boundary deviates from the ideal XOR step — curved
  wedges saturating at 0.73/0.27 — matching post 2's Scenario B claim);
  final pipeline log traceback-free. RESULT: VERIFIED (independently).

- **Scenario A figures**: viewed with image tokens:
  `XOR/full/viz/decision_boundary.png` (four-quadrant XOR boundary tracking the
  generator, corner probabilities 0.73/0.27 — post 2 Scenario A behavior) and
  `XOR/node34/circuit.png` (hidden layer 1: 2/3 nodes active; hidden layer 2:
  3/3). Both render correctly. RESULT: these two VERIFIED; remaining ~1210 PNGs
  spot-checked only via these samples, individually UNVERIFIED.


## 2026-12-14 — Fixes, Performance Optimizations & LessWrong Reruns

- **Core bug & identifiability fixes implemented**:
  1. `src/model/mlp.py`: Fixed off-by-one final-layer activation (`idx < n_linear_layers - 1`, previously applied `tanh`/activation to output logits on fast path `model(x)` while `return_activations=True` did not, flooring BCE at `~0.327` and saturating probabilities at `0.73/0.27`); fixed double-applied neuron patches (`+2v`/`v^2`) and caller `x` mutation in `MLP.forward`; added causal-scrubbing/ACDC `MLP.forward_edge_patched`; added optional `zero_disconnected_biases` to `separate_subcircuit`.
  2. `src/analysis/counterfactual.py` & `src/analysis/faithfulness.py` & `src/analysis/scoring.py` & `src/viz/export.py`: Default `pair_mode="asymmetric"` (clean `y=1`, corrupt `y=0`, decoupling necessity from sufficiency; legacy `"swap_closed"` kept via `--pair-mode`); default `counterfactual_patching_mode="edge"` (distinguishes edge variants sharing a node mask); continuous clamped `[0,1]` `logit_score` alongside bit scores; ground-truth mismatch warning/error; availability-aware averaging excluding empty patch sets (`None`) while preserving legitimate `0.0` scores.
  3. `src/analysis/identifiability.py` & `src/circuit/enumeration.py` & `src/trial/gate_analysis.py`: Added `compute_canonical_margin` (`min_margin`, `strict_perfect`), `check_strong_non_degeneracy`, `group_contribution_equivalence` (`ContributionEquiv` / `ScaledContributionEquiv`), and `allow_bias_only` edge enumeration.
  4. **Optimizations**: Direct in-memory tensor batching & reused logits in `train_loop.py`; single-pass vectorized `epiplexity.py:phase2_evaluate_final`; vectorized `perturbations.py` + gate-shared `precompute_observational_batch`; vectorized `interventional.py` + `store_raw_samples=(viz > 0)`; O(1) bitmask edge variant selection; compact JSON for `metrics.json`/`samples.json`; eliminated duplicate `build_trial_settings` in `main.py`; cached source lists & `zero_grad(set_to_none=True)` in `vpd_core.py`.
- **Tests (`pytest tests/ -q`)**: Repaired 4 stale test suites and added `tests/test_fixes_and_invariants.py`. **110 passed, 0 failed in 1.36 s**. RESULT: VERIFIED.
- **Benchmark (`--train-noise 0.2 --viz 0`, apples-to-apples before vs. after)**:
  - Full run wall clock: `17.72 s -> 3.57 s` (**4.97× faster**).
  - Training: `8,963 ms (172.4 ms/ep) -> 2,636 ms (19.2 ms/ep)` (**8.96× faster/epoch**, **3.40×** total while reaching `9.13×` lower BCE loss `0.3267 -> 0.0358`).
  - Epiplexity: `779 ms -> 51 ms` (**15.3×**); Faithfulness: `1,528 ms -> 68 ms` (**22.5×**); Post-trial save+reload: `5,956 ms -> 145 ms` (**41.1×**).
  - Disk footprint: `214 MiB -> 3.7 MiB` (**57.5× smaller**); `metrics.json`: `125.6 MiB -> 0.99 MiB` (**127.1×**); Peak RAM: `1,155 MB -> 497.9 MB` (**2.3×**). RESULT: VERIFIED.
- **LessWrong Scenario A (`runs/lw_scenarioA_fixed`, `noise=0.2`, `--viz 2`)**:
  - Full model: `test_acc=0.9889`, canonical logits `[-8.06, +6.59, +7.26, -6.36]`, `min_margin=6.364`. `decision_boundary.png` and `node44/all/circuit.png` inspected visually (crisp orthogonal XOR cross, `1.00/0.00` corners).
  - Only **1/48** proper node pattern (`#44`, `111|110`, `min_margin=2.200`, `strict_perfect=True`, `StronglyNonDegenerate=True`, 1 contribution class) reaches 100% canonical accuracy.
  - Edge patching separates variants of `#44`: `all` (`CF=0.50`, `logit=0.722`) vs `2_22529` (`CF=0.75`, `suff=0.50, nec=1.00, comp=1.00, ind=0.50`, `logit=0.745`); across all 625 connected variants of `#44`, `asym+edge` yields 8 BIT / 402 LOGIT distinct tuples vs 1 / 1 for legacy node mode. RESULT: VERIFIED.
- **LessWrong Scenario B (`runs/lw_scenarioB_fixed`, `noise=0.001`, `--viz 2`)**:
  - Full model: `test_acc=1.000`, canonical logits `[-4.02, +3.40, +7.64, -3.84]`, `min_margin=3.403`. `decision_boundary.png` (diagonal pinched stripe, `0.97/1.00/0.02/0.02`) and `node18/all/circuit.png` inspected visually.
  - **5/48** proper node patterns (`#41, #20, #46, #18, #34`) reach 100% canonical accuracy; all 5 are `strict_perfect`, `StronglyNonDegenerate`, and form **5 distinct contribution-equivalence classes** even up to positive rescaling.
  - `allow_bias_only=True` reveals bias-only perfect edge masks strictly sparser than any connected mask (8 vs 9–10 edges on `#41 [18], #20 [13], #34 [7], #46 [7]`), all broken by `zero_disconnected_biases=True`. RESULT: VERIFIED.
- **VPD recovery (`runs/lw_scenarioA_fixed/vpd_recovery/{vpd,spd_ablation,vpd_imp01}/recovery.json`, `runs/lw_scenarioB_fixed/vpd_recovery/vpd/recovery.json`)**:
  - At default `--imp 3e-3`: adversarial gap replicates (`recon_mse/pgd`: `0.0066–0.0101` VPD vs `0.168–4.622` SPD ablation; ScenB VPD `0.0071–0.0112`), but because fixed unbounded logits have ~36× larger MSE scale than old `tanh`-clamped logits, `l0/total` remains `21.7–23.4 / 24`.
  - At scale-matched `--imp 0.1` (`vpd_imp01`): sparsity and per-input case analysis return (`l0/total = 10.2–12.1 / 24`, `(0,0)` bias-only L1 in 3/3 seeds, per-input patterns `#34, #41, #20, #6`, union mask still full `[[1,1,1],[1,1,1]]` in 3/3 seeds, `recon_mse/pgd = 0.79–1.00`). RESULT: VERIFIED.
