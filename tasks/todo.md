# Session: LW replication + VPD integration (2026-08-11)

## 1. Replicate "Which Circuit is it?" results
- [x] Search for original run data (LOST — `runs/` gitignored, never committed)
- [x] Add `--train-noise` CLI flag to main.py
- [x] Run Scenario A (noise 0.2) → `runs/lw_scenarioA`
- [x] Run Scenario B (noise 0.001) → `runs/lw_scenarioB`
- [x] Verify post 2: multiple perfect node masks (A: {34,44}; B: {43,44,47})
- [x] Verify post 3: interventions favor #34 over #44 (0.864 vs 0.789)
- [x] Verify post 4: sufficiency/necessity saturate; completeness/independence
      uniquely pick #34 (0.75 vs 0.5); edge variants indistinguishable
- [ ] Final verifier-agent pass over artifacts

## 2. Replace SPD with VPD
- [x] Clone goodfire-ai/param-decomp; read nano_param_decomp reference
- [x] Write torch VPD engine for tiny MLPs (`src/spd/vpd_core.py`):
      ComponentLinear + Δ, shared-MLP CI function, faithfulness/importance-
      minimality(+frequency)/stochastic/adversarial(PPGD) losses
- [x] Rewire `decomposition.py`, `DecomposedMLP`, `SPDConfig`→`VPDConfig`
      (submodule dependency removed from the runtime path)
- [x] Unit test: convergence, importance matrix, save/load roundtrip
- [x] Hyperparameter sweep (imp_coeff × p_end); pick imp=3e-3, p_end=0.5
- [x] Recovery analysis (`scripts/vpd_recovery.py`): VPD recovers an
      input-conditional case analysis — per-input masks land on enumerated
      patterns (#47/#46/#34) but their union is the full circuit; no single
      node mask is recovered
- [x] Adversary ablation: without PPGD, PGD recon error is ~200x worse and
      CI-masked recon breaks — the adversarial term is what makes causal
      importances decisive
- [x] End-to-end pipeline test (`--spd-only`) — fixed 2 pre-existing bitrot
      bugs in trial_on_spd.py (stale CircuitStructure kwargs, stale
      counterfactual field names); final run clean
- [x] Verify + log results (VERIFICATION_LOG.md; verifier agent pass)
