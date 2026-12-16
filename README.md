# What Circuit Is It?

A research framework for studying mechanistic interpretability and circuit identifiability in neural networks using boolean logic gates as ground-truth circuits.

## Quick Start

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and setup
git clone https://github.com/unrulyabstractions/what-circuit-is-it.git
cd what-circuit-is-it
uv sync

# Run a quick experiment (XOR only, no plots)
uv run python main.py --test 0 --viz 0
```

## Running Experiments

```bash
# Show all available options
uv run python main.py --help

# Full experiment with multiple logic gates
uv run python main.py \
  --gates AND OR XOR \
  --num-runs 2 \
  --epochs 1000 \
  --viz 0

# Regenerate plots for an existing run
uv run python main.py --viz-only --run <name>
```

### Hardware Options

```bash
--device cpu      # CPU (default)
--device cuda:0   # NVIDIA GPUs / Google Colab
--device mps      # Apple Silicon Macs
```

## Key Parameters

### Model Configuration
| Parameter | Description | Default |
|-----------|-------------|---------|
| `--gates` | Logic gates to learn: NOT, ID, IMP, NIMP, XOR, AND, OR, NAND, NOR, MAJORITY, PARITY, FA_SUM, FA_CARRY | XOR |
| `--width` | Hidden layer width | 3 |
| `--depth` | Number of hidden layers | 2 |
| `--activation` | Hidden activation: tanh, relu, leaky_relu, sigmoid | tanh |

### Training Configuration
| Parameter | Description | Default |
|-----------|-------------|---------|
| `--num-runs` | Number of random seeds | 1 |
| `--epochs` | Maximum training epochs | 2000 |
| `--lr` | Learning rate | 0.01 |
| `--train-noise` | Standard deviation of the training input noise | 0.2 |
| `--l1-lambda` | L1 weight penalty | off |

### Analysis Configuration
| Parameter | Description | Default |
|-----------|-------------|---------|
| `--pair-mode` | Counterfactual pairs: asymmetric, asymmetric_rev, swap_closed | asymmetric |
| `--cf-patch-mode` | Counterfactual patching granularity: edge, node | edge |
| `--max-exhaustive-edges` | Edge variant count above which greedy pruning replaces enumeration | 10000 |
| `--only-observational`, `--only-interventional`, `--only-counterfactual` | Run a single faithfulness analysis | off |
| `--spd` | Run the SPD decomposition analysis | off |

### Output Control
| Parameter | Description | Default |
|-----------|-------------|---------|
| `--viz` | Plots: 0 none, 1 summary, 2 top subcircuit, 3 top 5, 4 all | 4 |
| `--rename` | Run directory name | `run_TIMESTAMP` |
| `--debug` | Enable debugging | off |

## Understanding the Metrics

Results are saved to `runs/run_TIMESTAMP/` with detailed metrics for each gate.

### Observational Metrics (Robustness)
Measure how well subcircuits maintain behavior under distribution shift:
- **Noise Robustness**: Performance with added Gaussian noise
- **OOD Extension**: Performance on out-of-distribution inputs (values outside [0,1])

### Interventional Metrics (Faithfulness)
Measure causal faithfulness of identified subcircuits:
- **Mean Intervention Effect**: Average effect of patching clean activations
- **Bit Similarity**: How closely patched outputs match clean outputs

### Counterfactual Metrics
Measure what-if scenarios:
- **Necessity**: Does ablating the circuit break the computation?
- **Sufficiency**: Does the circuit alone produce correct outputs?

### Per-Gate Summary (summary.json)
Each gate folder contains a `summary.json` with the gate accuracy and a ranked list of `subcircuits`. Each entry has:
- `node_pattern` and `subcircuit_idx`: Which subcircuit it is
- `observational`: Score based on noise/OOD robustness
- `interventional`: Score based on causal intervention effects
- `counterfactual`: Score based on the counterfactual tests
- `overall`: Combined score used for `rank`

## Output Structure

```
runs/run_TIMESTAMP/
  summary.json              # Ranked results across all trials
  summary_by_gate.json      # Results grouped by gate
  explanation.md            # How to read this folder
  config.json               # Experiment configuration
  circuits.json             # All enumerated subcircuits
  training_data/            # Train, validation and test tensors
  analysis/                 # Cross-gate comparisons
  profiling/                # Timing information
  subcircuits/
    summary.json            # Subcircuit rankings overview
    explanation.md          # How to read this folder
    subcircuit_score_ranking.json
  trials/
    {trial_id}/
      summary.json          # Trial-level results
      explanation.md        # How to read this folder
      config.json           # Trial configuration
      metrics.json          # All computed metrics
      tensors.pt            # Saved activations/weights
      all_gates/model.pt    # Trained MLP
      {gate}/
        summary.json        # Ranked subcircuits for this gate
        observational/      # Rankings per observational metric
        interventional/     # Rankings per interventional metric
        counterfactual/     # Rankings per counterfactual metric
        node{N}/            # Per-subcircuit faithfulness results
```

Runs with `--viz` above 0 also write plots.

## Attribution

This repository integrates code from:
- [MI-identifiability](https://github.com/MelouxM/MI-identifiability) by Maxime Meloux
- [spd](https://github.com/goodfire-ai/spd) by the Goodfire-AI team (vendored in `submodules/spd`)

External libraries (in `external/` folder, not tracked):
- [circuit-stability](https://github.com/alansun17904/circuit-stability) by Alan Sun
- [eap-ig-faithfulness](https://github.com/hannamw/eap-ig-faithfulness) by Hannah W.
- [SubspacePartition](https://github.com/huangxt39/SubspacePartition) by Xiaotian Huang et al.

All projects licensed under MIT. Modifications (C) 2025 Ian Rios-Sialer, MIT License.
