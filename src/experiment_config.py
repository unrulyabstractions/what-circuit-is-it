"""Configuration schema classes.

Contains all configuration-related dataclasses:
- DataParams: Data generation parameters
- ModelParams: Neural network architecture parameters
- TrainParams: Training hyperparameters
- FaithfulnessConfig: Faithfulness analysis configuration
- IdentifiabilityConstraints: Constraints for identifiability analysis
- TrialSetup: Complete trial configuration
- ExperimentConfig: Multi-trial experiment configuration

Note: ParallelConfig is in src.infra.parallel to avoid circular imports.
"""

import copy
import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Optional

from src.schema_class import SchemaClass

###############
# TEST HELPER
###############

_FAST_TEST_MODE = False
_FAST_TEST_GATES_IDX = 0

# Minimum number of non-subset subcircuits/edge variants to select
# Ensures structural diversity - at least this many will be independent
MIN_NON_SUBSET = 2

# Test gate configurations:
#   0: ["XOR"]                   - single 2-input gate (fastest)
#   1: ["OR", "AND"]             - two 2-input gates
#   2: ["XOR", "XOR"]            - duplicate gates
#   3: ["ID", "IMP"]             - identity gate test
#   4: ["ID", "MAJORITY"]        - 3-input gate test
#   5: ["XOR", "MAJORITY"]       - mixed 2-input and 3-input


def set_test_mode_global(val: bool, test_gates_idx: int = 0):
    global _FAST_TEST_MODE, _FAST_TEST_GATES_IDX
    _FAST_TEST_MODE = val
    _FAST_TEST_GATES_IDX = test_gates_idx


def get_default_train_n_samples():
    if _FAST_TEST_MODE:
        return 2**8
    return 2**14


def get_default_train_noise():
    if _FAST_TEST_MODE:
        return 0.00001
    return 0.2


def get_default_logic_gates():
    ALL_GATES = ["XOR"]
    if _FAST_TEST_MODE:
        if _FAST_TEST_GATES_IDX == 0:
            return ["XOR"]
        if _FAST_TEST_GATES_IDX == 1:
            return ["OR", "AND"]
        if _FAST_TEST_GATES_IDX == 2:
            return ["XOR", "XOR"]
        if _FAST_TEST_GATES_IDX == 3:
            return ["ID", "IMP"]
        if _FAST_TEST_GATES_IDX == 4:
            return ["ID", "MAJORITY"]
        if _FAST_TEST_GATES_IDX == 5:
            return ["XOR", "MAJORITY"]
    return ALL_GATES


def get_default_max_subcircuits_per_gate():
    if _FAST_TEST_MODE:
        return 1
    return 10


def get_default_max_edge_variations_per_subcircuits():
    if _FAST_TEST_MODE:
        return 1
    return 3


def get_default_epsilon():
    if _FAST_TEST_MODE:
        return 0.01
    return 0.8


def get_default_faith_n_samples():
    if _FAST_TEST_MODE:
        return 100
    return 10


def get_default_num_gates_per_run():
    if _FAST_TEST_MODE:
        return [1]
    return [1]


def get_default_activations():
    if _FAST_TEST_MODE:
        return ["tanh"]
    return ["tanh"]


###############
# CONFIGS
###############


@dataclass
class DataParams(SchemaClass):
    n_samples_train: int = field(default_factory=get_default_train_n_samples)
    n_samples_val: int = field(
        default_factory=lambda: get_default_train_n_samples() // 8
    )
    n_samples_test: int = field(
        default_factory=lambda: get_default_train_n_samples() // 8
    )
    noise_std: float = field(default_factory=get_default_train_noise)
    skewed_distribution: bool = False


@dataclass
class ModelParams(SchemaClass):
    logic_gates: list[str] = field(default_factory=lambda: get_default_logic_gates())
    width: int = 3
    depth: int = 2
    activation: str = "tanh"


@dataclass
class TrainParams(SchemaClass):
    learning_rate: float = 1e-2
    batch_size: int = field(default_factory=lambda: get_default_train_n_samples() // 8)
    epochs: int = 2000
    val_frequency: int = 20
    l1_lambda: float = -1.0


@dataclass
class IdentifiabilityConstraints(SchemaClass):
    epsilon: float = field(default_factory=get_default_epsilon)


@dataclass
class FaithfulnessConfig(SchemaClass):
    """Configuration for faithfulness analysis."""

    min_subcircuits_per_gate: int = 1
    max_subcircuits_per_gate: int = field(
        default_factory=get_default_max_subcircuits_per_gate
    )
    min_edge_variations_per_subcircuit: int = 1
    max_edge_variations_per_subcircuit: int = field(
        default_factory=get_default_max_edge_variations_per_subcircuits
    )
    n_interventions_per_patch: int = field(default_factory=get_default_faith_n_samples)

    # Skip flags for faithfulness pillars
    skip_observational: bool = False
    skip_interventional: bool = False
    skip_counterfactual: bool = False

    # Counterfactual & identifiability fixes
    counterfactual_pair_mode: str = "asymmetric"  # "asymmetric" | "asymmetric_rev" | "swap_closed"
    counterfactual_patching_mode: str = "edge"  # "edge" | "node"
    strict_margin: float = 1e-3  # Positive logit margin delta for StrictPerfect
    allow_bias_only_edges: bool = False  # Allow zero-indegree hidden neurons in edge enumeration
    zero_disconnected_biases: bool = False  # Zero hidden bias when all incoming edges are cut
    store_raw_samples: bool = True  # Store per-sample activation arrays for visualization
    max_exhaustive_edges: int = 10000  # Fallback to greedy ACDC pruning above this count

    def __post_init__(self):
        super().__post_init__()
        if self.min_subcircuits_per_gate < 1:
            raise ValueError("min_subcircuits_per_gate must be at least 1")
        if self.max_subcircuits_per_gate < 1:
            raise ValueError("max_subcircuits_per_gate must be at least 1")
        if self.min_edge_variations_per_subcircuit < 1:
            raise ValueError("min_edge_variations_per_subcircuit must be at least 1")
        if self.max_edge_variations_per_subcircuit < 1:
            raise ValueError("max_edge_variations_per_subcircuit must be at least 1")
        if self.n_interventions_per_patch < 1:
            raise ValueError("n_interventions_per_patch must be at least 1")
        if self.min_subcircuits_per_gate > self.max_subcircuits_per_gate:
            raise ValueError(
                "min_subcircuits_per_gate cannot exceed max_subcircuits_per_gate"
            )
        if (
            self.min_edge_variations_per_subcircuit
            > self.max_edge_variations_per_subcircuit
        ):
            raise ValueError(
                "min_edge_variations_per_subcircuit cannot exceed max_edge_variations_per_subcircuit"
            )


@dataclass
class TrialSetup(SchemaClass):
    seed: int = 0
    data_params: DataParams = field(default_factory=DataParams)
    model_params: ModelParams = field(default_factory=ModelParams)
    train_params: TrainParams = field(default_factory=TrainParams)
    constraints: IdentifiabilityConstraints = field(
        default_factory=IdentifiabilityConstraints
    )
    faithfulness_config: FaithfulnessConfig = field(default_factory=FaithfulnessConfig)

    def __str__(self) -> str:
        setup_dict = asdict(self)
        setup_dict["trial_id"] = self.get_id()
        return json.dumps(setup_dict, indent=4)

    def __post_init__(self):
        super().__post_init__()
        for f in fields(self):
            val = getattr(self, f.name)
            setattr(self, f.name, copy.deepcopy(val))


@dataclass
class ExperimentConfig(SchemaClass):
    logger: Optional[Any] = None
    debug: bool = False
    device: str = "cpu"

    base_trial: TrialSetup = field(default_factory=TrialSetup)

    # Sweep over activations/learning_rates only

    activations: list[str] = field(default_factory=get_default_activations)
    learning_rates: list[float] = field(
        default_factory=lambda: [TrainParams().learning_rate]
    )

    target_logic_gates: list[str] = field(
        default_factory=lambda: [*ModelParams().logic_gates]
    )

    # None = use all gates from target_logic_gates
    num_gates_per_run: int | list[int] | None = field(
        default_factory=lambda: get_default_num_gates_per_run()
    )

    num_runs: int = 1

    # If total trials > this threshold, use iterative mode (save after each trial)
    # Set to 0 to always use iterative mode, or a large number to always use monolith
    max_num_trials_in_monolith: int = 0

    def __str__(self) -> str:
        setup_dict = asdict(self)
        setup_dict["experiment_id"] = self.get_id()
        return json.dumps(setup_dict, indent=4)


@dataclass
class TrialSetting:
    """Configuration for a single trial within an experiment.

    Contains everything needed to run a trial:
    - setup: Trial configuration (seed, params, constraints)
    - gate_indices: Which columns from master data to use for this trial's gates
    - max_input_size: Experiment-wide max input size (must match precomputed circuits)
    - config: Reference to experiment config
    - subcircuits: Pre-computed subcircuits for this architecture
    - subcircuit_structures: Pre-computed structures for analysis
    """

    setup: TrialSetup
    gate_indices: list[int]  # Indices into master data's y columns
    max_input_size: int  # Experiment-wide max input size (max across all gates)
    config: ExperimentConfig
    subcircuits: list
    subcircuit_structures: list
