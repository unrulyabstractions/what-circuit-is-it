"""Parameter decomposition entry point: applies VPD to trained MLPs.

VPD (adVersarial Parameter Decomposition) decomposes model weights into rank-1
components using causal-importance masking trained against stochastic AND
adversarially-chosen ablations. The engine is `src/spd/vpd_core.py`, a torch
port of goodfire-ai/param-decomp's nano reference implementation adapted to
tiny MLPs (replaces the previous SPD engine from the goodfire `spd` submodule).
"""

import torch

from src.model import DecomposedMLP, MLP

from .types import VPDConfig
from .vpd_core import decompose_mlp_vpd


def decompose_mlp(
    x: torch.Tensor,
    y: torch.Tensor,
    target_model: MLP,
    device: str,
    spd_config: VPDConfig,
) -> DecomposedMLP:
    """Decompose an MLP with VPD.

    Args:
        x: Input data tensor (the decomposition trains on these inputs;
           targets are the frozen model's own outputs)
        y: Unused (kept for call-site compatibility; VPD reconstructs the
           target model's outputs, not the data labels)
        target_model: The MLP to decompose (deep-copied internally, not mutated)
        device: Device to run on
        spd_config: VPD hyperparameters

    Returns:
        DecomposedMLP wrapping the trained VPDComponentModel
    """
    component_model, eval_metrics = decompose_mlp_vpd(
        x=x,
        target_model=target_model,
        device=device,
        cfg=spd_config,
    )
    return DecomposedMLP(
        component_model=component_model,
        target_model=target_model,
        eval_metrics=eval_metrics,
    )
