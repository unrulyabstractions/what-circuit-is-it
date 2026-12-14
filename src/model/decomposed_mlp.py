"""DecomposedMLP - wrapper for VPD parameter-decomposition results."""

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from .mlp import MLP


class DecomposedMLP(nn.Module):
    """Holds the result of a VPD decomposition of an MLP.

    Wraps a `VPDComponentModel` (src/spd/vpd_core.py) and provides save/load.
    The component model exposes `components` (name -> ComponentLinear with
    `.C`, `.V [d_in, C]`, `.U [C, d_out]`, `.weight`, `.bias`),
    `calc_causal_importances`, and a cached target-mode forward.
    """

    def __init__(
        self,
        component_model=None,
        target_model: "MLP" = None,
        eval_metrics: dict | None = None,
    ):
        super().__init__()
        self.component_model = component_model  # VPDComponentModel after training
        self.target_model = target_model  # Original MLP that was decomposed
        self.eval_metrics = eval_metrics or {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Target-mode forward pass through the decomposed model."""
        assert self.component_model is not None, "No component model available"
        return self.component_model(x)

    def get_n_components(self) -> int:
        """Return number of components per layer."""
        assert self.component_model is not None
        first_component = next(iter(self.component_model.components.values()))
        return first_component.C

    def save(self, path: str):
        """Save decomposed model to file."""
        assert self.component_model is not None
        assert self.target_model is not None

        torch.save(
            {
                "component_model_state": self.component_model.state_dict(),
                "target_model_state": self.target_model.state_dict(),
                "c_per_module": self.component_model.c_per_module,
                "ci_hidden_dims": self.component_model.ci_hidden_dims,
                "leaky_alpha": self.component_model.leaky_alpha,
                "eval_metrics": self.eval_metrics,
            },
            path,
        )

    @classmethod
    def load(cls, path: str, target_model: "MLP", device: str = "cpu"):
        """Load decomposed model from file.

        Args:
            path: Path to saved decomposed model
            target_model: Pre-loaded target model (required)
            device: Device to load model to
        """
        import copy

        from src.spd.vpd_core import VPDComponentModel

        data = torch.load(path, map_location=device, weights_only=False)

        target_model.load_state_dict(data["target_model_state"])
        target_model.to(device)
        target_model.requires_grad_(False)

        # VPDComponentModel installs ComponentLinears in place; give it a copy
        # so the caller's target model stays intact.
        model_copy = copy.deepcopy(target_model)
        component_model = VPDComponentModel(
            target_model=model_copy,
            c_per_module=data["c_per_module"],
            ci_hidden_dims=data["ci_hidden_dims"],
            leaky_alpha=data["leaky_alpha"],
        )
        component_model.load_state_dict(data["component_model_state"])
        component_model.to(device)

        return cls(
            component_model=component_model,
            target_model=target_model,
            eval_metrics=data.get("eval_metrics", {}),
        )
