"""LoRA adapters on the camera head and the relative pose head of VGGT-μ; everything else is frozen."""

import math

import torch
import torch.nn as nn
from torch.nn.utils import parametrize
from vggtmu import VGGTMu


class LoRA(nn.Module):
    """weight + alpha / rank * B @ A, with B = 0 at the start.

    A parametrization of the weight, so it also covers upstream's LinearKMaskedBias and merges without a trace.
    """

    def __init__(self, weight: torch.Tensor, rank: int, alpha: float) -> None:
        super().__init__()
        outputs, inputs = weight.shape
        rank = min(rank, outputs, inputs)  # the output layers have as few as 1 output
        self.scaling = alpha / rank
        self.A = nn.Parameter(weight.new_empty(rank, inputs))
        self.B = nn.Parameter(weight.new_zeros(outputs, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return weight + self.scaling * self.B @ self.A


def head_linears(model: VGGTMu) -> list[nn.Linear]:
    return [m for head in (model.camera_head, model.rel_head) for m in head.modules() if isinstance(m, nn.Linear)]


def add_adapters(model: VGGTMu, rank: int, alpha: float) -> None:
    model.requires_grad_(False)
    for linear in head_linears(model):
        parametrize.register_parametrization(linear, "weight", LoRA(linear.weight, rank, alpha))


def adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """The adapters of a VGGTMu, or of its AveragedModel with the update count; load with ``load_adapter_state``."""
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    return {k: v for k, v in model.state_dict().items() if k in trainable or k == "n_averaged"}


def load_adapter_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    if state.keys() != adapter_state(model).keys():
        raise ValueError("The checkpoint's adapters do not match the model's")
    model.load_state_dict(state, strict=False)


@torch.no_grad()
def merged_state(model: VGGTMu) -> dict[str, torch.Tensor]:
    """Plain VGGT-μ weights with the adapters merged in, for ``VGGTMu.from_pretrained(path)``.

    Not with remove_parametrizations on a copy: a deep copy shares the parametrized classes, so it breaks the original.
    """
    state = {k: v for k, v in model.state_dict().items() if ".parametrizations." not in k}
    for name, module in model.named_modules():
        if parametrize.is_parametrized(module, "weight"):
            state[f"{name}.weight"] = module.weight
    return state
