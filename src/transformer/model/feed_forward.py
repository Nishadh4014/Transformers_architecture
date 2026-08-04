"""Position-wise feed-forward network (Vaswani et al., 2017, §3.3)."""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor

_ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
}


class PositionWiseFeedForward(nn.Module):
    """Two linear transformations with an activation in between.

    ``FFN(x) = W2 · act(W1 · x + b1) + b2``

    Applied identically and independently to every position.

    Args:
        d_model: Input/output dimension.
        d_ff: Inner (expanded) dimension, typically ``4 * d_model``.
        dropout: Dropout applied after the activation.
        activation: One of ``relu`` (paper default), ``gelu`` or ``silu``.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        if activation not in _ACTIVATIONS:
            raise ValueError(
                f"Unknown activation {activation!r}; choose from {sorted(_ACTIVATIONS)}"
            )

        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.activation = _ACTIVATIONS[activation]()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.dropout(self.activation(self.fc1(x))))
