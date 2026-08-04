"""Learning-rate schedules."""

from __future__ import annotations

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def noam_lambda(d_model: int, warmup_steps: int):
    r"""The schedule from Vaswani et al., 2017, §5.3.

    .. math::
        lrate = d_{model}^{-0.5} \cdot \min(step^{-0.5},\; step \cdot warmup^{-1.5})

    Linear warmup followed by inverse-square-root decay. Returned as a
    multiplier so it composes with ``LambdaLR``.
    """

    def fn(step: int) -> float:
        step = max(step, 1)
        return (d_model ** -0.5) * min(step ** -0.5, step * warmup_steps ** -1.5)

    return fn


def build_scheduler(
    optimizer: Optimizer,
    name: str,
    d_model: int,
    warmup_steps: int,
) -> LambdaLR | None:
    """Create a scheduler by name (``noam`` or ``none``)."""
    if name in {"none", None}:
        return None
    if name == "noam":
        return LambdaLR(optimizer, lr_lambda=noam_lambda(d_model, warmup_steps))
    raise ValueError(f"Unknown scheduler {name!r}; expected 'noam' or 'none'")
