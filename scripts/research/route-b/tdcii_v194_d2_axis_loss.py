"""Fixed-frame axis projection loss for the v1.9.4 D2 development check."""

from __future__ import annotations

import math

import torch


def axis_weights(target: torch.Tensor, scale_squared_floor: float) -> torch.Tensor:
    """Freeze inverse squared projection scales, with a floor near zero signal."""
    if not math.isfinite(scale_squared_floor) or scale_squared_floor <= 0:
        raise ValueError("Axis scale floor must be positive")
    if not torch.is_floating_point(target) or not torch.isfinite(target).all():
        raise ValueError("Axis projection targets must be finite and real")
    return torch.reciprocal(torch.clamp(target.detach().square(), min=scale_squared_floor))


def axis_projection_loss(
    masses: torch.Tensor, target: torch.Tensor, gram: torch.Tensor, weights: torch.Tensor,
) -> torch.Tensor:
    """Return the mean weighted residual over observations and the fixed axes.

    The last dimension of masses and target enumerates group then axis. The
    Gram is the fourth power of the common direction inner products, including
    both cross-group blocks. Targets and scales are treated as fixed labels.
    """
    if masses.ndim not in (1, 2) or not masses.numel():
        raise ValueError("Expected axis masses as a vector or an observation-by-axis matrix")
    width = masses.shape[-1]
    if target.shape != masses.shape or weights.shape != masses.shape or gram.shape != (width, width):
        raise ValueError("Axis masses, projections, scales or Gram have mismatched dimensions")
    if any(v.dtype != masses.dtype or v.device != masses.device for v in (target, gram, weights)):
        raise ValueError("Axis inputs must use the same floating dtype and device")
    if not torch.is_floating_point(masses) or not all(
        torch.isfinite(v).all() for v in (masses, target, gram, weights)
    ):
        raise ValueError("Axis supervision requires finite real values")
    if not (weights > 0).all():
        raise ValueError("Axis weights must be positive")
    residual = masses @ gram.detach() - target.detach()
    return (weights.detach() * residual.square()).mean()
