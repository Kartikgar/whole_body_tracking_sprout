"""Reward terms for the residual safety policy."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def residual_action_l2_norm(env: ManagerBasedRlEnv, eps: float = 1e-6) -> torch.Tensor:
    """Smooth L2 norm of the residual policy action vector: sqrt(||a_res||_2^2 + eps)."""
    return torch.sqrt(torch.sum(torch.square(env.action_manager.action), dim=-1) + eps)


def residual_action_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Squared L2 norm of the residual policy action vector: ||a_res||_2^2."""
    return torch.sum(torch.square(env.action_manager.action), dim=-1)
