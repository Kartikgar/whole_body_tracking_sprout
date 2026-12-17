"""Reward terms for the residual safety policy."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _get_residual_action(env: ManagerBasedRlEnv, action_name: str = "joint_pos") -> torch.Tensor:
    action_manager = env.action_manager
    if hasattr(action_manager, "get_term"):
        return action_manager.get_term(action_name).raw_action
    return action_manager.action


def residual_action_l2_norm(
    env: ManagerBasedRlEnv, eps: float = 1e-6, action_name: str = "joint_pos"
) -> torch.Tensor:
    """Smooth L2 norm of the residual policy action vector: sqrt(||a_res||_2^2 + eps)."""
    a_res = _get_residual_action(env, action_name=action_name)
    return torch.sqrt(torch.sum(torch.square(a_res), dim=-1) + eps)


def residual_action_l2(env: ManagerBasedRlEnv, action_name: str = "joint_pos") -> torch.Tensor:
    """Squared L2 norm of the residual policy action vector: ||a_res||_2^2."""
    a_res = _get_residual_action(env, action_name=action_name)
    return torch.sum(torch.square(a_res), dim=-1)
