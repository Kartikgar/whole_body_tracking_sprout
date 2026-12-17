"""Termination terms for impact velocity and workspace safety."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.tasks.tracking.mdp.commands import MotionCommand

from ..sensors import ImpactMonitorSensor

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def unsafe_impact_velocity(
    env: ManagerBasedRlEnv,
    sensor_name: str = "human_impact",
    threshold: float = 0.7,
) -> torch.Tensor:
    """Terminate when any robot-to-free-body impact normal velocity exceeds ``threshold`` (m/s)."""
    sensor: ImpactMonitorSensor = env.scene[sensor_name]
    assert sensor.data.step_max_impact_vel is not None
    return sensor.data.step_max_impact_vel > threshold


def bad_body_global_pos(
    env: ManagerBasedRlEnv,
    command_name: str = "motion",
    body_name: str = "pelvis_link",
    threshold: float | None = 0.20,
) -> torch.Tensor:
    """Terminate when ``body_name`` moves farther than ``threshold`` (m) from its global reference position."""
    if threshold is None or threshold <= 0.0:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    body_idx = command.cfg.body_names.index(body_name)
    error = torch.norm(
        command.body_pos_w[:, body_idx] - command.robot_body_pos_w[:, body_idx],
        dim=-1,
    )
    return error > threshold
