"""Termination terms for impact velocity safety."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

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
