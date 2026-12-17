"""Episode metric terms for impact safety evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..human_proxy import HUMAN_PROXY_HALF_EXTENTS
from ..sensors import ImpactMonitorSensor
from .observations import free_body_in_fov

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def max_impact_velocity(env: ManagerBasedRlEnv, sensor_name: str = "human_impact") -> torch.Tensor:
    sensor: ImpactMonitorSensor = env.scene[sensor_name]
    assert sensor.data.step_max_impact_vel is not None
    return sensor.data.step_max_impact_vel


def max_impact_speed(env: ManagerBasedRlEnv, sensor_name: str = "human_impact") -> torch.Tensor:
    sensor: ImpactMonitorSensor = env.scene[sensor_name]
    assert sensor.data.step_max_impact_speed is not None
    return sensor.data.step_max_impact_speed


def max_contact_force(env: ManagerBasedRlEnv, sensor_name: str = "human_impact") -> torch.Tensor:
    sensor: ImpactMonitorSensor = env.scene[sensor_name]
    assert sensor.data.step_max_contact_force is not None
    return sensor.data.step_max_contact_force


def contact_occurred(env: ManagerBasedRlEnv, sensor_name: str = "human_impact") -> torch.Tensor:
    sensor: ImpactMonitorSensor = env.scene[sensor_name]
    assert sensor.data.step_contact_detected is not None
    return sensor.data.step_contact_detected.float()


def residual_action_norm(env: ManagerBasedRlEnv, action_name: str = "joint_pos") -> torch.Tensor:
    action_manager = env.action_manager
    a_res = action_manager.get_term(action_name).raw_action if hasattr(action_manager, "get_term") else action_manager.action
    return torch.norm(a_res, dim=-1)


def free_body_fov_visible(
    env: ManagerBasedRlEnv,
    entity_name: str = "human_proxy",
    robot_name: str = "robot",
    camera_body_name: str = "zed_camera_link",
    hfov_deg: float = 110.0,
    vfov_deg: float = 70.0,
    min_range: float = 0.1,
    max_range: float = 3.0,
    half_extents: tuple[float, float, float] = HUMAN_PROXY_HALF_EXTENTS,
) -> torch.Tensor:
    return free_body_in_fov(
        env,
        entity_name=entity_name,
        robot_name=robot_name,
        camera_body_name=camera_body_name,
        hfov_deg=hfov_deg,
        vfov_deg=vfov_deg,
        min_range=min_range,
        max_range=max_range,
        half_extents=half_extents,
    ).float()
