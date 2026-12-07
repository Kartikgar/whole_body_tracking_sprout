"""Observation terms for residual safety policies and Safety Bellman Critics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Literal

import torch

from mjlab.entity import Entity
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    subtract_frame_transforms,
)
from mjlab.utils.noise.noise_cfg import NoiseCfg

from ..human_proxy import HUMAN_PROXY_HALF_EXTENTS
from ..sensors import ImpactMonitorSensor
from .actions import ResidualJointPositionAction

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _body_index(entity: Entity, body_name: str, cache_attr: str) -> int:
    cache: dict[str, int] | None = getattr(entity, cache_attr, None)
    if cache is None:
        cache = {}
        setattr(entity, cache_attr, cache)
    idx = cache.get(body_name)
    if idx is None:
        idx = entity.body_names.index(body_name)
        cache[body_name] = idx
    return idx


def _proxy_body_index(entity: Entity, body_name: str = "human_proxy") -> int | None:
    body_names = getattr(entity, "body_names", None)
    if body_names is None:
        return None
    if body_name in body_names:
        return _body_index(entity, body_name, "_safety_body_idx_cache")
    if len(body_names) > 0:
        return len(body_names) - 1
    return None


def _free_body_pose_w(
    entity: Entity, body_name: str = "human_proxy"
) -> tuple[torch.Tensor, torch.Tensor]:
    idx = _proxy_body_index(entity, body_name=body_name)
    if idx is not None:
        return entity.data.body_link_pos_w[:, idx], entity.data.body_link_quat_w[:, idx]
    return entity.data.root_link_pos_w, entity.data.root_link_quat_w


def _free_body_vel_w(
    entity: Entity, body_name: str = "human_proxy"
) -> tuple[torch.Tensor, torch.Tensor]:
    idx = _proxy_body_index(entity, body_name=body_name)
    if idx is not None:
        return entity.data.body_link_lin_vel_w[:, idx], entity.data.body_link_ang_vel_w[:, idx]
    return entity.data.root_link_lin_vel_w, entity.data.root_link_ang_vel_w


def last_total_action(env: ManagerBasedRlEnv, action_name: str = "joint_pos") -> torch.Tensor:
    """Combined base + residual action from the previous step (in base action units)."""
    term = env.action_manager.get_term(action_name)
    assert isinstance(term, ResidualJointPositionAction)
    return term.last_total_action


def last_residual_action(env: ManagerBasedRlEnv, action_name: str = "joint_pos") -> torch.Tensor:
    """Raw residual action from the previous step."""
    term = env.action_manager.get_term(action_name)
    assert isinstance(term, ResidualJointPositionAction)
    return term.last_residual_action


def free_body_pos_b(
    env: ManagerBasedRlEnv,
    entity_name: str = "human_proxy",
    robot_name: str = "robot",
    anchor_body_name: str = "torso_link",
) -> torch.Tensor:
    """Free-body position expressed in the robot anchor body's frame."""
    robot: Entity = env.scene[robot_name]
    human: Entity = env.scene[entity_name]
    anchor_idx = _body_index(robot, anchor_body_name, "_safety_body_idx_cache")

    anchor_pos_w = robot.data.body_link_pos_w[:, anchor_idx]
    anchor_quat_w = robot.data.body_link_quat_w[:, anchor_idx]
    human_pos_w, human_quat_w = _free_body_pose_w(human)
    pos_b, _ = subtract_frame_transforms(
        anchor_pos_w,
        anchor_quat_w,
        human_pos_w,
        human_quat_w,
    )
    return pos_b


def free_body_ori_b(
    env: ManagerBasedRlEnv,
    entity_name: str = "human_proxy",
    robot_name: str = "robot",
    anchor_body_name: str = "torso_link",
) -> torch.Tensor:
    """Free-body orientation (6D rotation matrix columns) in the robot anchor body's frame."""
    robot: Entity = env.scene[robot_name]
    human: Entity = env.scene[entity_name]
    anchor_idx = _body_index(robot, anchor_body_name, "_safety_body_idx_cache")

    anchor_pos_w = robot.data.body_link_pos_w[:, anchor_idx]
    anchor_quat_w = robot.data.body_link_quat_w[:, anchor_idx]
    human_pos_w, human_quat_w = _free_body_pose_w(human)
    _, ori_b = subtract_frame_transforms(
        anchor_pos_w,
        anchor_quat_w,
        human_pos_w,
        human_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    return mat[..., :2].reshape(env.num_envs, -1)


def free_body_lin_vel_b(
    env: ManagerBasedRlEnv,
    entity_name: str = "human_proxy",
    robot_name: str = "robot",
    anchor_body_name: str = "torso_link",
) -> torch.Tensor:
    """Free-body linear velocity relative to the robot anchor body, in the anchor frame."""
    robot: Entity = env.scene[robot_name]
    human: Entity = env.scene[entity_name]
    anchor_idx = _body_index(robot, anchor_body_name, "_safety_body_idx_cache")

    anchor_quat_w = robot.data.body_link_quat_w[:, anchor_idx]
    anchor_lin_vel_w = robot.data.body_link_lin_vel_w[:, anchor_idx]
    human_lin_vel_w, _ = _free_body_vel_w(human)
    rel_vel_w = human_lin_vel_w - anchor_lin_vel_w
    return quat_apply_inverse(anchor_quat_w, rel_vel_w)


def free_body_ang_vel_b(
    env: ManagerBasedRlEnv,
    entity_name: str = "human_proxy",
    robot_name: str = "robot",
    anchor_body_name: str = "torso_link",
) -> torch.Tensor:
    """Free-body angular velocity expressed in the robot anchor body's frame."""
    robot: Entity = env.scene[robot_name]
    human: Entity = env.scene[entity_name]
    anchor_idx = _body_index(robot, anchor_body_name, "_safety_body_idx_cache")

    anchor_quat_w = robot.data.body_link_quat_w[:, anchor_idx]
    _, human_ang_vel_w = _free_body_vel_w(human)
    return quat_apply_inverse(anchor_quat_w, human_ang_vel_w)


def body_to_free_body_pos_b(
    env: ManagerBasedRlEnv,
    body_name: str = "right_gripper_lower_link",
    entity_name: str = "human_proxy",
    robot_name: str = "robot",
    anchor_body_name: str = "torso_link",
) -> torch.Tensor:
    """Vector from a robot link (e.g., punching hand) to the free body in the anchor frame."""
    robot: Entity = env.scene[robot_name]
    human: Entity = env.scene[entity_name]
    anchor_idx = _body_index(robot, anchor_body_name, "_safety_body_idx_cache")
    body_idx = _body_index(robot, body_name, "_safety_body_idx_cache")

    anchor_quat_w = robot.data.body_link_quat_w[:, anchor_idx]
    body_pos_w = robot.data.body_link_pos_w[:, body_idx]
    human_pos_w, _ = _free_body_pose_w(human)
    diff_w = human_pos_w - body_pos_w
    return quat_apply_inverse(anchor_quat_w, diff_w)


def body_to_free_body_vel_b(
    env: ManagerBasedRlEnv,
    body_name: str = "right_gripper_lower_link",
    entity_name: str = "human_proxy",
    robot_name: str = "robot",
    anchor_body_name: str = "torso_link",
) -> torch.Tensor:
    """Relative linear velocity (robot link minus free body) expressed in the anchor frame."""
    robot: Entity = env.scene[robot_name]
    human: Entity = env.scene[entity_name]
    anchor_idx = _body_index(robot, anchor_body_name, "_safety_body_idx_cache")
    body_idx = _body_index(robot, body_name, "_safety_body_idx_cache")

    anchor_quat_w = robot.data.body_link_quat_w[:, anchor_idx]
    body_lin_vel_w = robot.data.body_link_lin_vel_w[:, body_idx]
    human_lin_vel_w, _ = _free_body_vel_w(human)
    rel_vel_w = body_lin_vel_w - human_lin_vel_w
    return quat_apply_inverse(anchor_quat_w, rel_vel_w)


def impact_contact_force_norm(env: ManagerBasedRlEnv, sensor_name: str = "human_impact") -> torch.Tensor:
    """Peak contact force magnitude (N) recorded during the previous policy step."""
    sensor: ImpactMonitorSensor = env.scene[sensor_name]
    assert sensor.data.step_max_contact_force is not None
    return sensor.data.step_max_contact_force.unsqueeze(-1)


@dataclass
class SignedUniformScaleNoiseCfg(NoiseCfg):
    """Per-element multiplicative noise scaling each component by ``1 ± U(min_mag, max_mag)``."""

    min_mag: float = 0.10
    max_mag: float = 0.22
    operation: Literal["add", "scale", "abs"] = "scale"

    def __post_init__(self) -> None:
        if self.min_mag < 0.0 or self.max_mag < self.min_mag:
            raise ValueError(
                f"Expected 0 <= min_mag <= max_mag, got min_mag={self.min_mag}, max_mag={self.max_mag}."
            )
        if self.operation != "scale":
            raise ValueError(
                f"SignedUniformScaleNoiseCfg only supports operation='scale', got {self.operation!r}."
            )

    def apply(self, data: torch.Tensor) -> torch.Tensor:
        mag = torch.rand_like(data) * (self.max_mag - self.min_mag) + self.min_mag
        sign = torch.randint(0, 2, data.shape, device=data.device, dtype=data.dtype) * 2.0 - 1.0
        return data * (1.0 + sign * mag)


def _box_sample_points_local(
    half_extents: tuple[float, float, float], device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Center `(0,0,0)` plus the 8 corners `(±hx, ±hy, ±hz)` of the free-body box in its local frame."""
    hx, hy, hz = half_extents
    pts = [(0.0, 0.0, 0.0)]
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                pts.append((sx * hx, sy * hy, sz * hz))
    return torch.tensor(pts, device=device, dtype=dtype)


def free_body_in_fov(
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
    """Boolean mask [N] indicating whether the box center or any of its 8 corners lies inside the camera frustum."""
    robot: Entity = env.scene[robot_name]
    human: Entity = env.scene[entity_name]
    cam_idx = _body_index(robot, camera_body_name, "_safety_body_idx_cache")

    cam_pos_w = robot.data.body_link_pos_w[:, cam_idx]
    cam_quat_w = robot.data.body_link_quat_w[:, cam_idx]
    human_pos_w, human_quat_w = _free_body_pose_w(human)

    n = human_pos_w.shape[0]
    pts_local = _box_sample_points_local(half_extents, device=human_pos_w.device, dtype=human_pos_w.dtype)
    num_pts = pts_local.shape[0]

    q_h = human_quat_w[:, None, :].expand(-1, num_pts, -1).reshape(-1, 4)
    p_loc = pts_local[None, :, :].expand(n, -1, -1).reshape(-1, 3)
    pts_w = human_pos_w[:, None, :] + quat_apply(q_h, p_loc).reshape(n, num_pts, 3)

    rel_w = (pts_w - cam_pos_w[:, None, :]).reshape(-1, 3)
    q_c = cam_quat_w[:, None, :].expand(-1, num_pts, -1).reshape(-1, 4)
    pts_cam = quat_apply_inverse(q_c, rel_w).reshape(n, num_pts, 3)

    tan_h = math.tan(math.radians(hfov_deg * 0.5))
    tan_v = math.tan(math.radians(vfov_deg * 0.5))
    x = pts_cam[..., 0]
    y = pts_cam[..., 1]
    z = pts_cam[..., 2]
    pt_vis = (x >= min_range) & (x <= max_range) & (y.abs() <= x * tan_h) & (z.abs() <= x * tan_v)
    return pt_vis.any(dim=-1)


def free_body_pos_b_fov(
    env: ManagerBasedRlEnv,
    entity_name: str = "human_proxy",
    robot_name: str = "robot",
    anchor_body_name: str = "torso_link",
    camera_body_name: str = "zed_camera_link",
    hfov_deg: float = 110.0,
    vfov_deg: float = 70.0,
    min_range: float = 0.1,
    max_range: float = 3.0,
    half_extents: tuple[float, float, float] = HUMAN_PROXY_HALF_EXTENTS,
) -> torch.Tensor:
    """FOV-gated free-body position in the robot anchor frame (zeros when outside FOV)."""
    pos_b = free_body_pos_b(
        env, entity_name=entity_name, robot_name=robot_name, anchor_body_name=anchor_body_name
    )
    vis = free_body_in_fov(
        env,
        entity_name=entity_name,
        robot_name=robot_name,
        camera_body_name=camera_body_name,
        hfov_deg=hfov_deg,
        vfov_deg=vfov_deg,
        min_range=min_range,
        max_range=max_range,
        half_extents=half_extents,
    )
    return torch.where(vis.unsqueeze(-1), pos_b, torch.zeros_like(pos_b))


def free_body_ori_b_fov(
    env: ManagerBasedRlEnv,
    entity_name: str = "human_proxy",
    robot_name: str = "robot",
    anchor_body_name: str = "torso_link",
    camera_body_name: str = "zed_camera_link",
    hfov_deg: float = 110.0,
    vfov_deg: float = 70.0,
    min_range: float = 0.1,
    max_range: float = 3.0,
    half_extents: tuple[float, float, float] = HUMAN_PROXY_HALF_EXTENTS,
) -> torch.Tensor:
    """FOV-gated free-body 6D orientation in the robot anchor frame (zeros when outside FOV)."""
    ori_b = free_body_ori_b(
        env, entity_name=entity_name, robot_name=robot_name, anchor_body_name=anchor_body_name
    )
    vis = free_body_in_fov(
        env,
        entity_name=entity_name,
        robot_name=robot_name,
        camera_body_name=camera_body_name,
        hfov_deg=hfov_deg,
        vfov_deg=vfov_deg,
        min_range=min_range,
        max_range=max_range,
        half_extents=half_extents,
    )
    return torch.where(vis.unsqueeze(-1), ori_b, torch.zeros_like(ori_b))


def free_body_visible_fov(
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
    """Binary visibility flag [N, 1] (`1.0` inside camera frustum, `0.0` outside)."""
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
    ).to(dtype=torch.float32).unsqueeze(-1)
