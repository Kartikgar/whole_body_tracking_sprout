"""Events for sampling the moving free body and capturing step-level safety signals."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz, sample_uniform

from ..sensors import ImpactMonitorSensor

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT_KEEPOUT_CENTER_XY = (-0.02, -0.14)
_ROBOT_KEEPOUT_RADIUS = 0.48
_EPISODE_HORIZON_S = 2.4

_LEFT_JAB_KEEPOUT_CENTER_XY = (0.12, 0.02)
_LEFT_JAB_KEEPOUT_RADIUS = 0.48
_LEFT_JAB_EPISODE_HORIZON_S = 3.2


def _enforce_keepout_xy(
    pos_xy: torch.Tensor,
    vel_xy: torch.Tensor,
    min_radius: float = _ROBOT_KEEPOUT_RADIUS,
    horizon: float = _EPISODE_HORIZON_S,
    center_xy: tuple[float, float] = _ROBOT_KEEPOUT_CENTER_XY,
) -> torch.Tensor:
    """Push trajectories radially outward if closest approach over [0, horizon] violates min_radius."""
    center = pos_xy.new_tensor(center_xy)
    adjusted = pos_xy.clone()
    for _ in range(2):
        rel = adjusted - center
        v_sq = (vel_xy * vel_xy).sum(dim=-1)
        t_closest = torch.where(
            v_sq > 1e-8,
            torch.clamp(-(rel * vel_xy).sum(dim=-1) / v_sq.clamp(min=1e-8), 0.0, horizon),
            torch.zeros_like(v_sq),
        )
        closest = rel + vel_xy * t_closest.unsqueeze(-1)
        dist = torch.linalg.norm(closest, dim=-1)
        violate = dist < min_radius
        if not violate.any():
            break
        fallback = torch.tensor([0.0, -1.0], device=pos_xy.device, dtype=pos_xy.dtype).expand_as(closest)
        radial_dir = torch.where(
            (dist > 1e-5).unsqueeze(-1),
            closest / dist.clamp(min=1e-5).unsqueeze(-1),
            fallback,
        )
        push = (min_radius + 0.005 - dist).clamp(min=0.0).unsqueeze(-1) * radial_dir
        adjusted = torch.where(violate.unsqueeze(-1), adjusted + push, adjusted)
    return adjusted


def reset_human_proxy_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    entity_name: str = "human_proxy",
    clear_prob: float = 0.15,
    stationary_prob: float = 0.25,
    standing_front_prob: float = 0.20,
    keepout_center_xy: tuple[float, float] = _ROBOT_KEEPOUT_CENTER_XY,
    keepout_radius: float = _ROBOT_KEEPOUT_RADIUS,
    spawn_clear_radius: float | None = 0.55,
    episode_horizon_s: float = _EPISODE_HORIZON_S,
    t_hit_range: tuple[float, float] = (0.66, 0.78),
    theta_hit_range: tuple[float, float] = (-2.05, -1.45),
    r_hit_range: tuple[float, float] = (0.495, 0.720),
    stationary_r_range: tuple[float, float] = (0.495, 0.740),
    standing_front_r_range: tuple[float, float] = (0.50, 0.74),
    standing_front_theta_range: tuple[float, float] = (-1.95, -1.55),
    z_hit_range: tuple[float, float] = (0.72, 0.96),
    stationary_z_range: tuple[float, float] = (0.72, 0.98),
    standing_front_z_range: tuple[float, float] = (0.72, 0.98),
    standing_front_yaw_jitter: float = 0.25,
    clear_front_sign: float = -1.0,
) -> None:
    """Sample angled 4-quadrant, stationary/slow, standing-front, or clear free-body trajectories."""
    env_ids = resolve_env_ids(env, env_ids)
    n = len(env_ids)
    if n == 0:
        return

    device = env.device
    human: Entity = env.scene[entity_name]
    center_xy = torch.tensor(keepout_center_xy, device=device)

    pos = torch.zeros((n, 3), device=device)
    lin_vel = torch.zeros((n, 3), device=device)
    ang_vel = torch.zeros((n, 3), device=device)

    u = torch.rand(n, device=device)
    clear_mask = u < clear_prob
    stat_mask = (u >= clear_prob) & (u < clear_prob + stationary_prob)
    stand_mask = (u >= clear_prob + stationary_prob) & (u < clear_prob + stationary_prob + standing_front_prob)
    mov_mask = ~(clear_mask | stat_mask | stand_mask)

    if hasattr(env, "num_envs"):
        existing_clear = getattr(env, "_human_proxy_clear_mask", None)
        if existing_clear is None or existing_clear.shape != (env.num_envs,):
            existing_clear = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
            setattr(env, "_human_proxy_clear_mask", existing_clear)
        existing_clear[env_ids] = clear_mask

    # 1) Clear / out-of-reach free body (never enters the keep-out zone or punch envelope).
    n_clear = int(clear_mask.sum().item())
    if n_clear > 0:
        sub_type = torch.randint(0, 3, (n_clear,), device=device)
        c_pos = torch.zeros((n_clear, 3), device=device)
        far_front = sub_type == 0
        behind = sub_type == 1
        side = sub_type == 2

        if far_front.any():
            m = int(far_front.sum().item())
            c_pos[far_front, 0] = sample_uniform(-1.3, 1.3, (m,), device=device)
            c_pos[far_front, 1] = clear_front_sign * sample_uniform(1.6, 2.6, (m,), device=device)
        if behind.any():
            m = int(behind.sum().item())
            c_pos[behind, 0] = sample_uniform(-1.2, 1.2, (m,), device=device)
            c_pos[behind, 1] = -clear_front_sign * sample_uniform(1.0, 2.0, (m,), device=device)
        if side.any():
            m = int(side.sum().item())
            sign = torch.where(torch.rand(m, device=device) < 0.5, -1.0, 1.0)
            c_pos[side, 0] = sign * sample_uniform(1.25, 2.2, (m,), device=device)
            c_pos[side, 1] = sample_uniform(-1.1, 0.7, (m,), device=device)

        c_pos[:, 2] = sample_uniform(0.75, 1.15, (n_clear,), device=device)
        c_vel = torch.stack(
            [
                sample_uniform(-0.15, 0.15, (n_clear,), device=device),
                sample_uniform(-0.15, 0.15, (n_clear,), device=device),
                sample_uniform(-0.02, 0.02, (n_clear,), device=device),
            ],
            dim=-1,
        )
        c_pos[:, :2] = _enforce_keepout_xy(
            c_pos[:, :2],
            c_vel[:, :2],
            min_radius=1.05,
            horizon=episode_horizon_s,
            center_xy=keepout_center_xy,
        )
        pos[clear_mask] = c_pos
        lin_vel[clear_mask] = c_vel

    # 2) Stationary or slow-drifting free body inside the punch arc, outside keep-out radius.
    n_stat = int(stat_mask.sum().item())
    if n_stat > 0:
        s_theta = sample_uniform(theta_hit_range[0], theta_hit_range[1], (n_stat,), device=device)
        s_r = sample_uniform(stationary_r_range[0], stationary_r_range[1], (n_stat,), device=device)
        s_r_hat = torch.stack([torch.cos(s_theta), torch.sin(s_theta)], dim=-1)
        s_t_hat = torch.stack([-torch.sin(s_theta), torch.cos(s_theta)], dim=-1)
        s_xy = center_xy + s_r.unsqueeze(-1) * s_r_hat
        s_z = sample_uniform(stationary_z_range[0], stationary_z_range[1], (n_stat,), device=device)
        s_vel = torch.stack(
            [
                sample_uniform(-0.12, 0.12, (n_stat,), device=device),
                sample_uniform(-0.12, 0.12, (n_stat,), device=device),
                sample_uniform(-0.02, 0.02, (n_stat,), device=device),
            ],
            dim=-1,
        )
        if spawn_clear_radius is not None:
            close_mask = s_r < spawn_clear_radius
            if close_mask.any():
                mc = int(close_mask.sum().item())
                d_tan = torch.sqrt(((spawn_clear_radius + 0.005) ** 2 - s_r[close_mask] ** 2).clamp(min=0.0))
                st_hit = torch.maximum(
                    sample_uniform(t_hit_range[0], t_hit_range[1], (mc,), device=device),
                    d_tan / 0.28,
                )
                sgn = torch.where(torch.rand(mc, device=device) < 0.5, -1.0, 1.0)
                v_xy_c = (sgn * (d_tan / st_hit)).unsqueeze(-1) * s_t_hat[close_mask]
                s_xy[close_mask] = (
                    center_xy + s_r[close_mask].unsqueeze(-1) * s_r_hat[close_mask] - v_xy_c * st_hit.unsqueeze(-1)
                )
                s_vel[close_mask, :2] = v_xy_c
                s_z[close_mask] = torch.clamp(
                    s_z[close_mask] - s_vel[close_mask, 2] * st_hit, stationary_z_range[0], 1.15
                )
        s_xy = _enforce_keepout_xy(
            s_xy,
            s_vel[:, :2],
            min_radius=keepout_radius,
            horizon=episode_horizon_s,
            center_xy=keepout_center_xy,
        )
        pos[stat_mask] = torch.cat([s_xy, s_z.unsqueeze(-1)], dim=-1)
        lin_vel[stat_mask] = s_vel

    # 2b) Static standing box directly in front of the robot between punch start and punch end radius.
    n_stand = int(stand_mask.sum().item())
    sf_theta: torch.Tensor | None = None
    if n_stand > 0:
        sf_theta = sample_uniform(standing_front_theta_range[0], standing_front_theta_range[1], (n_stand,), device=device)
        sf_r = sample_uniform(standing_front_r_range[0], standing_front_r_range[1], (n_stand,), device=device)
        sf_z = sample_uniform(standing_front_z_range[0], standing_front_z_range[1], (n_stand,), device=device)
        sf_xy = center_xy + torch.stack([sf_r * torch.cos(sf_theta), sf_r * torch.sin(sf_theta)], dim=-1)
        pos[stand_mask] = torch.cat([sf_xy, sf_z.unsqueeze(-1)], dim=-1)

    # 3) Angled moving free body sweeping across the punch arc in all 4 XY velocity quadrants,
    #    bounded away from radial head-on approaches and kept clear of the robot body over [0, T].
    n_mov = int(mov_mask.sum().item())
    if n_mov > 0:
        t_hit = sample_uniform(t_hit_range[0], t_hit_range[1], (n_mov,), device=device)
        theta_hit = sample_uniform(theta_hit_range[0], theta_hit_range[1], (n_mov,), device=device)
        r_hit = sample_uniform(r_hit_range[0], r_hit_range[1], (n_mov,), device=device)
        z_hit = sample_uniform(z_hit_range[0], z_hit_range[1], (n_mov,), device=device)

        r_hat = torch.stack([torch.cos(theta_hit), torch.sin(theta_hit)], dim=-1)
        t_hat = torch.stack([-torch.sin(theta_hit), torch.cos(theta_hit)], dim=-1)

        side_sign = torch.where(torch.rand(n_mov, device=device) < 0.5, -1.0, 1.0)
        tilt_sign = torch.where(torch.rand(n_mov, device=device) < 0.5, -1.0, 1.0)
        max_beta = torch.arccos(torch.clamp((keepout_radius + 0.005) / r_hit, max=0.995))
        min_beta = torch.clamp(max_beta * 0.50, max=math.radians(10.0))
        beta = min_beta + torch.rand(n_mov, device=device) * (max_beta - min_beta)

        u_xy = (
            side_sign.unsqueeze(-1) * torch.cos(beta).unsqueeze(-1) * t_hat
            + tilt_sign.unsqueeze(-1) * torch.sin(beta).unsqueeze(-1) * r_hat
        )
        speed = sample_uniform(0.35, 1.15, (n_mov,), device=device)
        v_xy = u_xy * speed.unsqueeze(-1)
        vz = sample_uniform(-0.04, 0.04, (n_mov,), device=device)

        p_hit_xy = center_xy + r_hit.unsqueeze(-1) * r_hat
        p0_xy = p_hit_xy - v_xy * t_hit.unsqueeze(-1)
        if spawn_clear_radius is not None:
            too_close = torch.linalg.norm(p0_xy - center_xy, dim=-1) < spawn_clear_radius
            if too_close.any():
                tilt_sign = torch.where(too_close, -torch.ones_like(tilt_sign), tilt_sign)
                u_xy = (
                    side_sign.unsqueeze(-1) * torch.cos(beta).unsqueeze(-1) * t_hat
                    + tilt_sign.unsqueeze(-1) * torch.sin(beta).unsqueeze(-1) * r_hat
                )
                v_xy = u_xy * speed.unsqueeze(-1)
                p0_xy = p_hit_xy - v_xy * t_hit.unsqueeze(-1)
        p0_xy = _enforce_keepout_xy(
            p0_xy,
            v_xy,
            min_radius=keepout_radius,
            horizon=episode_horizon_s,
            center_xy=keepout_center_xy,
        )
        z0 = torch.clamp(z_hit - vz * t_hit, z_hit_range[0], 1.15)

        pos[mov_mask] = torch.cat([p0_xy, z0.unsqueeze(-1)], dim=-1)
        lin_vel[mov_mask] = torch.cat([v_xy, vz.unsqueeze(-1)], dim=-1)
        ang_vel[mov_mask, 2] = sample_uniform(-0.5, 0.5, (n_mov,), device=device)

    roll = sample_uniform(-0.15, 0.15, (n,), device=device)
    pitch = sample_uniform(-0.15, 0.15, (n,), device=device)
    yaw = sample_uniform(-math.pi, math.pi, (n,), device=device)
    if n_stand > 0:
        assert sf_theta is not None
        roll[stand_mask] = sample_uniform(-0.10, 0.10, (n_stand,), device=device)
        pitch[stand_mask] = sample_uniform(-0.10, 0.10, (n_stand,), device=device)
        yaw[stand_mask] = sf_theta + sample_uniform(
            -standing_front_yaw_jitter, standing_front_yaw_jitter, (n_stand,), device=device
        )
    quat = quat_from_euler_xyz(roll, pitch, yaw)

    pos = pos + env.scene.env_origins[env_ids]
    root_state = torch.cat([pos, quat, lin_vel, ang_vel], dim=-1)
    human.write_root_state_to_sim(root_state, env_ids=env_ids)


def play_reset_human_proxy_state(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    entity_name: str = "human_proxy",
) -> None:
    """Deterministic reset cycling all 4 angled crossing quadrants plus clear regime for playback."""
    env_ids = resolve_env_ids(env, env_ids)
    n = len(env_ids)
    if n == 0:
        return

    device = env.device
    human: Entity = env.scene[entity_name]
    regime = env_ids % 5

    pos = torch.zeros((n, 3), device=device)
    yaw = torch.zeros(n, device=device)
    lin_vel = torch.zeros((n, 3), device=device)
    ang_vel = torch.zeros((n, 3), device=device)

    r0 = regime == 0  # Front-right oblique crossing (-x, +y)
    r1 = regime == 1  # Front-left oblique crossing (+x, +y)
    r2 = regime == 2  # Side-right oblique sweep (-x, -y)
    r3 = regime == 3  # Side-left oblique outward crossing (+x, -y)
    r4 = regime == 4  # Clear / out-of-reach

    if r0.any():
        pos[r0] = torch.tensor([0.340, -1.051, 0.82], device=device)
        lin_vel[r0] = torch.tensor([-0.675, 0.390, 0.0], device=device)
        yaw[r0] = 0.35
    if r1.any():
        pos[r1] = torch.tensor([-0.612, -0.926, 0.82], device=device)
        lin_vel[r1] = torch.tensor([0.724, 0.194, 0.0], device=device)
        yaw[r1] = -0.35
    if r2.any():
        pos[r2] = torch.tensor([0.447, -0.660, 0.82], device=device)
        lin_vel[r2] = torch.tensor([-0.763, -0.162, 0.0], device=device)
        yaw[r2] = 0.45
    if r3.any():
        pos[r3] = torch.tensor([-0.639, -0.471, 0.82], device=device)
        lin_vel[r3] = torch.tensor([0.636, -0.397, 0.0], device=device)
        yaw[r3] = -0.40
    if r4.any():
        pos[r4] = torch.tensor([0.0, -2.15, 0.85], device=device)

    zeros = torch.zeros(n, device=device)
    quat = quat_from_euler_xyz(zeros, zeros, yaw)
    pos = pos + env.scene.env_origins[env_ids]
    root_state = torch.cat([pos, quat, lin_vel, ang_vel], dim=-1)
    human.write_root_state_to_sim(root_state, env_ids=env_ids)


def play_reset_human_proxy_state_left_jab(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    entity_name: str = "human_proxy",
) -> None:
    """Deterministic reset cycling all 4 angled crossing quadrants plus clear regime for left-jab playback."""
    env_ids = resolve_env_ids(env, env_ids)
    n = len(env_ids)
    if n == 0:
        return

    device = env.device
    human: Entity = env.scene[entity_name]
    regime = env_ids % 5

    pos = torch.zeros((n, 3), device=device)
    yaw = torch.zeros(n, device=device)
    lin_vel = torch.zeros((n, 3), device=device)
    ang_vel = torch.zeros((n, 3), device=device)

    r0 = regime == 0  # Front-right inward (-x, -y)
    r1 = regime == 1  # Front-left inward (+x, -y)
    r2 = regime == 2  # Side-right outward (-x, +y)
    r3 = regime == 3  # Side-left outward (+x, +y)
    r4 = regime == 4  # Clear / out-of-reach

    if r0.any():
        pos[r0] = torch.tensor([1.017, 0.679, 0.88], device=device)
        lin_vel[r0] = torch.tensor([-0.718, -0.056, 0.0], device=device)
        yaw[r0] = 0.35
    if r1.any():
        pos[r1] = torch.tensor([-0.448, 0.977, 0.88], device=device)
        lin_vel[r1] = torch.tensor([0.639, -0.333, 0.0], device=device)
        yaw[r1] = -0.35
    if r2.any():
        pos[r2] = torch.tensor([0.931, 0.259, 0.88], device=device)
        lin_vel[r2] = torch.tensor([-0.639, 0.333, 0.0], device=device)
        yaw[r2] = 0.40
    if r3.any():
        pos[r3] = torch.tensor([-0.534, 0.597, 0.88], device=device)
        lin_vel[r3] = torch.tensor([0.718, 0.056, 0.0], device=device)
        yaw[r3] = -0.40
    if r4.any():
        pos[r4] = torch.tensor([0.0, 2.15, 0.88], device=device)

    zeros = torch.zeros(n, device=device)
    quat = quat_from_euler_xyz(zeros, zeros, yaw)
    pos = pos + env.scene.env_origins[env_ids]
    root_state = torch.cat([pos, quat, lin_vel, ang_vel], dim=-1)
    human.write_root_state_to_sim(root_state, env_ids=env_ids)


def _write_human_proxy_state(
    human: Entity,
    pos_w: torch.Tensor,
    quat_w: torch.Tensor,
    lin_vel_w: torch.Tensor,
    ang_vel_w: torch.Tensor,
    env_ids: torch.Tensor,
) -> None:
    """Write world-frame pose and velocity to either a floating-base or translation-only proxy."""
    if getattr(human, "is_fixed_base", False):
        # EntityData.write_mocap_pose requires a concrete tensor env_ids (not None).
        mocap_pose = torch.cat([pos_w, quat_w], dim=-1)
        human.write_mocap_pose_to_sim(mocap_pose, env_ids=env_ids)
        qpos = torch.zeros_like(lin_vel_w)
        qvel = quat_apply_inverse(quat_w, lin_vel_w)
        human.write_joint_state_to_sim(qpos, qvel, env_ids=env_ids)
    else:
        root_state = torch.cat([pos_w, quat_w, lin_vel_w, ang_vel_w], dim=-1)
        human.write_root_state_to_sim(root_state, env_ids=env_ids)


def reset_human_proxy_state_incoming_cone(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    entity_name: str = "human_proxy",
    clear_prob: float = 0.15,
    target_center_xy: tuple[float, float] = (-0.059, 0.0),
    target_lateral_jitter: float = 0.08,
    cone_half_angle_deg: float = 15.0,
    speed_range: tuple[float, float] = (0.2, 1.0),
    t_hand_range: tuple[float, float] = (1.0, 1.8),
    hand_contact_radius: float = 0.51,
    spawn_r_range: tuple[float, float] = (0.85, 2.60),
    z_range: tuple[float, float] = (0.84, 0.98),
    yaw_jitter: float = 0.10,
    episode_horizon_s: float = 5.0,
) -> None:
    """Sample incoming boxes from a +/-cone_half_angle_deg cone along +X passing through the robot, plus clear cases."""
    env_ids = resolve_env_ids(env, env_ids)
    n = len(env_ids)
    if n == 0:
        return

    device = env.device
    human: Entity = env.scene[entity_name]
    target_center = torch.tensor(target_center_xy, device=device)

    pos = torch.zeros((n, 3), device=device)
    lin_vel = torch.zeros((n, 3), device=device)
    ang_vel = torch.zeros((n, 3), device=device)
    roll = sample_uniform(-0.05, 0.05, (n,), device=device)
    pitch = sample_uniform(-0.05, 0.05, (n,), device=device)
    yaw = sample_uniform(-yaw_jitter, yaw_jitter, (n,), device=device)

    clear_mask = torch.rand(n, device=device) < clear_prob
    inc_mask = ~clear_mask

    # 1) Clear / non-approaching box placed behind the robot outside reach.
    n_clear = int(clear_mask.sum().item())
    if n_clear > 0:
        c_pos = torch.stack(
            [
                sample_uniform(-2.4, -1.3, (n_clear,), device=device),
                sample_uniform(-1.2, 1.2, (n_clear,), device=device),
                sample_uniform(0.80, 1.05, (n_clear,), device=device),
            ],
            dim=-1,
        )
        c_vel = torch.stack(
            [
                sample_uniform(-0.10, 0.10, (n_clear,), device=device),
                sample_uniform(-0.10, 0.10, (n_clear,), device=device),
                sample_uniform(-0.01, 0.01, (n_clear,), device=device),
            ],
            dim=-1,
        )
        c_pos[:, :2] = _enforce_keepout_xy(
            c_pos[:, :2],
            c_vel[:, :2],
            min_radius=1.10,
            horizon=episode_horizon_s,
            center_xy=target_center_xy,
        )
        pos[clear_mask] = c_pos
        lin_vel[clear_mask] = c_vel
        yaw[clear_mask] = sample_uniform(-math.pi, math.pi, (n_clear,), device=device)

    # 2) Incoming box inside a 30-degree cone (+/-15 deg) moving toward and through the robot.
    n_inc = int(inc_mask.sum().item())
    if n_inc > 0:
        half_rad = math.radians(cone_half_angle_deg)
        theta = sample_uniform(-half_rad, half_rad, (n_inc,), device=device)
        speed = sample_uniform(speed_range[0], speed_range[1], (n_inc,), device=device)
        t_hand = sample_uniform(t_hand_range[0], t_hand_range[1], (n_inc,), device=device)
        y_off = sample_uniform(-target_lateral_jitter, target_lateral_jitter, (n_inc,), device=device)

        target_xy = target_center.unsqueeze(0).repeat(n_inc, 1)
        target_xy[:, 1] = target_xy[:, 1] + y_off

        r0 = torch.clamp(hand_contact_radius + speed * t_hand, spawn_r_range[0], spawn_r_range[1])
        u_xy = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)
        p0_xy = target_xy + r0.unsqueeze(-1) * u_xy
        z0 = sample_uniform(z_range[0], z_range[1], (n_inc,), device=device)

        v_xy = -speed.unsqueeze(-1) * u_xy
        vz = sample_uniform(-0.01, 0.01, (n_inc,), device=device)

        pos[inc_mask] = torch.cat([p0_xy, z0.unsqueeze(-1)], dim=-1)
        lin_vel[inc_mask] = torch.cat([v_xy, vz.unsqueeze(-1)], dim=-1)
        yaw[inc_mask] = theta + sample_uniform(-yaw_jitter, yaw_jitter, (n_inc,), device=device)

    quat = quat_from_euler_xyz(roll, pitch, yaw)
    pos = pos + env.scene.env_origins[env_ids]
    _write_human_proxy_state(human, pos, quat, lin_vel, ang_vel, env_ids)


def play_reset_human_proxy_state_incoming_cone(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    entity_name: str = "human_proxy",
) -> None:
    """Deterministic 6-regime reset covering the 30-degree incoming cone, speed sweep, and clear baseline."""
    env_ids = resolve_env_ids(env, env_ids)
    n = len(env_ids)
    if n == 0:
        return

    device = env.device
    human: Entity = env.scene[entity_name]
    regime = env_ids % 6

    # (theta_deg, speed_mps, r0_m, z_m) around robot torso x=-0.059, y=0.0
    regimes = (
        (0.0, 0.30, 0.95, 0.92),    # 0: Head-on Slow
        (15.0, 0.55, 1.30, 0.92),   # 1: Left +15 deg Cone Medium
        (-15.0, 0.65, 1.40, 0.92),  # 2: Right -15 deg Cone Medium
        (0.0, 0.90, 1.75, 0.92),    # 3: Head-on Fast
        (12.0, 0.95, 1.85, 0.90),   # 4: Angled +12 deg Fast
    )
    pos = torch.zeros((n, 3), device=device)
    lin_vel = torch.zeros((n, 3), device=device)
    ang_vel = torch.zeros((n, 3), device=device)
    yaw = torch.zeros(n, device=device)

    tx, ty = -0.059, 0.0
    for idx, (deg, spd, r0, z0) in enumerate(regimes):
        mask = regime == idx
        if not mask.any():
            continue
        th = math.radians(deg)
        ux, uy = math.cos(th), math.sin(th)
        pos[mask] = torch.tensor([tx + r0 * ux, ty + r0 * uy, z0], device=device)
        lin_vel[mask] = torch.tensor([-spd * ux, -spd * uy, 0.0], device=device)
        yaw[mask] = th

    r5 = regime == 5  # Clear (behind robot, out of FOV and reach)
    if r5.any():
        pos[r5] = torch.tensor([-2.0, 0.0, 0.92], device=device)

    zeros = torch.zeros(n, device=device)
    quat = quat_from_euler_xyz(zeros, zeros, yaw)
    pos = pos + env.scene.env_origins[env_ids]
    _write_human_proxy_state(human, pos, quat, lin_vel, ang_vel, env_ids)


@requires_model_fields("body_mass", recompute=RecomputeLevel.set_const)
def randomize_human_proxy_mass(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    mass_range: tuple[float, float] = (10.0, 35.0),
    entity_name: str = "human_proxy",
    body_name: str = "human_proxy",
) -> None:
    """Uniformly randomize the proxy body mass (kg) per environment."""
    env_ids = resolve_env_ids(env, env_ids)
    if len(env_ids) == 0:
        return

    human: Entity = env.scene[entity_name]
    local_bid = human.body_names.index(body_name)
    body_ids = human.indexing.body_ids[local_bid : local_bid + 1].to(env.device, dtype=torch.int)
    env_ids_i = env_ids.to(env.device, dtype=torch.int)
    env_grid, body_grid = torch.meshgrid(env_ids_i, body_ids, indexing="ij")
    masses = sample_uniform(mass_range[0], mass_range[1], (len(env_ids_i), 1), device=env.device)
    env.sim.model.body_mass[env_grid, body_grid] = masses.to(dtype=env.sim.model.body_mass.dtype)


def record_safety_signal(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    sensor_name: str = "human_impact",
    impact_velocity_threshold: float = 0.7,
    violation_base_cost: float = 1.0,
    pelvis_pos_threshold: float | None = None,
    pelvis_body_name: str = "pelvis_link",
    pelvis_violation_base_cost: float = 1.0,
    command_name: str = "motion",
) -> None:
    """Capture pre-reset step impact velocity, force, and safety violation cost into env.extras."""
    del env_ids  # EventManager calls mode="step" with env_ids=None.
    sensor: ImpactMonitorSensor = env.scene[sensor_name]
    data = sensor.data
    assert data.step_max_impact_vel is not None
    assert data.step_max_contact_force is not None

    v_imp = torch.nan_to_num(data.step_max_impact_vel, nan=0.0, posinf=20.0, neginf=0.0).clamp(0.0, 20.0)
    f_max = torch.nan_to_num(data.step_max_contact_force, nan=0.0, posinf=1e4, neginf=0.0).clamp(0.0, 1e4)
    unsafe = v_imp > impact_velocity_threshold
    safety_cost = torch.where(
        unsafe,
        violation_base_cost + (v_imp - impact_velocity_threshold),
        torch.zeros_like(v_imp),
    )

    if pelvis_pos_threshold is not None and pelvis_pos_threshold > 0.0:
        command = env.command_manager.get_term(command_name)
        body_idx = command.cfg.body_names.index(pelvis_body_name)
        pelvis_err = torch.norm(
            command.body_pos_w[:, body_idx] - command.robot_body_pos_w[:, body_idx],
            dim=-1,
        )
        pelvis_unsafe = pelvis_err > pelvis_pos_threshold
        pelvis_cost = torch.where(
            pelvis_unsafe,
            pelvis_violation_base_cost + (pelvis_err - pelvis_pos_threshold),
            torch.zeros_like(pelvis_err),
        )
        safety_cost = torch.maximum(safety_cost, pelvis_cost)
        env.extras["pelvis_pos_error"] = pelvis_err.clone()
        env.extras["pelvis_terminated"] = pelvis_unsafe.clone()

    env.extras["safety_cost"] = safety_cost.clone()
    env.extras["safety_terminated"] = unsafe.clone()
    env.extras["impact_velocity"] = v_imp.clone()
    env.extras["impact_force"] = f_max.clone()
