"""Frozen base policy loader and residual joint-position action term."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from rsl_rl.modules import MLP, EmpiricalNormalization

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _resolve_checkpoint_path(checkpoint_path: str) -> Path:
    path = Path(checkpoint_path).expanduser()
    if path.exists():
        return path
    if not path.is_absolute():
        repo_root = Path(__file__).resolve().parents[5]
        candidate = repo_root / path
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Base policy checkpoint not found: {checkpoint_path}")


def _extract_actor_state_dict(ckpt: dict) -> dict[str, torch.Tensor]:
    if "actor_state_dict" in ckpt:
        return dict(ckpt["actor_state_dict"])
    if "model_state_dict" in ckpt:
        actor_sd: dict[str, torch.Tensor] = {}
        for key, value in ckpt["model_state_dict"].items():
            if key.startswith("actor."):
                actor_sd[key.replace("actor.", "mlp.", 1)] = value
            elif key.startswith("actor_obs_normalizer."):
                actor_sd[key.replace("actor_obs_normalizer.", "obs_normalizer.", 1)] = value
        if actor_sd:
            return actor_sd
    raise KeyError("Checkpoint does not contain 'actor_state_dict' or legacy 'model_state_dict'.")


class FrozenBasePolicy(nn.Module):
    """Frozen deterministic base policy reconstructed from an RSL-RL checkpoint."""

    def __init__(self, checkpoint_path: str, activation: str = "elu", device: str = "cpu") -> None:
        super().__init__()
        resolved_path = _resolve_checkpoint_path(checkpoint_path)
        ckpt = torch.load(resolved_path, map_location=device, weights_only=False)
        actor_sd = _extract_actor_state_dict(ckpt)

        weight_keys = sorted(
            (k for k in actor_sd if k.startswith("mlp.") and k.endswith(".weight")),
            key=lambda k: int(k.split(".")[1]),
        )
        if not weight_keys:
            raise ValueError(f"No MLP weights found in actor_state_dict of {resolved_path}")

        weights = [actor_sd[k] for k in weight_keys]
        self.obs_dim = int(weights[0].shape[1])
        self.action_dim = int(weights[-1].shape[0])
        hidden_dims = tuple(int(w.shape[0]) for w in weights[:-1])

        if "obs_normalizer._mean" in actor_sd:
            self.obs_normalizer: nn.Module = EmpiricalNormalization(self.obs_dim)
            norm_sd = {k.removeprefix("obs_normalizer."): v for k, v in actor_sd.items() if k.startswith("obs_normalizer.")}
            self.obs_normalizer.load_state_dict(norm_sd, strict=True)
        else:
            self.obs_normalizer = nn.Identity()

        self.mlp = MLP(self.obs_dim, self.action_dim, hidden_dims, activation=activation)
        mlp_sd = {k.removeprefix("mlp."): v for k, v in actor_sd.items() if k.startswith("mlp.")}
        self.mlp.load_state_dict(mlp_sd, strict=True)

        self.to(device)
        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.obs_normalizer(obs))


@dataclass(kw_only=True)
class ResidualJointPositionActionCfg(JointPositionActionCfg):
    """Joint-position action adding a learned residual onto a frozen base policy."""

    base_policy_checkpoint: str
    base_policy_activation: str = "elu"
    base_obs_group: str = "actor"
    base_obs_dim: int = 144
    residual_scale: float = 0.25
    residual_clip: float | None = None

    def build(self, env: ManagerBasedRlEnv) -> ResidualJointPositionAction:
        return ResidualJointPositionAction(self, env)


class ResidualJointPositionAction(JointPositionAction):
    """Applies `a_total = a_base(obs_base) + (residual_scale / scale) * a_res` to joint position targets."""

    cfg: ResidualJointPositionActionCfg

    def __init__(self, cfg: ResidualJointPositionActionCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg=cfg, env=env)
        self._base_policy = FrozenBasePolicy(
            checkpoint_path=cfg.base_policy_checkpoint,
            activation=cfg.base_policy_activation,
            device=self.device,
        )
        if self._base_policy.obs_dim != cfg.base_obs_dim:
            raise ValueError(
                f"Base policy expects {self._base_policy.obs_dim} obs dims, config specifies {cfg.base_obs_dim}."
            )
        if self._base_policy.action_dim != self.action_dim:
            raise ValueError(
                f"Base policy outputs {self._base_policy.action_dim} actions, robot has {self.action_dim} joints."
            )

        self._last_base_action = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self._last_total_action = torch.zeros(self.num_envs, self.action_dim, device=self.device)

    @property
    def base_policy(self) -> FrozenBasePolicy:
        return self._base_policy

    @property
    def last_base_action(self) -> torch.Tensor:
        return self._last_base_action

    @property
    def last_total_action(self) -> torch.Tensor:
        return self._last_total_action

    @property
    def last_residual_action(self) -> torch.Tensor:
        return self._raw_actions

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids=env_ids)
        self._last_base_action[env_ids] = 0.0
        self._last_total_action[env_ids] = 0.0

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        res_action = actions
        if self.cfg.residual_clip is not None:
            res_action = torch.clamp(res_action, -self.cfg.residual_clip, self.cfg.residual_clip)

        obs_group = self._env.obs_buf.get(self.cfg.base_obs_group)
        if obs_group is None:
            obs_group = self._env.observation_manager.compute()[self.cfg.base_obs_group]
        assert isinstance(obs_group, torch.Tensor)
        base_obs = obs_group[:, : self.cfg.base_obs_dim]

        base_action = self._base_policy(base_obs)
        scale_ratio = self.cfg.residual_scale / self._scale
        total_action = base_action + scale_ratio * res_action

        self._last_base_action[:] = base_action
        self._last_total_action[:] = total_action

        self._processed_actions = total_action * self._scale + self._offset
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(
                self._processed_actions,
                min=self._clip[:, :, 0],
                max=self._clip[:, :, 1],
            )


@dataclass(kw_only=True)
class HumanProxySteeringActionCfg(ActionTermCfg):
    """Bounded horizontal XY acceleration steering for an adversarial human proxy.

    When the 2D disturbance action is zero, zero external wrench is applied so the
    human proxy follows its exact nominal trajectory. Otherwise, horizontal forces
    ``F_xy = m * a_eff`` steer the proxy within realistic human acceleration, speed,
    live robot-torso keep-out, and front-sector (anti-blind-spot) bounds (and stay
    disabled on clear episodes).
    """

    entity_name: str = "human_proxy"
    body_name: str = "human_proxy"
    robot_entity_name: str = "robot"
    keepout_follow_robot_body: str | None = "torso_link"
    max_accel: float = 2.5
    max_speed: float = 1.15
    vel_brake_gain: float = 8.0
    keepout_center_xy: tuple[float, float] = (0.12, 0.02)
    keepout_radius: float = 0.48
    keepout_margin: float = 0.08
    keepout_repulse_stiffness: float = 60.0
    keepout_repulse_damping: float = 12.0
    front_barrier_enabled: bool = True
    front_azimuth_min_deg: float = -55.0
    front_azimuth_max_deg: float = 85.0
    front_barrier_margin: float = 0.08
    front_repulse_stiffness: float = 30.0
    front_repulse_damping: float = 8.0
    front_max_repulse_accel: float = 4.5
    max_total_accel: float = 8.0
    respect_clear_episodes: bool = True

    def build(self, env: ManagerBasedRlEnv) -> HumanProxySteeringAction:
        return HumanProxySteeringAction(self, env)


class HumanProxySteeringAction(ActionTerm):
    """Applies physically bounded XY steering forces to ``human_proxy``."""

    cfg: HumanProxySteeringActionCfg

    def __init__(self, cfg: HumanProxySteeringActionCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg=cfg, env=env)
        self._raw_actions = torch.zeros(self.num_envs, 2, device=self.device)
        self._desired_accel_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self._active_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._ever_steered = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._forces = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._torques = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._keepout_center_xy = torch.tensor(cfg.keepout_center_xy, dtype=torch.float32, device=self.device)
        self._unit_x = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32, device=self.device)

        local_bid = self._entity.body_names.index(cfg.body_name)
        self._body_sim_id = int(self._entity.indexing.body_ids[local_bid].item())

        self._robot_entity = None
        self._robot_body_idx: int | None = None
        if cfg.keepout_follow_robot_body is not None or cfg.front_barrier_enabled:
            self._robot_entity = self._env.scene[cfg.robot_entity_name]
            target_body = cfg.keepout_follow_robot_body or "torso_link"
            self._robot_body_idx = self._robot_entity.body_names.index(target_body)

        az_min = math.radians(float(cfg.front_azimuth_min_deg))
        az_max = math.radians(float(cfg.front_azimuth_max_deg))
        if cfg.front_barrier_enabled and not (0.0 < (az_max - az_min) < math.pi):
            raise ValueError(
                f"Front sector must be a strictly convex wedge (0 < az_max - az_min < 180 deg), "
                f"got [{cfg.front_azimuth_min_deg}, {cfg.front_azimuth_max_deg}]."
            )
        # Inward-pointing unit normals in the robot torso horizontal frame (x=forward, y=left):
        # - Right boundary ray at az_min: n_right_b = (-sin(az_min), cos(az_min))
        # - Left boundary ray at az_max:  n_left_b  = ( sin(az_max), -cos(az_max))
        self._n_right_b = torch.tensor([-math.sin(az_min), math.cos(az_min)], dtype=torch.float32, device=self.device)
        self._n_left_b = torch.tensor([math.sin(az_max), -math.cos(az_max)], dtype=torch.float32, device=self.device)

    @property
    def action_dim(self) -> int:
        return 2

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_actions

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._raw_actions[env_ids] = 0.0
        self._desired_accel_xy[env_ids] = 0.0
        self._active_mask[env_ids] = False
        self._ever_steered[env_ids] = False
        self._forces[env_ids] = 0.0
        self._torques[env_ids] = 0.0
        self._entity.write_external_wrench_to_sim(self._forces[env_ids], self._torques[env_ids], env_ids=env_ids)

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        cmd = torch.clamp(actions, -1.0, 1.0)
        cmd_norm = torch.linalg.norm(cmd, dim=-1, keepdim=True)
        # Preserve Euclidean acceleration bound <= max_accel (prevent diagonal sqrt(2) boost).
        scale = torch.where(cmd_norm > 1.0, 1.0 / cmd_norm.clamp(min=1e-6), torch.ones_like(cmd_norm))
        accel = (cmd * scale) * float(self.cfg.max_accel)

        active = cmd_norm.squeeze(-1) > 1e-6
        if self.cfg.respect_clear_episodes:
            clear_mask = getattr(self._env, "_human_proxy_clear_mask", None)
            if clear_mask is not None and clear_mask.shape == (self.num_envs,):
                active = active & (~clear_mask.to(self.device))

        self._active_mask[:] = active
        self._ever_steered |= active
        self._desired_accel_xy[:] = torch.where(active.unsqueeze(-1), accel, torch.zeros_like(accel))

    def apply_actions(self) -> None:
        self._forces.zero_()
        self._torques.zero_()

        barrier_active = self._active_mask | self._ever_steered
        if not bool(barrier_active.any()):
            self._entity.write_external_wrench_to_sim(self._forces, self._torques)
            return

        pos_xy = self._entity.data.root_link_pos_w[:, :2] - self._env.scene.env_origins[:, :2]
        vel_xy = self._entity.data.root_link_lin_vel_w[:, :2]
        accel = self._desired_accel_xy.clone()

        if self._robot_entity is not None and self._robot_body_idx is not None:
            robot_pos_xy = (
                self._robot_entity.data.body_link_pos_w[:, self._robot_body_idx, :2]
                - self._env.scene.env_origins[:, :2]
            )
            robot_vel_xy = self._robot_entity.data.body_link_lin_vel_w[:, self._robot_body_idx, :2]
            robot_quat_w = self._robot_entity.data.body_link_quat_w[:, self._robot_body_idx]
        else:
            robot_pos_xy = self._keepout_center_xy.unsqueeze(0).expand_as(pos_xy)
            robot_vel_xy = torch.zeros_like(vel_xy)
            robot_quat_w = None

        if self.cfg.keepout_follow_robot_body is not None:
            center_xy = robot_pos_xy
            center_vel_xy = robot_vel_xy
        else:
            center_xy = self._keepout_center_xy.unsqueeze(0).expand_as(pos_xy)
            center_vel_xy = torch.zeros_like(vel_xy)

        rel = pos_xy - center_xy
        rel_vel = vel_xy - center_vel_xy

        # 1) Front-sector (anti-blind-spot) barrier in the robot's live horizontal torso frame.
        if self.cfg.front_barrier_enabled and robot_quat_w is not None:
            unit_x = self._unit_x.to(dtype=rel.dtype).unsqueeze(0).expand(self.num_envs, 3)
            fwd_xy = quat_apply(robot_quat_w, unit_x)[:, :2]
            fwd_norm = torch.linalg.norm(fwd_xy, dim=-1, keepdim=True)
            fwd_fallback = torch.tensor([1.0, 0.0], device=self.device, dtype=rel.dtype).expand_as(fwd_xy)
            f_hat = torch.where(fwd_norm > 1e-5, fwd_xy / fwd_norm.clamp(min=1e-5), fwd_fallback)
            l_hat = torch.stack([-f_hat[:, 1], f_hat[:, 0]], dim=-1)

            rel_torso = pos_xy - robot_pos_xy
            rel_vel_torso = vel_xy - robot_vel_xy
            front_repulse = torch.zeros_like(accel)
            for n_b in (self._n_right_b, self._n_left_b):
                n_w = n_b[0] * f_hat + n_b[1] * l_hat
                signed_d = (rel_torso * n_w).sum(dim=-1, keepdim=True)
                # Project out steering acceleration pointing outside the allowed front sector.
                near_wall = signed_d < float(self.cfg.front_barrier_margin)
                a_n = (accel * n_w).sum(dim=-1, keepdim=True)
                accel = torch.where(near_wall & (a_n < 0.0), accel - a_n * n_w, accel)
                # Smooth spring-damper pushing back into the front sector if outside.
                pen = (-signed_d).clamp(min=0.0)
                v_out = (-(rel_vel_torso * n_w).sum(dim=-1, keepdim=True)).clamp(min=0.0)
                rep = torch.where(
                    pen > 0.0,
                    float(self.cfg.front_repulse_stiffness) * pen + float(self.cfg.front_repulse_damping) * v_out,
                    torch.zeros_like(pen),
                )
                front_repulse = front_repulse + rep * n_w

            fr_norm = torch.linalg.norm(front_repulse, dim=-1, keepdim=True)
            fr_cap = float(self.cfg.front_max_repulse_accel)
            front_repulse = torch.where(
                fr_norm > fr_cap,
                front_repulse * (fr_cap / fr_norm.clamp(min=1e-6)),
                front_repulse,
            )
            accel = accel + front_repulse

        # 2) Speed cap: never let steering or front-sector wall accelerate the proxy above max_speed.
        speed = torch.linalg.norm(vel_xy, dim=-1, keepdim=True)
        v_hat = vel_xy / speed.clamp(min=1e-5)
        at_or_above_max = speed >= float(self.cfg.max_speed)
        a_along_v = (accel * v_hat).sum(dim=-1, keepdim=True)
        accel = torch.where(
            at_or_above_max & (a_along_v > 0.0),
            accel - a_along_v * v_hat,
            accel,
        )
        excess_speed = (speed - float(self.cfg.max_speed)).clamp(min=0.0)
        accel = accel - float(self.cfg.vel_brake_gain) * excess_speed * v_hat

        # 3) Live-torso keep-out barrier: prevent adversary from ramming the robot's torso.
        dist = torch.linalg.norm(rel, dim=-1, keepdim=True)
        fallback = torch.tensor([0.0, 1.0], device=self.device, dtype=rel.dtype).expand_as(rel)
        r_hat = torch.where(dist > 1e-5, rel / dist.clamp(min=1e-5), fallback)

        # Project out inward steering acceleration near or inside the keep-out margin.
        near_keepout = dist < float(self.cfg.keepout_radius + self.cfg.keepout_margin)
        a_rad = (accel * r_hat).sum(dim=-1, keepdim=True)
        accel = torch.where(
            near_keepout & (a_rad < 0.0),
            accel - a_rad * r_hat,
            accel,
        )

        # Smooth outward spring-damper if steered inside keepout_radius + 0.04 m.
        repulse_r = float(self.cfg.keepout_radius + 0.04)
        penetration = (repulse_r - dist).clamp(min=0.0)
        v_rad = (rel_vel * r_hat).sum(dim=-1, keepdim=True)
        inward_speed = (-v_rad).clamp(min=0.0)
        repulse_accel = torch.where(
            penetration > 0.0,
            float(self.cfg.keepout_repulse_stiffness) * penetration
            + float(self.cfg.keepout_repulse_damping) * inward_speed,
            torch.zeros_like(penetration),
        )
        accel = accel + repulse_accel * r_hat

        # Clamp total acceleration magnitude and zero inactive / clear environments.
        total_norm = torch.linalg.norm(accel, dim=-1, keepdim=True)
        max_total = float(self.cfg.max_total_accel)
        accel = torch.where(
            total_norm > max_total,
            accel * (max_total / total_norm.clamp(min=1e-6)),
            accel,
        )
        accel = torch.where(barrier_active.unsqueeze(-1), accel, torch.zeros_like(accel))

        mass = self._env.sim.model.body_mass[:, self._body_sim_id].to(dtype=accel.dtype).unsqueeze(-1)
        self._forces[:, 0, :2] = mass * accel
        self._entity.write_external_wrench_to_sim(self._forces, self._torques)
