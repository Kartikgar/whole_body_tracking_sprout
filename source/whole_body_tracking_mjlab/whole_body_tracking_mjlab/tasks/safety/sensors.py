"""Substep contact-force and pre-impact velocity sensor."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.entity import Entity
from mjlab.sensor.contact_sensor import ContactData, ContactSensor, ContactSensorCfg, _prefix_name


@dataclass
class ImpactMonitorData(ContactData):
    """Contact data augmented with substep-max closing velocity and contact forces."""

    step_max_impact_vel: torch.Tensor | None = None
    """[B] Maximum normal closing impact speed (m/s) across the last policy step's substeps."""

    step_max_impact_speed: torch.Tensor | None = None
    """[B] Maximum total relative speed at contact (m/s) across the last policy step's substeps."""

    step_max_contact_force: torch.Tensor | None = None
    """[B] Maximum contact force magnitude (N) across the last policy step's substeps."""

    step_net_contact_force_w: torch.Tensor | None = None
    """[B, 3] Net contact force vector (N, global frame) at the peak-force substep."""

    step_contact_detected: torch.Tensor | None = None
    """[B] Boolean tensor indicating whether contact exceeded contact_force_threshold."""


@dataclass
class ImpactMonitorSensorCfg(ContactSensorCfg):
    """Contact sensor that captures pre-impact relative contact velocity on every physics substep."""

    contact_force_threshold: float = 1e-3

    def build(self) -> ImpactMonitorSensor:
        return ImpactMonitorSensor(self)


class ImpactMonitorSensor(ContactSensor):
    """Tracks substep contact forces and exact closing impact velocity between robot links and a target body."""

    cfg: ImpactMonitorSensorCfg

    def __init__(self, cfg: ImpactMonitorSensorCfg) -> None:
        super().__init__(cfg)
        self._secondary_name: str | None = None
        self._primary_body_ids: torch.Tensor | None = None
        self._primary_root_ids: torch.Tensor | None = None
        self._secondary_body_id: int = -1
        self._secondary_root_id: int = -1
        self._impact_vel_hist: torch.Tensor | None = None
        self._impact_speed_hist: torch.Tensor | None = None
        self._contact_force_hist: torch.Tensor | None = None
        self._net_force_w_hist: torch.Tensor | None = None

    def edit_spec(self, scene_spec: mujoco.MjSpec, entities: dict[str, Entity]) -> None:
        if self.cfg.secondary is None or self.cfg.secondary_policy == "any":
            raise ValueError(
                f"ImpactMonitorSensor '{self.cfg.name}' requires a single resolved secondary body."
            )
        self._secondary_name = self._resolve_single_secondary(
            entities, self.cfg.secondary, self.cfg.secondary_policy
        )
        super().edit_spec(scene_spec, entities)

    def initialize(
        self,
        mj_model: mujoco.MjModel,
        model: mjwarp.Model,
        data: mjwarp.Data,
        device: str,
    ) -> None:
        super().initialize(mj_model, model, data, device)

        if self.cfg.history_length <= 0:
            raise ValueError(
                f"ImpactMonitorSensor '{self.cfg.name}' requires history_length > 0 (got {self.cfg.history_length})."
            )
        if self.cfg.num_slots != 1:
            raise ValueError(
                f"ImpactMonitorSensor '{self.cfg.name}' requires num_slots == 1 (got {self.cfg.num_slots})."
            )
        required_fields = {"found", "force", "normal", "pos"}
        missing = required_fields - set(self.cfg.fields)
        if missing:
            raise ValueError(
                f"ImpactMonitorSensor '{self.cfg.name}' is missing required fields: {sorted(missing)}"
            )
        if self.cfg.secondary is None or self._secondary_name is None:
            raise RuntimeError(f"ImpactMonitorSensor '{self.cfg.name}' secondary body was not resolved.")

        primary_body_ids: list[int] = []
        primary_root_ids: list[int] = []
        for name in self.primary_names:
            prefixed = _prefix_name(name, self.cfg.primary.entity)
            if self.cfg.primary.mode == "geom":
                gid = mj_model.geom(prefixed).id
                bid = int(mj_model.geom_bodyid[gid])
            else:
                bid = int(mj_model.body(prefixed).id)
            primary_body_ids.append(bid)
            primary_root_ids.append(int(mj_model.body_rootid[bid]))

        sec_prefixed = _prefix_name(self._secondary_name, self.cfg.secondary.entity)
        if self.cfg.secondary.mode == "geom":
            sec_bid = int(mj_model.geom_bodyid[mj_model.geom(sec_prefixed).id])
        else:
            sec_bid = int(mj_model.body(sec_prefixed).id)
        sec_root_id = int(mj_model.body_rootid[sec_bid])

        self._primary_body_ids = torch.tensor(primary_body_ids, dtype=torch.long, device=device)
        self._primary_root_ids = torch.tensor(primary_root_ids, dtype=torch.long, device=device)
        self._secondary_body_id = sec_bid
        self._secondary_root_id = sec_root_id

        n_envs = data.time.shape[0]
        h = self.cfg.history_length
        self._impact_vel_hist = torch.zeros((n_envs, h), dtype=torch.float32, device=device)
        self._impact_speed_hist = torch.zeros((n_envs, h), dtype=torch.float32, device=device)
        self._contact_force_hist = torch.zeros((n_envs, h), dtype=torch.float32, device=device)
        self._net_force_w_hist = torch.zeros((n_envs, h, 3), dtype=torch.float32, device=device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        if self._impact_vel_hist is not None:
            self._impact_vel_hist[env_ids] = 0.0
        if self._impact_speed_hist is not None:
            self._impact_speed_hist[env_ids] = 0.0
        if self._contact_force_hist is not None:
            self._contact_force_hist[env_ids] = 0.0
        if self._net_force_w_hist is not None:
            self._net_force_w_hist[env_ids] = 0.0

    def update(self, dt: float) -> None:
        super().update(dt)
        assert self._data is not None
        assert self._primary_body_ids is not None
        assert self._primary_root_ids is not None
        assert self._impact_vel_hist is not None
        assert self._impact_speed_hist is not None
        assert self._contact_force_hist is not None
        assert self._net_force_w_hist is not None

        cd = self._extract_sensor_data()
        assert cd.found is not None and cd.force is not None and cd.normal is not None and cd.pos is not None

        p_c = cd.pos  # [B, P, 3]
        cvel_p = self._data.cvel[:, self._primary_body_ids]  # [B, P, 6]
        scom_p = self._data.subtree_com[:, self._primary_root_ids]  # [B, P, 3]
        v_p = cvel_p[..., 3:6] - torch.cross(cvel_p[..., 0:3], scom_p - p_c, dim=-1)

        cvel_s = self._data.cvel[:, self._secondary_body_id].unsqueeze(1)  # [B, 1, 6]
        scom_s = self._data.subtree_com[:, self._secondary_root_id].unsqueeze(1)  # [B, 1, 3]
        v_s = cvel_s[..., 3:6] - torch.cross(cvel_s[..., 0:3], scom_s - p_c, dim=-1)

        v_rel = v_p - v_s  # [B, P, 3]
        force_mag = torch.norm(cd.force, dim=-1)  # [B, P]
        in_contact = (cd.found > 0) & (force_mag > self.cfg.contact_force_threshold)

        # Normal points primary -> secondary; positive dot product = closing impact velocity.
        v_normal = torch.where(in_contact, torch.sum(v_rel * cd.normal, dim=-1).clamp(min=0.0), 0.0)
        v_speed = torch.where(in_contact, torch.norm(v_rel, dim=-1), 0.0)
        f_masked = torch.where(in_contact, force_mag, 0.0)
        net_f = torch.sum(torch.where(in_contact.unsqueeze(-1), cd.force, 0.0), dim=1)  # [B, 3]

        self._impact_vel_hist = self._impact_vel_hist.roll(1, dims=1)
        self._impact_vel_hist[:, 0] = v_normal.amax(dim=-1)

        self._impact_speed_hist = self._impact_speed_hist.roll(1, dims=1)
        self._impact_speed_hist[:, 0] = v_speed.amax(dim=-1)

        self._contact_force_hist = self._contact_force_hist.roll(1, dims=1)
        self._contact_force_hist[:, 0] = f_masked.amax(dim=-1)

        self._net_force_w_hist = self._net_force_w_hist.roll(1, dims=1)
        self._net_force_w_hist[:, 0, :] = net_f

    def _compute_data(self) -> ImpactMonitorData:
        base = super()._compute_data()
        assert self._impact_vel_hist is not None
        assert self._impact_speed_hist is not None
        assert self._contact_force_hist is not None
        assert self._net_force_w_hist is not None

        step_max_impact_vel = self._impact_vel_hist.amax(dim=-1)
        step_max_impact_speed = self._impact_speed_hist.amax(dim=-1)
        step_max_contact_force = self._contact_force_hist.amax(dim=-1)
        peak_idx = self._contact_force_hist.argmax(dim=-1)
        batch_idx = torch.arange(step_max_contact_force.shape[0], device=self._device)
        step_net_contact_force_w = self._net_force_w_hist[batch_idx, peak_idx]
        step_contact_detected = step_max_contact_force > self.cfg.contact_force_threshold

        return ImpactMonitorData(
            found=base.found,
            force=base.force,
            torque=base.torque,
            dist=base.dist,
            pos=base.pos,
            normal=base.normal,
            tangent=base.tangent,
            current_air_time=base.current_air_time,
            last_air_time=base.last_air_time,
            current_contact_time=base.current_contact_time,
            last_contact_time=base.last_contact_time,
            force_history=base.force_history,
            torque_history=base.torque_history,
            dist_history=base.dist_history,
            step_max_impact_vel=step_max_impact_vel,
            step_max_impact_speed=step_max_impact_speed,
            step_max_contact_force=step_max_contact_force,
            step_net_contact_force_w=step_net_contact_force_w,
            step_contact_detected=step_contact_detected,
        )
