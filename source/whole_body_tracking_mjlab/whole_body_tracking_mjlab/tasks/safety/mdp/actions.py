"""Frozen base policy loader and residual joint-position action term."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from rsl_rl.modules import MLP, EmpiricalNormalization

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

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
