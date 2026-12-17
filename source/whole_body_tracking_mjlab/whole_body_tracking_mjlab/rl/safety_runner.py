from __future__ import annotations

import torch
from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner
from rsl_rl.env.vec_env import VecEnv

from .safety_ppo_2p import SafetyBellmanPPO2P


class _ZeroDstbPaddedInferencePolicy:
    """Wraps a 2P control actor for play/viewer rollouts by padding zero disturbance actions."""

    def __init__(self, ctrl_policy, dstb_action_dim: int) -> None:
        self._ctrl_policy = ctrl_policy
        self._dstb_action_dim = int(dstb_action_dim)

    def __call__(self, obs) -> torch.Tensor:
        ctrl_action = self._ctrl_policy(obs)
        zeros = torch.zeros(
            (*ctrl_action.shape[:-1], self._dstb_action_dim),
            device=ctrl_action.device,
            dtype=ctrl_action.dtype,
        )
        return torch.cat([ctrl_action, zeros], dim=-1)


class SafetyResidualOnPolicyRunner(MotionTrackingOnPolicyRunner):
    """Runner for residual safety training with a Safety Bellman Critic (1P and 2P)."""

    def __init__(
        self,
        env: VecEnv,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
        registry_name: str | None = None,
    ) -> None:
        for model_key in ("safety_critic", "dstb_actor", "dstb_critic"):
            if model_key in train_cfg and isinstance(train_cfg[model_key], dict):
                for opt in ("cnn_cfg", "distribution_cfg"):
                    if train_cfg[model_key].get(opt) is None:
                        train_cfg[model_key].pop(opt, None)
                if train_cfg[model_key].get("rnn_type") is None:
                    for opt in ("rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
                        train_cfg[model_key].pop(opt, None)
        super().__init__(env, train_cfg, log_dir, device, registry_name=registry_name)

    def get_inference_policy(self, device: str | None = None):
        policy = super().get_inference_policy(device=device)
        if (
            isinstance(self.alg, SafetyBellmanPPO2P)
            and self.env.num_actions == self.alg.ctrl_action_dim + self.alg.dstb_action_dim
        ):
            return _ZeroDstbPaddedInferencePolicy(policy, self.alg.dstb_action_dim)
        return policy

    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)
        _, _, onnx_path = self._get_export_paths(path)
        if not onnx_path.exists():
            return
        extra_metadata: dict[str, list | str | float] = {}
        try:
            joint_action = self.env.unwrapped.action_manager.get_term("joint_pos")
            if hasattr(joint_action.cfg, "base_policy_checkpoint"):
                extra_metadata["base_policy_checkpoint"] = str(joint_action.cfg.base_policy_checkpoint)
            if hasattr(joint_action.cfg, "residual_scale"):
                extra_metadata["residual_action_scale"] = float(joint_action.cfg.residual_scale)
        except Exception:
            pass
        try:
            term_cfg = self.env.unwrapped.termination_manager.get_term_cfg("unsafe_impact")
            if "threshold" in term_cfg.params:
                extra_metadata["impact_velocity_threshold"] = float(term_cfg.params["threshold"])
        except Exception:
            pass
        if extra_metadata:
            try:
                attach_metadata_to_onnx(str(onnx_path), extra_metadata)
            except Exception as e:
                print(f"[WARN] Failed to attach safety metadata to ONNX: {e}")
