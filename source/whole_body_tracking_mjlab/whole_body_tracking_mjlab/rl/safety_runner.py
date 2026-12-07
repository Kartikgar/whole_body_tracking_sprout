from __future__ import annotations

from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner
from rsl_rl.env.vec_env import VecEnv


class SafetyResidualOnPolicyRunner(MotionTrackingOnPolicyRunner):
    """Runner for residual safety training with a Safety Bellman Critic."""

    def __init__(
        self,
        env: VecEnv,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
        registry_name: str | None = None,
    ) -> None:
        if "safety_critic" in train_cfg:
            for opt in ("cnn_cfg", "distribution_cfg"):
                if train_cfg["safety_critic"].get(opt) is None:
                    train_cfg["safety_critic"].pop(opt, None)
            if train_cfg["safety_critic"].get("rnn_type") is None:
                for opt in ("rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
                    train_cfg["safety_critic"].pop(opt, None)
        super().__init__(env, train_cfg, log_dir, device, registry_name=registry_name)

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
