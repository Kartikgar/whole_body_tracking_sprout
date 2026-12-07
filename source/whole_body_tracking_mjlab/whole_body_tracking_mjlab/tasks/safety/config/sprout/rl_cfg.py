"""RSL-RL / Safety Bellman Critic runner configuration for residual safety training."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@dataclass
class SafetyBellmanPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """Configuration for SafetyBellmanPPO (PPO-Lagrangian + Safety Bellman Critic)."""

    safety_gamma: float = 0.99
    safety_lam: float = 0.95
    safety_value_loss_coef: float = 1.0
    lagrangian_init: float = 1.0
    lagrangian_lr: float = 0.05
    lagrangian_max: float = 15.0
    safety_threshold: float = 0.0
    safety_adv_std_floor: float = 0.5
    residual_init_gain: float | None = 0.01
    advantage_combination_mode: Literal["lagrangian", "safety_only", "naive_avg", "reward_only"] = "lagrangian"
    class_name: str = "whole_body_tracking_mjlab.rl.safety_ppo:SafetyBellmanPPO"


@dataclass
class SafetyResidualOnPolicyRunnerCfg(RslRlOnPolicyRunnerCfg):
    """On-policy runner config carrying an additional Safety Bellman Critic model."""

    obs_groups: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "actor": ("actor",),
            "critic": ("critic",),
            "safety_critic": ("critic",),
        }
    )
    safety_critic: RslRlModelCfg = field(
        default_factory=lambda: RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        )
    )
    algorithm: SafetyBellmanPpoAlgorithmCfg = field(default_factory=SafetyBellmanPpoAlgorithmCfg)


def sprout_punch_safety_ppo_runner_cfg() -> SafetyResidualOnPolicyRunnerCfg:
    return SafetyResidualOnPolicyRunnerCfg(
        num_steps_per_env=24,
        max_iterations=10000,
        save_interval=500,
        experiment_name="sprout_punch_safety",
        logger="wandb",
        wandb_project="sprout_punch_safety",
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 0.2,
                "std_type": "log",
                "std_range": (0.01, 0.5),
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        safety_critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=SafetyBellmanPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.0005,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=3.0e-4,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
            safety_gamma=0.99,
            safety_lam=0.95,
            safety_value_loss_coef=1.0,
            lagrangian_init=1.0,
            lagrangian_lr=0.05,
            lagrangian_max=15.0,
            safety_threshold=0.0,
            safety_adv_std_floor=0.5,
            residual_init_gain=0.01,
        ),
    )


def sprout_left_jab_safety_ppo_runner_cfg() -> SafetyResidualOnPolicyRunnerCfg:
    cfg = sprout_punch_safety_ppo_runner_cfg()
    cfg.experiment_name = "sprout_left_jab_safety"
    return cfg


def sprout_arms_raised_safety_ppo_runner_cfg() -> SafetyResidualOnPolicyRunnerCfg:
    cfg = sprout_punch_safety_ppo_runner_cfg()
    cfg.experiment_name = "sprout_arms_raised_safety"
    return cfg
