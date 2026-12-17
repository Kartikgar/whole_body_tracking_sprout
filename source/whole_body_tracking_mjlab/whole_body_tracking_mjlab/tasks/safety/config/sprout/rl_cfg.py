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
    fall_termination_safety_cost: float = 1.0
    residual_kl_coef: float = 0.0
    residual_kl_prior_std: float = 0.2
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
            fall_termination_safety_cost=1.0,
            residual_kl_coef=0.0,
            residual_kl_prior_std=0.2,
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


@dataclass
class SafetyBellmanPpo2PAlgorithmCfg(SafetyBellmanPpoAlgorithmCfg):
    """Configuration for SafetyBellmanPPO2P (two-player adversarial safety game + opponent league)."""

    ctrl_action_dim: int = 27
    dstb_pretrain_rollouts: int = 20
    ctrl_rollouts_per_cycle: int = 4
    dstb_rollouts_per_cycle: int = 1
    dstb_learning_rate: float | None = 3.0e-4
    dstb_entropy_coef: float = 0.005
    dstb_desired_kl: float | None = 0.01
    dstb_action_clip: float = 1.0
    use_leaderboard: bool = True
    save_top_k_ctrl: int = 5
    save_top_k_dstb: int = 5
    softmax_rationality: float = 3.0
    leaderboard_freq_cycles: int = 5
    num_slices: int = 8
    leaderboard_seed: int = 0
    class_name: str = "whole_body_tracking_mjlab.rl.safety_ppo_2p:SafetyBellmanPPO2P"


@dataclass
class SafetyResidualAdv2POnPolicyRunnerCfg(SafetyResidualOnPolicyRunnerCfg):
    """On-policy runner config carrying control + adversarial disturbance models."""

    obs_groups: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "actor": ("actor",),
            "critic": ("critic",),
            "safety_critic": ("critic",),
            "dstb_actor": ("critic",),
            "dstb_critic": ("critic",),
        }
    )
    dstb_actor: RslRlModelCfg = field(
        default_factory=lambda: RslRlModelCfg(
            hidden_dims=(256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 0.5,
                "std_type": "log",
                "std_range": (0.05, 1.0),
            },
        )
    )
    dstb_critic: RslRlModelCfg = field(
        default_factory=lambda: RslRlModelCfg(
            hidden_dims=(256, 128),
            activation="elu",
            obs_normalization=True,
        )
    )
    algorithm: SafetyBellmanPpo2PAlgorithmCfg = field(default_factory=SafetyBellmanPpo2PAlgorithmCfg)


def sprout_left_jab_safety_adv2p_ppo_runner_cfg() -> SafetyResidualAdv2POnPolicyRunnerCfg:
    return SafetyResidualAdv2POnPolicyRunnerCfg(
        num_steps_per_env=24,
        max_iterations=15000,
        save_interval=500,
        experiment_name="sprout_left_jab_safety_adv2p",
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
        algorithm=SafetyBellmanPpo2PAlgorithmCfg(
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
            fall_termination_safety_cost=1.0,
            residual_kl_coef=0.0,
            residual_kl_prior_std=0.2,
            residual_init_gain=0.01,
            ctrl_action_dim=27,
            dstb_pretrain_rollouts=20,
            ctrl_rollouts_per_cycle=4,
            dstb_rollouts_per_cycle=1,
            dstb_learning_rate=3.0e-4,
            dstb_entropy_coef=0.005,
            dstb_desired_kl=0.01,
            dstb_action_clip=1.0,
            use_leaderboard=True,
            save_top_k_ctrl=5,
            save_top_k_dstb=5,
            softmax_rationality=3.0,
            leaderboard_freq_cycles=5,
            num_slices=8,
            leaderboard_seed=0,
        ),
    )
