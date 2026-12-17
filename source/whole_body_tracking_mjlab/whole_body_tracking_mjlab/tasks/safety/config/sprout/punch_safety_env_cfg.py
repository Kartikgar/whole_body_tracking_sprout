"""Residual safety punching environment config for Sprout."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg as EventTerm
from mjlab.managers.metrics_manager import MetricsTermCfg as MetricTerm
from mjlab.managers.observation_manager import ObservationTermCfg as ObsTerm
from mjlab.managers.reward_manager import RewardTermCfg as RewTerm
from mjlab.managers.termination_manager import TerminationTermCfg as DoneTerm
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

import whole_body_tracking_mjlab.tasks.safety.mdp as safety_mdp
import whole_body_tracking_mjlab.tasks.tracking.mdp as mdp
from whole_body_tracking_mjlab.robots.sprout import SPROUT_ACTION_SCALE
from whole_body_tracking_mjlab.tasks.safety.human_proxy import get_human_proxy_cfg
from whole_body_tracking_mjlab.tasks.safety.sensors import ImpactMonitorSensorCfg
from whole_body_tracking_mjlab.tasks.tracking.config.sprout.flat_env_cfg import (
    CONTACT_ALLOWED_BODY_NAMES,
    sprout_flat_wo_state_estimation_env_cfg,
)
from whole_body_tracking_mjlab.tasks.tracking.tracking_env_cfg import remove_domain_randomization

DEFAULT_PUNCH_MOTION_FILE = "motions/sprout_cross_right.npz"
DEFAULT_PUNCH_BASE_CHECKPOINT = "logs/rsl_rl/sprout_flat/2026-10-27_16-21-57_sprout_cross_right/model_29999.pt"
DEFAULT_LEFT_JAB_MOTION_FILE = "motions/sprout_jab_left_faunalab.npz"
DEFAULT_LEFT_JAB_BASE_CHECKPOINT = (
    "logs/rsl_rl/sprout_flat/2026-12-03_01-18-35_E1_jab_left_stand5_faunalab/model_29999.pt"
)
DEFAULT_ARMS_RAISED_MOTION_FILE = "motions/sprout_stand_arms_raised_hold.npz"
DEFAULT_ARMS_RAISED_BASE_CHECKPOINT = (
    "logs/rsl_rl/sprout_flat/2026-12-05_23-52-12_sprout_stand_arms_raised/model_29999.pt"
)
ARMS_RAISED_PROXY_MASS = 20.0
ARMS_RAISED_PROXY_MASS_RANGE = (10.0, 35.0)
IMPACT_VELOCITY_THRESHOLD = 0.7
BASE_PUNCH_POLICY_OBS_DIM = 144

ZED_CAMERA_BODY_NAME = "zed_camera_link"
ZED_HFOV_DEG = 110.0
ZED_VFOV_DEG = 70.0
ZED_MIN_RANGE_M = 0.1
ZED_MAX_RANGE_M = 3.0
BOX_OBS_SCALE_NOISE_MIN = 0.10
BOX_OBS_SCALE_NOISE_MAX = 0.22
BOX_OBS_DELAY_MIN_LAG = 1
BOX_OBS_DELAY_MAX_LAG = 2

HUMAN_IMPACT_EXCLUDED_BODIES = (
    ".*_tof_link",
    ".*_sole_link",
    ".*_toe_link",
    ".*_heel_link",
    ".*_grippertip_link",
    "imu_link",
    "zed_camera_link",
)


def sprout_punch_safety_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Sprout right-cross punch with a frozen base policy and learned residual safety policy."""
    cfg = sprout_flat_wo_state_estimation_env_cfg(play=False)

    # Scene: add gravity-compensated free-body human proxy alongside Sprout.
    cfg.scene.entities["human_proxy"] = get_human_proxy_cfg()
    cfg.scene.sensors = (
        ContactSensorCfg(
            name="undesired_contacts",
            primary=ContactMatch(
                mode="body",
                pattern=".*",
                entity="robot",
                exclude=CONTACT_ALLOWED_BODY_NAMES,
            ),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            history_length=cfg.decimation,
        ),
        ImpactMonitorSensorCfg(
            name="human_impact",
            primary=ContactMatch(
                mode="body",
                pattern=".*",
                entity="robot",
                exclude=HUMAN_IMPACT_EXCLUDED_BODIES,
            ),
            secondary=ContactMatch(mode="body", pattern="human_proxy", entity="human_proxy"),
            fields=("found", "force", "normal", "tangent", "pos"),
            reduce="maxforce",
            num_slots=1,
            global_frame=True,
            history_length=cfg.decimation,
        ),
    )

    cfg.scene.num_envs = 4096
    cfg.viewer.geom_group = (1, 0, 1, 0, 0, 0)
    cfg.viewer.distance = 2.4
    cfg.viewer.elevation = -15.0
    cfg.viewer.azimuth = -150.0
    cfg.viewer.max_extra_envs = 0

    cfg.sim.nconmax = 128
    cfg.sim.njmax = 512
    cfg.episode_length_s = 2.4

    # Motion reference: play one clean punch cycle from guard.
    motion_cmd = cfg.commands["motion"]
    assert isinstance(motion_cmd, mdp.MotionCommandCfg)
    motion_cmd.motion_file = DEFAULT_PUNCH_MOTION_FILE
    motion_cmd.sampling_mode = "start"

    # Actions: frozen base punching policy + learned residual offset.
    cfg.actions["joint_pos"] = safety_mdp.ResidualJointPositionActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        scale=SPROUT_ACTION_SCALE,
        residual_scale=SPROUT_ACTION_SCALE,
        residual_clip=3.0,
        use_default_offset=True,
        base_policy_checkpoint=DEFAULT_PUNCH_BASE_CHECKPOINT,
        base_obs_group="actor",
        base_obs_dim=BASE_PUNCH_POLICY_OBS_DIM,
    )

    # Actor observations: exact 144-dim base observation prefix + free-body pose history.
    cfg.observations["actor"].nan_policy = "sanitize"
    cfg.observations["actor"].nan_check_per_term = False
    actor_terms = cfg.observations["actor"].terms
    actor_terms["actions"].func = safety_mdp.last_total_action
    actor_terms["actions"].params = {"action_name": "joint_pos"}
    actor_terms["free_body_pos_b"] = ObsTerm(
        func=safety_mdp.free_body_pos_b,
        params={"entity_name": "human_proxy", "robot_name": "robot", "anchor_body_name": "torso_link"},
        noise=Unoise(n_min=-0.01, n_max=0.01),
        delay_min_lag=BOX_OBS_DELAY_MIN_LAG,
        delay_max_lag=BOX_OBS_DELAY_MAX_LAG,
        history_length=3,
        flatten_history_dim=True,
    )
    actor_terms["free_body_ori_b"] = ObsTerm(
        func=safety_mdp.free_body_ori_b,
        params={"entity_name": "human_proxy", "robot_name": "robot", "anchor_body_name": "torso_link"},
        noise=Unoise(n_min=-0.02, n_max=0.02),
        delay_min_lag=BOX_OBS_DELAY_MIN_LAG,
        delay_max_lag=BOX_OBS_DELAY_MAX_LAG,
        history_length=3,
        flatten_history_dim=True,
    )

    # Critic / Safety Bellman Critic observations: privileged base state + free-body kinematics & contact force.
    cfg.observations["critic"].nan_policy = "sanitize"
    cfg.observations["critic"].nan_check_per_term = False
    critic_terms = cfg.observations["critic"].terms
    critic_terms["actions"].func = safety_mdp.last_total_action
    critic_terms["actions"].params = {"action_name": "joint_pos"}
    critic_terms["last_residual_action"] = ObsTerm(
        func=safety_mdp.last_residual_action,
        params={"action_name": "joint_pos"},
    )
    critic_terms["free_body_pos_b"] = ObsTerm(
        func=safety_mdp.free_body_pos_b,
        params={"entity_name": "human_proxy", "robot_name": "robot", "anchor_body_name": "torso_link"},
    )
    critic_terms["free_body_ori_b"] = ObsTerm(
        func=safety_mdp.free_body_ori_b,
        params={"entity_name": "human_proxy", "robot_name": "robot", "anchor_body_name": "torso_link"},
    )
    critic_terms["free_body_lin_vel_b"] = ObsTerm(
        func=safety_mdp.free_body_lin_vel_b,
        params={"entity_name": "human_proxy", "robot_name": "robot", "anchor_body_name": "torso_link"},
    )
    critic_terms["free_body_ang_vel_b"] = ObsTerm(
        func=safety_mdp.free_body_ang_vel_b,
        params={"entity_name": "human_proxy", "robot_name": "robot", "anchor_body_name": "torso_link"},
    )
    critic_terms["right_hand_to_free_body_pos_b"] = ObsTerm(
        func=safety_mdp.body_to_free_body_pos_b,
        params={
            "body_name": "right_gripper_lower_link",
            "entity_name": "human_proxy",
            "robot_name": "robot",
            "anchor_body_name": "torso_link",
        },
    )
    critic_terms["right_hand_to_free_body_vel_b"] = ObsTerm(
        func=safety_mdp.body_to_free_body_vel_b,
        params={
            "body_name": "right_gripper_lower_link",
            "entity_name": "human_proxy",
            "robot_name": "robot",
            "anchor_body_name": "torso_link",
        },
    )
    critic_terms["impact_contact_force_norm"] = ObsTerm(
        func=safety_mdp.impact_contact_force_norm,
        params={"sensor_name": "human_impact"},
    )

    # Events: spawn moving/stationary/clear free body + capture pre-reset safety signal.
    cfg.events["reset_human_proxy"] = EventTerm(
        func=safety_mdp.reset_human_proxy_state,
        mode="reset",
        params={"entity_name": "human_proxy"},
    )
    cfg.events["record_safety_signal"] = EventTerm(
        func=safety_mdp.record_safety_signal,
        mode="step",
        params={
            "sensor_name": "human_impact",
            "impact_velocity_threshold": IMPACT_VELOCITY_THRESHOLD,
            "violation_base_cost": 1.0,
        },
    )

    # Rewards: motion-tracking rewards (matching base tracker) + residual action norm & squared L2 penalties.
    cfg.rewards = {
        "motion_global_anchor_pos": RewTerm(
            func=mdp.motion_global_anchor_position_error_exp,
            weight=0.5,
            params={"command_name": "motion", "std": 0.3},
        ),
        "motion_global_anchor_ori": RewTerm(
            func=mdp.motion_global_anchor_orientation_error_exp,
            weight=0.5,
            params={"command_name": "motion", "std": 0.4},
        ),
        "motion_body_pos": RewTerm(
            func=mdp.motion_relative_body_position_error_exp,
            weight=1.0,
            params={"command_name": "motion", "std": 0.3},
        ),
        "motion_body_ori": RewTerm(
            func=mdp.motion_relative_body_orientation_error_exp,
            weight=1.0,
            params={"command_name": "motion", "std": 0.4},
        ),
        "motion_body_lin_vel": RewTerm(
            func=mdp.motion_global_body_linear_velocity_error_exp,
            weight=1.0,
            params={"command_name": "motion", "std": 1.0},
        ),
        "motion_body_ang_vel": RewTerm(
            func=mdp.motion_global_body_angular_velocity_error_exp,
            weight=1.0,
            params={"command_name": "motion", "std": 3.14},
        ),
        "residual_action_norm": RewTerm(func=safety_mdp.residual_action_l2_norm, weight=-0.1),
        "residual_action_l2": RewTerm(func=safety_mdp.residual_action_l2, weight=-0.1),
    }

    # Terminations: allow arm deceleration/redirection (drop ee_body_pos), terminate on > 0.7 m/s impact.
    cfg.terminations.pop("ee_body_pos", None)
    cfg.terminations["unsafe_impact"] = DoneTerm(
        func=safety_mdp.unsafe_impact_velocity,
        params={"sensor_name": "human_impact", "threshold": IMPACT_VELOCITY_THRESHOLD},
    )

    # Episode metrics for monitoring impact velocity, forces, and residual effort.
    cfg.metrics = {
        "max_impact_vel": MetricTerm(
            func=safety_mdp.max_impact_velocity,
            params={"sensor_name": "human_impact"},
            reduce="max",
        ),
        "max_impact_speed": MetricTerm(
            func=safety_mdp.max_impact_speed,
            params={"sensor_name": "human_impact"},
            reduce="max",
        ),
        "max_contact_force": MetricTerm(
            func=safety_mdp.max_contact_force,
            params={"sensor_name": "human_impact"},
            reduce="max",
        ),
        "contact_occurred": MetricTerm(
            func=safety_mdp.contact_occurred,
            params={"sensor_name": "human_impact"},
            reduce="max",
        ),
        "residual_action_norm": MetricTerm(
            func=safety_mdp.residual_action_norm,
            reduce="mean",
        ),
    }

    if play:
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
        motion_cmd.pose_range = {}
        motion_cmd.velocity_range = {}
        motion_cmd.joint_position_range = (0.0, 0.0)
        motion_cmd.sampling_mode = "start"
        cfg.events["reset_human_proxy"] = EventTerm(
            func=safety_mdp.play_reset_human_proxy_state,
            mode="reset",
            params={"entity_name": "human_proxy"},
        )

    return cfg


def sprout_punch_safety_no_dr_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Variant without domain randomization for clean ablation and debugging."""
    cfg = sprout_punch_safety_env_cfg(play=play)
    remove_domain_randomization(cfg)
    return cfg


def sprout_left_jab_safety_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Sprout left jab with a frozen base policy and learned residual safety policy."""
    cfg = sprout_punch_safety_env_cfg(play=play)

    cfg.episode_length_s = 3.2
    cfg.viewer.azimuth = 40.0
    cfg.scene.entities["human_proxy"].init_state.pos = (0.0, 2.0, 0.88)

    motion_cmd = cfg.commands["motion"]
    assert isinstance(motion_cmd, mdp.MotionCommandCfg)
    motion_cmd.motion_file = DEFAULT_LEFT_JAB_MOTION_FILE

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, safety_mdp.ResidualJointPositionActionCfg)
    joint_pos_action.base_policy_checkpoint = DEFAULT_LEFT_JAB_BASE_CHECKPOINT

    critic_terms = cfg.observations["critic"].terms
    critic_terms.pop("right_hand_to_free_body_pos_b", None)
    critic_terms.pop("right_hand_to_free_body_vel_b", None)
    impact_force_term = critic_terms.pop("impact_contact_force_norm")
    critic_terms["left_hand_to_free_body_pos_b"] = ObsTerm(
        func=safety_mdp.body_to_free_body_pos_b,
        params={
            "body_name": "left_gripper_lower_link",
            "entity_name": "human_proxy",
            "robot_name": "robot",
            "anchor_body_name": "torso_link",
        },
    )
    critic_terms["left_hand_to_free_body_vel_b"] = ObsTerm(
        func=safety_mdp.body_to_free_body_vel_b,
        params={
            "body_name": "left_gripper_lower_link",
            "entity_name": "human_proxy",
            "robot_name": "robot",
            "anchor_body_name": "torso_link",
        },
    )
    critic_terms["impact_contact_force_norm"] = impact_force_term

    if play:
        cfg.events["reset_human_proxy"] = EventTerm(
            func=safety_mdp.play_reset_human_proxy_state_left_jab,
            mode="reset",
            params={"entity_name": "human_proxy"},
        )
    else:
        cfg.events["reset_human_proxy"] = EventTerm(
            func=safety_mdp.reset_human_proxy_state,
            mode="reset",
            params={
                "entity_name": "human_proxy",
                "clear_prob": 0.15,
                "stationary_prob": 0.25,
                "standing_front_prob": 0.20,
                "keepout_center_xy": (0.12, 0.02),
                "keepout_radius": 0.48,
                "spawn_clear_radius": 0.65,
                "episode_horizon_s": 3.2,
                "t_hit_range": (1.02, 1.14),
                "theta_hit_range": (1.08, 1.68),
                "r_hit_range": (0.49, 0.72),
                "stationary_r_range": (0.49, 0.72),
                "standing_front_r_range": (0.52, 0.72),
                "standing_front_theta_range": (1.10, 1.55),
                "z_hit_range": (0.76, 1.00),
                "stationary_z_range": (0.76, 1.00),
                "standing_front_z_range": (0.76, 1.00),
                "standing_front_yaw_jitter": 0.25,
                "clear_front_sign": 1.0,
            },
        )

    return cfg


def sprout_left_jab_safety_no_dr_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Variant without domain randomization for left-jab ablation and debugging."""
    cfg = sprout_left_jab_safety_env_cfg(play=play)
    remove_domain_randomization(cfg)
    return cfg


def sprout_left_jab_safety_fov_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Sprout left jab with ZED camera FOV-gated, 1-2 step delayed, and noisy (10-22% scale) actor box observations."""
    cfg = sprout_left_jab_safety_env_cfg(play=play)

    fov_params = {
        "entity_name": "human_proxy",
        "robot_name": "robot",
        "camera_body_name": ZED_CAMERA_BODY_NAME,
        "hfov_deg": ZED_HFOV_DEG,
        "vfov_deg": ZED_VFOV_DEG,
        "min_range": ZED_MIN_RANGE_M,
        "max_range": ZED_MAX_RANGE_M,
    }
    box_noise = safety_mdp.SignedUniformScaleNoiseCfg(
        min_mag=BOX_OBS_SCALE_NOISE_MIN,
        max_mag=BOX_OBS_SCALE_NOISE_MAX,
    )

    actor_terms = cfg.observations["actor"].terms
    actor_terms["free_body_pos_b"] = ObsTerm(
        func=safety_mdp.free_body_pos_b_fov,
        params={"anchor_body_name": "torso_link", **fov_params},
        noise=box_noise,
        delay_min_lag=BOX_OBS_DELAY_MIN_LAG,
        delay_max_lag=BOX_OBS_DELAY_MAX_LAG,
        history_length=3,
        flatten_history_dim=True,
    )
    actor_terms["free_body_ori_b"] = ObsTerm(
        func=safety_mdp.free_body_ori_b_fov,
        params={"anchor_body_name": "torso_link", **fov_params},
        noise=safety_mdp.SignedUniformScaleNoiseCfg(
            min_mag=BOX_OBS_SCALE_NOISE_MIN,
            max_mag=BOX_OBS_SCALE_NOISE_MAX,
        ),
        delay_min_lag=BOX_OBS_DELAY_MIN_LAG,
        delay_max_lag=BOX_OBS_DELAY_MAX_LAG,
        history_length=3,
        flatten_history_dim=True,
    )
    actor_terms["free_body_visible"] = ObsTerm(
        func=safety_mdp.free_body_visible_fov,
        params=dict(fov_params),
        noise=None,
        delay_min_lag=BOX_OBS_DELAY_MIN_LAG,
        delay_max_lag=BOX_OBS_DELAY_MAX_LAG,
        history_length=3,
        flatten_history_dim=True,
    )

    cfg.metrics["fov_visible_rate"] = MetricTerm(
        func=safety_mdp.free_body_fov_visible,
        params=dict(fov_params),
        reduce="mean",
    )
    return cfg


def sprout_left_jab_safety_fov_no_dr_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """FOV-gated left-jab variant without domain randomization (disables push, DR, and obs noise)."""
    cfg = sprout_left_jab_safety_fov_env_cfg(play=play)
    remove_domain_randomization(cfg)
    return cfg


def sprout_left_jab_safety_fov_pelvis_bound_env_cfg(
    play: bool = False,
    pelvis_threshold: float = 0.30,
) -> ManagerBasedRlEnvCfg:
    """FOV-gated left-jab variant adding a 30 cm global pelvis-deviation safety cost & termination."""
    cfg = sprout_left_jab_safety_fov_env_cfg(play=play)
    cfg.terminations["pelvis_pos"] = DoneTerm(
        func=safety_mdp.bad_body_global_pos,
        params={
            "command_name": "motion",
            "body_name": "pelvis_link",
            "threshold": pelvis_threshold,
        },
    )
    cfg.events["record_safety_signal"].params["pelvis_pos_threshold"] = pelvis_threshold
    cfg.events["record_safety_signal"].params["pelvis_body_name"] = "pelvis_link"
    cfg.events["record_safety_signal"].params["pelvis_violation_base_cost"] = 1.0
    return cfg


def sprout_left_jab_safety_fov_adv2p_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Two-player adversarial FOV-gated left-jab task with bounded human-proxy XY steering.

    Augments ``Safety-Left-Jab-Residual-FOV-Sprout-v0`` with a 2-DOF adversarial disturbance
    action (``human_proxy_dstb``) that applies bounded horizontal acceleration forces to
    ``human_proxy`` while preserving human speed bounds (<= 1.15 m/s), robot-torso keep-out
    (>= 0.48 m), and untouched clear episodes. When ``human_proxy_dstb == 0``, physics are
    identical to the nominal 1P task.
    """
    cfg = sprout_left_jab_safety_fov_env_cfg(play=play)
    cfg.actions["human_proxy_dstb"] = safety_mdp.HumanProxySteeringActionCfg(
        entity_name="human_proxy",
        body_name="human_proxy",
        robot_entity_name="robot",
        keepout_follow_robot_body="torso_link",
        max_accel=2.5,
        max_speed=1.15,
        vel_brake_gain=8.0,
        keepout_center_xy=(0.12, 0.02),
        keepout_radius=0.48,
        keepout_margin=0.08,
        keepout_repulse_stiffness=60.0,
        keepout_repulse_damping=12.0,
        front_barrier_enabled=True,
        front_azimuth_min_deg=-55.0,
        front_azimuth_max_deg=85.0,
        front_barrier_margin=0.08,
        front_repulse_stiffness=30.0,
        front_repulse_damping=8.0,
        front_max_repulse_accel=4.5,
        max_total_accel=8.0,
        respect_clear_episodes=True,
    )
    cfg.metrics["dstb_action_norm"] = MetricTerm(
        func=safety_mdp.residual_action_norm,
        params={"action_name": "human_proxy_dstb"},
        reduce="mean",
    )
    return cfg


def sprout_arms_raised_safety_fov_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Sprout hands-in-front (arms raised) with ZED FOV-gated, 1-2 step delayed, noisy actor box observations.

    Uses a translation-only (3 slide DOFs, no contact-induced rotation) incoming box with startup
    mass randomized in 10-35 kg, sampled from a 30-degree cone along +X moving toward and through
    the robot at 0.2-1.0 m/s so robot contact force visibly decelerates/stops slow and medium boxes
    while faster impacts exceed 0.7 m/s on the frozen base policy.
    """
    cfg = sprout_left_jab_safety_fov_env_cfg(play=play)

    cfg.episode_length_s = 5.0
    cfg.viewer.distance = 3.1
    cfg.viewer.elevation = -18.0
    cfg.viewer.azimuth = 118.0
    cfg.viewer.lookat = (0.35, 0.0, 0.78)

    cfg.scene.entities["human_proxy"] = get_human_proxy_cfg(
        mass=ARMS_RAISED_PROXY_MASS,
        init_pos=(2.0, 0.0, 0.92),
        translation_only=True,
    )

    motion_cmd = cfg.commands["motion"]
    assert isinstance(motion_cmd, mdp.MotionCommandCfg)
    motion_cmd.motion_file = DEFAULT_ARMS_RAISED_MOTION_FILE
    motion_cmd.sampling_mode = "start"

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, safety_mdp.ResidualJointPositionActionCfg)
    joint_pos_action.base_policy_checkpoint = DEFAULT_ARMS_RAISED_BASE_CHECKPOINT

    critic_terms = cfg.observations["critic"].terms
    impact_force_term = critic_terms.pop("impact_contact_force_norm")
    critic_terms["right_hand_to_free_body_pos_b"] = ObsTerm(
        func=safety_mdp.body_to_free_body_pos_b,
        params={
            "body_name": "right_gripper_lower_link",
            "entity_name": "human_proxy",
            "robot_name": "robot",
            "anchor_body_name": "torso_link",
        },
    )
    critic_terms["right_hand_to_free_body_vel_b"] = ObsTerm(
        func=safety_mdp.body_to_free_body_vel_b,
        params={
            "body_name": "right_gripper_lower_link",
            "entity_name": "human_proxy",
            "robot_name": "robot",
            "anchor_body_name": "torso_link",
        },
    )
    critic_terms["impact_contact_force_norm"] = impact_force_term

    cfg.events["human_proxy_mass"] = EventTerm(
        func=safety_mdp.randomize_human_proxy_mass,
        mode="startup",
        params={
            "mass_range": ARMS_RAISED_PROXY_MASS_RANGE,
            "entity_name": "human_proxy",
            "body_name": "human_proxy",
        },
    )

    if play:
        cfg.events["reset_human_proxy"] = EventTerm(
            func=safety_mdp.play_reset_human_proxy_state_incoming_cone,
            mode="reset",
            params={"entity_name": "human_proxy"},
        )
    else:
        cfg.events["reset_human_proxy"] = EventTerm(
            func=safety_mdp.reset_human_proxy_state_incoming_cone,
            mode="reset",
            params={
                "entity_name": "human_proxy",
                "clear_prob": 0.15,
                "target_center_xy": (-0.059, 0.0),
                "target_lateral_jitter": 0.08,
                "cone_half_angle_deg": 15.0,
                "speed_range": (0.2, 1.0),
                "t_hand_range": (1.0, 1.8),
                "hand_contact_radius": 0.51,
                "spawn_r_range": (0.85, 2.60),
                "z_range": (0.84, 0.98),
                "yaw_jitter": 0.10,
                "episode_horizon_s": 5.0,
            },
        )

    return cfg


def sprout_arms_raised_safety_fov_no_dr_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """FOV-gated arms-raised variant without domain randomization (disables push, DR, mass DR, and obs noise)."""
    cfg = sprout_arms_raised_safety_fov_env_cfg(play=play)
    remove_domain_randomization(cfg)
    cfg.events.pop("human_proxy_mass", None)
    return cfg
