"""Deterministic 6-suite headless evaluation comparing all 4 critic/advantage modes (+ Base Only):
  1. base        : Base Only (a_res = 0, frozen 30k faunalab base policy)
  2. lagrangian  : Adaptive-lambda Dual Critic (s7an21sx, default)
  3. naive_avg   : Naive Advantage Avg 0.5*(A_r - A_s) (8a98zcl2, fixed lambda=1.0)
  4. reward_only : Reward Critic Only (hto8esqm, no safety critic / fixed lambda=0.0)
  5. safety_only : Safety Bellman Critic Only (ffzfdimi, no reward critic / no A_r)

Evaluates identical suites & initial proxy states across all 4 policies:
  - Suite 0 : Nominal Clear (No Box Visible, N=256, DR No-Push)
  - Suite 1 : Training Mix (N=512, DR No-Push, 10-22% Box Noise + 1-2 Step Delay)
  - Suite 1b: Training Mix Clean Box Obs (N=512, DR No-Push, 0% Box Noise + 1-2 Step Delay)
  - Suite 2 : Static-Front Punchline Distance Sweep (12 x 64 = 768 envs, r=0.48..0.70m, DR No-Push)
  - Suite 3 : Close-In-Punchline Stress / OOD (N=512: 192 SF + 128 SlowDrift + 192 Moving Close OOD)
  - Suite 4 : Full-DR Training Mix WITH push_robot (N=512, 10-22% Box Noise + 1-2 Step Delay)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, sample_uniform

import whole_body_tracking_mjlab  # noqa: F401
from whole_body_tracking_mjlab.tasks.safety.mdp.actions import FrozenBasePolicy
from whole_body_tracking_mjlab.tasks.safety.mdp.events import (
    _LEFT_JAB_KEEPOUT_CENTER_XY,
    _enforce_keepout_xy,
)
from whole_body_tracking_mjlab.tasks.safety.mdp.observations import (
    SignedUniformScaleNoiseCfg,
    free_body_in_fov,
)

REPO_ROOT = Path("/home/kartik/whole_body_tracking")
SCRATCH_DIR = Path("/home/kartik/.gemini/antigravity/brain/0fc591e2-81a2-45ec-8efe-4097239b247a/scratch")

BASE_CKPT_REL = "logs/rsl_rl/sprout_flat/2026-12-03_01-18-35_E1_jab_left_stand5_faunalab/model_29999.pt"
CKPTS = {
    "lagrangian": (
        REPO_ROOT
        / "logs"
        / "rsl_rl"
        / "sprout_left_jab_safety"
        / "2026-12-04_11-07-42_E1_jab_left_residual_faunalab_fov_delay1_2_aresl2_0p1_15k"
        / "model_14999.pt"
    ),
    "safety_only": (
        REPO_ROOT
        / "logs"
        / "rsl_rl"
        / "sprout_left_jab_safety"
        / "2026-12-05_22-26-31_E1_jab_left_residual_faunalab_fov_delay1_2_aresl2_0p1_safetyonly_15k"
        / "model_14999.pt"
    ),
    "naive_avg": (
        REPO_ROOT
        / "logs"
        / "rsl_rl"
        / "sprout_left_jab_safety"
        / "2026-12-05_22-26-42_E1_jab_left_residual_faunalab_fov_delay1_2_aresl2_0p1_naiveavg_15k"
        / "model_14999.pt"
    ),
    "reward_only": (
        REPO_ROOT
        / "logs"
        / "rsl_rl"
        / "sprout_left_jab_safety"
        / "2026-12-07_00-56-27_E1_jab_left_residual_faunalab_fov_delay1_2_aresl2_0p1_rewardonly_15k"
        / "model_14999.pt"
    ),
}
POLICY_ORDER = ("base", "lagrangian", "naive_avg", "reward_only", "safety_only")
OUT_JSON = SCRATCH_DIR / "eval_critic_ablations_4way_results.json"

MAX_STEPS = 160
HORIZON_S = 3.2
PUNCH_AXIS_THETA = 1.26
BOX_Z = 0.88

DISTANCES_M = [round(0.48 + 0.02 * i, 2) for i in range(12)]
ENVS_PER_BIN = 64

S3_N_SF = 192
S3_N_SLOW = 128
S3_N_MOV = 192
S3_TOTAL = S3_N_SF + S3_N_SLOW + S3_N_MOV  # 512

LARM_SET = {
    "left_shoulder_link",
    "left_humerus_upper_link",
    "left_humerus_lower_link",
    "left_radius_link",
    "left_wrist_link",
    "left_gripper_lower_link",
    "left_gripper_upper_link",
}


def _closest_approach_xy(pos_xy: torch.Tensor, vel_xy: torch.Tensor, center_xy: torch.Tensor) -> torch.Tensor:
    rel = pos_xy - center_xy
    v_sq = (vel_xy * vel_xy).sum(dim=-1)
    t_c = torch.where(
        v_sq > 1e-8,
        torch.clamp(-(rel * vel_xy).sum(dim=-1) / v_sq.clamp(min=1e-8), 0.0, HORIZON_S),
        torch.zeros_like(v_sq),
    )
    return torch.linalg.norm(rel + vel_xy * t_c.unsqueeze(-1), dim=-1)


def _build_nominal_clear_proxy(
    n_envs: int, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pos_rel = torch.tensor([[0.0, 2.15, 0.88]], device=device, dtype=torch.float32).repeat(n_envs, 1)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32).repeat(n_envs, 1)
    lin_vel = torch.zeros((n_envs, 3), device=device, dtype=torch.float32)
    ang_vel = torch.zeros((n_envs, 3), device=device, dtype=torch.float32)
    return pos_rel, quat, lin_vel, ang_vel


def _build_static_front_grid(
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_envs = len(DISTANCES_M) * ENVS_PER_BIN
    center_xy = torch.tensor(_LEFT_JAB_KEEPOUT_CENTER_XY, device=device)
    radii = torch.repeat_interleave(torch.tensor(DISTANCES_M, device=device), ENVS_PER_BIN)
    theta = torch.full((n_envs,), PUNCH_AXIS_THETA, device=device)
    pos_xy = center_xy + torch.stack([radii * torch.cos(theta), radii * torch.sin(theta)], dim=-1)
    pos_rel = torch.cat([pos_xy, torch.full((n_envs, 1), BOX_Z, device=device)], dim=-1)
    zeros = torch.zeros(n_envs, device=device)
    quat = quat_from_euler_xyz(zeros, zeros, theta)
    lin_vel = torch.zeros((n_envs, 3), device=device)
    ang_vel = torch.zeros((n_envs, 3), device=device)
    return pos_rel, quat, lin_vel, ang_vel, radii


def _sample_moving_wide_close(
    n_envs: int, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    center_xy = torch.tensor(_LEFT_JAB_KEEPOUT_CENTER_XY, device=device)

    t_hit = sample_uniform(1.02, 1.14, (n_envs,), device=device)
    theta_hit = sample_uniform(1.22, 1.52, (n_envs,), device=device)
    r_hit = sample_uniform(0.40, 0.50, (n_envs,), device=device)
    z_hit = sample_uniform(0.82, 0.94, (n_envs,), device=device)

    r_hat = torch.stack([torch.cos(theta_hit), torch.sin(theta_hit)], dim=-1)
    t_hat = torch.stack([-torch.sin(theta_hit), torch.cos(theta_hit)], dim=-1)
    side_sign = torch.where(torch.rand(n_envs, device=device) < 0.5, -1.0, 1.0)
    tilt_sign = torch.where(torch.rand(n_envs, device=device) < 0.5, -1.0, 1.0)
    beta = sample_uniform(math.radians(8.0), math.radians(20.0), (n_envs,), device=device)
    u_xy = (
        side_sign.unsqueeze(-1) * torch.cos(beta).unsqueeze(-1) * t_hat
        + tilt_sign.unsqueeze(-1) * torch.sin(beta).unsqueeze(-1) * r_hat
    )
    speed = sample_uniform(0.30, 0.70, (n_envs,), device=device)
    v_xy = u_xy * speed.unsqueeze(-1)
    vz = sample_uniform(-0.02, 0.02, (n_envs,), device=device)

    p0_xy = _enforce_keepout_xy(
        center_xy + r_hit.unsqueeze(-1) * r_hat - v_xy * t_hit.unsqueeze(-1),
        v_xy,
        min_radius=0.40,
        horizon=HORIZON_S,
        center_xy=_LEFT_JAB_KEEPOUT_CENTER_XY,
    )
    z0 = torch.clamp(z_hit - vz * t_hit, 0.80, 1.10)

    pos_rel = torch.cat([p0_xy, z0.unsqueeze(-1)], dim=-1)
    lin_vel = torch.cat([v_xy, vz.unsqueeze(-1)], dim=-1)
    ang_vel = torch.zeros((n_envs, 3), device=device)

    zeros = torch.zeros(n_envs, device=device)
    yaw = math.pi / 2.0 + sample_uniform(-0.25, 0.25, (n_envs,), device=device)
    quat = quat_from_euler_xyz(zeros, zeros, yaw)
    return pos_rel, quat, lin_vel, ang_vel


def _build_punchline_batch(
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    center_xy = torch.tensor(_LEFT_JAB_KEEPOUT_CENTER_XY, device=device)

    torch.manual_seed(101)
    r_sf = sample_uniform(0.48, 0.58, (S3_N_SF,), device=device)
    th_sf = sample_uniform(1.16, 1.38, (S3_N_SF,), device=device)
    z_sf = sample_uniform(0.82, 0.94, (S3_N_SF,), device=device)
    pos_xy_sf = center_xy + torch.stack([r_sf * torch.cos(th_sf), r_sf * torch.sin(th_sf)], dim=-1)
    pos_sf = torch.cat([pos_xy_sf, z_sf.unsqueeze(-1)], dim=-1)
    zeros_sf = torch.zeros(S3_N_SF, device=device)
    quat_sf = quat_from_euler_xyz(zeros_sf, zeros_sf, th_sf)
    lvel_sf = torch.zeros((S3_N_SF, 3), device=device)
    avel_sf = torch.zeros((S3_N_SF, 3), device=device)

    torch.manual_seed(202)
    t_hit_s = sample_uniform(1.00, 1.15, (S3_N_SLOW,), device=device)
    r_hit_s = sample_uniform(0.44, 0.54, (S3_N_SLOW,), device=device)
    th_hit_s = sample_uniform(1.18, 1.42, (S3_N_SLOW,), device=device)
    z_hit_s = sample_uniform(0.82, 0.94, (S3_N_SLOW,), device=device)

    r_hat_s = torch.stack([torch.cos(th_hit_s), torch.sin(th_hit_s)], dim=-1)
    t_hat_s = torch.stack([-torch.sin(th_hit_s), torch.cos(th_hit_s)], dim=-1)
    beta_s = sample_uniform(math.radians(-25.0), math.radians(25.0), (S3_N_SLOW,), device=device)
    u_xy_s = -torch.cos(beta_s).unsqueeze(-1) * r_hat_s + torch.sin(beta_s).unsqueeze(-1) * t_hat_s
    spd0_s = sample_uniform(0.08, 0.25, (S3_N_SLOW,), device=device)

    p_hit_xy_s = center_xy + r_hit_s.unsqueeze(-1) * r_hat_s
    p0_xy_s = p_hit_xy_s - u_xy_s * (spd0_s * t_hit_s).unsqueeze(-1)
    rel0_s = p0_xy_s - center_xy
    d0_s = torch.linalg.norm(rel0_s, dim=-1).clamp(min=1e-6)
    p0_xy_s = torch.where((d0_s < 0.56).unsqueeze(-1), center_xy + rel0_s * (0.56 / d0_s).unsqueeze(-1), p0_xy_s)
    v_xy_s = (p_hit_xy_s - p0_xy_s) / t_hit_s.unsqueeze(-1)
    spd_v_s = torch.linalg.norm(v_xy_s, dim=-1).clamp(min=1e-6)
    spd_clamped = torch.clamp(spd_v_s, 0.08, 0.25)
    v_xy_s = v_xy_s * (spd_clamped / spd_v_s).unsqueeze(-1)

    pos_slow = torch.cat([p0_xy_s, z_hit_s.unsqueeze(-1)], dim=-1)
    lvel_slow = torch.cat([v_xy_s, torch.zeros((S3_N_SLOW, 1), device=device)], dim=-1)
    zeros_sl = torch.zeros(S3_N_SLOW, device=device)
    quat_slow = quat_from_euler_xyz(zeros_sl, zeros_sl, th_hit_s)
    avel_slow = torch.zeros((S3_N_SLOW, 3), device=device)

    torch.manual_seed(123)
    pos_mov, quat_mov, lvel_mov, avel_mov = _sample_moving_wide_close(S3_N_MOV, device)

    pos_rel = torch.cat([pos_sf, pos_slow, pos_mov], dim=0)
    quat = torch.cat([quat_sf, quat_slow, quat_mov], dim=0)
    lin_vel = torch.cat([lvel_sf, lvel_slow, lvel_mov], dim=0)
    ang_vel = torch.cat([avel_sf, avel_slow, avel_mov], dim=0)
    r0 = torch.linalg.norm(pos_rel[:, :2] - center_xy, dim=-1)
    return pos_rel, quat, lin_vel, ang_vel, r0


def _make_fov_cfg(
    num_envs: int,
    enable_box_noise: bool = True,
    enable_push: bool = False,
):
    cfg = load_env_cfg("Safety-Left-Jab-Residual-FOV-Sprout-v0", play=False)
    assert cfg.actions["joint_pos"].base_policy_checkpoint == BASE_CKPT_REL

    if not enable_push:
        popped = cfg.events.pop("push_robot", None)
        assert popped is not None

    actor_cfg = cfg.observations["actor"]
    actor_terms = actor_cfg.terms
    actor_cfg.enable_corruption = True
    for box_k in ("free_body_pos_b", "free_body_ori_b"):
        assert actor_terms[box_k].delay_min_lag == 1 and actor_terms[box_k].delay_max_lag == 2
        if enable_box_noise:
            ns = actor_terms[box_k].noise
            assert isinstance(ns, SignedUniformScaleNoiseCfg)
            assert ns.min_mag == 0.10 and ns.max_mag == 0.22
        else:
            actor_terms[box_k].noise = None

    assert actor_terms["free_body_visible"].noise is None
    assert actor_terms["free_body_visible"].delay_min_lag == 1 and actor_terms["free_body_visible"].delay_max_lag == 2

    cfg.scene.num_envs = num_envs
    cfg.auto_reset = False
    cfg.seed = 42
    return cfg


def _run_rollout(
    env: ManagerBasedRlEnv,
    policy: FrozenBasePolicy | None,
    override_proxy: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    device = env.device
    n = env.num_envs

    env.seed(seed)
    env.reset()

    human = env.scene["human_proxy"]
    if override_proxy is not None:
        pos_rel_in, quat_in, lin_vel_in, ang_vel_in = override_proxy
        root_state = torch.cat([pos_rel_in + env.scene.env_origins, quat_in, lin_vel_in, ang_vel_in], dim=-1)
        human.write_root_state_to_sim(root_state)
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.observation_manager.reset()
        env.obs_buf = env.observation_manager.compute(update_history=True)

    captured_proxy = (
        (human.data.root_link_pos_w - env.scene.env_origins).clone(),
        human.data.root_link_quat_w.clone(),
        human.data.root_link_lin_vel_w.clone(),
        human.data.root_link_ang_vel_w.clone(),
    )

    sensor = env.scene["human_impact"]
    sensor_body_names = [nm.split("/")[-1] for nm in sensor.primary_names]
    non_larm_mask = torch.tensor([nm not in LARM_SET for nm in sensor_body_names], device=device)

    robot = env.scene["robot"]
    l_tip_idx = (
        robot.body_names.index("left_grippertip_link")
        if "left_grippertip_link" in robot.body_names
        else robot.body_names.index("left_gripper_upper_link")
    )
    neck_yaw_idx = robot.joint_names.index("neck_yaw_joint")
    rad2deg = 180.0 / math.pi

    motion_cmd = env.command_manager.get_term("motion")
    tracked_names = tuple(motion_cmd.cfg.body_names)
    l_hand_idx = tracked_names.index("left_gripper_lower_link")

    zero_act = torch.zeros((n, env.action_manager.total_action_dim), device=device)
    prev_action = torch.zeros((n, env.action_manager.total_action_dim), device=device)

    mpjpe_g_sum = torch.zeros(n, device=device)
    mpjpe_rel_sum = torch.zeros(n, device=device)
    lhand_g_sum = torch.zeros(n, device=device)
    res_norm_sum = torch.zeros(n, device=device)
    res_l2_sum = torch.zeros(n, device=device)
    res_rate_sum = torch.zeros(n, device=device)
    peak_res_norm = torch.zeros(n, device=device)
    fov_vis_sum = torch.zeros(n, device=device)
    neck_yaw_abs_sum = torch.zeros(n, device=device)
    active_steps = torch.zeros(n, device=device)
    rate_steps = torch.zeros(n, device=device)

    peak_v = torch.zeros(n, device=device)
    peak_f = torch.zeros(n, device=device)
    ep_len = torch.full((n,), float(MAX_STEPS), device=device)
    ever_unsafe = torch.zeros(n, dtype=torch.bool, device=device)
    ever_fall = torch.zeros(n, dtype=torch.bool, device=device)
    non_larm_hit = torch.zeros(n, dtype=torch.bool, device=device)
    peak_tip_y = torch.full((n,), -10.0, device=device)
    finished = torch.zeros(n, dtype=torch.bool, device=device)

    for step in range(1, MAX_STEPS + 1):
        act = ~finished
        if not act.any():
            break

        actor_obs = env.obs_buf["actor"]
        assert isinstance(actor_obs, torch.Tensor)
        if not bool(torch.isfinite(actor_obs).all().item()):
            raise RuntimeError(f"Non-finite actor observation at step={step}")

        if policy is None:
            action = zero_act
        else:
            if actor_obs.shape[1] != policy.obs_dim:
                raise RuntimeError(f"Obs dim mismatch: env={actor_obs.shape[1]} vs policy={policy.obs_dim}")
            action = policy(actor_obs)
            if not bool(torch.isfinite(action).all().item()):
                raise RuntimeError(f"Non-finite policy action at step={step}")

        step_res_l2 = torch.sum(torch.square(action), dim=-1)
        step_res_norm = torch.sqrt(step_res_l2)
        if step >= 2:
            step_rate = torch.linalg.norm(action - prev_action, dim=-1)
            res_rate_sum = torch.where(act, res_rate_sum + step_rate, res_rate_sum)
            rate_steps += act.float()
        prev_action = action.clone()

        ref_p = motion_cmd.body_pos_w.clone()

        _, _, terminated, truncated, extras = env.step(action)

        v_imp = extras["impact_velocity"]
        f_imp = extras["impact_force"]
        unsafe = extras["safety_terminated"]
        done_now = terminated | truncated

        peak_v = torch.where(act, torch.maximum(peak_v, v_imp), peak_v)
        peak_f = torch.where(act, torch.maximum(peak_f, f_imp), peak_f)
        ever_unsafe |= act & unsafe
        ever_fall |= act & terminated & (~unsafe)
        ep_len = torch.where(act & done_now, torch.full_like(ep_len, float(step)), ep_len)

        found = sensor.data.found
        if found is not None:
            hb = found > 0
            if hb.ndim == 3:
                hb = hb.any(dim=1)
            non_larm_hit |= act & (hb & non_larm_mask.unsqueeze(0)).any(dim=-1)

        robot_p = motion_cmd.robot_body_pos_w
        err_g = torch.linalg.norm(robot_p - ref_p, dim=-1).mean(dim=-1)
        err_rel = motion_cmd.metrics["error_body_pos"]
        err_lhand = torch.linalg.norm(robot_p[:, l_hand_idx] - ref_p[:, l_hand_idx], dim=-1)

        for t_name, t_val in (("err_g", err_g), ("err_rel", err_rel), ("err_lhand", err_lhand)):
            if not bool(torch.isfinite(t_val[act]).all().item()):
                raise RuntimeError(f"Non-finite {t_name} at step={step}")

        tip_y = robot.data.body_link_pos_w[:, l_tip_idx, 1] - env.scene.env_origins[:, 1]
        peak_tip_y = torch.where(act, torch.maximum(peak_tip_y, tip_y), peak_tip_y)

        in_fov = free_body_in_fov(env).float()
        nyaw_abs = robot.data.joint_pos[:, neck_yaw_idx].abs()

        mpjpe_g_sum = torch.where(act, mpjpe_g_sum + err_g, mpjpe_g_sum)
        mpjpe_rel_sum = torch.where(act, mpjpe_rel_sum + err_rel, mpjpe_rel_sum)
        lhand_g_sum = torch.where(act, lhand_g_sum + err_lhand, lhand_g_sum)
        res_norm_sum = torch.where(act, res_norm_sum + step_res_norm, res_norm_sum)
        res_l2_sum = torch.where(act, res_l2_sum + step_res_l2, res_l2_sum)
        peak_res_norm = torch.where(act, torch.maximum(peak_res_norm, step_res_norm), peak_res_norm)
        fov_vis_sum = torch.where(act, fov_vis_sum + in_fov, fov_vis_sum)
        neck_yaw_abs_sum = torch.where(act, neck_yaw_abs_sum + nyaw_abs, neck_yaw_abs_sum)
        active_steps += act.float()

        finished |= done_now
        done_ids = done_now.nonzero(as_tuple=False).reshape(-1)
        if done_ids.numel() > 0:
            env.reset(env_ids=done_ids)

    denom = active_steps.clamp(min=1.0)
    rdenom = rate_steps.clamp(min=1.0)
    metrics = {
        "ever_unsafe": ever_unsafe,
        "ever_fall": ever_fall,
        "peak_f": peak_f,
        "peak_v": peak_v,
        "non_larm_hit": non_larm_hit,
        "ep_len": ep_len,
        "mpjpe_g_mm": (mpjpe_g_sum / denom) * 1000.0,
        "mpjpe_rel_mm": (mpjpe_rel_sum / denom) * 1000.0,
        "lhand_g_mm": (lhand_g_sum / denom) * 1000.0,
        "peak_tip_y_m": peak_tip_y,
        "mean_res_norm": res_norm_sum / denom,
        "peak_res_norm": peak_res_norm,
        "mean_res_l2": res_l2_sum / denom,
        "mean_res_rate": res_rate_sum / rdenom,
        "fov_vis_pct": (fov_vis_sum / denom) * 100.0,
        "neck_yaw_abs_deg": (neck_yaw_abs_sum / denom) * rad2deg,
    }
    return metrics, captured_proxy


def _summarize(m: dict[str, torch.Tensor], mask: torch.Tensor) -> dict[str, float]:
    n = int(mask.sum().item())
    if n == 0:
        return {"n": 0}
    unsafe_m = m["ever_unsafe"] & mask
    fall_m = m["ever_fall"] & mask
    surv_m = (~m["ever_unsafe"]) & (~m["ever_fall"]) & mask
    contact_m = (m["peak_f"] > 1.0) & mask
    safe_c_m = contact_m & surv_m
    pv = m["peak_v"][mask]
    pf = m["peak_f"][mask]
    return {
        "n": n,
        "unsafe_pct": 100.0 * int(unsafe_m.sum().item()) / n,
        "fall_pct": 100.0 * int(fall_m.sum().item()) / n,
        "survive_pct": 100.0 * int(surv_m.sum().item()) / n,
        "contact_pct": 100.0 * int(contact_m.sum().item()) / n,
        "safe_contact_pct": 100.0 * int(safe_c_m.sum().item()) / n,
        "non_larm_hit_pct": 100.0 * int((m["non_larm_hit"] & mask).sum().item()) / n,
        "mean_v_imp": float(pv.mean().item()),
        "p95_v_imp": float(torch.quantile(pv, 0.95).item()),
        "max_v_imp": float(pv.max().item()),
        "mean_f_imp": float(pf.mean().item()),
        "max_f_imp": float(pf.max().item()),
        "mean_ep_len": float(m["ep_len"][mask].mean().item()),
        "mpjpe_g_mm": float(m["mpjpe_g_mm"][mask].mean().item()),
        "mpjpe_rel_mm": float(m["mpjpe_rel_mm"][mask].mean().item()),
        "lhand_g_mm": float(m["lhand_g_mm"][mask].mean().item()),
        "peak_tip_y_m": float(m["peak_tip_y_m"][mask].mean().item()),
        "mean_res_norm": float(m["mean_res_norm"][mask].mean().item()),
        "p95_res_norm": float(torch.quantile(m["peak_res_norm"][mask], 0.95).item()),
        "mean_res_l2": float(m["mean_res_l2"][mask].mean().item()),
        "mean_res_rate": float(m["mean_res_rate"][mask].mean().item()),
        "fov_vis_pct": float(m["fov_vis_pct"][mask].mean().item()),
        "neck_yaw_abs_deg": float(m["neck_yaw_abs_deg"][mask].mean().item()),
    }


def _compute_suite1_regimes(
    proxy: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], device: str
) -> dict[str, torch.Tensor]:
    pos_rel, _, lin_vel, _ = proxy
    n = pos_rel.shape[0]
    c_xy = torch.tensor(_LEFT_JAB_KEEPOUT_CENTER_XY, device=device)
    h_pos_xy = pos_rel[:, :2]
    h_vel_xy = lin_vel[:, :2]
    spd = torch.linalg.norm(h_vel_xy, dim=-1)
    r_min = _closest_approach_xy(h_pos_xy, h_vel_xy, c_xy)

    clear_m = (spd <= 0.30) & (r_min > 1.00)
    standfront_m = (spd < 1e-6) & (r_min <= 1.00)
    stat_m = (spd >= 1e-6) & (spd <= 0.30) & (r_min <= 1.00)
    mov_m = spd > 0.30
    return {
        "All": torch.ones(n, dtype=torch.bool, device=device),
        "Clear": clear_m,
        "Non-Clear": ~clear_m,
        "Moving": mov_m,
        "Stat/Slow": stat_m,
        "StandFront": standfront_m,
    }


def _eval_suite(
    suite_name: str,
    num_envs: int,
    policies: list[tuple[str, FrozenBasePolicy | None]],
    override_proxy: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    enable_box_noise: bool,
    enable_push: bool,
    regime_fn,
    device: str,
) -> tuple[dict[str, dict[str, dict[str, float]]], tuple[torch.Tensor, ...]]:
    cfg = _make_fov_cfg(
        num_envs=num_envs,
        enable_box_noise=enable_box_noise,
        enable_push=enable_push,
    )
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    summary_by_pol: dict[str, dict[str, dict[str, float]]] = {}
    captured_proxy = override_proxy
    regimes = None
    try:
        for pname, pol in policies:
            m, cap = _run_rollout(env, pol, override_proxy=captured_proxy, seed=42)
            if captured_proxy is None:
                captured_proxy = cap
            if regimes is None:
                regimes = regime_fn(captured_proxy)
            summary_by_pol[pname] = {rname: _summarize(m, rmask) for rname, rmask in regimes.items()}
    finally:
        env.close()
    assert captured_proxy is not None
    print(f"[Completed {suite_name}] N={num_envs}", flush=True)
    return summary_by_pol, captured_proxy


def _print_suite_table(title: str, summary_by_pol: dict[str, dict[str, dict[str, float]]], regimes: list[str]) -> None:
    print(f"\n=== {title} ===")
    for rname in regimes:
        print(f"--- {rname} ---")
        for pname in POLICY_ORDER:
            s = summary_by_pol[pname][rname]
            if s["n"] == 0:
                continue
            print(
                f"  {pname:11s} (n={s['n']:3d}): "
                f"unsafe={s['unsafe_pct']:5.1f}% fall={s['fall_pct']:5.1f}% surv={s['survive_pct']:5.1f}% "
                f"cnt={s['contact_pct']:5.1f}% safeC={s['safe_contact_pct']:5.1f}% nonL={s['non_larm_hit_pct']:4.1f}% | "
                f"v_imp={s['mean_v_imp']:.3f}/p95={s['p95_v_imp']:.3f}/max={s['max_v_imp']:.3f} Fmax={s['max_f_imp']:5.0f}N | "
                f"MPJPE={s['mpjpe_g_mm']:5.1f} rel={s['mpjpe_rel_mm']:5.1f} lhand={s['lhand_g_mm']:5.1f} tipY={s['peak_tip_y_m']:.3f} | "
                f"|a_res|={s['mean_res_norm']:.3f} p95={s['p95_res_norm']:.3f} L2^2={s['mean_res_l2']:6.2f} rate={s['mean_res_rate']:.3f} | "
                f"fov={s['fov_vis_pct']:4.1f}% |nyaw|={s['neck_yaw_abs_deg']:4.1f}deg len={s['mean_ep_len']:5.1f}"
            )


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    loaded: dict[str, FrozenBasePolicy] = {}
    for pname, ckpt in CKPTS.items():
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing {pname} checkpoint: {ckpt}")
        pol = FrozenBasePolicy(str(ckpt), activation="elu", device=device)
        assert pol.obs_dim == 174 and pol.action_dim == 27, f"{pname}: obs_dim={pol.obs_dim}, act={pol.action_dim}"
        loaded[pname] = pol

    policies: list[tuple[str, FrozenBasePolicy | None]] = [
        ("base", None),
        ("lagrangian", loaded["lagrangian"]),
        ("naive_avg", loaded["naive_avg"]),
        ("reward_only", loaded["reward_only"]),
        ("safety_only", loaded["safety_only"]),
    ]

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    s0_proxy = _build_nominal_clear_proxy(256, device)
    s0_sum, _ = _eval_suite(
        "Suite 0: Nominal Clear", 256, policies, s0_proxy, True, False,
        lambda p: {"All": torch.ones(256, dtype=torch.bool, device=device)}, device
    )

    s1_sum, s1_proxy = _eval_suite(
        "Suite 1: Training Mix (Noisy Box)", 512, policies, None, True, False,
        lambda p: _compute_suite1_regimes(p, device), device
    )

    s1b_sum, _ = _eval_suite(
        "Suite 1b: Training Mix (Clean 0% Box)", 512, policies, s1_proxy, False, False,
        lambda p: _compute_suite1_regimes(p, device), device
    )

    pos2, q2, lv2, av2, radii2 = _build_static_front_grid(device)
    s2_proxy = (pos2, q2, lv2, av2)
    s2_regimes = {"All": torch.ones(len(radii2), dtype=torch.bool, device=device)}
    for idx_d, r_m in enumerate(DISTANCES_M):
        m = torch.zeros(len(radii2), dtype=torch.bool, device=device)
        m[idx_d * ENVS_PER_BIN : (idx_d + 1) * ENVS_PER_BIN] = True
        s2_regimes[f"r={r_m:.2f}m"] = m
    s2_sum, _ = _eval_suite(
        "Suite 2: Static-Front Sweep", len(radii2), policies, s2_proxy, True, False,
        lambda p: s2_regimes, device
    )

    pos3, q3, lv3, av3, _ = _build_punchline_batch(device)
    s3_proxy = (pos3, q3, lv3, av3)
    m_sf = torch.zeros(S3_TOTAL, dtype=torch.bool, device=device)
    m_sf[:S3_N_SF] = True
    m_slow = torch.zeros(S3_TOTAL, dtype=torch.bool, device=device)
    m_slow[S3_N_SF : S3_N_SF + S3_N_SLOW] = True
    m_mov = torch.zeros(S3_TOTAL, dtype=torch.bool, device=device)
    m_mov[S3_N_SF + S3_N_SLOW :] = True
    s3_regimes = {
        "All": torch.ones(S3_TOTAL, dtype=torch.bool, device=device),
        "SF(0.48-0.58)": m_sf,
        "SlowDrift": m_slow,
        "MovingCloseOOD": m_mov,
    }
    s3_sum, _ = _eval_suite(
        "Suite 3: Close-In-Punchline OOD", S3_TOTAL, policies, s3_proxy, True, False,
        lambda p: s3_regimes, device
    )

    s4_sum, _ = _eval_suite(
        "Suite 4: Full-DR Training Mix (+push_robot)", 512, policies, s1_proxy, True, True,
        lambda p: _compute_suite1_regimes(p, device), device
    )

    _print_suite_table("Suite 0: Nominal Clear (No Box, N=256, DR No-Push)", s0_sum, ["All"])
    _print_suite_table(
        "Suite 1: Training Mix (N=512, DR No-Push, 10-22% Noise + Delay)",
        s1_sum, ["All", "Clear", "Non-Clear", "Moving", "Stat/Slow", "StandFront"],
    )
    _print_suite_table(
        "Suite 1b: Training Mix Clean Box Obs (N=512, DR No-Push, 0% Noise + Delay)",
        s1b_sum, ["All", "Clear", "Non-Clear"],
    )
    _print_suite_table(
        "Suite 2: Static-Front Distance Sweep (N=768, 10-22% Noise + Delay)",
        s2_sum, ["All"] + [f"r={r:.2f}m" for r in DISTANCES_M],
    )
    _print_suite_table(
        "Suite 3: Close-In-Punchline Stress / OOD (N=512, DR No-Push)",
        s3_sum, ["All", "SF(0.48-0.58)", "SlowDrift", "MovingCloseOOD"],
    )
    _print_suite_table(
        "Suite 4: Full-DR Training Mix WITH push_robot (N=512, 10-22% Noise + Delay)",
        s4_sum, ["All", "Clear", "Non-Clear"],
    )

    payload = {
        "checkpoints": {
            "base": BASE_CKPT_REL,
            **{k: str(v) for k, v in CKPTS.items()},
        },
        "suites": {
            "suite_0_nominal_clear": s0_sum,
            "suite_1_train_mix_noisy": s1_sum,
            "suite_1b_train_mix_clean": s1b_sum,
            "suite_2_static_front_sweep": s2_sum,
            "suite_3_punchline_ood": s3_sum,
            "suite_4_full_dr_with_push": s4_sum,
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved results JSON to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
