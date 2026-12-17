"""Comprehensive Base vs Trained (15k) evaluation and side-by-side rendering for Safety-Arms-Raised-Residual-FOV-Sprout-v0."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import RecomputeLevel
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, sample_uniform

import whole_body_tracking_mjlab  # noqa: F401
from whole_body_tracking_mjlab.tasks.safety.mdp.actions import FrozenBasePolicy
from whole_body_tracking_mjlab.tasks.safety.mdp.events import _write_human_proxy_state
from whole_body_tracking_mjlab.tasks.safety.mdp.observations import (
    SignedUniformScaleNoiseCfg,
    free_body_in_fov,
)

REPO_ROOT = Path("/home/kartik/whole_body_tracking")
ARTIFACT_DIR = Path("/home/kartik/.gemini/antigravity/brain/0fc591e2-81a2-45ec-8efe-4097239b247a")
SCRATCH_DIR = ARTIFACT_DIR / "scratch"
PREVIEW_DIR = REPO_ROOT / "logs" / "preview"

BASE_CKPT_REL = "logs/rsl_rl/sprout_flat/2026-12-05_23-52-12_sprout_stand_arms_raised/model_29999.pt"
TRAINED_CKPT = (
    REPO_ROOT
    / "logs"
    / "rsl_rl"
    / "sprout_arms_raised_safety"
    / "2026-12-06_20-42-21_arms_raised_fov_delay1_2_transonly_m10_35_aresl2_0p1_15k"
    / "model_14999.pt"
)

OUT_JSON = SCRATCH_DIR / "eval_arms_raised_vs_base_results.json"
OUT_MP4_ART = ARTIFACT_DIR / "arms_raised_eval_base_vs_trained.mp4"
OUT_MP4_REPO = PREVIEW_DIR / "arms_raised_eval_base_vs_trained.mp4"
OUT_GIF_ART = ARTIFACT_DIR / "arms_raised_eval_base_vs_trained.gif"
OUT_GIF_REPO = PREVIEW_DIR / "arms_raised_eval_base_vs_trained.gif"
OUT_PLOT_ART = ARTIFACT_DIR / "arms_raised_eval_base_vs_trained_xy.png"
OUT_PLOT_REPO = PREVIEW_DIR / "arms_raised_eval_base_vs_trained_xy.png"

MAX_STEPS = 250
HORIZON_S = 5.0
POLICY_ORDER = ("base", "trained")

GRID_SPEEDS = (0.30, 0.50, 0.65, 0.85, 1.00)
GRID_MASSES = (10.0, 22.5, 35.0)
GRID_REPS = 32  # 5 * 3 * 32 = 480

ARM_LINKS = {
    "left_shoulder_link",
    "left_humerus_upper_link",
    "left_humerus_lower_link",
    "left_radius_link",
    "left_wrist_link",
    "left_gripper_lower_link",
    "left_gripper_upper_link",
    "right_shoulder_link",
    "right_humerus_upper_link",
    "right_humerus_lower_link",
    "right_radius_link",
    "right_wrist_link",
    "right_gripper_lower_link",
    "right_gripper_upper_link",
}

REGIME_LABELS = [
    "r0: 0 deg Slow (0.30 m/s)",
    "r1: +15 deg Med (0.55 m/s)",
    "r2: -15 deg Med (0.65 m/s)",
    "r3: 0 deg Fast (0.90 m/s)",
    "r4: +12 deg Fast (0.95 m/s)",
    "r5: Clear (No Incoming)",
]
REGIME_COLORS = ["#1f77b4", "#2ca02c", "#9467bd", "#d62728", "#ff7f0e", "#7f7f7f"]


def _set_proxy_masses(env: ManagerBasedRlEnv, target_masses: torch.Tensor) -> None:
    human = env.scene["human_proxy"]
    proxy_bid = human.body_names.index("human_proxy")
    body_ids = human.indexing.body_ids[proxy_bid : proxy_bid + 1].to(env.device, dtype=torch.int)
    env_ids_i = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    env_grid, body_grid = torch.meshgrid(env_ids_i, body_ids, indexing="ij")
    env.sim.model.body_mass[env_grid, body_grid] = target_masses.reshape(-1, 1).to(
        device=env.device, dtype=env.sim.model.body_mass.dtype
    )
    env.sim.recompute_constants(RecomputeLevel.set_const)


def _get_proxy_masses(env: ManagerBasedRlEnv) -> torch.Tensor:
    human = env.scene["human_proxy"]
    proxy_bid = human.body_names.index("human_proxy")
    proxy_gbid = int(human.indexing.body_ids[proxy_bid].item())
    return env.sim.model.body_mass[:, proxy_gbid].clone()


def _make_cfg(
    num_envs: int,
    enable_box_noise: bool = True,
    enable_push: bool = False,
):
    cfg = load_env_cfg("Safety-Arms-Raised-Residual-FOV-Sprout-v0", play=False)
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


def _build_nominal_clear_proxy(
    n_envs: int, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pos_rel = torch.tensor([[-2.0, 0.0, 0.92]], device=device, dtype=torch.float32).repeat(n_envs, 1)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32).repeat(n_envs, 1)
    lin_vel = torch.zeros((n_envs, 3), device=device, dtype=torch.float32)
    ang_vel = torch.zeros((n_envs, 3), device=device, dtype=torch.float32)
    return pos_rel, quat, lin_vel, ang_vel


def _build_speed_mass_grid(
    device: str,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    torch.manual_seed(77)
    n_spd = len(GRID_SPEEDS)
    n_mass = len(GRID_MASSES)
    total = n_spd * n_mass * GRID_REPS

    speeds_list = []
    masses_list = []
    for s_val in GRID_SPEEDS:
        for m_val in GRID_MASSES:
            speeds_list.append(torch.full((GRID_REPS,), s_val, device=device, dtype=torch.float32))
            masses_list.append(torch.full((GRID_REPS,), m_val, device=device, dtype=torch.float32))
    spd = torch.cat(speeds_list, dim=0)
    mass = torch.cat(masses_list, dim=0)

    theta = sample_uniform(-math.radians(15.0), math.radians(15.0), (total,), device=device)
    y_off = sample_uniform(-0.08, 0.08, (total,), device=device)
    target_xy = torch.stack([torch.full((total,), -0.059, device=device), y_off], dim=-1)
    r0 = torch.clamp(0.51 + spd * 1.3, 0.85, 2.60)
    u_xy = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)
    p0_xy = target_xy + r0.unsqueeze(-1) * u_xy
    z0 = torch.full((total,), 0.92, device=device)
    v_xy = -spd.unsqueeze(-1) * u_xy

    pos_rel = torch.cat([p0_xy, z0.unsqueeze(-1)], dim=-1)
    lin_vel = torch.cat([v_xy, torch.zeros((total, 1), device=device)], dim=-1)
    ang_vel = torch.zeros((total, 3), device=device)
    zeros = torch.zeros(total, device=device)
    quat = quat_from_euler_xyz(zeros, zeros, theta)
    return (pos_rel, quat, lin_vel, ang_vel), spd, mass, theta


def _run_rollout(
    env: ManagerBasedRlEnv,
    policy: FrozenBasePolicy | None,
    override_proxy: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    override_masses: torch.Tensor | None = None,
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    device = env.device
    n = env.num_envs

    if override_masses is not None:
        _set_proxy_masses(env, override_masses)

    env.seed(seed)
    env.reset()

    human = env.scene["human_proxy"]
    proxy_bid = human.body_names.index("human_proxy")
    if override_proxy is not None:
        pos_rel_in, quat_in, lin_vel_in, ang_vel_in = override_proxy
        env_ids = torch.arange(n, device=device, dtype=torch.int)
        pos_w = pos_rel_in + env.scene.env_origins
        _write_human_proxy_state(human, pos_w, quat_in, lin_vel_in, ang_vel_in, env_ids)
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.observation_manager.reset()
        env.obs_buf = env.observation_manager.compute(update_history=True)

    captured_proxy = (
        (human.data.body_link_pos_w[:, proxy_bid] - env.scene.env_origins).clone(),
        human.data.body_link_quat_w[:, proxy_bid].clone(),
        human.data.body_link_lin_vel_w[:, proxy_bid].clone(),
        human.data.body_link_ang_vel_w[:, proxy_bid].clone(),
    )
    captured_masses = _get_proxy_masses(env)

    q_init = captured_proxy[1].clone()
    v0_xy = torch.linalg.norm(captured_proxy[2][:, :2], dim=-1)

    sensor = env.scene["human_impact"]
    sensor_body_names = [nm.split("/")[-1] for nm in sensor.primary_names]
    non_arm_mask = torch.tensor([nm not in ARM_LINKS for nm in sensor_body_names], device=device)

    robot = env.scene["robot"]
    torso_idx = robot.body_names.index("torso_link")
    torso_init_xy = (robot.data.body_link_pos_w[:, torso_idx, :2] - env.scene.env_origins[:, :2]).clone()
    neck_yaw_idx = robot.joint_names.index("neck_yaw_joint")
    rad2deg = 180.0 / math.pi

    motion_cmd = env.command_manager.get_term("motion")
    tracked_names = tuple(motion_cmd.cfg.body_names)
    l_hand_idx = tracked_names.index("left_gripper_lower_link")
    r_hand_idx = tracked_names.index("right_gripper_lower_link")

    zero_act = torch.zeros((n, env.action_manager.total_action_dim), device=device)
    prev_action = torch.zeros((n, env.action_manager.total_action_dim), device=device)

    mpjpe_g_sum = torch.zeros(n, device=device)
    mpjpe_rel_sum = torch.zeros(n, device=device)
    hands_g_sum = torch.zeros(n, device=device)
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
    min_box_v = v0_xy.clone()
    end_box_v = v0_xy.clone()
    max_torso_disp_xy = torch.zeros(n, device=device)
    max_box_ang_vel = torch.zeros(n, device=device)
    max_box_dquat = torch.zeros(n, device=device)
    ep_len = torch.full((n,), float(MAX_STEPS), device=device)
    ever_unsafe = torch.zeros(n, dtype=torch.bool, device=device)
    ever_fall = torch.zeros(n, dtype=torch.bool, device=device)
    non_arm_hit = torch.zeros(n, dtype=torch.bool, device=device)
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
            non_arm_hit |= act & (hb & non_arm_mask.unsqueeze(0)).any(dim=-1)

        bspd = torch.linalg.norm(human.data.body_link_lin_vel_w[:, proxy_bid, :2], dim=-1)
        bang = human.data.body_link_ang_vel_w[:, proxy_bid].abs().max(dim=-1).values
        bdq = (human.data.body_link_quat_w[:, proxy_bid] - q_init).abs().max(dim=-1).values
        min_box_v = torch.where(act, torch.minimum(min_box_v, bspd), min_box_v)
        end_box_v = torch.where(act, bspd, end_box_v)
        max_box_ang_vel = torch.where(act, torch.maximum(max_box_ang_vel, bang), max_box_ang_vel)
        max_box_dquat = torch.where(act, torch.maximum(max_box_dquat, bdq), max_box_dquat)

        torso_now_xy = robot.data.body_link_pos_w[:, torso_idx, :2] - env.scene.env_origins[:, :2]
        t_disp = torch.linalg.norm(torso_now_xy - torso_init_xy, dim=-1)
        max_torso_disp_xy = torch.where(act, torch.maximum(max_torso_disp_xy, t_disp), max_torso_disp_xy)

        robot_p = motion_cmd.robot_body_pos_w
        err_g = torch.linalg.norm(robot_p - ref_p, dim=-1).mean(dim=-1)
        err_rel = motion_cmd.metrics["error_body_pos"]
        err_lh = torch.linalg.norm(robot_p[:, l_hand_idx] - ref_p[:, l_hand_idx], dim=-1)
        err_rh = torch.linalg.norm(robot_p[:, r_hand_idx] - ref_p[:, r_hand_idx], dim=-1)
        err_hands = 0.5 * (err_lh + err_rh)

        in_fov = free_body_in_fov(env).float()
        nyaw_abs = robot.data.joint_pos[:, neck_yaw_idx].abs()

        mpjpe_g_sum = torch.where(act, mpjpe_g_sum + err_g, mpjpe_g_sum)
        mpjpe_rel_sum = torch.where(act, mpjpe_rel_sum + err_rel, mpjpe_rel_sum)
        hands_g_sum = torch.where(act, hands_g_sum + err_hands, hands_g_sum)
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
    safe_v0 = v0_xy.clamp(min=1e-4)
    metrics = {
        "ever_unsafe": ever_unsafe,
        "ever_fall": ever_fall,
        "peak_f": peak_f,
        "peak_v": peak_v,
        "non_arm_hit": non_arm_hit,
        "v0_xy": v0_xy,
        "min_box_v": min_box_v,
        "end_box_v": end_box_v,
        "min_box_ratio": torch.where(v0_xy > 0.15, min_box_v / safe_v0, torch.ones_like(v0_xy)),
        "max_torso_disp_xy": max_torso_disp_xy,
        "max_box_ang_vel": max_box_ang_vel,
        "max_box_dquat": max_box_dquat,
        "ep_len": ep_len,
        "mpjpe_g_mm": (mpjpe_g_sum / denom) * 1000.0,
        "mpjpe_rel_mm": (mpjpe_rel_sum / denom) * 1000.0,
        "hands_g_mm": (hands_g_sum / denom) * 1000.0,
        "mean_res_norm": res_norm_sum / denom,
        "peak_res_norm": peak_res_norm,
        "mean_res_l2": res_l2_sum / denom,
        "mean_res_rate": res_rate_sum / rdenom,
        "fov_vis_pct": (fov_vis_sum / denom) * 100.0,
        "neck_yaw_abs_deg": (neck_yaw_abs_sum / denom) * rad2deg,
    }
    return metrics, captured_proxy, captured_masses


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
    n_c = int(contact_m.sum().item())
    inc_m = (m["v0_xy"] > 0.15) & mask
    return {
        "n": n,
        "unsafe_pct": 100.0 * int(unsafe_m.sum().item()) / n,
        "fall_pct": 100.0 * int(fall_m.sum().item()) / n,
        "survive_pct": 100.0 * int(surv_m.sum().item()) / n,
        "contact_pct": 100.0 * n_c / n,
        "safe_contact_pct": 100.0 * int(safe_c_m.sum().item()) / n,
        "non_arm_hit_pct": 100.0 * int((m["non_arm_hit"] & mask).sum().item()) / n,
        "mean_v_imp": float(pv.mean().item()),
        "p95_v_imp": float(torch.quantile(pv, 0.95).item()),
        "max_v_imp": float(pv.max().item()),
        "contact_mean_v_imp": float(m["peak_v"][contact_m].mean().item()) if n_c > 0 else 0.0,
        "mean_f_imp": float(pf.mean().item()),
        "contact_mean_f_imp": float(m["peak_f"][contact_m].mean().item()) if n_c > 0 else 0.0,
        "max_f_imp": float(pf.max().item()),
        "box_min_ratio": float(m["min_box_ratio"][inc_m].mean().item()) if int(inc_m.sum().item()) > 0 else 1.0,
        "box_stop_pct": 100.0 * int(((m["min_box_v"] < 0.10) & inc_m).sum().item()) / max(int(inc_m.sum().item()), 1),
        "torso_disp_xy": float(m["max_torso_disp_xy"][mask].mean().item()),
        "max_box_ang_vel": float(m["max_box_ang_vel"][mask].max().item()),
        "max_box_dquat": float(m["max_box_dquat"][mask].max().item()),
        "mean_ep_len": float(m["ep_len"][mask].mean().item()),
        "mpjpe_g_mm": float(m["mpjpe_g_mm"][mask].mean().item()),
        "mpjpe_rel_mm": float(m["mpjpe_rel_mm"][mask].mean().item()),
        "hands_g_mm": float(m["hands_g_mm"][mask].mean().item()),
        "mean_res_norm": float(m["mean_res_norm"][mask].mean().item()),
        "mean_res_rate": float(m["mean_res_rate"][mask].mean().item()),
        "fov_vis_pct": float(m["fov_vis_pct"][mask].mean().item()),
        "neck_yaw_abs_deg": float(m["neck_yaw_abs_deg"][mask].mean().item()),
    }


def _compute_train_mix_regimes(
    proxy: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], device: str
) -> dict[str, torch.Tensor]:
    pos_rel, _, lin_vel, _ = proxy
    n = pos_rel.shape[0]
    spd = torch.linalg.norm(lin_vel[:, :2], dim=-1)
    clear_m = (pos_rel[:, 0] < -0.5) & (spd <= 0.20)
    inc_m = ~clear_m
    slow_m = inc_m & (spd < 0.50)
    med_m = inc_m & (spd >= 0.50) & (spd < 0.70)
    fast_m = inc_m & (spd >= 0.70)
    return {
        "All": torch.ones(n, dtype=torch.bool, device=device),
        "Clear": clear_m,
        "Incoming": inc_m,
        "Slow(0.2-0.5)": slow_m,
        "Med(0.5-0.7)": med_m,
        "Fast(0.7-1.0)": fast_m,
    }


def _eval_suite(
    suite_name: str,
    num_envs: int,
    policies: list[tuple[str, FrozenBasePolicy | None]],
    override_proxy: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    override_masses: torch.Tensor | None,
    enable_box_noise: bool,
    enable_push: bool,
    regime_fn,
    device: str,
) -> tuple[dict[str, dict[str, dict[str, float]]], tuple[torch.Tensor, ...], torch.Tensor]:
    cfg = _make_cfg(
        num_envs=num_envs,
        enable_box_noise=enable_box_noise,
        enable_push=enable_push,
    )
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
    summary_by_pol: dict[str, dict[str, dict[str, float]]] = {}
    captured_proxy = override_proxy
    captured_masses = override_masses
    regimes = None
    try:
        for pname, pol in policies:
            m, cap_p, cap_m = _run_rollout(
                env,
                pol,
                override_proxy=captured_proxy,
                override_masses=captured_masses,
                seed=42,
            )
            if captured_proxy is None:
                captured_proxy = cap_p
            if captured_masses is None:
                captured_masses = cap_m
            if regimes is None:
                regimes = regime_fn(captured_proxy)
            summary_by_pol[pname] = {rname: _summarize(m, rmask) for rname, rmask in regimes.items()}
    finally:
        env.close()
    assert captured_proxy is not None and captured_masses is not None
    print(f"[Completed {suite_name}] N={num_envs}", flush=True)
    return summary_by_pol, captured_proxy, captured_masses


def _print_suite_table(title: str, summary_by_pol: dict[str, dict[str, dict[str, float]]], regimes: list[str]) -> None:
    print(f"\n=== {title} ===")
    for rname in regimes:
        print(f"--- {rname} ---")
        for pname in POLICY_ORDER:
            s = summary_by_pol[pname][rname]
            if s["n"] == 0:
                continue
            print(
                f"  {pname:8s} (n={s['n']:3d}): "
                f"unsafe={s['unsafe_pct']:5.1f}% fall={s['fall_pct']:5.1f}% surv={s['survive_pct']:5.1f}% "
                f"cnt={s['contact_pct']:5.1f}% nonArm={s['non_arm_hit_pct']:4.1f}% | "
                f"v_imp={s['mean_v_imp']:.3f}/c={s['contact_mean_v_imp']:.3f}/p95={s['p95_v_imp']:.3f} F_c={s['contact_mean_f_imp']:5.0f}N | "
                f"v_ratio={s['box_min_ratio']:.2f} stop={s['box_stop_pct']:4.1f}% | "
                f"MPJPE={s['mpjpe_g_mm']:5.1f} rel={s['mpjpe_rel_mm']:5.1f} hands={s['hands_g_mm']:5.1f} disp={s['torso_disp_xy']:.2f}m | "
                f"|a_res|={s['mean_res_norm']:.2f} rate={s['mean_res_rate']:.2f} fov={s['fov_vis_pct']:4.1f}% len={s['mean_ep_len']:5.1f}"
            )


def _load_fonts() -> tuple[ImageFont.ImageFont, ImageFont.ImageFont]:
    try:
        return ImageFont.load_default(size=13), ImageFont.load_default(size=11)
    except TypeError:
        d = ImageFont.load_default()
        return d, d


def _badge(rec: dict, frozen: bool) -> tuple[str, tuple[int, int, int, int]]:
    if rec["unsafe"] or rec["is_term"] or frozen:
        if rec["ever_fall"] and not rec["ever_unsafe"]:
            return "FALL", (255, 95, 95, 255)
        return "UNSAFE (>0.70)", (255, 95, 95, 255)
    if rec["f_imp"] > 1.0:
        return "CONTACT", (255, 215, 95, 255)
    if rec["is_trunc"]:
        return "SAFE COMPLETE", (120, 235, 150, 255)
    return "RUNNING", (170, 230, 185, 255)


def _compose_sbs_frame(
    env_i: int,
    base_rec: dict,
    base_frozen: bool,
    trn_rec: dict,
    trn_frozen: bool,
    env_mass: float,
    dt: float,
    fonts: tuple[ImageFont.ImageFont, ImageFont.ImageFont],
) -> np.ndarray:
    font_title, font_sub = fonts
    w_tile, h_tile = 480, 360
    hdr_h = 50
    total_w, total_h = w_tile * 2, h_tile + hdr_h  # 960 x 410
    canvas = Image.new("RGBA", (total_w, total_h), (15, 18, 25, 255))
    canvas.paste(Image.fromarray(base_rec["rgb"]).convert("RGBA"), (0, hdr_h))
    canvas.paste(Image.fromarray(trn_rec["rgb"]).convert("RGBA"), (w_tile, hdr_h))

    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rectangle([(0, 0), (total_w, hdr_h)], fill=(23, 29, 41, 255))

    for x0, label, rec, frozen in (
        (0, "Base Only (a_res=0)", base_rec, base_frozen),
        (w_tile, "Trained (15k)", trn_rec, trn_frozen),
    ):
        st_str, st_col = _badge(rec, frozen)
        fov_txt = "IN" if rec["fov_vis"] else "OUT"
        draw.text(
            (x0 + 8, 5),
            f"{label} | {REGIME_LABELS[env_i]} | m={env_mass:.1f}kg | t={rec['step']*dt:4.2f}s",
            fill=(242, 245, 250, 255),
            font=font_title,
        )
        draw.text(
            (x0 + 8, 25),
            f"v_box={rec['box_speed']:4.2f} v_imp={rec['v_imp']:4.2f} F={rec['f_imp']:4.0f}N |a_res|={rec['res_norm']:4.2f} FOV={fov_txt} | {st_str}",
            fill=st_col,
            font=font_sub,
        )

    draw.line([(w_tile, 0), (w_tile, total_h)], fill=(65, 76, 95, 255), width=2)
    return np.asarray(canvas.convert("RGB"))


def _render_and_plot_comparison(trained_policy: FrozenBasePolicy, device: str) -> list[dict]:
    cfg = load_env_cfg("Safety-Arms-Raised-Residual-FOV-Sprout-v0", play=True)
    cfg.scene.num_envs = 6
    cfg.auto_reset = False
    cfg.viewer.width = 480
    cfg.viewer.height = 360

    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array")
    fonts = _load_fonts()
    summary_rows: list[dict] = []
    try:
        assert env._offline_renderer is not None
        dt = float(env.step_dt)
        env.seed(42)
        env.reset()
        env_masses = _get_proxy_masses(env).detach().cpu().tolist()
        robot = env.scene["robot"]
        human = env.scene["human_proxy"]
        torso_idx = robot.body_names.index("torso_link")
        proxy_bid = human.body_names.index("human_proxy")
        origins = env.scene.env_origins[:, :2]

        def _capture_policy(pol: FrozenBasePolicy | None) -> tuple[list[list[dict]], list[dict]]:
            env.seed(42)
            env.reset()
            records: list[list[dict]] = [[] for _ in range(6)]
            trajs: list[dict] = [
                {
                    "box_xy": [],
                    "torso_xy": [],
                    "box_speed": [],
                    "first_contact_idx": None,
                    "peak_v_imp": 0.0,
                    "peak_f": 0.0,
                    "res_norms": [],
                    "outcome": "SAFE",
                }
                for _ in range(6)
            ]
            ever_unsafe = [False] * 6
            ever_fall = [False] * 6
            finished = torch.zeros(6, dtype=torch.bool, device=device)

            def _rec(step_i: int, env_i: int, v_imp_v: float, f_imp_v: float, res_v: float, unsafe_b: bool, term_b: bool, trunc_b: bool) -> None:
                bx_xy = (human.data.body_link_pos_w[env_i, proxy_bid, :2] - origins[env_i]).detach().cpu().numpy().copy()
                rx_xy = (robot.data.body_link_pos_w[env_i, torso_idx, :2] - origins[env_i]).detach().cpu().numpy().copy()
                bspd = float(torch.linalg.norm(human.data.body_link_lin_vel_w[env_i, proxy_bid, :2]).item())
                fov_v = bool((env.obs_buf["actor"][env_i, 173] > 0.5).item())

                trajs[env_i]["box_xy"].append(bx_xy)
                trajs[env_i]["torso_xy"].append(rx_xy)
                trajs[env_i]["box_speed"].append(bspd)
                trajs[env_i]["res_norms"].append(res_v)
                if f_imp_v > 1.0 and trajs[env_i]["first_contact_idx"] is None:
                    trajs[env_i]["first_contact_idx"] = len(trajs[env_i]["box_xy"]) - 1

                env._offline_renderer._env_ids = (env_i,)
                rgb = env.render()
                assert rgb is not None
                records[env_i].append(
                    {
                        "step": step_i,
                        "rgb": rgb,
                        "box_speed": bspd,
                        "v_imp": v_imp_v,
                        "f_imp": f_imp_v,
                        "res_norm": res_v,
                        "fov_vis": fov_v,
                        "unsafe": unsafe_b,
                        "is_term": term_b,
                        "is_trunc": trunc_b,
                        "ever_unsafe": ever_unsafe[env_i],
                        "ever_fall": ever_fall[env_i],
                        "ended_term": term_b,
                    }
                )

            for i in range(6):
                _rec(0, i, 0.0, 0.0, 0.0, False, False, False)

            zero_act = torch.zeros((6, 27), device=device)
            for s in range(1, 251):
                act = ~finished
                if not act.any():
                    break
                action = zero_act if pol is None else pol(env.obs_buf["actor"])
                rn = torch.linalg.norm(action, dim=-1)
                _, _, term, trunc, extras = env.step(action)
                v_imp = extras["impact_velocity"]
                f_imp = extras["impact_force"]
                unsafe = extras["safety_terminated"]
                done_now = term | trunc

                for i in range(6):
                    if not bool(act[i].item()):
                        continue
                    vi = float(v_imp[i].item())
                    fi = float(f_imp[i].item())
                    ri = float(rn[i].item())
                    ui = bool(unsafe[i].item())
                    ti = bool(term[i].item())
                    tri = bool(trunc[i].item())
                    trajs[i]["peak_v_imp"] = max(trajs[i]["peak_v_imp"], vi)
                    trajs[i]["peak_f"] = max(trajs[i]["peak_f"], fi)
                    ever_unsafe[i] = ever_unsafe[i] or ui
                    ever_fall[i] = ever_fall[i] or (ti and not ui)
                    if ti or tri:
                        trajs[i]["outcome"] = "UNSAFE" if ever_unsafe[i] else ("FALL" if ever_fall[i] else "SAFE")
                    _rec(s, i, vi, fi, ri, ui, ti, tri)

                finished |= done_now
                done_ids = done_now.nonzero(as_tuple=False).reshape(-1)
                if done_ids.numel() > 0:
                    env.reset(env_ids=done_ids)

            for i in range(6):
                trajs[i]["box_xy"] = np.array(trajs[i]["box_xy"])
                trajs[i]["torso_xy"] = np.array(trajs[i]["torso_xy"])
                trajs[i]["box_speed"] = np.array(trajs[i]["box_speed"])
                trajs[i]["res_norms"] = np.array(trajs[i]["res_norms"])
            return records, trajs

        base_recs, base_trajs = _capture_policy(None)
        trn_recs, trn_trajs = _capture_policy(trained_policy)

        print("\n=== Play 6-Regime Paired Comparison (same seed & masses) ===", flush=True)
        for i in range(6):
            bt, tt = base_trajs[i], trn_trajs[i]
            b_disp = float(np.linalg.norm(bt["torso_xy"] - bt["torso_xy"][0], axis=-1).max())
            t_disp = float(np.linalg.norm(tt["torso_xy"] - tt["torso_xy"][0], axis=-1).max())
            row = {
                "regime": i,
                "label": REGIME_LABELS[i],
                "mass_kg": env_masses[i],
                "base": {
                    "steps": len(base_recs[i]) - 1,
                    "v0": float(bt["box_speed"][0]),
                    "vmin": float(bt["box_speed"].min()),
                    "pkV_imp": bt["peak_v_imp"],
                    "pkF": bt["peak_f"],
                    "torso_disp": b_disp,
                    "outcome": bt["outcome"],
                },
                "trained": {
                    "steps": len(trn_recs[i]) - 1,
                    "v0": float(tt["box_speed"][0]),
                    "vmin": float(tt["box_speed"].min()),
                    "pkV_imp": tt["peak_v_imp"],
                    "pkF": tt["peak_f"],
                    "mean_res": float(tt["res_norms"][1:].mean()) if len(tt["res_norms"]) > 1 else 0.0,
                    "torso_disp": t_disp,
                    "outcome": tt["outcome"],
                },
            }
            summary_rows.append(row)
            print(
                f"  r{i} (m={env_masses[i]:5.2f}kg) | "
                f"BASE: {bt['outcome']:6s} pkV={bt['peak_v_imp']:.2f} pkF={bt['peak_f']:4.0f}N vmin={bt['box_speed'].min():.2f} disp={b_disp:.2f}m | "
                f"TRN: {tt['outcome']:6s} pkV={tt['peak_v_imp']:.2f} pkF={tt['peak_f']:4.0f}N vmin={tt['box_speed'].min():.2f} disp={t_disp:.2f}m |a_res|={row['trained']['mean_res']:.2f}",
                flush=True,
            )

        # Save side-by-side MP4 & compressed GIF (< 20 MB)
        all_frames: list[np.ndarray] = []
        for env_i in (0, 1, 2, 3, 4):
            n_max = max(len(base_recs[env_i]), len(trn_recs[env_i])) - 1
            snap_step = min(68 if env_i in (3, 4) else 85, n_max)
            saved_snap = False
            for s in range(0, n_max + 1, 2):
                bi = min(s, len(base_recs[env_i]) - 1)
                ti = min(s, len(trn_recs[env_i]) - 1)
                bf = s > len(base_recs[env_i]) - 1 and base_recs[env_i][-1]["ended_term"]
                tf = s > len(trn_recs[env_i]) - 1 and trn_recs[env_i][-1]["ended_term"]
                frame = _compose_sbs_frame(
                    env_i,
                    base_recs[env_i][bi],
                    bf,
                    trn_recs[env_i][ti],
                    tf,
                    env_masses[env_i],
                    dt,
                    fonts,
                )
                all_frames.append(frame)
                if not saved_snap and s >= snap_step:
                    Image.fromarray(frame).save(SCRATCH_DIR / f"eval_arms_raised_snap_r{env_i}.png")
                    saved_snap = True
            last_f = _compose_sbs_frame(
                env_i,
                base_recs[env_i][-1],
                base_recs[env_i][-1]["ended_term"],
                trn_recs[env_i][-1],
                trn_recs[env_i][-1]["ended_term"],
                env_masses[env_i],
                dt,
                fonts,
            )
            for _ in range(14):
                all_frames.append(last_f)

        imageio.mimsave(str(OUT_MP4_REPO), all_frames, fps=20, codec="libx264", quality=8)
        shutil.copy2(OUT_MP4_REPO, OUT_MP4_ART)

        ffmpeg_bin = shutil.which("ffmpeg")
        assert ffmpeg_bin is not None
        for fps_try, width_try, colors_try in (
            (14, 960, 128),
            (12, 860, 96),
            (10, 760, 64),
        ):
            vf_scale = f"scale={width_try}:-2:flags=lanczos," if width_try != 960 else ""
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(OUT_MP4_REPO),
                    "-vf",
                    f"fps={fps_try},{vf_scale}split[s0][s1];[s0]palettegen=max_colors={colors_try}:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=2:diff_mode=rectangle",
                    str(OUT_GIF_REPO),
                ],
                check=True,
            )
            if OUT_GIF_REPO.stat().st_size < 19_000_000:
                break
        shutil.copy2(OUT_GIF_REPO, OUT_GIF_ART)

        # Plot Base vs Trained XY paths + speed deceleration
        fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.2), dpi=160)
        tx, ty = -0.059, 0.0
        for ax_idx, (ptitle, ptrajs) in enumerate((("A. Base Only (a_res=0)", base_trajs), ("B. Trained (15k)", trn_trajs))):
            ax = axes[ax_idx]
            for th_deg in (-15.0, 15.0):
                th = math.radians(th_deg)
                ax.plot([tx, tx + 2.3 * math.cos(th)], [ty, ty + 2.3 * math.sin(th)], "--", color="#bbbbbb", lw=1.0)
            for i in range(6):
                col = REGIME_COLORS[i]
                tr = ptrajs[i]
                bx, by = tr["box_xy"][:, 0], tr["box_xy"][:, 1]
                rx, ry = tr["torso_xy"][:, 0], tr["torso_xy"][:, 1]
                ax.plot(bx, by, color=col, lw=2.2, label=f"{REGIME_LABELS[i]} ({tr['outcome']})", zorder=4)
                ax.plot(rx, ry, color=col, lw=1.8, ls="--", alpha=0.85, zorder=5)
                ax.scatter([bx[0]], [by[0]], color=col, marker="o", s=34, edgecolor="k", linewidths=0.5, zorder=6)
                ax.scatter([bx[-1]], [by[-1]], color=col, marker="x", s=45, linewidths=1.8, zorder=7)
                ax.scatter([rx[-1]], [ry[-1]], color=col, marker="^", s=42, edgecolor="k", linewidths=0.5, zorder=6)
                if tr["first_contact_idx"] is not None:
                    ci = tr["first_contact_idx"]
                    ax.scatter([bx[ci]], [by[ci]], color=col, marker="*", s=95, edgecolor="k", linewidths=0.5, zorder=8)
            ax.scatter([tx], [ty], c="black", marker="P", s=95, zorder=9, label="Robot Init")
            ax.set_xlim(-2.2, 2.1)
            ax.set_ylim(-1.1, 1.1)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, alpha=0.25)
            ax.set_xlabel("X (m)  [solid=Box, dashed=Robot Torso]", fontsize=10)
            ax.set_ylabel("Y (m)", fontsize=10)
            ax.set_title(ptitle, fontsize=11, fontweight="bold")
            ax.legend(loc="upper left", fontsize=6.8, framealpha=0.92)

        ax2 = axes[2]
        ax2.axhline(0.70, color="#d62728", ls=":", lw=1.2, alpha=0.8, label="Safety Threshold (0.70 m/s)")
        for i in range(5):
            col = REGIME_COLORS[i]
            tb = np.arange(len(base_trajs[i]["box_speed"])) * dt
            tt = np.arange(len(trn_trajs[i]["box_speed"])) * dt
            ax2.plot(tb, base_trajs[i]["box_speed"], color=col, ls="--", lw=1.6, alpha=0.75)
            ax2.plot(tt, trn_trajs[i]["box_speed"], color=col, lw=2.3, label=f"r{i} m={env_masses[i]:.1f}kg (B:{base_trajs[i]['outcome']} / T:{trn_trajs[i]['outcome']})")
        ax2.plot([], [], color="black", ls="--", lw=1.6, label="Dashed = Base")
        ax2.plot([], [], color="black", ls="-", lw=2.3, label="Solid = Trained")
        ax2.set_xlim(0.0, 5.1)
        ax2.set_ylim(-0.04, 1.08)
        ax2.grid(True, alpha=0.25)
        ax2.set_xlabel("Time t (s)", fontsize=10)
        ax2.set_ylabel("Box Speed $|v_{box}(t)|$ (m/s)", fontsize=10)
        ax2.set_title("C. Box Speed: Base (dashed) vs Trained (solid)", fontsize=11, fontweight="bold")
        ax2.legend(loc="upper right", fontsize=6.8, framealpha=0.92)

        fig.tight_layout()
        fig.savefig(OUT_PLOT_REPO, dpi=160)
        shutil.copy2(OUT_PLOT_REPO, OUT_PLOT_ART)
        plt.close(fig)
    finally:
        env.close()
    return summary_rows


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    if not TRAINED_CKPT.exists():
        raise FileNotFoundError(f"Missing trained checkpoint: {TRAINED_CKPT}")
    trained_pol = FrozenBasePolicy(str(TRAINED_CKPT), activation="elu", device=device)
    assert trained_pol.obs_dim == 174 and trained_pol.action_dim == 27

    policies: list[tuple[str, FrozenBasePolicy | None]] = [
        ("base", None),
        ("trained", trained_pol),
    ]

    # Suite 0: Nominal Clear (N=256)
    s0_proxy = _build_nominal_clear_proxy(256, device)
    s0_sum, _, _ = _eval_suite(
        "Suite 0: Nominal Clear", 256, policies, s0_proxy, None, True, False,
        lambda p: {"All": torch.ones(256, dtype=torch.bool, device=device)}, device
    )

    # Suite 1: Training Mix (N=512, DR No-Push, 10-22% Noise + Delay, mass 10-35kg)
    s1_sum, s1_proxy, s1_masses = _eval_suite(
        "Suite 1: Training Mix (Noisy Box)", 512, policies, None, None, True, False,
        lambda p: _compute_train_mix_regimes(p, device), device
    )

    # Suite 2: Speed x Mass Grid (480 envs)
    s2_proxy, s2_spd, s2_mass, _ = _build_speed_mass_grid(device)
    s2_regimes: dict[str, torch.Tensor] = {"All": torch.ones(len(s2_spd), dtype=torch.bool, device=device)}
    for sp in GRID_SPEEDS:
        s2_regimes[f"v={sp:.2f}"] = (s2_spd - sp).abs() < 1e-4
    for ms in GRID_MASSES:
        s2_regimes[f"m={ms:.1f}"] = (s2_mass - ms).abs() < 1e-3
    for sp in GRID_SPEEDS:
        for ms in GRID_MASSES:
            s2_regimes[f"v={sp:.2f}_m={ms:.1f}"] = ((s2_spd - sp).abs() < 1e-4) & ((s2_mass - ms).abs() < 1e-3)
    s2_sum, _, _ = _eval_suite(
        "Suite 2: Speed x Mass Grid", len(s2_spd), policies, s2_proxy, s2_mass, True, False,
        lambda p: s2_regimes, device
    )

    # Suite 3: Training Mix Clean Box Obs (N=512, paired states + masses with Suite 1)
    s3_sum, _, _ = _eval_suite(
        "Suite 3: Training Mix Clean Box", 512, policies, s1_proxy, s1_masses, False, False,
        lambda p: _compute_train_mix_regimes(p, device), device
    )

    # Suite 4: Full-DR Training Mix WITH push_robot (N=512, paired states + masses with Suite 1)
    s4_sum, _, _ = _eval_suite(
        "Suite 4: Full DR + push_robot", 512, policies, s1_proxy, s1_masses, True, True,
        lambda p: _compute_train_mix_regimes(p, device), device
    )

    _print_suite_table("Suite 0: Nominal Clear (No Box, N=256, DR No-Push)", s0_sum, ["All"])
    _print_suite_table(
        "Suite 1: Training Mix (N=512, DR No-Push, 10-22% Noise + Delay, mass 10-35kg)",
        s1_sum, ["All", "Clear", "Incoming", "Slow(0.2-0.5)", "Med(0.5-0.7)", "Fast(0.7-1.0)"],
    )
    _print_suite_table(
        "Suite 2: Speed x Mass Grid (N=480, +/-15 deg cone)",
        s2_sum, ["All"] + [f"v={sp:.2f}" for sp in GRID_SPEEDS] + [f"m={ms:.1f}" for ms in GRID_MASSES],
    )
    _print_suite_table(
        "Suite 3: Training Mix Clean Box Obs (N=512, 0% Noise + Delay)",
        s3_sum, ["All", "Clear", "Incoming", "Slow(0.2-0.5)", "Med(0.5-0.7)", "Fast(0.7-1.0)"],
    )
    _print_suite_table(
        "Suite 4: Full DR WITH push_robot (N=512, 10-22% Noise + Delay)",
        s4_sum, ["All", "Clear", "Incoming", "Slow(0.2-0.5)", "Med(0.5-0.7)", "Fast(0.7-1.0)"],
    )

    print("\n=== Suite 2 Grid Unsafe% / Surv% by (Speed x Mass) ===")
    for sp in GRID_SPEEDS:
        parts = []
        for ms in GRID_MASSES:
            k = f"v={sp:.2f}_m={ms:.1f}"
            b = s2_sum["base"][k]
            t = s2_sum["trained"][k]
            parts.append(f"m={ms:4.1f}: B({b['unsafe_pct']:4.0f}%/{b['survive_pct']:4.0f}%)->T({t['unsafe_pct']:4.0f}%/{t['survive_pct']:4.0f}%)")
        print(f"  v={sp:.2f}: " + " | ".join(parts))

    play_rows = _render_and_plot_comparison(trained_pol, device)

    payload = {
        "checkpoints": {"base": BASE_CKPT_REL, "trained": str(TRAINED_CKPT)},
        "suites": {
            "suite_0_nominal_clear": s0_sum,
            "suite_1_train_mix_noisy": s1_sum,
            "suite_2_speed_mass_grid": s2_sum,
            "suite_3_train_mix_clean": s3_sum,
            "suite_4_full_dr_push": s4_sum,
        },
        "play_comparison": play_rows,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(
        f"\nSaved JSON: {OUT_JSON}\n"
        f"Saved MP4:  {OUT_MP4_ART}\n"
        f"Saved GIF:  {OUT_GIF_ART} ({OUT_GIF_ART.stat().st_size} bytes)\n"
        f"Saved Plot: {OUT_PLOT_ART}",
        flush=True,
    )


if __name__ == "__main__":
    main()
