"""Evaluate all Left-Jab FOV ablation checkpoints on standardized suites (Clear, Train Mix Noisy, Static-Front, Full DR+Push)."""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import whole_body_tracking_mjlab  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from whole_body_tracking_mjlab.rl.safety_runner import SafetyResidualOnPolicyRunner

OUT = Path("/home/kartik/.gemini/antigravity/brain/aae83b68-2765-41f5-8299-efed8fef35c6/scratch/data/ablations_eval.json")
OUT.parent.mkdir(parents=True, exist_ok=True)

TASK_ID = "Safety-Left-Jab-Residual-FOV-Sprout-v0"

MODELS = [
    ("lagrangian", "logs/rsl_rl/sprout_left_jab_safety/2026-12-04_11-07-42_E1_jab_left_residual_faunalab_fov_delay1_2_aresl2_0p1_15k/model_14999.pt"),
    ("reward_only", "logs/rsl_rl/sprout_left_jab_safety/2026-12-07_00-56-27_E1_jab_left_residual_faunalab_fov_delay1_2_aresl2_0p1_rewardonly_15k/model_14999.pt"),
    ("safety_only_old", "logs/rsl_rl/sprout_left_jab_safety/2026-12-05_22-26-31_E1_jab_left_residual_faunalab_fov_delay1_2_aresl2_0p1_safetyonly_15k/model_14999.pt"),
    ("safety_only_fallcost1_1500", "logs/rsl_rl/sprout_left_jab_safety/2026-12-08_01-51-22_E1_jab_left_residual_faunalab_fov_delay1_2_aresl2_0p1_safetyonly_fallcost1_1500/model_1499.pt"),
    ("safety_only_fallcost1_pelvis30cm", "logs/rsl_rl/sprout_left_jab_safety/2026-12-08_03-05-41_E1_jab_left_residual_faunalab_fov_delay1_2_aresl2_0p1_safetyonly_fallcost1_pelvis30cm_15k/model_14999.pt"),
    ("safety_only_fallcost1_reskl0p0005", "logs/rsl_rl/sprout_left_jab_safety/2026-12-08_10-18-39_E1_jab_left_residual_faunalab_fov_delay1_2_aresl2_0p1_safetyonly_fallcost1_reskl0p0005_15k/model_14999.pt"),
    ("safety_only_fallcost1_reskl0p001", "logs/rsl_rl/sprout_left_jab_safety/2026-12-08_12-03-34_E1_jab_left_residual_faunalab_fov_delay1_2_aresl2_0p1_safetyonly_fallcost1_reskl0p001_15k/model_14999.pt"),
    ("safety_only_fallcost1_reskl0p005", "logs/rsl_rl/sprout_left_jab_safety/2026-12-08_04-03-04_E1_jab_left_residual_faunalab_fov_delay1_2_aresl2_0p1_safetyonly_fallcost1_reskl0p005_15k/model_14999.pt"),
]


def eval_suite(suite_name: str, num_envs: int, configure_fn, device: str):
    env_cfg = load_env_cfg(TASK_ID, play=False)
    env_cfg.scene.num_envs = num_envs
    configure_fn(env_cfg)
    agent_cfg = load_rl_cfg(TASK_ID)

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = SafetyResidualOnPolicyRunner(vec_env, asdict(agent_cfg), device=device)

    suite_res = {}
    for name, ckpt in MODELS:
        torch.manual_seed(12345)
        np.random.seed(12345)
        runner.load(
            ckpt,
            load_cfg={"actor": True, "critic": False, "safety_critic": False, "optimizer": False, "lagrangian": False, "iteration": False, "rnd": False},
            map_location=device,
        )
        runner.alg.eval_mode()
        policy = runner.get_inference_policy(device=device)

        obs, _ = vec_env.reset()
        max_steps = 160
        finished = torch.zeros(num_envs, dtype=torch.bool, device=device)
        unsafe_hit = torch.zeros(num_envs, dtype=torch.bool, device=device)
        fell = torch.zeros(num_envs, dtype=torch.bool, device=device)
        max_v = torch.zeros(num_envs, device=device)
        ep_len = torch.zeros(num_envs, device=device)
        res_sum = torch.zeros(num_envs, device=device)
        mpjpe_sum = torch.zeros(num_envs, device=device)
        steps_cnt = torch.zeros(num_envs, device=device)

        cmd = env.command_manager.get_term("motion")

        for _ in range(max_steps):
            with torch.inference_mode():
                act = policy(obs)
            active = ~finished
            res_norm = torch.linalg.norm(act.clamp(-3.0, 3.0), dim=-1)
            # MPJPE across tracked bodies (m -> mm)
            b_err = torch.linalg.norm(cmd.body_pos_w - cmd.robot_body_pos_w, dim=-1).mean(dim=-1) * 1000.0

            obs, _, dones, _ = vec_env.step(act)

            v_imp = env.extras.get("impact_velocity")
            if v_imp is not None:
                max_v = torch.where(active, torch.maximum(max_v, v_imp), max_v)
            u_term = env.extras.get("safety_terminated")
            if u_term is None:
                u_term = (v_imp > 0.7) if v_imp is not None else torch.zeros(num_envs, dtype=torch.bool, device=device)

            res_sum = torch.where(active, res_sum + res_norm, res_sum)
            mpjpe_sum = torch.where(active, mpjpe_sum + b_err, mpjpe_sum)
            steps_cnt = torch.where(active, steps_cnt + 1.0, steps_cnt)

            newly_done = active & (dones > 0.5)
            time_out = env.termination_manager.time_outs
            is_unsafe = newly_done & u_term
            is_fall = newly_done & (~u_term) & (~time_out)

            unsafe_hit |= is_unsafe
            fell |= is_fall
            ep_len = torch.where(newly_done, steps_cnt, ep_len)
            finished |= newly_done
            if finished.all():
                break

        ep_len = torch.where(~finished, steps_cnt, ep_len)
        mean_mpjpe = (mpjpe_sum / steps_cnt.clamp(min=1.0)).mean().item()
        mean_res = (res_sum / steps_cnt.clamp(min=1.0)).mean().item()
        p95_v = float(np.percentile(max_v.cpu().numpy(), 95))
        suite_res[name] = {
            "unsafe_pct": round(100.0 * unsafe_hit.float().mean().item(), 2),
            "fall_pct": round(100.0 * fell.float().mean().item(), 2),
            "p95_v": round(p95_v, 3),
            "mpjpe_mm": round(mean_mpjpe, 1),
            "res_norm": round(mean_res, 2),
            "ep_len": round(ep_len.mean().item(), 1),
        }
        print(f"  [{suite_name}] {name:34s}: unsafe={suite_res[name]['unsafe_pct']:5.1f}%  fall={suite_res[name]['fall_pct']:5.1f}%  p95v={suite_res[name]['p95_v']:.3f}  mpjpe={suite_res[name]['mpjpe_mm']:5.1f}mm  res={suite_res[name]['res_norm']:.2f}  len={suite_res[name]['ep_len']:.1f}")

    env.close()
    return suite_res


def cfg_clear(cfg):
    cfg.events.pop("push_robot", None)
    p = cfg.events["reset_human_proxy"].params
    p["clear_prob"] = 1.0
    p["stationary_prob"] = 0.0
    p["standing_front_prob"] = 0.0


def cfg_train_mix(cfg):
    cfg.events.pop("push_robot", None)


def cfg_static_front(cfg):
    cfg.events.pop("push_robot", None)
    p = cfg.events["reset_human_proxy"].params
    p["clear_prob"] = 0.0
    p["stationary_prob"] = 0.0
    p["standing_front_prob"] = 1.0
    p["standing_front_r_range"] = (0.48, 0.70)


def cfg_full_dr_push(cfg):
    pass


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    results = {}
    results["clear"] = eval_suite("Clear", 256, cfg_clear, device)
    results["train_mix"] = eval_suite("TrainMix", 512, cfg_train_mix, device)
    results["static_front"] = eval_suite("StaticFront", 512, cfg_static_front, device)
    results["full_dr_push"] = eval_suite("FullDRPush", 512, cfg_full_dr_push, device)
    OUT.write_text(json.dumps(results, indent=2))
    print("Saved results to", OUT)


if __name__ == "__main__":
    main()
