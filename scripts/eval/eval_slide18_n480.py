"""Run exact canonical Slide 18 evaluation for Task 1 (Left Jab) & Task 2 (Arms-Raised Hold)
using N = 480 episodes for EVERY SINGLE evaluation suite!
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/kartik/.gemini/antigravity/brain/0fc591e2-81a2-45ec-8efe-4097239b247a/scratch")
import eval_critic_ablations_4way as ev_lj
import eval_arms_raised_vs_base as ev_ar
from whole_body_tracking_mjlab.tasks.safety.mdp.actions import FrozenBasePolicy

OUT_DIR = Path("/home/kartik/.gemini/antigravity/brain/aae83b68-2765-41f5-8299-efed8fef35c6/scratch/data")
OUT_DIR.mkdir(parents=True, exist_ok=True)
N = 480


def run_left_jab(device: str):
    # Monkey-patch exact bin counts to sum to N = 480 cleanly!
    ev_lj.ENVS_PER_BIN = 40          # 12 * 40 = 480
    ev_lj.S3_N_SF = 180              # 180 + 120 + 180 = 480 (exact 3:2:3 ratio!)
    ev_lj.S3_N_SLOW = 120
    ev_lj.S3_N_MOV = 180
    ev_lj.S3_TOTAL = 480

    lag_pol = FrozenBasePolicy(str(ev_lj.CKPTS["lagrangian"]), activation="elu", device=device)
    policies = [("base", None), ("lagrangian", lag_pol)]

    all_fn = lambda p: {"All": torch.ones(N, dtype=torch.bool, device=device)}
    suites = {}
    # 0) Clear (N=480)
    clear_proxy = ev_lj._build_nominal_clear_proxy(N, device)
    s0, _ = ev_lj._eval_suite("Clear", N, policies, clear_proxy, True, False, all_fn, device)
    suites["clear"] = {k: s0[k]["All"] for k in ("base", "lagrangian")}

    # 1) Train Mix Noisy (N=480)
    s1, _ = ev_lj._eval_suite("Train Mix Noisy", N, policies, None, True, False, all_fn, device)
    suites["train_mix"] = {k: s1[k]["All"] for k in ("base", "lagrangian")}

    # 2) Static-Front (12 x 40 = 480)
    sf_pos, sf_q, sf_lv, sf_av, _ = ev_lj._build_static_front_grid(device)
    s2, _ = ev_lj._eval_suite("Static-Front", N, policies, (sf_pos, sf_q, sf_lv, sf_av), True, False, all_fn, device)
    suites["static_front"] = {k: s2[k]["All"] for k in ("base", "lagrangian")}

    # 3) Close-In OOD (180 + 120 + 180 = 480)
    o_pos, o_q, o_lv, o_av, _ = ev_lj._build_punchline_batch(device)
    s3, _ = ev_lj._eval_suite("Close-In OOD", N, policies, (o_pos, o_q, o_lv, o_av), True, False, all_fn, device)
    suites["close_in_ood"] = {k: s3[k]["All"] for k in ("base", "lagrangian")}

    # 4) Full DR + Push (N=480)
    s4, _ = ev_lj._eval_suite("Full DR + Push", N, policies, None, True, True, all_fn, device)
    suites["full_dr_push"] = {k: s4[k]["All"] for k in ("base", "lagrangian")}

    out_path = OUT_DIR / "s18_lj_n480.json"
    out_path.write_text(json.dumps(suites, indent=2))
    print("=== LEFT JAB (N=480) ===")
    for k, v in suites.items():
        b, l = v["base"], v["lagrangian"]
        print(f"  {k:15s}: BASE {b['unsafe_pct']:5.1f}% / {b['mpjpe_g_mm']:5.1f} mm  |  LAG {l['unsafe_pct']:5.1f}% / {l['mpjpe_g_mm']:5.1f} mm")


def run_arms_raised(device: str):
    lag_pol = FrozenBasePolicy(str(ev_ar.TRAINED_CKPT), activation="elu", device=device)
    policies = [("base", None), ("lagrangian", lag_pol)]

    def eval_ar_suite(name: str, override_proxy, override_masses, enable_push: bool):
        cfg = ev_ar._make_cfg(num_envs=N, enable_box_noise=True, enable_push=enable_push)
        env = ev_ar.ManagerBasedRlEnv(cfg=cfg, device=device)
        res = {}
        try:
            for pname, pol in policies:
                m, _, _ = ev_ar._run_rollout(env, pol, override_proxy=override_proxy, override_masses=override_masses, seed=42)
                mask = torch.ones(N, dtype=torch.bool, device=device)
                n_cnt = N
                unsafe_pct = 100.0 * int((m["ever_unsafe"] & mask).sum().item()) / n_cnt
                fall_pct = 100.0 * int((m["ever_fall"] & mask).sum().item()) / n_cnt
                mpjpe_mm = float(m["mpjpe_g_mm"][mask].mean().item())
                res[pname] = {
                    "n": n_cnt,
                    "unsafe_pct": round(unsafe_pct, 2),
                    "fall_pct": round(fall_pct, 2),
                    "mpjpe_g_mm": round(mpjpe_mm, 1),
                }
        finally:
            env.close()
        return res

    suites = {}
    # 0) Clear (N=480)
    clear_proxy = ev_ar._build_nominal_clear_proxy(N, device)
    suites["clear"] = eval_ar_suite("Clear", clear_proxy, None, False)

    # 1) Train Mix Noisy (N=480)
    suites["train_mix"] = eval_ar_suite("Train Mix Noisy", None, None, False)

    # 2) Speed x Mass Grid (5 x 3 x 32 = 480)
    grid_proxy, _, grid_mass, _ = ev_ar._build_speed_mass_grid(device)
    suites["speed_mass"] = eval_ar_suite("Speed x Mass Grid", grid_proxy, grid_mass, False)

    # 3) Full DR + Push (N=480)
    suites["full_dr_push"] = eval_ar_suite("Full DR + Push", None, None, True)

    out_path = OUT_DIR / "s18_ar_n480.json"
    out_path.write_text(json.dumps(suites, indent=2))
    print("=== ARMS-RAISED HOLD (N=480) ===")
    for k, v in suites.items():
        b, l = v["base"], v["lagrangian"]
        print(f"  {k:15s}: BASE {b['unsafe_pct']:5.1f}% / {b['mpjpe_g_mm']:5.1f} mm  |  LAG {l['unsafe_pct']:5.1f}% / {l['mpjpe_g_mm']:5.1f} mm")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["lj", "ar"])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.task == "lj":
        run_left_jab(args.device)
    else:
        run_arms_raised(args.device)


if __name__ == "__main__":
    main()
