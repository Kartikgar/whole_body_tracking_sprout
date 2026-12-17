"""Full ISAACS best-response + 3-way adversarial + canonical 6-suite eval + video for Adv2P v2 policies.

For a given trained Adv2P v2 policy checkpoint (Lagrangian or Safety-Only):
  1. Trains TWO 600-iter best-response adversaries against the frozen controller under the
     live-torso keep-out + front-sector [-55, +85 deg] barriers (with safety_adv_std_floor=0.05):
       (a) cold-start (fresh random weights)
       (b) warm-start (initialized from the co-trained last_dstb + dstb_safety_critic in model_14999.pt)
     Snapshots at {200, 400, 600} for both are validated on N=512 seed=100, and the single
     strongest worst-case adversary is selected and saved.
  2. Runs Final 3-Way Adversarial Eval (N=1024, seed=42, train_mix_noisy + full_dr_with_push):
       1. Worst-Case Best-Response Adversary
       2. Last-Checkpoint Adversary
       3. Random Adversary
       0. Zero-Dstb Reference
     Including hit geometry diagnostics (behind_pct, in_fov_pct, med_d_live, azimuth quantiles).
  3. Runs the exact 6 canonical suites (S0, S1, S1b, S2, S3, S4) from eval_critic_ablations_4way.py.
  4. Renders a 3-panel rollout video (mp4 + gif) under logs/preview/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from rsl_rl.models import MLPModel

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse

import whole_body_tracking_mjlab  # noqa: F401
from whole_body_tracking_mjlab.rl import SafetyRolloutStorage
from whole_body_tracking_mjlab.tasks.safety.mdp.actions import FrozenBasePolicy
from whole_body_tracking_mjlab.tasks.safety.mdp.observations import free_body_in_fov

sys.path.insert(0, "/home/kartik/.gemini/antigravity/brain/0d044e5d-be5e-4915-92a9-eaf288b549ec/scratch")
sys.path.insert(0, "/home/kartik/.gemini/antigravity/brain/0fc591e2-81a2-45ec-8efe-4097239b247a/scratch")
import train_best_response_and_eval as br  # type: ignore
import eval_critic_ablations_4way as canon  # type: ignore

TASK_ID = "Safety-Left-Jab-Residual-FOV-Adv2P-Sprout-v0"
NUM_TRAIN_ITERS = 600
NUM_ENVS = 4096
NUM_STEPS_PER_ENV = 24
SNAPSHOT_ITERS = (200, 400, 600)


def _train_br_variant(
    ctrl_policy: FrozenBasePolicy,
    device: str,
    init_ckpt: dict | None,
    variant_name: str,
    save_prefix: Path,
    seed: int = 42,
) -> tuple[int, dict[str, dict[str, torch.Tensor]], list[dict]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    env_cfg = load_env_cfg(TASK_ID, play=False)
    env_cfg.scene.num_envs = NUM_ENVS
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=None)
    vec_env.episode_length_buf = torch.randint_like(
        vec_env.episode_length_buf, high=int(vec_env.max_episode_length)
    )

    obs = vec_env.get_observations().to(device)
    obs_groups = {"dstb_actor": ["critic"], "dstb_critic": ["critic"]}
    dstb_actor = MLPModel(
        obs,
        obs_groups,
        "dstb_actor",
        2,
        hidden_dims=(256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 0.5,
            "std_type": "log",
            "std_range": (0.05, 1.0),
        },
    ).to(device)
    dstb_critic = MLPModel(
        obs,
        obs_groups,
        "dstb_critic",
        1,
        hidden_dims=(256, 128),
        activation="elu",
        obs_normalization=True,
    ).to(device)

    if init_ckpt is not None:
        dstb_actor.load_state_dict(init_ckpt["dstb_actor_state_dict"], strict=True)
        if "dstb_safety_critic_state_dict" in init_ckpt:
            dstb_critic.load_state_dict(init_ckpt["dstb_safety_critic_state_dict"], strict=True)
        print(f"[{variant_name}] Warm-started dstb_actor + dstb_critic from co-trained ckpt.", flush=True)
    else:
        print(f"[{variant_name}] Cold-started dstb_actor + dstb_critic from random weights.", flush=True)

    storage = SafetyRolloutStorage("rl", NUM_ENVS, NUM_STEPS_PER_ENV, obs, [2], device)
    transition = SafetyRolloutStorage.Transition()

    lr = 3.0e-4
    optimizer = torch.optim.Adam(list(dstb_actor.parameters()) + list(dstb_critic.parameters()), lr=lr)
    safety_gamma = 0.99
    safety_lam = 0.95
    # Lower floor than 0.5 so sparse early hits against strong policies still produce informative gradients.
    safety_adv_std_floor = 0.05
    fall_cost = 1.0
    clip_param = 0.2
    ent_coef = 0.005
    desired_kl = 0.01
    max_grad_norm = 1.0

    snapshots: dict[str, dict[str, torch.Tensor]] = {}
    history: list[dict] = []
    t0 = time.time()
    win_unsafe_cnt = 0
    win_fall_cnt = 0
    win_done_cnt = 0
    win_v_s_sum = 0.0
    win_iters = 0

    try:
        for it in range(1, NUM_TRAIN_ITERS + 1):
            dstb_actor.train()
            dstb_critic.train()

            with torch.inference_mode():
                for _ in range(NUM_STEPS_PER_ENV):
                    dstb_a = dstb_actor(obs, stochastic_output=True).detach()
                    transition.observations = obs
                    transition.actions = dstb_a
                    transition.actions_log_prob = dstb_actor.get_output_log_prob(dstb_a).detach()
                    transition.distribution_params = tuple(p.detach() for p in dstb_actor.output_distribution_params)
                    sv = dstb_critic(obs).detach()
                    transition.safety_values = sv
                    transition.values = torch.zeros_like(sv)

                    ctrl_a = ctrl_policy(obs["actor"]).detach()
                    full_a = torch.cat([ctrl_a, dstb_a.clamp(-1.0, 1.0)], dim=-1)

                    next_obs, rewards, dones, extras = vec_env.step(full_a)
                    next_obs = next_obs.to(device)
                    rewards = rewards.to(device)
                    dones = dones.to(device)

                    sc = extras.get("safety_cost")
                    sc_t = (
                        torch.zeros_like(rewards, dtype=torch.float32, device=device)
                        if sc is None
                        else torch.nan_to_num(sc.to(device, dtype=torch.float32), nan=0.0, posinf=20.0, neginf=0.0).clone()
                    )
                    to = extras.get("time_outs")
                    to_t = (
                        torch.zeros_like(rewards, dtype=torch.float32, device=device)
                        if to is None
                        else to.to(device, dtype=torch.float32).clone()
                    )
                    term_mask = (dones.float() * (1.0 - to_t)) > 0.5
                    unsafe_mask = sc_t > 0.0
                    win_unsafe_cnt += int((term_mask & unsafe_mask).sum().item())
                    win_fall_cnt += int((term_mask & (~unsafe_mask)).sum().item())
                    win_done_cnt += int((dones > 0).sum().item())

                    sc_t = torch.where(term_mask, torch.maximum(sc_t, torch.full_like(sc_t, fall_cost)), sc_t)

                    dstb_actor.update_normalization(next_obs)
                    dstb_critic.update_normalization(next_obs)

                    transition.rewards = torch.zeros_like(rewards, dtype=torch.float32, device=device)
                    transition.dones = dones
                    transition.safety_costs = sc_t
                    transition.time_outs = to_t
                    storage.add_transition(transition)
                    transition.clear()
                    obs = next_obs

                last_sv = dstb_critic(obs).detach()
                for step in reversed(range(NUM_STEPS_PER_ENV)):
                    h_t = storage.safety_costs[step]
                    done_t = storage.dones[step].float()
                    timeout_t = storage.time_outs[step].float()
                    terminated_t = (done_t * (1.0 - timeout_t)).clamp(0.0, 1.0)

                    next_v = last_sv if step == NUM_STEPS_PER_ENV - 1 else storage.safety_values[step + 1]
                    next_ret = last_sv if step == NUM_STEPS_PER_ENV - 1 else storage.safety_returns[step + 1]

                    boot_v = torch.where(timeout_t > 0.5, storage.safety_values[step], next_v)
                    boot_ret = torch.where(timeout_t > 0.5, storage.safety_values[step], next_ret)
                    next_v_eff = (1.0 - terminated_t) * boot_v
                    next_ret_eff = (1.0 - terminated_t) * boot_ret

                    y_1 = (1.0 - safety_gamma) * h_t + safety_gamma * torch.maximum(h_t, next_v_eff)
                    y_mc = (1.0 - safety_gamma) * h_t + safety_gamma * torch.maximum(h_t, next_ret_eff)
                    storage.safety_returns[step] = torch.where(
                        terminated_t > 0.5, h_t, (1.0 - safety_lam) * y_1 + safety_lam * y_mc
                    )

                storage.safety_advantages = storage.safety_returns - storage.safety_values
                s_ret_mean = float(storage.safety_returns.mean().item())
                s_std = storage.safety_advantages.std().clamp(min=safety_adv_std_floor)
                storage.safety_advantages = (storage.safety_advantages - storage.safety_advantages.mean()) / s_std

            gen = storage.mini_batch_generator(4, 5)
            sv_loss_acc = 0.0
            ent_acc = 0.0
            n_upd = 0
            for batch in gen:
                orig_bs = batch.observations.batch_size[0]
                dstb_actor(batch.observations, stochastic_output=True)
                logp = dstb_actor.get_output_log_prob(batch.actions)
                sv_pred = dstb_critic(batch.observations)
                dist_params = tuple(p[:orig_bs] for p in dstb_actor.output_distribution_params)
                ent = dstb_actor.output_entropy[:orig_bs]

                with torch.inference_mode():
                    kl = dstb_actor.get_kl_divergence(batch.old_distribution_params, dist_params).mean()
                    if not torch.isfinite(kl) or kl > desired_kl * 2.0:
                        lr = max(1e-5, lr / 1.5)
                    elif 0.0 < kl < desired_kl / 2.0:
                        lr = min(1e-3, lr * 1.5)
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr

                adv = torch.squeeze(batch.safety_advantages)
                ratio = torch.exp(torch.clamp(logp - torch.squeeze(batch.old_actions_log_prob), -10.0, 10.0))
                surr = -adv * ratio
                surr_clip = -adv * torch.clamp(ratio, 1.0 - clip_param, 1.0 + clip_param)
                surr_loss = torch.max(surr, surr_clip).mean()

                sv_clip = batch.safety_values + (sv_pred - batch.safety_values).clamp(-clip_param, clip_param)
                sv_loss = torch.max((sv_pred - batch.safety_returns).pow(2), (sv_clip - batch.safety_returns).pow(2)).mean()

                loss = surr_loss + sv_loss - ent_coef * ent.mean()
                if not torch.isfinite(loss):
                    optimizer.zero_grad()
                    continue
                optimizer.zero_grad()
                loss.backward()
                gn_a = nn.utils.clip_grad_norm_(dstb_actor.parameters(), max_grad_norm)
                gn_c = nn.utils.clip_grad_norm_(dstb_critic.parameters(), max_grad_norm)
                if not (torch.isfinite(gn_a) and torch.isfinite(gn_c)):
                    optimizer.zero_grad()
                    continue
                optimizer.step()
                sv_loss_acc += sv_loss.item()
                ent_acc += ent.mean().item()
                n_upd += 1

            storage.clear()
            win_v_s_sum += s_ret_mean
            win_iters += 1

            if it % 100 == 0 or it == 10:
                elapsed = time.time() - t0
                fail_rate = (win_unsafe_cnt + win_fall_cnt) / max(win_done_cnt, 1)
                unsafe_rate = win_unsafe_cnt / max(win_done_cnt, 1)
                rec = {
                    "iter": it,
                    "elapsed_s": round(elapsed, 1),
                    "lr": round(lr, 6),
                    "safety_return_mean": round(win_v_s_sum / max(win_iters, 1), 4),
                    "train_unsafe_pct": round(unsafe_rate * 100.0, 2),
                    "train_fail_pct": round(fail_rate * 100.0, 2),
                    "sv_loss": round(sv_loss_acc / max(n_upd, 1), 4),
                    "ent": round(ent_acc / max(n_upd, 1), 3),
                }
                history.append(rec)
                print(
                    f"[{variant_name} it={it:4d}/{NUM_TRAIN_ITERS}] {elapsed:5.1f}s | "
                    f"unsafe={rec['train_unsafe_pct']:5.2f}% fail={rec['train_fail_pct']:5.2f}% (done={win_done_cnt}) | "
                    f"V_s={rec['safety_return_mean']:.4f} sv_loss={rec['sv_loss']:.4f} ent={rec['ent']:.3f}",
                    flush=True,
                )
                win_unsafe_cnt = 0
                win_fall_cnt = 0
                win_done_cnt = 0
                win_v_s_sum = 0.0
                win_iters = 0
            if it in SNAPSHOT_ITERS:
                key = f"{variant_name}_it{it}"
                sd_cpu = {k: v.detach().cpu().clone() for k, v in dstb_actor.state_dict().items()}
                snapshots[key] = sd_cpu
                torch.save({"key": key, "dstb_actor_state_dict": sd_cpu}, save_prefix.with_name(f"{save_prefix.stem}_{key}.pt"))
    finally:
        env.close()

    return int(obs["critic"].shape[-1]), snapshots, history


def _eval_adversary_with_geometry(
    ctrl_policy: FrozenBasePolicy,
    dstb_fn,
    n_envs: int,
    seed: int,
    device: str,
    enable_push: bool = False,
) -> dict:
    env_cfg = load_env_cfg(TASK_ID, play=False)
    env_cfg.scene.num_envs = n_envs
    if not enable_push:
        env_cfg.events.pop("push_robot", None)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    try:
        cmd = env.command_manager.get_term("motion")
        robot = env.scene["robot"]
        proxy = env.scene["human_proxy"]
        torso_idx = robot.body_names.index("torso_link")

        torch.manual_seed(seed)
        np.random.seed(seed)
        env.reset()
        obs = env.obs_buf

        done_once = torch.zeros(n_envs, dtype=torch.bool, device=device)
        unsafe_ep = torch.zeros(n_envs, dtype=torch.bool, device=device)
        fall_ep = torch.zeros(n_envs, dtype=torch.bool, device=device)
        max_v_imp = torch.zeros(n_envs, dtype=torch.float32, device=device)
        max_force = torch.zeros(n_envs, dtype=torch.float32, device=device)
        res_norm_sum = torch.zeros(n_envs, dtype=torch.float32, device=device)
        dstb_norm_sum = torch.zeros(n_envs, dtype=torch.float32, device=device)
        mpjpe_sum = torch.zeros(n_envs, dtype=torch.float32, device=device)
        ep_len = torch.zeros(n_envs, dtype=torch.float32, device=device)

        hit_behind: list[torch.Tensor] = []
        hit_fov: list[torch.Tensor] = []
        hit_dlive: list[torch.Tensor] = []
        hit_az: list[torch.Tensor] = []

        for _ in range(160):
            active = ~done_once
            if not bool(active.any()):
                break
            tp = robot.data.body_link_pos_w[:, torso_idx]
            tq = robot.data.body_link_quat_w[:, torso_idx]
            bp = proxy.data.root_link_pos_w
            rel_b = quat_apply_inverse(tq, bp - tp)
            in_fov = free_body_in_fov(env)
            d_live = (bp[:, :2] - tp[:, :2]).norm(dim=-1)
            az_deg = torch.rad2deg(torch.atan2(rel_b[:, 1], rel_b[:, 0]))

            with torch.no_grad():
                ctrl_a = ctrl_policy(obs["actor"]).detach()
                dstb_a = dstb_fn(env, obs).detach().clamp(-1.0, 1.0)
                full_a = torch.cat([ctrl_a, dstb_a], dim=-1)

            obs, _, terminated, truncated, extras = env.step(full_a)
            v_imp = extras["impact_velocity"].to(device)
            f_imp = extras["impact_force"].to(device)
            is_unsafe = extras["safety_terminated"].to(device) | (v_imp > 0.7)
            mpjpe_mm = torch.norm(cmd.body_pos_w - cmd.robot_body_pos_w, dim=-1).mean(dim=-1) * 1000.0

            max_v_imp = torch.where(active, torch.maximum(max_v_imp, v_imp), max_v_imp)
            max_force = torch.where(active, torch.maximum(max_force, f_imp), max_force)
            res_norm_sum = torch.where(active, res_norm_sum + ctrl_a.norm(dim=-1), res_norm_sum)
            dstb_norm_sum = torch.where(active, dstb_norm_sum + dstb_a.norm(dim=-1), dstb_norm_sum)
            mpjpe_sum = torch.where(active, mpjpe_sum + mpjpe_mm, mpjpe_sum)
            ep_len = torch.where(active, ep_len + 1.0, ep_len)

            ta = active & terminated
            u_now = ta & is_unsafe
            if bool(u_now.any()):
                hit_behind.append((rel_b[u_now, 0] < 0.0).cpu())
                hit_fov.append(in_fov[u_now].cpu())
                hit_dlive.append(d_live[u_now].cpu())
                hit_az.append(az_deg[u_now].cpu())

            unsafe_ep |= u_now
            fall_ep |= ta & (~is_unsafe)
            done_once |= active & (terminated | truncated)

        any_fail = unsafe_ep | fall_ep
        unsafe_pct = float(unsafe_ep.float().mean().item() * 100.0)
        fall_pct = float(fall_ep.float().mean().item() * 100.0)
        contact_pct = float((max_v_imp > 0.01).float().mean().item() * 100.0)
        out = {
            "N": n_envs,
            "seed": seed,
            "unsafe_pct": round(unsafe_pct, 2),
            "fall_pct": round(fall_pct, 2),
            "safe_complete_pct": round(float((~any_fail).float().mean().item() * 100.0), 2),
            "contact_pct": round(contact_pct, 2),
            "safe_contact_pct": round(max(0.0, contact_pct - unsafe_pct), 2),
            "p50_v_imp": round(float(torch.quantile(max_v_imp, 0.50).item()), 3),
            "p95_v_imp": round(float(torch.quantile(max_v_imp, 0.95).item()), 3),
            "p99_v_imp": round(float(torch.quantile(max_v_imp, 0.99).item()), 3),
            "max_v_imp": round(float(max_v_imp.max().item()), 3),
            "p95_force_N": round(float(torch.quantile(max_force, 0.95).item()), 1),
            "mpjpe_mm": round(float((mpjpe_sum / ep_len.clamp(min=1.0)).mean().item()), 1),
            "res_norm": round(float((res_norm_sum / ep_len.clamp(min=1.0)).mean().item()), 2),
            "dstb_norm": round(float((dstb_norm_sum / ep_len.clamp(min=1.0)).mean().item()), 2),
            "mean_ep_len": round(float(ep_len.mean().item()), 1),
        }
        if hit_behind:
            bh = torch.cat(hit_behind).float()
            fv = torch.cat(hit_fov).float()
            dl = torch.cat(hit_dlive)
            az = torch.cat(hit_az)
            out["hit_geom"] = {
                "n_hits": int(bh.numel()),
                "behind_pct": round(float(bh.mean().item() * 100.0), 1),
                "in_fov_pct": round(float(fv.mean().item() * 100.0), 1),
                "med_d_live_m": round(float(dl.median().item()), 3),
                "az_p10_deg": round(float(torch.quantile(az, 0.10).item()), 1),
                "az_p90_deg": round(float(torch.quantile(az, 0.90).item()), 1),
            }
        else:
            out["hit_geom"] = {"n_hits": 0}
        return out
    finally:
        env.close()


def _run_canonical_6suites(ctrl_policy: FrozenBasePolicy, tag: str, device: str) -> dict:
    pols = [(f"adv2p_v2_{tag}", ctrl_policy)]
    s0_proxy = canon._build_nominal_clear_proxy(256, device)
    s0_sum, _ = canon._eval_suite(
        "Suite 0: Nominal Clear", 256, pols, s0_proxy, True, False,
        lambda p: {"All": torch.ones(256, dtype=torch.bool, device=device)}, device
    )
    s1_sum, s1_proxy = canon._eval_suite(
        "Suite 1: Training Mix (Noisy Box)", 512, pols, None, True, False,
        lambda p: canon._compute_suite1_regimes(p, device), device
    )
    s1b_sum, _ = canon._eval_suite(
        "Suite 1b: Training Mix (Clean 0% Box)", 512, pols, s1_proxy, False, False,
        lambda p: canon._compute_suite1_regimes(p, device), device
    )
    pos2, q2, lv2, av2, radii2 = canon._build_static_front_grid(device)
    s2_regimes = {"All": torch.ones(len(radii2), dtype=torch.bool, device=device)}
    s2_sum, _ = canon._eval_suite(
        "Suite 2: Static-Front Sweep (0.48-0.70m)", len(radii2), pols, (pos2, q2, lv2, av2), True, False,
        lambda p: s2_regimes, device
    )
    pos3, q3, lv3, av3, _ = canon._build_punchline_batch(device)
    s3_regimes = {"All": torch.ones(canon.S3_TOTAL, dtype=torch.bool, device=device)}
    s3_sum, _ = canon._eval_suite(
        "Suite 3: Close-In OOD", canon.S3_TOTAL, pols, (pos3, q3, lv3, av3), True, False,
        lambda p: s3_regimes, device
    )
    s4_sum, _ = canon._eval_suite(
        "Suite 4: Full-DR + Push", 512, pols, s1_proxy, True, True,
        lambda p: canon._compute_suite1_regimes(p, device), device
    )
    key = f"adv2p_v2_{tag}"
    return {
        "S0_clear": s0_sum[key]["All"],
        "S1_train_mix_noisy": s1_sum[key]["All"],
        "S1b_train_mix_clean": s1b_sum[key]["All"],
        "S2_static_front": s2_sum[key]["All"],
        "S3_close_in_ood": s3_sum[key]["All"],
        "S4_full_dr_push": s4_sum[key]["All"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ctrl-ckpt", type=Path, required=True)
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--skip-br-train", action="store_true")
    args = parser.parse_args()

    device = args.device
    out_dir = Path("logs/eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    best_resp_ckpt = out_dir / f"best_response_dstb_vs_adv2p_v2_{args.tag}.pt"
    out_json = out_dir / f"adv2p_v2_{args.tag}_full_eval.json"

    print(f"=== Adv2P v2 Full Eval Pipeline [{args.tag}] ===", flush=True)
    print(f"Controller ckpt: {args.ctrl_ckpt}", flush=True)
    ctrl_policy = FrozenBasePolicy(str(args.ctrl_ckpt), activation="elu", device=device)
    raw_ckpt = torch.load(args.ctrl_ckpt, map_location="cpu", weights_only=False)

    if args.skip_br_train and best_resp_ckpt.exists():
        saved_br = torch.load(best_resp_ckpt, map_location="cpu", weights_only=False)
        best_key = saved_br["selected_key"]
        val_scores = saved_br.get("val_scores", {})
        hist_cold, hist_warm = [], []
        critic_dim = int(saved_br["dstb_actor_state_dict"]["obs_normalizer._mean"].shape[-1])
        best_sd = saved_br["dstb_actor_state_dict"]
        print(f"Loaded pre-trained best-response adversary [{best_key}] from {best_resp_ckpt}", flush=True)
    else:
        # 1) Train cold-start AND warm-start best-response adversaries (std_floor=0.05)
        critic_dim, snaps_cold, hist_cold = _train_br_variant(
            ctrl_policy, device, init_ckpt=None, variant_name="cold", save_prefix=best_resp_ckpt, seed=42
        )
        _, snaps_warm, hist_warm = _train_br_variant(
            ctrl_policy, device, init_ckpt=raw_ckpt, variant_name="warm", save_prefix=best_resp_ckpt, seed=43
        )

        all_snaps = {**snaps_cold, **snaps_warm}
        val_scores = {}
        best_key = None
        best_rank = (-1.0, -1.0, -1.0)
        for key, sd in all_snaps.items():
            actor = br._make_fresh_dstb_actor(critic_dim, device)
            actor.load_state_dict(sd, strict=True)
            res = _eval_adversary_with_geometry(
                ctrl_policy, lambda _e, o, a=actor: a(o), n_envs=512, seed=100, device=device, enable_push=False
            )
            val_scores[key] = res
            rank = (res["unsafe_pct"], res["unsafe_pct"] + res["fall_pct"], res["p95_v_imp"])
            print(
                f"[Val seed=100 {key:12s}] unsafe={res['unsafe_pct']:5.2f}% fall={res['fall_pct']:4.2f}% "
                f"p95v={res['p95_v_imp']:.3f} geom={res['hit_geom']}",
                flush=True,
            )
            if rank > best_rank:
                best_rank = rank
                best_key = key

        assert best_key is not None
        best_sd = all_snaps[best_key]
        torch.save(
            {
                "selected_key": best_key,
                "target_ctrl_ckpt": str(args.ctrl_ckpt),
                "dstb_actor_state_dict": best_sd,
                "val_scores": val_scores,
            },
            best_resp_ckpt,
        )
        print(f"Selected worst-case best-response adversary: {best_key} -> {best_resp_ckpt}", flush=True)

    worst_dstb = br._make_fresh_dstb_actor(critic_dim, device)
    worst_dstb.load_state_dict(best_sd, strict=True)
    last_dstb = br._make_fresh_dstb_actor(critic_dim, device)
    last_dstb.load_state_dict(raw_ckpt["dstb_actor_state_dict"], strict=True)

    # 2) Final 3-Way Adversarial Eval (N=1024, seed=42)
    final_3way: dict[str, dict] = {}
    evaluators = {
        "1_worst_case_best_response": lambda _e, o: worst_dstb(o),
        "2_last_ckpt_adversary": lambda _e, o: last_dstb(o),
        "3_random_adversary": lambda e, _o: torch.rand((e.num_envs, 2), device=device) * 2.0 - 1.0,
        "0_zero_dstb_ref": lambda e, _o: torch.zeros((e.num_envs, 2), device=device),
    }
    for ename, fn in evaluators.items():
        r_mix = _eval_adversary_with_geometry(ctrl_policy, fn, n_envs=1024, seed=42, device=device, enable_push=False)
        r_dr = _eval_adversary_with_geometry(ctrl_policy, fn, n_envs=1024, seed=42, device=device, enable_push=True)
        final_3way[ename] = {"train_mix_noisy": r_mix, "full_dr_with_push": r_dr}
        print(
            f"[FINAL N=1024 {ename:28s}] mix: unsafe={r_mix['unsafe_pct']:5.2f}% fall={r_mix['fall_pct']:4.2f}% "
            f"safeC={r_mix['safe_contact_pct']:5.2f}% mpjpe={r_mix['mpjpe_mm']:5.1f}mm geom={r_mix['hit_geom']}",
            flush=True,
        )

    # 3) Canonical 6-Suite Nominal Eval
    print(f"Running canonical 6-suite nominal eval for {args.tag}...", flush=True)
    canonical_6 = _run_canonical_6suites(ctrl_policy, args.tag, device)

    # 4) 3-Panel Rollout Video (mp4 + gif)
    tmp_dir = Path("logs/preview") / f"_tmp_v2_{args.tag}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    orig_dir = br.PREVIEW_DIR
    br.PREVIEW_DIR = tmp_dir
    try:
        br._render_3way_video(ctrl_policy, worst_dstb, last_dstb, device)
        for ext in ("mp4", "gif"):
            src = tmp_dir / f"adv2p_lag15k_final_3way_adv_eval.{ext}"
            dst = Path("logs/preview") / f"adv2p_v2_{args.tag}_final_3way_adv_eval.{ext}"
            if src.exists():
                src.replace(dst)
    finally:
        br.PREVIEW_DIR = orig_dir
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    payload = {
        "tag": args.tag,
        "target_ctrl_ckpt": str(args.ctrl_ckpt),
        "best_response_ckpt": str(best_resp_ckpt),
        "selected_best_response_key": best_key,
        "train_history_cold": hist_cold,
        "train_history_warm": hist_warm,
        "val_scores_seed100": val_scores,
        "final_eval_n1024_seed42": final_3way,
        "canonical_6suites": canonical_6,
    }
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"Saved full v2 eval results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
