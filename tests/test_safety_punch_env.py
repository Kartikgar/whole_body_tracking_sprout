"""Unit and integration tests for the residual safety punching env and Safety Bellman Critic."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
import torch
import yaml
from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.scene import Scene, SceneCfg
from mjlab.sensor import ContactMatch
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, subtract_frame_transforms

import whole_body_tracking_mjlab  # noqa: F401
from whole_body_tracking_mjlab.rl import (
    OPP_CURRENT,
    OPP_RANDOM,
    OPP_ZERO,
    OpponentLeaderboard,
    SafetyBellmanPPO,
    SafetyBellmanPPO2P,
    SafetyResidualOnPolicyRunner,
    SafetyRolloutStorage,
)
from whole_body_tracking_mjlab.robots.sprout import SPROUT_MODEL_DIR, get_spec, get_sprout_xml_path
from whole_body_tracking_mjlab.tasks.safety.config.sprout.punch_safety_env_cfg import (
    DEFAULT_ARMS_RAISED_BASE_CHECKPOINT,
    DEFAULT_ARMS_RAISED_MOTION_FILE,
    DEFAULT_LEFT_JAB_BASE_CHECKPOINT,
    DEFAULT_LEFT_JAB_MOTION_FILE,
    DEFAULT_PUNCH_BASE_CHECKPOINT,
    sprout_arms_raised_safety_fov_env_cfg,
    sprout_arms_raised_safety_fov_no_dr_env_cfg,
    sprout_left_jab_safety_env_cfg,
    sprout_left_jab_safety_fov_env_cfg,
    sprout_left_jab_safety_fov_no_dr_env_cfg,
    sprout_left_jab_safety_no_dr_env_cfg,
    sprout_punch_safety_no_dr_env_cfg,
)
from whole_body_tracking_mjlab.tasks.safety.config.sprout.rl_cfg import (
    sprout_punch_safety_ppo_runner_cfg,
)
from whole_body_tracking_mjlab.tasks.safety.human_proxy import (
    HUMAN_PROXY_HALF_EXTENTS,
    get_human_proxy_cfg,
)
from whole_body_tracking_mjlab.tasks.safety.mdp.actions import FrozenBasePolicy
from whole_body_tracking_mjlab.tasks.safety.mdp.events import (
    play_reset_human_proxy_state,
    play_reset_human_proxy_state_incoming_cone,
    play_reset_human_proxy_state_left_jab,
    reset_human_proxy_state,
    reset_human_proxy_state_incoming_cone,
)
from whole_body_tracking_mjlab.tasks.safety.mdp.observations import (
    SignedUniformScaleNoiseCfg,
    free_body_ang_vel_b,
    free_body_in_fov,
    free_body_lin_vel_b,
    free_body_ori_b,
    free_body_ori_b_fov,
    free_body_pos_b,
    free_body_pos_b_fov,
    free_body_visible_fov,
)
from whole_body_tracking_mjlab.tasks.safety.mdp.rewards import (
    residual_action_l2,
    residual_action_l2_norm,
)
from whole_body_tracking_mjlab.tasks.safety.sensors import ImpactMonitorSensorCfg

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_CKPT = REPO_ROOT / DEFAULT_PUNCH_BASE_CHECKPOINT
LEFT_JAB_CKPT = REPO_ROOT / DEFAULT_LEFT_JAB_BASE_CHECKPOINT
LEFT_JAB_MOTION = REPO_ROOT / DEFAULT_LEFT_JAB_MOTION_FILE
ARMS_RAISED_CKPT = REPO_ROOT / DEFAULT_ARMS_RAISED_BASE_CHECKPOINT
ARMS_RAISED_MOTION = REPO_ROOT / DEFAULT_ARMS_RAISED_MOTION_FILE


class _DummySafetyVecEnv(VecEnv):
    """Minimal VecEnv stub for unit-testing SafetyBellmanPPO and SafetyResidualOnPolicyRunner."""

    def __init__(self, num_envs: int = 8, actor_dim: int = 16, critic_dim: int = 24, num_actions: int = 6, device: str = "cpu") -> None:
        self.num_envs = num_envs
        self.num_obs = actor_dim
        self.num_privileged_obs = critic_dim
        self.num_actions = num_actions
        self.max_episode_length = 24
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.device = torch.device(device)
        self.cfg = {"dummy": True}
        self._actor_dim = actor_dim
        self._critic_dim = critic_dim
        self._step_count = 0
        self.next_safety_cost: torch.Tensor | None = None

    def get_observations(self) -> TensorDict:
        return TensorDict(
            {
                "actor": torch.randn(self.num_envs, self._actor_dim, device=self.device),
                "critic": torch.randn(self.num_envs, self._critic_dim, device=self.device),
            },
            batch_size=[self.num_envs],
        )

    def reset(self) -> tuple[TensorDict, dict]:
        return self.get_observations(), {}

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        self._step_count += 1
        rewards = torch.ones(self.num_envs, device=self.device) - 0.1 * actions.norm(dim=-1)
        dones = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        safety_cost = (
            self.next_safety_cost.clone()
            if self.next_safety_cost is not None
            else torch.zeros(self.num_envs, device=self.device)
        )
        extras = {
            "safety_cost": safety_cost,
            "time_outs": torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
        }
        return self.get_observations(), rewards, dones, extras


@unittest.skipUnless(BASE_CKPT.exists(), "Base punch checkpoint not found")
class FrozenBasePolicyTest(unittest.TestCase):
    def test_matches_rsl_rl_mlp_model_exactly(self) -> None:
        ckpt = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
        dummy_obs = TensorDict({"actor": torch.zeros(1, 144)}, batch_size=[1])
        ref_model = MLPModel(
            dummy_obs,
            {"actor": ["actor"]},
            "actor",
            27,
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        )
        ref_model.load_state_dict(ckpt["actor_state_dict"], strict=True)
        ref_model.eval()

        frozen = FrozenBasePolicy(str(BASE_CKPT), activation="elu", device="cpu")
        self.assertEqual(frozen.obs_dim, 144)
        self.assertEqual(frozen.action_dim, 27)
        self.assertTrue(all(not p.requires_grad for p in frozen.parameters()))

        x = torch.randn(16, 144)
        with torch.no_grad():
            expected = ref_model(TensorDict({"actor": x}, batch_size=[16]))
            actual = frozen(x)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


class ImpactMonitorSensorPhysicsTest(unittest.TestCase):
    @staticmethod
    def _make_striker_spec() -> mujoco.MjSpec:
        spec = mujoco.MjSpec()
        body = spec.worldbody.add_body(name="striker", gravcomp=1.0)
        body.add_freejoint(name="striker_joint")
        body.add_geom(
            name="striker_geom",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=(0.05, 0.0, 0.0),
            mass=1.0,
            contype=1,
            conaffinity=1,
            condim=3,
        )
        return spec

    def _run_impact_probe(self, striker_vy: float) -> tuple[float, float, bool]:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        sensor_cfg = ImpactMonitorSensorCfg(
            name="human_impact",
            primary=ContactMatch(mode="body", pattern="striker", entity="striker"),
            secondary=ContactMatch(mode="body", pattern="human_proxy", entity="human_proxy"),
            fields=("found", "force", "normal", "tangent", "pos"),
            reduce="maxforce",
            num_slots=1,
            global_frame=True,
            history_length=4,
        )
        scene = Scene(
            SceneCfg(
                terrain=TerrainEntityCfg(terrain_type="plane"),
                entities={
                    "striker": EntityCfg(
                        spec_fn=self._make_striker_spec,
                        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.85), lin_vel=(0.0, striker_vy, 0.0)),
                    ),
                    "human_proxy": get_human_proxy_cfg(),
                },
                sensors=(sensor_cfg,),
                num_envs=2,
                env_spacing=3.0,
            ),
            device=device,
        )
        sim = Simulation(
            num_envs=2,
            cfg=SimulationCfg(nconmax=20, njmax=100, mujoco=MujocoCfg(timestep=0.005)),
            spec=scene.spec,
            device=device,
        )
        scene.initialize(sim.mj_model, sim.model, sim.data)
        sim.reset()
        scene.reset()

        striker = scene["striker"]
        human = scene["human_proxy"]
        s_state = striker.data.default_root_state.clone()
        s_state[:, :3] += scene.env_origins
        striker.write_root_state_to_sim(s_state)

        # Place near face of human_proxy at y = -0.30 + 0.20 = -0.10 m (15 cm gap from striker surface at -0.05 m).
        h_state = human.data.default_root_state.clone()
        h_state[:, 0] = scene.env_origins[:, 0]
        h_state[:, 1] = scene.env_origins[:, 1] - 0.30
        h_state[:, 2] = scene.env_origins[:, 2] + 0.85
        human.write_root_state_to_sim(h_state)
        scene.write_data_to_sim()
        sim.forward()

        max_vel_seen = 0.0
        max_force_seen = 0.0
        detected = False
        sensor = scene["human_impact"]

        # Verify gravcomp=1.0 holds height before contact, then simulate policy steps (4 substeps/step).
        for _ in range(15):
            for _sub in range(4):
                sim.step()
                scene.update(dt=0.005)
            sim.forward()
            data = sensor.data
            v_imp = float(data.step_max_impact_vel[0].item())
            f_imp = float(data.step_max_contact_force[0].item())
            if data.step_contact_detected[0].item():
                detected = True
                max_vel_seen = max(max_vel_seen, v_imp)
                max_force_seen = max(max_force_seen, f_imp)
            elif not detected:
                # Before collision, gravity-compensated free body should remain near z=0.85 m.
                self.assertAlmostEqual(
                    float((human.data.root_link_pos_w[0, 2] - scene.env_origins[0, 2]).item()),
                    0.85,
                    places=3,
                )
        return max_vel_seen, max_force_seen, detected

    def test_fast_vs_gentle_impact_detection(self) -> None:
        v_fast, f_fast, det_fast = self._run_impact_probe(striker_vy=-3.0)
        self.assertTrue(det_fast)
        self.assertGreater(v_fast, 2.5)
        self.assertGreater(f_fast, 10.0)

        v_slow, f_slow, det_slow = self._run_impact_probe(striker_vy=-0.4)
        self.assertTrue(det_slow)
        self.assertGreater(v_slow, 0.25)
        self.assertLessEqual(v_slow, 0.7)
        self.assertGreater(f_slow, 1.0)


class SafetyBellmanPPOTest(unittest.TestCase):
    def _build_alg(
        self,
        num_envs: int = 8,
        safety_lam: float = 1.0,
        distribution_cfg: dict | None = None,
        advantage_combination_mode: str = "lagrangian",
    ) -> tuple[SafetyBellmanPPO, _DummySafetyVecEnv]:
        env = _DummySafetyVecEnv(num_envs=num_envs, actor_dim=12, critic_dim=18, num_actions=4, device="cpu")
        obs = env.get_observations()
        obs_groups = {"actor": ["actor"], "critic": ["critic"], "safety_critic": ["critic"]}
        actor = MLPModel(
            obs,
            obs_groups,
            "actor",
            env.num_actions,
            hidden_dims=(32, 32),
            distribution_cfg=distribution_cfg
            or {"class_name": "GaussianDistribution", "init_std": 0.2, "std_type": "scalar"},
        )
        critic = MLPModel(obs, obs_groups, "critic", 1, hidden_dims=(32, 32))
        safety_critic = MLPModel(obs, obs_groups, "safety_critic", 1, hidden_dims=(32, 32))
        storage = SafetyRolloutStorage("rl", num_envs, 24, obs, [env.num_actions], device="cpu")
        alg = SafetyBellmanPPO(
            actor=actor,
            critic=critic,
            safety_critic=safety_critic,
            storage=storage,
            num_learning_epochs=2,
            num_mini_batches=2,
            learning_rate=1e-3,
            safety_gamma=0.9,
            safety_lam=safety_lam,
            lagrangian_init=1.0,
            lagrangian_lr=0.5,
            lagrangian_max=10.0,
            safety_threshold=0.0,
            advantage_combination_mode=advantage_combination_mode,
            device="cpu",
        )
        return alg, env

    def test_contractive_safety_bellman_backup_and_lagrangian(self) -> None:
        alg, env = self._build_alg(num_envs=4, safety_lam=1.0)
        for mod in reversed(list(alg.safety_critic.mlp)):
            if isinstance(mod, torch.nn.Linear):
                with torch.no_grad():
                    mod.weight.zero_()
                    mod.bias.zero_()
                break
        st = alg.storage
        obs = env.get_observations()
        for t in range(24):
            tr = SafetyRolloutStorage.Transition()
            tr.observations = obs
            tr.actions = torch.zeros(4, 4)
            tr.rewards = torch.ones(4)
            tr.dones = torch.zeros(4, dtype=torch.long)
            tr.values = torch.zeros(4, 1)
            tr.actions_log_prob = torch.zeros(4)
            tr.distribution_params = (torch.zeros(4, 4), torch.ones(4, 4) * 0.2)
            tr.safety_costs = torch.zeros(4)
            tr.safety_values = torch.zeros(4, 1)
            tr.time_outs = torch.zeros(4)
            if t == 15:
                tr.safety_costs = torch.full((4,), 2.5)
                tr.dones = torch.ones(4, dtype=torch.long)
            st.add_transition(tr)

        alg.compute_returns(obs)
        for k in range(16):
            expected = (0.9**k) * 2.5
            self.assertAlmostEqual(float(st.safety_returns[15 - k, 0, 0].item()), expected, places=5)
        for t in range(16, 24):
            self.assertAlmostEqual(float(st.safety_returns[t, 0, 0].item()), 0.0, places=5)

        lam_before = alg.lagrangian
        losses = alg.update()
        self.assertIn("safety_value", losses)
        self.assertGreater(alg.lagrangian, lam_before)
        for v in losses.values():
            self.assertTrue(torch.isfinite(torch.tensor(v)))

    def test_zero_violations_decays_lagrangian_and_save_load(self) -> None:
        alg, env = self._build_alg(num_envs=4, safety_lam=0.95)
        # Zero the safety critic output layer so zero-cost safe rollouts evaluate exact zero Bellman targets.
        for mod in reversed(list(alg.safety_critic.mlp)):
            if isinstance(mod, torch.nn.Linear):
                with torch.no_grad():
                    mod.weight.zero_()
                    mod.bias.zero_()
                break
        alg.safety_threshold = 0.05
        lam_before = alg.lagrangian

        obs = env.get_observations()
        env.next_safety_cost = torch.zeros(4)
        for _ in range(24):
            actions = alg.act(obs)
            next_obs, rewards, dones, extras = env.step(actions)
            alg.process_env_step(next_obs, rewards, dones, extras)
            obs = next_obs
        alg.compute_returns(obs)
        self.assertTrue(torch.allclose(alg.storage.safety_returns, torch.zeros_like(alg.storage.safety_returns)))
        losses = alg.update()
        self.assertAlmostEqual(losses["safety_return_mean"], 0.0, places=6)
        self.assertLess(alg.lagrangian, lam_before)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "ckpt.pt"
            alg.lagrangian = 3.75
            saved = alg.save()
            saved["iter"] = 5
            saved["infos"] = {}
            torch.save(saved, ckpt_path)

            alg2, _ = self._build_alg(num_envs=4, safety_lam=0.95)
            alg2.load(torch.load(ckpt_path, map_location="cpu", weights_only=False), load_cfg=None, strict=True)
            self.assertAlmostEqual(alg2.lagrangian, 3.75, places=6)
            for p1, p2 in zip(alg.safety_critic.parameters(), alg2.safety_critic.parameters(), strict=True):
                torch.testing.assert_close(p1, p2)

            # Actor-only loading (wbt-play path) must work cleanly.
            alg3, _ = self._build_alg(num_envs=4, safety_lam=0.95)
            alg3.load(
                torch.load(ckpt_path, map_location="cpu", weights_only=False),
                load_cfg={"actor": True},
                strict=True,
            )

    def test_log_std_and_non_finite_guards(self) -> None:
        cfg = sprout_punch_safety_ppo_runner_cfg()
        dist_cfg = cfg.actor.distribution_cfg
        assert dist_cfg is not None
        self.assertEqual(dist_cfg["std_type"], "log")
        self.assertEqual(tuple(dist_cfg["std_range"]), (0.01, 0.5))
        self.assertAlmostEqual(cfg.algorithm.entropy_coef, 0.0005)

        alg, env = self._build_alg(num_envs=4, safety_lam=0.95, distribution_cfg=dist_cfg)
        obs = env.get_observations()
        for _ in range(24):
            actions = alg.act(obs)
            next_obs, rewards, dones, extras = env.step(actions)
            alg.process_env_step(next_obs, rewards, dones, extras)
            obs = next_obs
        alg.compute_returns(obs)

        # Outlier old_actions_log_prob would overflow exp() without log_ratio clamping.
        alg.storage.actions_log_prob[0, 0] = -200.0
        alg.update()
        for model in (alg.actor, alg.critic, alg.safety_critic):
            for p in model.parameters():
                self.assertTrue(bool(torch.isfinite(p).all().item()))
        out = alg.actor(obs, stochastic_output=True)
        self.assertTrue(bool(torch.isfinite(out).all().item()))
        std = alg.actor.output_distribution_params[1]
        self.assertGreaterEqual(float(std.min().item()), 0.01 - 1e-6)
        self.assertLessEqual(float(std.max().item()), 0.5 + 1e-6)

        # Non-finite target returns must be skipped cleanly without poisoning parameters.
        alg.storage.returns[0, 0] = float("nan")
        alg.update()
        for model in (alg.actor, alg.critic, alg.safety_critic):
            for p in model.parameters():
                self.assertTrue(bool(torch.isfinite(p).all().item()))
        out2 = alg.actor(obs, stochastic_output=True)
        self.assertTrue(bool(torch.isfinite(out2).all().item()))

    def test_advantage_combination_modes(self) -> None:
        # 1. safety_only: drops reward critic / A_r completely, actor uses -A_s, lagrangian fixed at 0.0.
        alg_s, env_s = self._build_alg(num_envs=4, safety_lam=0.95, advantage_combination_mode="safety_only")
        self.assertEqual(alg_s.lagrangian, 0.0)
        critic_before = [p.detach().clone() for p in alg_s.critic.parameters()]
        actor_before = [p.detach().clone() for p in alg_s.actor.parameters()]
        safety_before = [p.detach().clone() for p in alg_s.safety_critic.parameters()]

        obs_s = env_s.get_observations()
        env_s.next_safety_cost = torch.full((4,), 1.5)
        for _ in range(24):
            actions = alg_s.act(obs_s)
            next_obs, rewards, dones, extras = env_s.step(actions)
            alg_s.process_env_step(next_obs, rewards, dones, extras)
            obs_s = next_obs
        alg_s.compute_returns(obs_s)
        losses_s = alg_s.update()
        self.assertEqual(losses_s["value"], 0.0)
        self.assertEqual(losses_s["lagrangian"], 0.0)
        self.assertEqual(alg_s.lagrangian, 0.0)
        for p0, p1 in zip(critic_before, alg_s.critic.parameters(), strict=True):
            torch.testing.assert_close(p0, p1)
        self.assertTrue(any(not torch.equal(p0, p1) for p0, p1 in zip(actor_before, alg_s.actor.parameters(), strict=True)))
        self.assertTrue(
            any(not torch.equal(p0, p1) for p0, p1 in zip(safety_before, alg_s.safety_critic.parameters(), strict=True))
        )
        saved = alg_s.save()
        alg_s2, _ = self._build_alg(num_envs=4, safety_lam=0.95, advantage_combination_mode="safety_only")
        alg_s2.load(saved, load_cfg=None, strict=True)
        self.assertEqual(alg_s2.lagrangian, 0.0)

        # 2. naive_avg: 0.5 * (A_r - A_s) with lagrangian fixed at 1.0 (no dual ascent) and all 3 models updated.
        alg_n, env_n = self._build_alg(num_envs=4, safety_lam=0.95, advantage_combination_mode="naive_avg")
        self.assertEqual(alg_n.lagrangian, 1.0)
        actor_n_before = [p.detach().clone() for p in alg_n.actor.parameters()]
        critic_n_before = [p.detach().clone() for p in alg_n.critic.parameters()]
        safety_n_before = [p.detach().clone() for p in alg_n.safety_critic.parameters()]

        obs_n = env_n.get_observations()
        env_n.next_safety_cost = torch.full((4,), 2.0)
        for _ in range(24):
            actions = alg_n.act(obs_n)
            next_obs, rewards, dones, extras = env_n.step(actions)
            alg_n.process_env_step(next_obs, rewards, dones, extras)
            obs_n = next_obs
        alg_n.compute_returns(obs_n)
        losses_n = alg_n.update()
        self.assertEqual(alg_n.lagrangian, 1.0)
        self.assertEqual(losses_n["lagrangian"], 1.0)
        self.assertGreater(losses_n["value"], 0.0)
        self.assertTrue(any(not torch.equal(p0, p1) for p0, p1 in zip(actor_n_before, alg_n.actor.parameters(), strict=True)))
        self.assertTrue(
            any(not torch.equal(p0, p1) for p0, p1 in zip(critic_n_before, alg_n.critic.parameters(), strict=True))
        )
        self.assertTrue(
            any(
                not torch.equal(p0, p1)
                for p0, p1 in zip(safety_n_before, alg_n.safety_critic.parameters(), strict=True)
            )
        )

        # 3. reward_only: drops safety critic / A_s completely, actor uses +A_r, lagrangian fixed at 0.0.
        alg_r, env_r = self._build_alg(num_envs=4, safety_lam=0.95, advantage_combination_mode="reward_only")
        self.assertEqual(alg_r.lagrangian, 0.0)
        actor_r_before = [p.detach().clone() for p in alg_r.actor.parameters()]
        critic_r_before = [p.detach().clone() for p in alg_r.critic.parameters()]
        safety_r_before = [p.detach().clone() for p in alg_r.safety_critic.parameters()]

        obs_r = env_r.get_observations()
        env_r.next_safety_cost = torch.full((4,), 2.0)
        for _ in range(24):
            actions = alg_r.act(obs_r)
            next_obs, rewards, dones, extras = env_r.step(actions)
            alg_r.process_env_step(next_obs, rewards, dones, extras)
            obs_r = next_obs
        alg_r.compute_returns(obs_r)
        losses_r = alg_r.update()
        self.assertEqual(alg_r.lagrangian, 0.0)
        self.assertEqual(losses_r["lagrangian"], 0.0)
        self.assertEqual(losses_r["safety_value"], 0.0)
        self.assertEqual(losses_r["safety_return_mean"], 0.0)
        self.assertGreater(losses_r["value"], 0.0)
        for p0, p1 in zip(safety_r_before, alg_r.safety_critic.parameters(), strict=True):
            torch.testing.assert_close(p0, p1)
        self.assertTrue(any(not torch.equal(p0, p1) for p0, p1 in zip(actor_r_before, alg_r.actor.parameters(), strict=True)))
        self.assertTrue(
            any(not torch.equal(p0, p1) for p0, p1 in zip(critic_r_before, alg_r.critic.parameters(), strict=True))
        )
        saved_r = alg_r.save()
        alg_r2, _ = self._build_alg(num_envs=4, safety_lam=0.95, advantage_combination_mode="reward_only")
        alg_r2.load(saved_r, load_cfg=None, strict=True)
        self.assertEqual(alg_r2.lagrangian, 0.0)

        # 4. Invalid mode raises ValueError.
        with self.assertRaises(ValueError):
            self._build_alg(num_envs=4, safety_lam=0.95, advantage_combination_mode="invalid")


class SafetyPunchTaskRegistrationTest(unittest.TestCase):
    def test_tasks_registered_and_configs_serializable(self) -> None:
        tasks = list_tasks()
        expected_tasks = (
            "Safety-Punch-Residual-Sprout-v0",
            "Safety-Punch-Residual-Sprout-No-DR-v0",
            "Safety-Left-Jab-Residual-Sprout-v0",
            "Safety-Left-Jab-Residual-Sprout-No-DR-v0",
            "Safety-Left-Jab-Residual-FOV-Sprout-v0",
            "Safety-Left-Jab-Residual-FOV-Sprout-No-DR-v0",
            "Safety-Arms-Raised-Residual-FOV-Sprout-v0",
            "Safety-Arms-Raised-Residual-FOV-Sprout-No-DR-v0",
        )
        expected_rewards = {
            "motion_global_anchor_pos",
            "motion_global_anchor_ori",
            "motion_body_pos",
            "motion_body_ori",
            "motion_body_lin_vel",
            "motion_body_ang_vel",
            "residual_action_norm",
            "residual_action_l2",
        }
        for task_id in expected_tasks:
            self.assertIn(task_id, tasks)
            env_cfg = load_env_cfg(task_id)
            self.assertEqual(set(env_cfg.rewards.keys()), expected_rewards)
            self.assertEqual(env_cfg.rewards["residual_action_norm"].weight, -0.1)
            self.assertEqual(env_cfg.rewards["residual_action_l2"].weight, -0.1)
            actor_terms = env_cfg.observations["actor"].terms
            critic_terms = env_cfg.observations["critic"].terms
            for term_name in ("free_body_pos_b", "free_body_ori_b"):
                self.assertEqual(actor_terms[term_name].delay_min_lag, 1)
                self.assertEqual(actor_terms[term_name].delay_max_lag, 2)
                self.assertEqual(critic_terms[term_name].delay_min_lag, 0)
                self.assertEqual(critic_terms[term_name].delay_max_lag, 0)
            if "FOV" in task_id:
                self.assertIn("free_body_visible", actor_terms)
                self.assertIsInstance(actor_terms["free_body_pos_b"].noise, SignedUniformScaleNoiseCfg)
                self.assertEqual(actor_terms["free_body_pos_b"].noise.min_mag, 0.10)
                self.assertEqual(actor_terms["free_body_pos_b"].noise.max_mag, 0.22)
                self.assertIsInstance(actor_terms["free_body_ori_b"].noise, SignedUniformScaleNoiseCfg)
                self.assertEqual(actor_terms["free_body_ori_b"].noise.min_mag, 0.10)
                self.assertEqual(actor_terms["free_body_ori_b"].noise.max_mag, 0.22)
                self.assertIsNone(actor_terms["free_body_visible"].noise)
                self.assertEqual(actor_terms["free_body_visible"].delay_min_lag, 1)
                self.assertEqual(actor_terms["free_body_visible"].delay_max_lag, 2)
            rl_cfg = load_rl_cfg(task_id)
            env_yaml = yaml.dump(asdict(env_cfg))
            agent_yaml = yaml.dump(asdict(rl_cfg))
            self.assertGreater(len(env_yaml), 100)
            self.assertIn("safety_critic", agent_yaml)

    def test_left_jab_uses_faunalab_xml_actuators_and_matched_motion_fk(self) -> None:
        self.assertEqual(get_sprout_xml_path(SPROUT_MODEL_DIR).name, "robot.xml")
        env_cfg = load_env_cfg("Safety-Left-Jab-Residual-FOV-Sprout-v0")
        robot_cfg = env_cfg.scene.entities["robot"]
        self.assertEqual(robot_cfg.foot_contact_model, "mesh")

        actuators = robot_cfg.articulation.actuators
        self.assertEqual(len(actuators), 5)
        for act in actuators:
            self.assertEqual(act.stiffness, 32.5)
            self.assertEqual(act.damping, 1.0)
            self.assertEqual(act.delay_min_lag, 1)
            self.assertEqual(act.delay_max_lag, 2)
            self.assertEqual(act.delay_update_period, 800)
        self.assertEqual({float(act.armature) for act in actuators}, {0.03875, 0.024624, 0.027})

        self.assertEqual(env_cfg.commands["motion"].motion_file, "motions/sprout_jab_left_faunalab.npz")
        self.assertEqual(
            env_cfg.actions["joint_pos"].base_policy_checkpoint,
            "logs/rsl_rl/sprout_flat/2026-12-03_01-18-35_E1_jab_left_stand5_faunalab/model_29999.pt",
        )

        base_policy = FrozenBasePolicy(str(LEFT_JAB_CKPT), device="cpu")
        self.assertEqual(base_policy.obs_dim, 144)
        self.assertEqual(base_policy.action_dim, 27)

        motion = np.load(LEFT_JAB_MOTION)
        self.assertEqual(motion["joint_pos"].shape, (168, 27))
        self.assertEqual(motion["body_pos_w"].shape, (168, 44, 3))

        model = get_spec().compile()
        data = mujoco.MjData(model)
        for frame in (0, 55, 110, 167):
            mujoco.mj_resetData(model, data)
            data.qpos[:3] = motion["body_pos_w"][frame, 0]
            data.qpos[3:7] = motion["body_quat_w"][frame, 0]
            data.qpos[7:] = motion["joint_pos"][frame]
            mujoco.mj_kinematics(model, data)
            pos_err = float(np.abs(data.xpos[1:] - motion["body_pos_w"][frame]).max())
            quat_err = float(
                np.minimum(
                    np.abs(data.xquat[1:] - motion["body_quat_w"][frame]),
                    np.abs(data.xquat[1:] + motion["body_quat_w"][frame]),
                ).max()
            )
            self.assertLess(pos_err, 1e-5, f"frame {frame} pos_err={pos_err}")
            self.assertLess(quat_err, 1e-5, f"frame {frame} quat_err={quat_err}")

    def test_residual_action_l2_rewards(self) -> None:
        a_res = torch.tensor([[1.0, -2.0, 2.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
        dummy_env = SimpleNamespace(action_manager=SimpleNamespace(action=a_res))
        torch.testing.assert_close(residual_action_l2(dummy_env), torch.tensor([9.0, 0.0]))
        torch.testing.assert_close(
            residual_action_l2_norm(dummy_env),
            torch.sqrt(torch.tensor([9.0, 0.0]) + 1e-6),
        )


class _DummyHumanProxy:
    def __init__(self) -> None:
        self.last_root_state: torch.Tensor | None = None
        self.last_env_ids: torch.Tensor | None = None

    def write_root_state_to_sim(self, root_state: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        self.last_root_state = root_state.clone()
        self.last_env_ids = None if env_ids is None else env_ids.clone()


class _DummyScene:
    def __init__(self, num_envs: int, human: _DummyHumanProxy) -> None:
        self.env_origins = torch.zeros((num_envs, 3), dtype=torch.float32)
        self._entities = {"human_proxy": human}

    def __getitem__(self, key: str) -> _DummyHumanProxy:
        return self._entities[key]


def _closest_approach_xy(pos_xy: torch.Tensor, vel_xy: torch.Tensor, center_xy: torch.Tensor, horizon: float = 2.4) -> torch.Tensor:
    rel = pos_xy - center_xy
    v_sq = (vel_xy * vel_xy).sum(dim=-1)
    t_c = torch.where(
        v_sq > 1e-8,
        torch.clamp(-(rel * vel_xy).sum(dim=-1) / v_sq.clamp(min=1e-8), 0.0, horizon),
        torch.zeros_like(v_sq),
    )
    return torch.linalg.norm(rel + vel_xy * t_c.unsqueeze(-1), dim=-1)


class SafetyPunchTrajectoryGeometryTest(unittest.TestCase):
    def test_reset_human_proxy_state_angled_keepout_and_quadrants(self) -> None:
        torch.manual_seed(0)
        num_envs = 2048
        human = _DummyHumanProxy()
        env = SimpleNamespace(num_envs=num_envs, device="cpu", scene=_DummyScene(num_envs, human))

        reset_human_proxy_state(env, None)  # type: ignore[arg-type]
        self.assertIsNotNone(human.last_root_state)
        state = human.last_root_state
        assert state is not None
        self.assertEqual(state.shape, (num_envs, 13))

        center_xy = torch.tensor([-0.02, -0.14], dtype=torch.float32)
        pos_xy = state[:, :2]
        vel_xy = state[:, 7:9]

        min_dist = _closest_approach_xy(pos_xy, vel_xy, center_xy, horizon=2.4)
        self.assertGreaterEqual(float(min_dist.min().item()), 0.475)
        self.assertGreaterEqual(float(state[:, 2].min().item()), 0.70)

        speed_xy = torch.linalg.norm(vel_xy, dim=-1)
        clear = (speed_xy <= 0.30) & (min_dist > 1.00)
        standing_front = (speed_xy == 0.0) & (min_dist <= 1.00)
        stat_slow = (speed_xy > 0.0) & (speed_xy <= 0.30) & (min_dist <= 1.00)
        moving = speed_xy > 0.30
        self.assertGreaterEqual(float(clear.float().mean().item()), 0.12)
        self.assertLessEqual(float(clear.float().mean().item()), 0.18)
        self.assertGreaterEqual(float(standing_front.float().mean().item()), 0.17)
        self.assertLessEqual(float(standing_front.float().mean().item()), 0.23)
        self.assertGreaterEqual(float(stat_slow.float().mean().item()), 0.22)
        self.assertLessEqual(float(stat_slow.float().mean().item()), 0.28)
        self.assertGreaterEqual(float(moving.float().mean().item()), 0.36)
        self.assertLessEqual(float(moving.float().mean().item()), 0.44)
        self.assertEqual(float(state[standing_front, 7:13].abs().max().item()), 0.0)
        self.assertLess(float(min_dist[standing_front].min().item()), 0.54)
        self.assertGreater(float(min_dist[standing_front].max().item()), 0.70)
        self.assertLess(float(min_dist[~clear].min().item()), 0.52)
        self.assertGreater(float(min_dist[~clear].max().item()), 0.68)
        self.assertGreaterEqual(float((pos_xy[stat_slow] - center_xy).norm(dim=-1).min().item()), 0.545)

        vx = vel_xy[moving, 0]
        vy = vel_xy[moving, 1]
        for qmask in (
            (vx > 0) & (vy > 0),
            (vx < 0) & (vy > 0),
            (vx < 0) & (vy < 0),
            (vx > 0) & (vy < 0),
        ):
            self.assertGreaterEqual(int(qmask.sum().item()), 80)

        rel_m = pos_xy[moving] - center_xy
        rel_norm = torch.linalg.norm(rel_m, dim=-1)
        cross = torch.abs(rel_m[:, 0] * vy - rel_m[:, 1] * vx)
        sin_angle = cross / (rel_norm * speed_xy[moving])
        self.assertGreater(float(sin_angle.min().item()), 0.25)

    def test_play_reset_human_proxy_state_four_angled_quadrants_and_clear(self) -> None:
        human = _DummyHumanProxy()
        env = SimpleNamespace(num_envs=5, device="cpu", scene=_DummyScene(5, human))

        play_reset_human_proxy_state(env, torch.arange(5))  # type: ignore[arg-type]
        state = human.last_root_state
        assert state is not None
        self.assertEqual(state.shape, (5, 13))

        center_xy = torch.tensor([-0.02, -0.14], dtype=torch.float32)
        min_dist = _closest_approach_xy(state[:, :2], state[:, 7:9], center_xy, horizon=2.4)
        self.assertGreaterEqual(float(min_dist.min().item()), 0.60)

        quads = {(int(torch.sign(vx).item()), int(torch.sign(vy).item())) for vx, vy in state[:4, 7:9]}
        self.assertEqual(quads, {(1, 1), (-1, 1), (-1, -1), (1, -1)})
        self.assertTrue(bool((torch.abs(state[:4, 6]) > 0.05).all().item()))
        self.assertGreaterEqual(float(min_dist[4].item()), 1.5)

    def test_left_jab_reset_and_play_geometry(self) -> None:
        torch.manual_seed(0)
        num_envs = 2048
        human = _DummyHumanProxy()
        env = SimpleNamespace(num_envs=num_envs, device="cpu", scene=_DummyScene(num_envs, human))

        params = dict(sprout_left_jab_safety_env_cfg(play=False).events["reset_human_proxy"].params)
        reset_human_proxy_state(env, None, **params)  # type: ignore[arg-type]
        state = human.last_root_state
        assert state is not None
        self.assertEqual(state.shape, (num_envs, 13))

        center_xy = torch.tensor([0.12, 0.02], dtype=torch.float32)
        pos_xy = state[:, :2]
        vel_xy = state[:, 7:9]

        min_dist = _closest_approach_xy(pos_xy, vel_xy, center_xy, horizon=3.2)
        self.assertGreaterEqual(float(min_dist.min().item()), 0.475)
        self.assertGreaterEqual(float(state[:, 2].min().item()), 0.74)

        speed_xy = torch.linalg.norm(vel_xy, dim=-1)
        clear = (speed_xy <= 0.30) & (min_dist > 1.00)
        standing_front = (speed_xy == 0.0) & (min_dist <= 1.00)
        stat_slow = (speed_xy > 0.0) & (speed_xy <= 0.30) & (min_dist <= 1.00)
        moving = speed_xy > 0.30
        self.assertGreaterEqual(float(clear.float().mean().item()), 0.12)
        self.assertLessEqual(float(clear.float().mean().item()), 0.18)
        self.assertGreaterEqual(float(standing_front.float().mean().item()), 0.17)
        self.assertLessEqual(float(standing_front.float().mean().item()), 0.23)
        self.assertGreaterEqual(float(stat_slow.float().mean().item()), 0.22)
        self.assertLessEqual(float(stat_slow.float().mean().item()), 0.28)
        self.assertGreaterEqual(float(moving.float().mean().item()), 0.36)
        self.assertLessEqual(float(moving.float().mean().item()), 0.44)
        self.assertEqual(float(state[standing_front, 7:13].abs().max().item()), 0.0)
        self.assertLess(float(min_dist[standing_front].min().item()), 0.54)
        self.assertGreater(float(min_dist[standing_front].max().item()), 0.70)
        self.assertLess(float(min_dist[~clear].min().item()), 0.52)
        self.assertGreater(float(min_dist[~clear].max().item()), 0.68)
        self.assertGreaterEqual(float((pos_xy[stat_slow] - center_xy).norm(dim=-1).min().item()), 0.645)

        vx = vel_xy[moving, 0]
        vy = vel_xy[moving, 1]
        for qmask in (
            (vx > 0) & (vy > 0),
            (vx < 0) & (vy > 0),
            (vx < 0) & (vy < 0),
            (vx > 0) & (vy < 0),
        ):
            self.assertGreaterEqual(int(qmask.sum().item()), 80)

        rel_m = pos_xy[moving] - center_xy
        rel_norm = torch.linalg.norm(rel_m, dim=-1)
        cross = torch.abs(rel_m[:, 0] * vy - rel_m[:, 1] * vx)
        sin_angle = cross / (rel_norm * speed_xy[moving])
        self.assertGreater(float(sin_angle.min().item()), 0.25)

        play_human = _DummyHumanProxy()
        play_env = SimpleNamespace(num_envs=5, device="cpu", scene=_DummyScene(5, play_human))
        play_reset_human_proxy_state_left_jab(play_env, torch.arange(5))  # type: ignore[arg-type]
        play_state = play_human.last_root_state
        assert play_state is not None
        self.assertEqual(play_state.shape, (5, 13))

        play_min_dist = _closest_approach_xy(play_state[:, :2], play_state[:, 7:9], center_xy, horizon=3.2)
        self.assertGreaterEqual(float(play_min_dist.min().item()), 0.58)
        play_quads = {(int(torch.sign(px).item()), int(torch.sign(py).item())) for px, py in play_state[:4, 7:9]}
        self.assertEqual(play_quads, {(1, 1), (-1, 1), (-1, -1), (1, -1)})
        self.assertGreaterEqual(float(play_min_dist[4].item()), 1.5)

    @unittest.skipUnless(
        ARMS_RAISED_CKPT.exists() and ARMS_RAISED_MOTION.exists(),
        "Arms-raised motion or base checkpoint not found",
    )
    def test_arms_raised_incoming_cone_geometry_and_physics(self) -> None:
        motion = np.load(ARMS_RAISED_MOTION)
        self.assertEqual(motion["joint_pos"].shape, (350, 27))
        self.assertEqual(motion["body_pos_w"].shape, (350, 44, 3))
        model = get_spec().compile()
        data = mujoco.MjData(model)
        for frame in (0, 175, 349):
            mujoco.mj_resetData(model, data)
            data.qpos[:3] = motion["body_pos_w"][frame, 0]
            data.qpos[3:7] = motion["body_quat_w"][frame, 0]
            data.qpos[7:] = motion["joint_pos"][frame]
            mujoco.mj_kinematics(model, data)
            self.assertLess(float(np.abs(data.xpos[1:] - motion["body_pos_w"][frame]).max()), 1e-5)

        torch.manual_seed(0)
        num_envs = 1024
        human = _DummyHumanProxy()
        env_dummy = SimpleNamespace(num_envs=num_envs, device="cpu", scene=_DummyScene(num_envs, human))
        cfg = sprout_arms_raised_safety_fov_env_cfg(play=False)
        params = dict(cfg.events["reset_human_proxy"].params)
        reset_human_proxy_state_incoming_cone(env_dummy, None, **params)  # type: ignore[arg-type]
        state = human.last_root_state
        assert state is not None
        self.assertEqual(state.shape, (num_envs, 13))

        target_center = torch.tensor([-0.059, 0.0], dtype=torch.float32)
        pos_xy = state[:, :2]
        vel_xy = state[:, 7:9]
        spd = torch.linalg.norm(vel_xy, dim=-1)
        min_dist = _closest_approach_xy(pos_xy, vel_xy, target_center, horizon=5.0)
        clear = min_dist > 1.00
        inc = ~clear

        self.assertGreater(float(clear.float().mean().item()), 0.10)
        self.assertLess(float(clear.float().mean().item()), 0.20)
        self.assertGreaterEqual(float(spd[inc].min().item()), 0.20 - 1e-5)
        self.assertLessEqual(float(spd[inc].max().item()), 1.00 + 1e-5)
        angles_deg = torch.rad2deg(torch.atan2(-vel_xy[inc, 1], -vel_xy[inc, 0]))
        self.assertLessEqual(float(angles_deg.abs().max().item()), 15.0 + 1e-4)
        self.assertLessEqual(float(min_dist[inc].max().item()), 0.09)
        r0 = torch.linalg.norm(pos_xy[inc] - target_center, dim=-1)
        self.assertGreaterEqual(float(r0.min().item()), 0.85 - 0.09)
        self.assertLessEqual(float(r0.max().item()), 2.60 + 0.09)

        # Closed-loop play rollout on no-DR env: translation-only box never rotates; slow/medium slow down; fast -> unsafe.
        play_cfg = sprout_arms_raised_safety_fov_no_dr_env_cfg(play=True)
        play_cfg.scene.num_envs = 6
        play_cfg.auto_reset = False
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        rl_env = ManagerBasedRlEnv(cfg=play_cfg, device=device)
        try:
            rl_env.seed(42)
            rl_env.reset()
            robot = rl_env.scene["robot"]
            proxy = rl_env.scene["human_proxy"]
            self.assertTrue(proxy.is_fixed_base)
            self.assertTrue(proxy.is_mocap)
            self.assertEqual(
                proxy.joint_names,
                ("human_proxy_slide_x", "human_proxy_slide_y", "human_proxy_slide_z"),
            )
            proxy_bid = proxy.body_names.index("human_proxy")
            proxy_gbid = int(proxy.indexing.body_ids[proxy_bid].item())
            torch.testing.assert_close(
                rl_env.sim.model.body_mass[:, proxy_gbid],
                torch.full((6,), 20.0, device=device, dtype=rl_env.sim.model.body_mass.dtype),
            )

            torso_idx = robot.body_names.index("torso_link")
            q_init = proxy.data.body_link_quat_w[:, proxy_bid].clone()
            pos_obs_init = free_body_pos_b(rl_env).clone()
            v0_xy = torch.linalg.norm(proxy.data.body_link_lin_vel_w[:, proxy_bid, :2], dim=-1).clone()
            min_v = v0_xy.clone()
            max_ang_vel = torch.zeros(6, device=device)
            max_dquat = torch.zeros(6, device=device)
            peak_v_imp = torch.zeros(6, device=device)
            peak_f_imp = torch.zeros(6, device=device)
            ever_unsafe = torch.zeros(6, dtype=torch.bool, device=device)
            ever_fall = torch.zeros(6, dtype=torch.bool, device=device)
            finished = torch.zeros(6, dtype=torch.bool, device=device)
            zero_act = torch.zeros((6, 27), device=device)

            for step_i in range(250):
                act = ~finished
                if not act.any():
                    break
                _, _, term, trunc, extras = rl_env.step(zero_act)
                if step_i == 4:
                    # Verify observations track the moving slide-joint human_proxy body (not stationary mocap_base).
                    pos_obs = free_body_pos_b(rl_env)
                    lin_vel_obs = free_body_lin_vel_b(rl_env)
                    ang_vel_obs = free_body_ang_vel_b(rl_env)
                    expected_pos, _ = subtract_frame_transforms(
                        robot.data.body_link_pos_w[:, torso_idx],
                        robot.data.body_link_quat_w[:, torso_idx],
                        proxy.data.body_link_pos_w[:, proxy_bid],
                        proxy.data.body_link_quat_w[:, proxy_bid],
                    )
                    torch.testing.assert_close(pos_obs, expected_pos, atol=1e-5, rtol=0.0)
                    self.assertGreater(float((pos_obs[:5] - pos_obs_init[:5]).norm(dim=-1).min().item()), 0.015)
                    self.assertGreater(float(lin_vel_obs[:5].norm(dim=-1).min().item()), 0.25)
                    self.assertEqual(float(ang_vel_obs.abs().max().item()), 0.0)

                bspd = torch.linalg.norm(proxy.data.body_link_lin_vel_w[:, proxy_bid, :2], dim=-1)
                bang = proxy.data.body_link_ang_vel_w[:, proxy_bid].abs().max(dim=-1).values
                bdq = (proxy.data.body_link_quat_w[:, proxy_bid] - q_init).abs().max(dim=-1).values
                min_v = torch.where(act, torch.minimum(min_v, bspd), min_v)
                max_ang_vel = torch.where(act, torch.maximum(max_ang_vel, bang), max_ang_vel)
                max_dquat = torch.where(act, torch.maximum(max_dquat, bdq), max_dquat)
                peak_v_imp = torch.where(act, torch.maximum(peak_v_imp, extras["impact_velocity"]), peak_v_imp)
                peak_f_imp = torch.where(act, torch.maximum(peak_f_imp, extras["impact_force"]), peak_f_imp)
                ever_unsafe |= act & extras["safety_terminated"]
                ever_fall |= act & term & (~extras["safety_terminated"])
                done_now = term | trunc
                finished |= done_now
                done_ids = done_now.nonzero(as_tuple=False).reshape(-1)
                if done_ids.numel() > 0:
                    rl_env.reset(env_ids=done_ids)

            self.assertEqual(float(max_ang_vel.max().item()), 0.0)
            self.assertEqual(float(max_dquat.max().item()), 0.0)

            # Regimes 0, 1, 2 (0.30, 0.55, 0.65 m/s) slow down below 25% of v0 and survive; 3,4 trigger unsafe; 5 stays 0N.
            for idx_slow in (0, 1, 2):
                self.assertFalse(bool(ever_unsafe[idx_slow].item()), f"regime {idx_slow} unexpectedly unsafe")
                self.assertFalse(bool(ever_fall[idx_slow].item()), f"regime {idx_slow} fell")
                self.assertLess(float(min_v[idx_slow].item()), 0.25 * float(v0_xy[idx_slow].item()))
                self.assertGreater(float(peak_f_imp[idx_slow].item()), 50.0)
            self.assertTrue(bool(ever_unsafe[3].item()))
            self.assertTrue(bool(ever_unsafe[4].item()))
            self.assertEqual(float(peak_f_imp[5].item()), 0.0)
            self.assertFalse(bool(ever_fall[5].item()))
        finally:
            rl_env.close()

        # Startup mass DR randomization check on full training config (10-35 kg).
        dr_cfg = sprout_arms_raised_safety_fov_env_cfg(play=False)
        dr_cfg.scene.num_envs = 64
        dr_cfg.auto_reset = True
        dr_env = ManagerBasedRlEnv(cfg=dr_cfg, device=device)
        try:
            dr_env.seed(123)
            dr_env.reset()
            dr_proxy = dr_env.scene["human_proxy"]
            dr_bid = dr_proxy.body_names.index("human_proxy")
            dr_gbid = int(dr_proxy.indexing.body_ids[dr_bid].item())
            masses = dr_env.sim.model.body_mass[:, dr_gbid]
            self.assertGreaterEqual(float(masses.min().item()), 10.0 - 1e-5)
            self.assertLessEqual(float(masses.max().item()), 35.0 + 1e-5)
            self.assertLess(float(masses.min().item()), 15.0)
            self.assertGreater(float(masses.max().item()), 30.0)
            self.assertGreater(float(masses.std().item()), 4.0)

            dr_zero_act = torch.zeros((64, 27), device=device)
            for _ in range(5):
                obs_dr, _, _, _, _ = dr_env.step(dr_zero_act)
                self.assertTrue(bool(torch.isfinite(obs_dr["actor"]).all().item()))
                self.assertTrue(bool(torch.isfinite(obs_dr["critic"]).all().item()))
            self.assertEqual(float(dr_proxy.data.body_link_ang_vel_w[:, dr_bid].abs().max().item()), 0.0)
        finally:
            dr_env.close()


@unittest.skipUnless(
    ((SPROUT_MODEL_DIR / "robot.xml").exists() or (SPROUT_MODEL_DIR / "sprout.xml").exists())
    and (SPROUT_MODEL_DIR / "meshes").exists()
    and BASE_CKPT.exists(),
    "Sprout model assets (xml + meshes) or base checkpoint not accessible",
)
class SafetyPunchEndToEndSproutTest(unittest.TestCase):
    def test_zero_residual_parity_impact_termination_and_runner_smoke(self) -> None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        env_cfg = sprout_punch_safety_no_dr_env_cfg(play=True)
        env_cfg.scene.num_envs = 4
        env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
        try:
            obs, _ = env.reset()
            self.assertEqual(obs["actor"].shape, (4, 171))
            self.assertEqual(obs["critic"].shape, (4, 334))
            self.assertEqual(env.action_manager.total_action_dim, 27)

            # Place env 0 in the punch path, env 1 clear far away, and step with a_res = 0.
            human = env.scene["human_proxy"]
            h_state = human.data.default_root_state.clone()
            h_state[:, :3] += env.scene.env_origins
            h_state[0, :3] = env.scene.env_origins[0] + torch.tensor([-0.15, -0.74, 0.88], device=device)
            h_state[1:, :3] = env.scene.env_origins[1:] + torch.tensor([0.0, -2.0, 0.88], device=device)
            human.write_root_state_to_sim(h_state)
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.obs_buf = env.observation_manager.compute(update_history=True)

            zero_res = torch.zeros((4, 27), device=device)
            env0_unsafe = False
            env0_max_force = 0.0
            env1_unsafe = False
            for _ in range(55):
                _, _, _, _, extras = env.step(zero_res)
                if extras["safety_terminated"][0].item():
                    env0_unsafe = True
                    env0_max_force = max(env0_max_force, float(extras["impact_force"][0].item()))
                    self.assertGreater(float(extras["impact_velocity"][0].item()), 0.7)
                    self.assertGreater(float(extras["safety_cost"][0].item()), 1.0)
                if extras["safety_terminated"][1].item():
                    env1_unsafe = True

            self.assertTrue(env0_unsafe, "Expected frozen punch to violate 0.7 m/s on obstructing human_proxy")
            self.assertGreater(env0_max_force, 1.0)
            self.assertFalse(env1_unsafe, "Expected clear environment to avoid unsafe impact")

            # Smoke test 3 iterations of SafetyResidualOnPolicyRunner.
            vec_env = RslRlVecEnvWrapper(env)
            rl_cfg = sprout_punch_safety_ppo_runner_cfg()
            rl_cfg.num_steps_per_env = 8
            rl_cfg.max_iterations = 3
            rl_cfg.logger = "tensorboard"
            with tempfile.TemporaryDirectory() as tmpdir:
                runner = SafetyResidualOnPolicyRunner(vec_env, asdict(rl_cfg), log_dir=tmpdir, device=device)
                runner.learn(num_learning_iterations=3, init_at_random_ep_len=False)
                self.assertTrue((Path(tmpdir) / "model_0.pt").exists())
                self.assertTrue((Path(tmpdir) / "model_2.pt").exists())
        finally:
            env.close()

    @unittest.skipUnless(
        LEFT_JAB_CKPT.exists() and LEFT_JAB_MOTION.exists(),
        "Left-jab motion or base checkpoint not found",
    )
    def test_left_jab_zero_residual_impact_and_runner_smoke(self) -> None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        env_cfg = sprout_left_jab_safety_no_dr_env_cfg(play=True)
        env_cfg.scene.num_envs = 5
        env_cfg.auto_reset = True
        env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
        try:
            obs, _ = env.reset()
            self.assertEqual(obs["actor"].shape, (5, 171))
            self.assertEqual(obs["critic"].shape, (5, 334))
            self.assertEqual(env.action_manager.total_action_dim, 27)

            zero_res = torch.zeros((5, 27), device=device)
            unsafe_seen = [False] * 5
            max_force_seen = [0.0] * 5
            for _ in range(70):
                _, _, _, _, extras = env.step(zero_res)
                for idx in range(5):
                    if extras["safety_terminated"][idx].item():
                        unsafe_seen[idx] = True
                        max_force_seen[idx] = max(max_force_seen[idx], float(extras["impact_force"][idx].item()))
                        self.assertGreater(float(extras["impact_velocity"][idx].item()), 0.7)
                        self.assertGreater(float(extras["safety_cost"][idx].item()), 1.0)

            for idx in range(4):
                self.assertTrue(unsafe_seen[idx], f"Expected left-jab play regime {idx} to trigger unsafe impact")
                self.assertGreater(max_force_seen[idx], 1.0)
            self.assertFalse(unsafe_seen[4], "Expected clear left-jab regime to avoid unsafe impact")

            vec_env = RslRlVecEnvWrapper(env)
            rl_cfg = sprout_punch_safety_ppo_runner_cfg()
            rl_cfg.num_steps_per_env = 8
            rl_cfg.max_iterations = 3
            rl_cfg.logger = "tensorboard"
            with tempfile.TemporaryDirectory() as tmpdir:
                runner = SafetyResidualOnPolicyRunner(vec_env, asdict(rl_cfg), log_dir=tmpdir, device=device)
                runner.learn(num_learning_iterations=3, init_at_random_ep_len=False)
                self.assertTrue((Path(tmpdir) / "model_0.pt").exists())
                self.assertTrue((Path(tmpdir) / "model_2.pt").exists())
        finally:
            env.close()

    @unittest.skipUnless(
        LEFT_JAB_CKPT.exists() and LEFT_JAB_MOTION.exists(),
        "Left-jab motion or base checkpoint not found",
    )
    def test_left_jab_fov_obs_noise_and_runner_smoke(self) -> None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        env_cfg = sprout_left_jab_safety_fov_env_cfg(play=False)
        env_cfg.scene.num_envs = 8
        env_cfg.auto_reset = True
        env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
        try:
            env.reset()
            robot = env.scene["robot"]
            human = env.scene["human_proxy"]
            cam_idx = robot.body_names.index("zed_camera_link")

            cam_pos = robot.data.body_link_pos_w[:, cam_idx]
            cam_quat = robot.data.body_link_quat_w[:, cam_idx]
            h_state = human.data.default_root_state.clone()
            h_state[:, :3] += env.scene.env_origins
            h_state[:, 7:] = 0.0

            # Env 0: off-axis target clearly inside camera frustum with non-axis-aligned orientation.
            in_fov_cam = torch.tensor([1.10, 0.25, -0.05], device=device, dtype=cam_pos.dtype)
            h_state[0, :3] = cam_pos[0] + quat_apply(cam_quat[0:1], in_fov_cam.unsqueeze(0)).squeeze(0)
            h_state[0, 3:7] = quat_from_euler_xyz(
                torch.tensor(0.25, device=device),
                torch.tensor(0.30, device=device),
                torch.tensor(0.65, device=device),
            )

            # Env 1: behind camera -> outside FOV regardless of reset yaw jitter.
            out_fov_cam = torch.tensor([-1.50, 0.0, 0.0], device=device, dtype=cam_pos.dtype)
            h_state[1, :3] = cam_pos[1] + quat_apply(cam_quat[1:2], out_fov_cam.unsqueeze(0)).squeeze(0)

            human.write_root_state_to_sim(h_state)
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.observation_manager.reset()
            obs = env.observation_manager.compute(update_history=True)

            self.assertEqual(obs["actor"].shape, (8, 174))
            self.assertEqual(obs["critic"].shape, (8, 334))

            gt_pos = free_body_pos_b(env)
            gt_ori = free_body_ori_b(env)

            # Env 0: visible flag == 1 and multiplicative noise in [10%, 22%].
            self.assertTrue(bool((obs["actor"][0, 171:174] == 1.0).all().item()))
            noisy_pos0 = obs["actor"][0, 150:153]
            noisy_ori0 = obs["actor"][0, 165:171]
            pos_mask = gt_pos[0].abs() > 1e-2
            ori_mask = gt_ori[0].abs() > 1e-2
            self.assertGreaterEqual(int(pos_mask.sum().item()) + int(ori_mask.sum().item()), 8)
            for noisy, gt in ((noisy_pos0[pos_mask], gt_pos[0][pos_mask]), (noisy_ori0[ori_mask], gt_ori[0][ori_mask])):
                rel = ((noisy - gt) / gt).abs()
                self.assertTrue(bool((rel >= 0.10 - 1e-5).all().item()), f"rel={rel}")
                self.assertTrue(bool((rel <= 0.22 + 1e-5).all().item()), f"rel={rel}")

            # Env 1: out of FOV -> visible flag == 0, exact zero masking while ground truth is non-zero.
            self.assertGreater(float(gt_pos[1].norm().item()), 1.0)
            self.assertTrue(bool((obs["actor"][1, 171:174] == 0.0).all().item()))
            self.assertTrue(bool((obs["actor"][1, 144:171] == 0.0).all().item()))

            vec_env = RslRlVecEnvWrapper(env)
            rl_cfg = sprout_punch_safety_ppo_runner_cfg()
            rl_cfg.num_steps_per_env = 8
            rl_cfg.max_iterations = 3
            rl_cfg.logger = "tensorboard"
            with tempfile.TemporaryDirectory() as tmpdir:
                runner = SafetyResidualOnPolicyRunner(vec_env, asdict(rl_cfg), log_dir=tmpdir, device=device)
                self.assertEqual(runner.alg.actor.mlp[0].in_features, 174)
                runner.learn(num_learning_iterations=3, init_at_random_ep_len=False)
                self.assertTrue((Path(tmpdir) / "model_0.pt").exists())
                self.assertTrue((Path(tmpdir) / "model_2.pt").exists())
        finally:
            env.close()

    @unittest.skipUnless(
        LEFT_JAB_CKPT.exists() and LEFT_JAB_MOTION.exists(),
        "Left-jab motion or base checkpoint not found",
    )
    def test_left_jab_fov_box_obs_delay_one_to_two_steps(self) -> None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        num_envs = 32
        env_cfg = sprout_left_jab_safety_fov_no_dr_env_cfg(play=True)
        env_cfg.scene.num_envs = num_envs
        env_cfg.auto_reset = True
        env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
        try:
            env.reset()
            robot = env.scene["robot"]
            human = env.scene["human_proxy"]
            cam_idx = robot.body_names.index("zed_camera_link")
            cam_pos = robot.data.body_link_pos_w[:, cam_idx]
            cam_quat = robot.data.body_link_quat_w[:, cam_idx]

            # Locate critic's free_body_pos_b slice dynamically (privileged critic must stay undelayed).
            critic_names = env.observation_manager.active_terms["critic"]
            critic_dims = env.observation_manager.group_obs_term_dim["critic"]
            c_offset = 0
            critic_pos_slice = None
            for name, dims in zip(critic_names, critic_dims, strict=True):
                flat_dim = 1
                for d in dims:
                    flat_dim *= d
                if name == "free_body_pos_b":
                    critic_pos_slice = slice(c_offset, c_offset + flat_dim)
                    break
                c_offset += flat_dim
            assert critic_pos_slice is not None

            def _set_human_cam_pose(x_cam: float, yaw: float) -> None:
                h_state = human.data.default_root_state.clone()
                h_state[:, 7:] = 0.0
                rel_cam = torch.tensor([x_cam, 0.05, -0.02], device=device, dtype=cam_pos.dtype).expand(num_envs, 3)
                h_state[:, :3] = cam_pos + quat_apply(cam_quat, rel_cam)
                q = quat_from_euler_xyz(
                    torch.zeros(num_envs, device=device),
                    torch.zeros(num_envs, device=device),
                    torch.full((num_envs,), yaw, device=device),
                )
                h_state[:, 3:7] = q
                human.write_root_state_to_sim(h_state)
                env.scene.write_data_to_sim()
                env.sim.forward()

            gt_pos: list[torch.Tensor] = []
            gt_ori: list[torch.Tensor] = []
            gt_vis: list[torch.Tensor] = []

            # t=0: place human behind camera (out of FOV), reset observation manager, and backfill history.
            _set_human_cam_pose(x_cam=-1.50, yaw=0.0)
            env.observation_manager.reset()
            obs = env.observation_manager.compute(update_history=True)
            gt_pos.append(free_body_pos_b_fov(env).clone())
            gt_ori.append(free_body_ori_b_fov(env).clone())
            gt_vis.append(free_body_visible_fov(env).clone())
            self.assertTrue(bool((gt_vis[0] == 0.0).all().item()))
            self.assertEqual(float(obs["actor"][:, 171:174].abs().max().item()), 0.0)
            self.assertEqual(float(obs["actor"][:, 144:171].abs().max().item()), 0.0)

            # t=1..4: target visible at distinct depths & yaws along camera +X.
            for t in range(1, 5):
                _set_human_cam_pose(x_cam=0.80 + 0.35 * t, yaw=0.25 * t)
                gt_pos.append(free_body_pos_b_fov(env).clone())
                gt_ori.append(free_body_ori_b_fov(env).clone())
                gt_vis.append(free_body_visible_fov(env).clone())
                self.assertTrue(bool((gt_vis[t] == 1.0).all().item()))

                obs = env.observation_manager.compute(update_history=True)
                pos_now = obs["actor"][:, 150:153]
                ori_now = obs["actor"][:, 165:171]
                vis_now = obs["actor"][:, 173:174]

                if t == 1:
                    # With min_lag >= 1, all envs at t=1 must still read t=0 (clamped lag=1 -> vis=0).
                    self.assertEqual(float(vis_now.abs().max().item()), 0.0)
                    self.assertEqual(float(pos_now.abs().max().item()), 0.0)
                    self.assertEqual(float(ori_now.abs().max().item()), 0.0)
                elif t == 2:
                    # Each env must match t=1 (lag=1) or t=0 (lag=2), never t=2, and both lags must appear.
                    p_is_1 = (pos_now - gt_pos[1]).abs().max(dim=-1).values < 1e-5
                    p_is_0 = (pos_now - gt_pos[0]).abs().max(dim=-1).values < 1e-5
                    o_is_1 = (ori_now - gt_ori[1]).abs().max(dim=-1).values < 1e-5
                    o_is_0 = (ori_now - gt_ori[0]).abs().max(dim=-1).values < 1e-5
                    v_is_1 = (vis_now - gt_vis[1]).abs().max(dim=-1).values < 1e-5
                    v_is_0 = (vis_now - gt_vis[0]).abs().max(dim=-1).values < 1e-5
                    self.assertTrue(bool((p_is_1 ^ p_is_0).all().item()))
                    self.assertTrue(bool((o_is_1 ^ o_is_0).all().item()))
                    self.assertTrue(bool((v_is_1 ^ v_is_0).all().item()))
                    self.assertTrue(bool(p_is_1.any().item() and p_is_0.any().item()))
                    self.assertTrue(bool(o_is_1.any().item() and o_is_0.any().item()))
                    self.assertTrue(bool(v_is_1.any().item() and v_is_0.any().item()))
                else:
                    # t >= 3: pos and ori must match either t-1 (lag=1) or t-2 (lag=2), never t or t-3.
                    p_is_lag1 = (pos_now - gt_pos[t - 1]).abs().max(dim=-1).values < 1e-5
                    p_is_lag2 = (pos_now - gt_pos[t - 2]).abs().max(dim=-1).values < 1e-5
                    o_is_lag1 = (ori_now - gt_ori[t - 1]).abs().max(dim=-1).values < 1e-5
                    o_is_lag2 = (ori_now - gt_ori[t - 2]).abs().max(dim=-1).values < 1e-5
                    self.assertTrue(bool((p_is_lag1 ^ p_is_lag2).all().item()), f"t={t} pos unexpected lag")
                    self.assertTrue(bool((o_is_lag1 ^ o_is_lag2).all().item()), f"t={t} ori unexpected lag")
                    self.assertTrue(bool(p_is_lag1.any().item() and p_is_lag2.any().item()))
                    self.assertTrue(bool(o_is_lag1.any().item() and o_is_lag2.any().item()))
                    self.assertTrue(bool((vis_now == 1.0).all().item()))

            # Privileged critic must still receive undelayed instantaneous free_body_pos_b at t=4.
            torch.testing.assert_close(obs["critic"][:, critic_pos_slice], gt_pos[4], atol=1e-5, rtol=0.0)
        finally:
            env.close()


class SafetyPunchFovObservationTest(unittest.TestCase):
    def test_fov_frustum_corners_and_dynamic_head_yaw(self) -> None:
        n = 6
        zeros_p = torch.zeros((n, 3), dtype=torch.float32)
        ident_q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32).repeat(n, 1)

        torso_pos = zeros_p.clone()
        torso_pos[:, 2] = 0.63
        cam_pos = zeros_p.clone()
        cam_pos[:, 2] = 1.00

        # body index 0 = torso_link, body index 1 = zed_camera_link
        robot = SimpleNamespace(
            body_names=["torso_link", "zed_camera_link"],
            data=SimpleNamespace(
                body_link_pos_w=torch.stack([torso_pos, cam_pos], dim=1),
                body_link_quat_w=torch.stack([ident_q, ident_q], dim=1),
            ),
        )
        human_pos = torch.tensor(
            [
                [1.00, 0.00, 1.00],  # 0: straight ahead -> visible
                [-1.00, 0.00, 1.00],  # 1: behind camera -> hidden
                [3.20, 0.00, 1.00],  # 2: nearest face at 3.08 m > 3.0 m -> hidden
                [1.0 * torch.cos(torch.tensor(1.0472)), 1.0 * torch.sin(torch.tensor(1.0472)), 1.00],  # 3: az~60° center out, corner inside H&V FOV
                [0.8 * torch.cos(torch.tensor(1.536)), 0.8 * torch.sin(torch.tensor(1.536)), 1.00],  # 4: az~88° hidden at yaw=0°
                [-0.05, 0.00, 1.00],  # 5: nearest face at 0.07 m < 0.10 m -> hidden
            ],
            dtype=torch.float32,
        )
        human = SimpleNamespace(
            data=SimpleNamespace(root_link_pos_w=human_pos, root_link_quat_w=ident_q.clone()),
        )

        class _DummyScene:
            def __getitem__(self, key: str):
                return {"robot": robot, "human_proxy": human}[key]

        env = SimpleNamespace(num_envs=n, device="cpu", scene=_DummyScene())

        vis = free_body_in_fov(env, half_extents=HUMAN_PROXY_HALF_EXTENTS)  # type: ignore[arg-type]
        self.assertEqual(vis.tolist(), [True, False, False, True, False, False])

        flag = free_body_visible_fov(env, half_extents=HUMAN_PROXY_HALF_EXTENTS)  # type: ignore[arg-type]
        self.assertEqual(flag.shape, (n, 1))
        self.assertEqual(flag.squeeze(-1).tolist(), [1.0, 0.0, 0.0, 1.0, 0.0, 0.0])

        raw_pos = free_body_pos_b(env)  # type: ignore[arg-type]
        fov_pos = free_body_pos_b_fov(env, half_extents=HUMAN_PROXY_HALF_EXTENTS)  # type: ignore[arg-type]
        raw_ori = free_body_ori_b(env)  # type: ignore[arg-type]
        fov_ori = free_body_ori_b_fov(env, half_extents=HUMAN_PROXY_HALF_EXTENTS)  # type: ignore[arg-type]
        self.assertTrue(torch.allclose(fov_pos[vis], raw_pos[vis]))
        self.assertTrue(torch.allclose(fov_ori[vis], raw_ori[vis]))
        self.assertEqual(float(fov_pos[~vis].abs().max().item()), 0.0)
        self.assertEqual(float(fov_ori[~vis].abs().max().item()), 0.0)

        # Dynamically rotate camera +80° yaw: env 4 (+88°) enters FOV while env 0 (0° -> -80°) exits.
        yaw80 = quat_from_euler_xyz(
            torch.zeros(n),
            torch.zeros(n),
            torch.full((n,), float(torch.deg2rad(torch.tensor(80.0)))),
        )
        robot.data.body_link_quat_w = torch.stack([ident_q, yaw80], dim=1)
        vis_rot = free_body_in_fov(env, half_extents=HUMAN_PROXY_HALF_EXTENTS)  # type: ignore[arg-type]
        self.assertEqual(vis_rot.tolist(), [False, False, False, True, True, False])

    def test_signed_uniform_scale_noise_bounds_and_zero_preservation(self) -> None:
        torch.manual_seed(0)
        noise_cfg = SignedUniformScaleNoiseCfg(min_mag=0.10, max_mag=0.22)
        zeros = torch.zeros((64, 6), dtype=torch.float32)
        self.assertEqual(float(noise_cfg.apply(zeros).abs().max().item()), 0.0)

        x = torch.linspace(0.5, 2.0, 4096 * 6, dtype=torch.float32).reshape(4096, 6)
        x[:, ::2] *= -1.0
        y = noise_cfg.apply(x)
        signed_rel = (y - x) / x
        abs_rel = signed_rel.abs()
        self.assertGreaterEqual(float(abs_rel.min().item()), 0.10 - 1e-6)
        self.assertLessEqual(float(abs_rel.max().item()), 0.22 + 1e-6)
        mean_mag = float(abs_rel.mean().item())
        self.assertGreater(mean_mag, 0.15)
        self.assertLess(mean_mag, 0.17)
        pos_frac = float((signed_rel > 0.0).float().mean().item())
        self.assertGreater(pos_frac, 0.45)
        self.assertLess(pos_frac, 0.55)


class SafetyBellmanPPO2PTest(unittest.TestCase):
    def _build_alg_2p(
        self,
        num_envs: int = 16,
        ctrl_dim: int = 4,
        dstb_dim: int = 2,
        dstb_pretrain_rollouts: int = 2,
        ctrl_rollouts_per_cycle: int = 2,
        dstb_rollouts_per_cycle: int = 1,
        leaderboard_freq_cycles: int = 1,
    ) -> tuple[SafetyBellmanPPO2P, _DummySafetyVecEnv]:
        env = _DummySafetyVecEnv(
            num_envs=num_envs,
            actor_dim=12,
            critic_dim=18,
            num_actions=ctrl_dim + dstb_dim,
            device="cpu",
        )
        obs = env.get_observations()
        obs_groups = {
            "actor": ["actor"],
            "critic": ["critic"],
            "safety_critic": ["critic"],
            "dstb_actor": ["critic"],
            "dstb_critic": ["critic"],
        }
        actor = MLPModel(
            obs,
            obs_groups,
            "actor",
            ctrl_dim,
            hidden_dims=(32, 32),
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.2, "std_type": "log", "std_range": (0.01, 0.5)},
        )
        critic = MLPModel(obs, obs_groups, "critic", 1, hidden_dims=(32, 32))
        safety_critic = MLPModel(obs, obs_groups, "safety_critic", 1, hidden_dims=(32, 32))
        dstb_actor = MLPModel(
            obs,
            obs_groups,
            "dstb_actor",
            dstb_dim,
            hidden_dims=(32, 32),
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "log", "std_range": (0.05, 1.0)},
        )
        dstb_safety_critic = MLPModel(obs, obs_groups, "dstb_critic", 1, hidden_dims=(32, 32))
        ctrl_storage = SafetyRolloutStorage("rl", num_envs, 8, obs, [ctrl_dim], device="cpu")
        dstb_storage = SafetyRolloutStorage("rl", num_envs, 8, obs, [dstb_dim], device="cpu")
        alg = SafetyBellmanPPO2P(
            actor=actor,
            critic=critic,
            safety_critic=safety_critic,
            storage=ctrl_storage,
            dstb_actor=dstb_actor,
            dstb_safety_critic=dstb_safety_critic,
            dstb_storage=dstb_storage,
            ctrl_action_dim=ctrl_dim,
            dstb_action_dim=dstb_dim,
            dstb_pretrain_rollouts=dstb_pretrain_rollouts,
            ctrl_rollouts_per_cycle=ctrl_rollouts_per_cycle,
            dstb_rollouts_per_cycle=dstb_rollouts_per_cycle,
            leaderboard_freq_cycles=leaderboard_freq_cycles,
            num_slices=4,
            save_top_k_ctrl=2,
            save_top_k_dstb=2,
            num_learning_epochs=2,
            num_mini_batches=2,
            learning_rate=1e-3,
            dstb_learning_rate=5e-4,
            dstb_entropy_coef=0.005,
            safety_gamma=0.95,
            safety_lam=0.95,
            device="cpu",
        )
        return alg, env

    def test_opponent_leaderboard_scoring_pruning_and_sampling(self) -> None:
        lb = OpponentLeaderboard(save_top_k_ctrl=2, save_top_k_dstb=2, softmax_rationality=5.0, seed=42)
        m1 = torch.nn.Linear(4, 2)
        m2 = torch.nn.Linear(4, 2)
        m3 = torch.nn.Linear(4, 2)

        # Archive first dstb (weak: ctrl safe rate 0.90)
        lb.ema_score(-1, lb.board.shape[1] - 2, 0.90)
        lb.prune(step=10, dstb_actor=m1)
        self.assertEqual(lb.dstb_steps, [10])

        # Archive second dstb (strong: ctrl safe rate 0.10)
        lb.board[-1, -2] = 0.10
        lb.prune(step=20, dstb_actor=m2)
        self.assertEqual(lb.dstb_steps, [10, 20])

        # Third dstb (stronger than m1: ctrl safe rate 0.25) evicts m1 (slot 0)
        lb.board[-1, -2] = 0.25
        lb.prune(step=30, dstb_actor=m3)
        self.assertEqual(lb.dstb_steps, [30, 20])

        # Slices 0 and 1 are always ZERO and RANDOM; stronger dstb (slot 1, score 0.10) sampled most often.
        counts = {0: 0, 1: 0, OPP_CURRENT: 0}
        for _ in range(200):
            slices = lb.sample_dstb_slices(6)
            self.assertEqual(slices[0], OPP_ZERO)
            self.assertEqual(slices[1], OPP_RANDOM)
            for s in slices[2:]:
                counts[s] += 1
        self.assertGreater(counts[1], counts[0])

        # Round-trip state_dict preserves archive and board.
        sd = lb.state_dict()
        lb2 = OpponentLeaderboard(save_top_k_ctrl=2, save_top_k_dstb=2, softmax_rationality=5.0, seed=0)
        lb2.load_state_dict(sd)
        self.assertEqual(lb2.dstb_steps, [30, 20])
        np.testing.assert_allclose(np.nan_to_num(lb2.board), np.nan_to_num(lb.board))

    def test_phase_alternation_parameter_isolation_and_save_load(self) -> None:
        alg, env = self._build_alg_2p(
            num_envs=16,
            ctrl_dim=4,
            dstb_dim=2,
            dstb_pretrain_rollouts=1,
            ctrl_rollouts_per_cycle=2,
            dstb_rollouts_per_cycle=1,
            leaderboard_freq_cycles=1,
        )
        # Expected phase sequence: 0=dstb (pretrain), 1=dstb, 2=ctrl, 3=ctrl, 4=dstb, 5=ctrl
        expected_phases = ["dstb", "dstb", "ctrl", "ctrl", "dstb", "ctrl"]
        self.assertEqual([alg._phase_for_rollout(i) for i in range(6)], expected_phases)

        obs = env.get_observations()
        for idx, exp_phase in enumerate(expected_phases):
            self.assertEqual(alg.current_phase(), exp_phase)
            ctrl_before = [p.detach().clone() for p in alg.actor.parameters()]
            dstb_before = [p.detach().clone() for p in alg.dstb_actor.parameters()]
            lam_before = alg.lagrangian

            for step_i in range(8):
                env.next_safety_cost = torch.full((16,), 1.5 if step_i == 5 else 0.0)
                actions = alg.act(obs)
                self.assertEqual(actions.shape, (16, 6))
                next_obs, rewards, dones, extras = env.step(actions)
                if step_i == 7:
                    dones = torch.ones(16, dtype=torch.long)
                    extras["time_outs"] = torch.ones(16, dtype=torch.bool)
                alg.process_env_step(next_obs, rewards, dones, extras)
                obs = next_obs

            alg.compute_returns(obs)
            losses = alg.update()
            self.assertEqual(losses["adv2p_phase_is_dstb"], float(exp_phase == "dstb"))
            for v in losses.values():
                self.assertTrue(torch.isfinite(torch.tensor(v)))

            ctrl_changed = any(not torch.equal(p0, p1) for p0, p1 in zip(ctrl_before, alg.actor.parameters(), strict=True))
            dstb_changed = any(
                not torch.equal(p0, p1) for p0, p1 in zip(dstb_before, alg.dstb_actor.parameters(), strict=True)
            )
            if exp_phase == "dstb":
                self.assertFalse(ctrl_changed, f"ctrl actor changed during dstb rollout {idx}")
                self.assertTrue(dstb_changed, f"dstb actor did not update during dstb rollout {idx}")
                self.assertEqual(alg.lagrangian, lam_before)
            else:
                self.assertTrue(ctrl_changed, f"ctrl actor did not update during ctrl rollout {idx}")
                self.assertFalse(dstb_changed, f"dstb actor changed during ctrl rollout {idx}")

        # After completing cycle 1 (rollout 4 -> _rollouts_done == 4 == pretrain(1) + cycle_len(3)),
        # leaderboard must have archived at least 1 disturbance checkpoint.
        assert alg._leaderboard is not None
        self.assertGreaterEqual(alg._leaderboard.num_archived_dstb, 1)

        # Save/load full round-trip + actor-only 1P compatibility.
        saved = alg.save()
        alg2, _ = self._build_alg_2p()
        alg2.load(saved, load_cfg=None, strict=True)
        self.assertEqual(alg2._rollouts_done, alg._rollouts_done)
        assert alg2._leaderboard is not None
        self.assertEqual(alg2._leaderboard.dstb_steps, alg._leaderboard.dstb_steps)
        for p1, p2 in zip(alg.dstb_actor.parameters(), alg2.dstb_actor.parameters(), strict=True):
            torch.testing.assert_close(p1, p2)

        alg3, _ = self._build_alg_2p()
        alg3.load(saved, load_cfg={"actor": True}, strict=True)
        for p1, p2 in zip(alg.actor.parameters(), alg3.actor.parameters(), strict=True):
            torch.testing.assert_close(p1, p2)

    @unittest.skipUnless(LEFT_JAB_CKPT.exists() and LEFT_JAB_MOTION.exists(), "Left-jab assets not found")
    def test_adv2p_env_physics_bounds_and_short_training_run(self) -> None:
        task_id = "Safety-Left-Jab-Residual-FOV-Adv2P-Sprout-v0"
        self.assertIn(task_id, list_tasks())
        env_cfg = load_env_cfg(task_id)
        rl_cfg = load_rl_cfg(task_id)
        self.assertGreater(len(yaml.dump(asdict(env_cfg))), 100)
        self.assertIn("dstb_actor", yaml.dump(asdict(rl_cfg)))

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        env_cfg.scene.num_envs = 16
        env_cfg.events.pop("push_robot", None)
        env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
        try:
            self.assertEqual(env.action_manager.total_action_dim, 29)
            obs, _ = env.reset()
            self.assertEqual(obs["actor"].shape, (16, 174))
            self.assertEqual(obs["critic"].shape, (16, 334))

            # Verify residual_action_l2 ignores the 2-dim disturbance slice.
            a_test = torch.zeros((16, 29), device=device)
            a_test[:, 27:] = 1.0
            env.action_manager.process_action(a_test)
            self.assertEqual(float(residual_action_l2(env).abs().max().item()), 0.0)

            # Verify bounded speed, live-torso keep-out, and front-sector barrier under full adversarial push.
            robot = env.scene["robot"]
            torso_idx = robot.body_names.index("torso_link")
            human = env.scene["human_proxy"]
            clear_mask = getattr(env, "_human_proxy_clear_mask")
            # Force non-clear spawn at r=0.62 m in front-left of live torso.
            clear_mask[:] = False
            torso_xy0 = robot.data.body_link_pos_w[:, torso_idx, :2]
            h_state = human.data.default_root_state.clone()
            h_state[:, 0] = torso_xy0[:, 0] + 0.45
            h_state[:, 1] = torso_xy0[:, 1] + 0.45
            h_state[:, 2] = env.scene.env_origins[:, 2] + 0.88
            h_state[:, 7:] = 0.0
            human.write_root_state_to_sim(h_state)
            env.sim.forward()

            # Steer straight backward/inward (-X, -Y) toward and behind the live torso for 40 steps (0.8 s).
            act_inward = torch.zeros((16, 29), device=device)
            act_inward[:, 27] = -1.0
            act_inward[:, 28] = -0.6
            max_speed_seen = 0.0
            min_dist_seen = 10.0
            min_xb_seen = 10.0
            for _ in range(40):
                env.step(act_inward)
                torso_pos = robot.data.body_link_pos_w[:, torso_idx]
                torso_quat = robot.data.body_link_quat_w[:, torso_idx]
                rel_xy = human.data.root_link_pos_w[:, :2] - torso_pos[:, :2]
                dist = torch.linalg.norm(rel_xy, dim=-1)
                speed = torch.linalg.norm(human.data.root_link_lin_vel_w[:, :2], dim=-1)
                rel_b = quat_apply_inverse(torso_quat, human.data.root_link_pos_w - torso_pos)
                min_dist_seen = min(min_dist_seen, float(dist.min().item()))
                max_speed_seen = max(max_speed_seen, float(speed.max().item()))
                min_xb_seen = min(min_xb_seen, float(rel_b[:, 0].min().item()))

            # Live-torso keep-out keeps proxy outside torso core, capped near max_speed (1.15 m/s),
            # and front-sector barrier prevents steering behind Sprout's back (x_b < 0).
            self.assertGreater(min_dist_seen, 0.44)
            self.assertLess(max_speed_seen, 1.35)
            self.assertGreater(min_xb_seen, -0.08)

            # End-to-end runner smoke test across dstb pretrain -> dstb -> ctrl + ONNX export + inference policy.
            vec_env = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
            train_cfg = asdict(rl_cfg)
            train_cfg["num_steps_per_env"] = 8
            train_cfg["max_iterations"] = 5
            train_cfg["save_interval"] = 100
            train_cfg["logger"] = "tensorboard"
            train_cfg["algorithm"]["dstb_pretrain_rollouts"] = 1
            train_cfg["algorithm"]["dstb_rollouts_per_cycle"] = 1
            train_cfg["algorithm"]["ctrl_rollouts_per_cycle"] = 2
            train_cfg["algorithm"]["leaderboard_freq_cycles"] = 1
            train_cfg["algorithm"]["num_slices"] = 4
            train_cfg["algorithm"]["num_learning_epochs"] = 2
            train_cfg["algorithm"]["num_mini_batches"] = 2

            with tempfile.TemporaryDirectory() as tmpdir:
                runner = SafetyResidualOnPolicyRunner(vec_env, train_cfg, log_dir=tmpdir, device=device)
                runner.learn(num_learning_iterations=5, init_at_random_ep_len=False)
                ckpt_path = Path(tmpdir) / "model_4.pt"
                runner.save(str(ckpt_path))
                self.assertTrue(ckpt_path.exists())
                onnx_files = list(Path(tmpdir).glob("*.onnx"))
                self.assertEqual(len(onnx_files), 1)
                # Deployed inference policy outputs 29-dim padded action for Adv2P play env,
                # while raw alg.get_policy() outputs 27-dim residual action for 1P/ONNX.
                inf_obs = vec_env.get_observations()
                self.assertEqual(runner.alg.get_policy()(inf_obs).shape, (16, 27))
                inf_out = runner.get_inference_policy(device=device)(inf_obs)
                self.assertEqual(inf_out.shape, (16, 29))
                self.assertEqual(float(inf_out[:, 27:].abs().max().item()), 0.0)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
