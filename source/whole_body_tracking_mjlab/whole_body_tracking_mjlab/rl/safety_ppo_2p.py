from __future__ import annotations

import copy
from itertools import chain

import torch
import torch.nn as nn
from rsl_rl.env import VecEnv
from rsl_rl.extensions import resolve_rnd_config, resolve_symmetry_config
from rsl_rl.models import MLPModel
from rsl_rl.utils import compile_model, resolve_callable, resolve_obs_groups, resolve_optimizer
from tensordict import TensorDict

from .adversarial_leaderboard import OPP_CURRENT, OPP_RANDOM, OPP_ZERO, OpponentLeaderboard
from .safety_ppo import SafetyBellmanPPO
from .safety_storage import SafetyRolloutStorage


class SafetyBellmanPPO2P(SafetyBellmanPPO):
    """Two-player adversarial SafetyBellmanPPO (SafetyPPO2P-style alternating game + league).

    - **Control player** (residual robot policy): trains with ``SafetyBellmanPPO``
      (tracking reward critic + contractive HJ safety critic, combined via ``advantage_combination_mode``)
      against an env-sliced league of disturbance opponents (``ZERO``, ``RANDOM``, ``CURRENT``,
      and softmax-sampled archived adversaries).
    - **Disturbance player** (adversarial human-proxy steering policy): trains on its own
      on-policy rollout buffer, HJ safety critic, KL-adaptive LR, and entropy coefficient
      to **maximize** worst-case future safety violation cost (``+A_s``).
    - ``self.get_policy()`` always returns the deployable control actor (``ctrl_action_dim``),
      preserving drop-in ONNX export and 1P evaluation compatibility.
    """

    dstb_actor: MLPModel
    dstb_safety_critic: MLPModel
    dstb_storage: SafetyRolloutStorage

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        safety_critic: MLPModel,
        storage: SafetyRolloutStorage,
        dstb_actor: MLPModel,
        dstb_safety_critic: MLPModel,
        dstb_storage: SafetyRolloutStorage,
        ctrl_action_dim: int,
        dstb_action_dim: int,
        # 2-player game schedule & adversary hyperparameters
        dstb_pretrain_rollouts: int = 20,
        ctrl_rollouts_per_cycle: int = 4,
        dstb_rollouts_per_cycle: int = 1,
        dstb_learning_rate: float | None = 3.0e-4,
        dstb_entropy_coef: float = 0.005,
        dstb_desired_kl: float | None = 0.01,
        dstb_action_clip: float = 1.0,
        # Opponent league (leaderboard)
        use_leaderboard: bool = True,
        save_top_k_ctrl: int = 5,
        save_top_k_dstb: int = 5,
        softmax_rationality: float = 3.0,
        leaderboard_freq_cycles: int = 5,
        num_slices: int = 8,
        leaderboard_seed: int = 0,
        **kwargs,
    ) -> None:
        super().__init__(
            actor=actor,
            critic=critic,
            safety_critic=safety_critic,
            storage=storage,
            **kwargs,
        )

        self.ctrl_action_dim = int(ctrl_action_dim)
        self.dstb_action_dim = int(dstb_action_dim)
        if self.ctrl_action_dim <= 0 or self.dstb_action_dim <= 0:
            raise ValueError(
                f"ctrl_action_dim ({self.ctrl_action_dim}) and dstb_action_dim ({self.dstb_action_dim}) must be > 0."
            )

        self.dstb_actor = dstb_actor.to(self.device)
        self._raw_dstb_actor = self.dstb_actor
        self.dstb_safety_critic = dstb_safety_critic.to(self.device)
        self._raw_dstb_safety_critic = self.dstb_safety_critic
        self.dstb_storage = dstb_storage
        self.dstb_transition = SafetyRolloutStorage.Transition()

        self.dstb_pretrain_rollouts = int(dstb_pretrain_rollouts)
        self.ctrl_rollouts_per_cycle = int(ctrl_rollouts_per_cycle)
        self.dstb_rollouts_per_cycle = int(dstb_rollouts_per_cycle)
        if self.ctrl_rollouts_per_cycle <= 0 or self.dstb_rollouts_per_cycle <= 0:
            raise ValueError("ctrl_rollouts_per_cycle and dstb_rollouts_per_cycle must be > 0.")

        self._ctrl_lr = float(self.learning_rate)
        self._dstb_lr = float(self.learning_rate if dstb_learning_rate is None else dstb_learning_rate)
        self.dstb_entropy_coef = float(dstb_entropy_coef)
        self.dstb_desired_kl = None if dstb_desired_kl is None else float(dstb_desired_kl)
        self.dstb_action_clip = float(dstb_action_clip)

        self.dstb_optimizer = resolve_optimizer(self._optimizer_name)(
            chain(self.dstb_actor.parameters(), self.dstb_safety_critic.parameters()),
            lr=self._dstb_lr,
        )  # type: ignore

        self.use_leaderboard = bool(use_leaderboard)
        self.leaderboard_freq_cycles = max(1, int(leaderboard_freq_cycles))
        self.num_slices = max(1, int(num_slices))
        self._rollouts_done = 0
        self._active_phase: str = self._phase_for_rollout(0)

        self._leaderboard: OpponentLeaderboard | None = None
        self._scratch_dstb: list[MLPModel] = []
        self._loaded_scratch: dict[int, MLPModel] = {}
        if self.use_leaderboard:
            self._leaderboard = OpponentLeaderboard(
                save_top_k_ctrl=save_top_k_ctrl,
                save_top_k_dstb=save_top_k_dstb,
                softmax_rationality=softmax_rationality,
                seed=leaderboard_seed,
            )
            for _ in range(max(1, int(save_top_k_dstb))):
                scratch = copy.deepcopy(self._raw_dstb_actor).to(self.device)
                scratch.eval()
                for param in scratch.parameters():
                    param.requires_grad_(False)
                self._scratch_dstb.append(scratch)

        n_envs = self.storage.num_envs
        slice_ids = (torch.arange(n_envs, device=self.device) * self.num_slices) // max(n_envs, 1)
        self._slice_of_env = slice_ids.clamp(max=self.num_slices - 1)
        self._slice_opps: list[int] = [OPP_ZERO, OPP_RANDOM] + [OPP_CURRENT] * max(self.num_slices - 2, 0)
        self._ever_unsafe = torch.zeros(n_envs, dtype=torch.bool, device=self.device)

        self._last_dstb_safety_return_mean = 0.0
        self._last_dstb_surrogate_loss = 0.0
        self._last_dstb_safety_value_loss = 0.0
        self._last_dstb_entropy = 0.0

    # --- phase machine & opponent slicing ------------------------------------

    def _phase_for_rollout(self, rollout_idx: int) -> str:
        if rollout_idx < self.dstb_pretrain_rollouts:
            return "dstb"
        cycle_len = self.dstb_rollouts_per_cycle + self.ctrl_rollouts_per_cycle
        k = (rollout_idx - self.dstb_pretrain_rollouts) % cycle_len
        return "dstb" if k < self.dstb_rollouts_per_cycle else "ctrl"

    def current_phase(self) -> str:
        return self._phase_for_rollout(self._rollouts_done)

    def _resample_slice_opponents(self) -> None:
        if self._leaderboard is None:
            self._slice_opps = ([OPP_ZERO, OPP_RANDOM] + [OPP_CURRENT] * max(self.num_slices - 2, 0))[
                : self.num_slices
            ]
            self._loaded_scratch = {}
            return
        self._slice_opps = self._leaderboard.sample_dstb_slices(self.num_slices)
        self._loaded_scratch = {}
        archived_needed = sorted({opp for opp in self._slice_opps if opp >= 0})
        for slot_i, opp in enumerate(archived_needed):
            scratch = self._scratch_dstb[slot_i % len(self._scratch_dstb)]
            self._leaderboard.load_dstb_into(scratch, opp)
            scratch.to(self.device)
            scratch.eval()
            self._loaded_scratch[opp] = scratch

    def _sample_ctrl_phase_dstb_actions(self, obs: TensorDict) -> torch.Tensor:
        n_envs = self.storage.num_envs
        out = torch.zeros((n_envs, self.dstb_action_dim), device=self.device, dtype=torch.float32)
        cur_cache: torch.Tensor | None = None
        clip = self.dstb_action_clip

        for si, opp in enumerate(self._slice_opps):
            mask = self._slice_of_env == si
            if not bool(mask.any()) or opp == OPP_ZERO:
                continue
            if opp == OPP_RANDOM:
                n_m = int(mask.sum().item())
                out[mask] = (2.0 * torch.rand((n_m, self.dstb_action_dim), device=self.device) - 1.0) * clip
            elif opp == OPP_CURRENT:
                if cur_cache is None:
                    with torch.no_grad():
                        cur_cache = self.dstb_actor(obs, stochastic_output=True).detach()
                out[mask] = cur_cache[mask].clamp(-clip, clip)
            else:
                scratch = self._loaded_scratch[opp]
                with torch.no_grad():
                    arch_a = scratch(obs, stochastic_output=True).detach()
                out[mask] = arch_a[mask].clamp(-clip, clip)
        return out

    # --- rollout hooks -------------------------------------------------------

    def act(self, obs: TensorDict) -> torch.Tensor:
        phase = self.current_phase()
        self._active_phase = phase

        if phase == "ctrl":
            if self.storage.step == 0:
                self._resample_slice_opponents()
            ctrl_actions = super().act(obs)
            dstb_actions = self._sample_ctrl_phase_dstb_actions(obs)
            return torch.cat([ctrl_actions, dstb_actions], dim=-1)

        # Disturbance phase: dstb_actor is active, ctrl actor is frozen stochastic opponent.
        dstb_actions = self.dstb_actor(obs, stochastic_output=True).detach()
        self.dstb_transition.actions = dstb_actions
        self.dstb_transition.actions_log_prob = self.dstb_actor.get_output_log_prob(dstb_actions).detach()
        self.dstb_transition.distribution_params = tuple(
            p.detach() for p in self.dstb_actor.output_distribution_params
        )
        dstb_sv = self.dstb_safety_critic(obs).detach()
        self.dstb_transition.safety_values = dstb_sv
        self.dstb_transition.values = torch.zeros_like(dstb_sv)
        self.dstb_transition.observations = obs

        with torch.no_grad():
            ctrl_actions = self.actor(obs, stochastic_output=True).detach()
        return torch.cat([ctrl_actions, dstb_actions.clamp(-self.dstb_action_clip, self.dstb_action_clip)], dim=-1)

    def _extract_safety_cost_and_timeouts(
        self, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        safety_cost = extras.get("safety_cost")
        if safety_cost is None:
            safety_cost_tensor = torch.zeros_like(rewards, dtype=torch.float32, device=self.device)
        else:
            safety_cost_tensor = torch.nan_to_num(
                safety_cost.to(self.device, dtype=torch.float32), nan=0.0, posinf=20.0, neginf=0.0
            ).clone()

        time_outs = extras.get("time_outs")
        if time_outs is None:
            time_outs_tensor = torch.zeros_like(rewards, dtype=torch.float32, device=self.device)
        else:
            time_outs_tensor = time_outs.to(self.device, dtype=torch.float32).clone()

        if self.fall_termination_safety_cost > 0.0:
            terminated_mask = (dones.to(self.device, dtype=torch.float32) * (1.0 - time_outs_tensor)) > 0.5
            safety_cost_tensor = torch.where(
                terminated_mask,
                torch.maximum(
                    safety_cost_tensor,
                    torch.full_like(safety_cost_tensor, self.fall_termination_safety_cost),
                ),
                safety_cost_tensor,
            )
        return safety_cost_tensor, time_outs_tensor

    def _update_league_outcomes(
        self, safety_cost_tensor: torch.Tensor, dones: torch.Tensor, time_outs_tensor: torch.Tensor
    ) -> None:
        self._ever_unsafe |= safety_cost_tensor > 0.0
        d_b = dones.to(self.device).bool()
        if not bool(d_b.any()):
            return
        if self._leaderboard is not None:
            succ = d_b & (time_outs_tensor > 0.5) & (~self._ever_unsafe)
            board = self._leaderboard.board
            if self._active_phase == "ctrl":
                for si, opp in enumerate(self._slice_opps):
                    m = d_b & (self._slice_of_env == si)
                    if not bool(m.any()):
                        continue
                    col = (
                        board.shape[1] - 1
                        if opp == OPP_ZERO
                        else board.shape[1] - 2
                        if opp in (OPP_RANDOM, OPP_CURRENT)
                        else opp
                    )
                    self._leaderboard.ema_score(-1, col, float(succ[m].float().mean().item()))
            else:
                self._leaderboard.ema_score(-1, board.shape[1] - 2, float(succ[d_b].float().mean().item()))
        self._ever_unsafe[d_b] = False

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        safety_cost_tensor, time_outs_tensor = self._extract_safety_cost_and_timeouts(rewards, dones, extras)
        self._update_league_outcomes(safety_cost_tensor, dones, time_outs_tensor)

        if self._active_phase == "ctrl":
            super().process_env_step(obs, rewards, dones, extras)
            return

        # Disturbance phase: update only dstb obs normalizers and append to dstb_storage.
        self.dstb_actor.update_normalization(obs)
        self.dstb_safety_critic.update_normalization(obs)

        self.dstb_transition.rewards = torch.zeros_like(rewards, dtype=torch.float32, device=self.device)
        self.dstb_transition.dones = dones.to(self.device)
        self.dstb_transition.safety_costs = safety_cost_tensor
        self.dstb_transition.time_outs = time_outs_tensor
        self.dstb_storage.add_transition(self.dstb_transition)
        self.dstb_transition.clear()
        self.dstb_actor.reset(dones)
        self.dstb_safety_critic.reset(dones)

    def _compute_safety_returns_into(self, st: SafetyRolloutStorage, safety_critic: MLPModel, obs: TensorDict) -> float:
        hidden_state = safety_critic.get_hidden_state()
        last_safety_values = safety_critic(obs).detach()
        safety_critic.reset(hidden_state=hidden_state)

        num_steps = st.num_transitions_per_env
        for step in reversed(range(num_steps)):
            h_t = st.safety_costs[step]
            done_t = st.dones[step].float()
            timeout_t = st.time_outs[step].float()
            terminated_t = (done_t * (1.0 - timeout_t)).clamp(0.0, 1.0)

            next_v = last_safety_values if step == num_steps - 1 else st.safety_values[step + 1]
            next_ret = last_safety_values if step == num_steps - 1 else st.safety_returns[step + 1]

            boot_v = torch.where(timeout_t > 0.5, st.safety_values[step], next_v)
            boot_ret = torch.where(timeout_t > 0.5, st.safety_values[step], next_ret)
            next_v_eff = (1.0 - terminated_t) * boot_v
            next_ret_eff = (1.0 - terminated_t) * boot_ret

            y_1 = (1.0 - self.safety_gamma) * h_t + self.safety_gamma * torch.maximum(h_t, next_v_eff)
            y_mc = (1.0 - self.safety_gamma) * h_t + self.safety_gamma * torch.maximum(h_t, next_ret_eff)
            st.safety_returns[step] = torch.where(
                terminated_t > 0.5,
                h_t,
                (1.0 - self.safety_lam) * y_1 + self.safety_lam * y_mc,
            )

        st.safety_advantages = st.safety_returns - st.safety_values
        ret_mean = float(st.safety_returns.mean().item())
        if not self.normalize_advantage_per_mini_batch:
            s_std = st.safety_advantages.std().clamp(min=self.safety_adv_std_floor)
            st.safety_advantages = (st.safety_advantages - st.safety_advantages.mean()) / s_std
        return ret_mean

    def compute_returns(self, obs: TensorDict) -> None:
        if self._active_phase == "ctrl":
            super().compute_returns(obs)
            return
        self._last_dstb_safety_return_mean = self._compute_safety_returns_into(
            self.dstb_storage, self.dstb_safety_critic, obs
        )

    # --- updates -------------------------------------------------------------

    def _update_dstb(self) -> dict[str, float]:
        mean_dstb_safety_value_loss = 0.0
        mean_dstb_surrogate_loss = 0.0
        mean_dstb_entropy = 0.0
        valid_updates = 0

        if self.dstb_actor.is_recurrent or self.dstb_safety_critic.is_recurrent:
            raise ValueError("SafetyBellmanPPO2P does not support recurrent disturbance models.")

        generator = self.dstb_storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for batch in generator:
            assert isinstance(batch, SafetyRolloutStorage.Batch)
            original_batch_size = batch.observations.batch_size[0]  # type: ignore[union-attr]

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    s_std = batch.safety_advantages.std().clamp(min=self.safety_adv_std_floor)  # type: ignore
                    batch.safety_advantages = (batch.safety_advantages - batch.safety_advantages.mean()) / s_std  # type: ignore

            self.dstb_actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.dstb_actor.get_output_log_prob(batch.actions)  # type: ignore
            safety_values = self.dstb_safety_critic(
                batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1]
            )
            distribution_params = tuple(p[:original_batch_size] for p in self.dstb_actor.output_distribution_params)
            entropy = self.dstb_actor.output_entropy[:original_batch_size]

            if self.dstb_desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.dstb_actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                    kl_mean = torch.mean(kl)
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size
                    if self.gpu_global_rank == 0:
                        if not torch.isfinite(kl_mean) or kl_mean > self.dstb_desired_kl * 2.0:
                            self._dstb_lr = max(1e-5, self._dstb_lr / 1.5)
                        elif kl_mean < self.dstb_desired_kl / 2.0 and kl_mean > 0.0:
                            self._dstb_lr = min(1e-2, self._dstb_lr * 1.5)
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self._dstb_lr, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self._dstb_lr = float(lr_tensor.item())
                    for param_group in self.dstb_optimizer.param_groups:
                        param_group["lr"] = self._dstb_lr

            # Zero-sum safety objective: disturbance MAXIMIZES worst-case safety cost (+A_s).
            dstb_adv = torch.squeeze(batch.safety_advantages)  # type: ignore[arg-type]
            log_ratio = torch.clamp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob), -10.0, 10.0)  # type: ignore
            ratio = torch.exp(log_ratio)
            surrogate = -dstb_adv * ratio
            surrogate_clipped = -dstb_adv * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                sv_clipped = batch.safety_values + (safety_values - batch.safety_values).clamp(  # type: ignore
                    -self.clip_param, self.clip_param
                )
                sv_losses = (safety_values - batch.safety_returns).pow(2)
                sv_losses_clipped = (sv_clipped - batch.safety_returns).pow(2)
                safety_value_loss = torch.max(sv_losses, sv_losses_clipped).mean()
            else:
                safety_value_loss = (batch.safety_returns - safety_values).pow(2).mean()

            loss = (
                surrogate_loss
                + self.safety_value_loss_coef * safety_value_loss
                - self.dstb_entropy_coef * entropy.mean()
            )
            if not torch.isfinite(loss):
                self.dstb_optimizer.zero_grad()
                continue

            self.dstb_optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self._reduce_params_list(chain(self.dstb_actor.parameters(), self.dstb_safety_critic.parameters()))

            actor_gn = nn.utils.clip_grad_norm_(self.dstb_actor.parameters(), self.max_grad_norm)
            critic_gn = nn.utils.clip_grad_norm_(self.dstb_safety_critic.parameters(), self.max_grad_norm)
            if not (torch.isfinite(actor_gn) and torch.isfinite(critic_gn)):
                self.dstb_optimizer.zero_grad()
                continue
            self.dstb_optimizer.step()
            valid_updates += 1

            mean_dstb_safety_value_loss += safety_value_loss.item()
            mean_dstb_surrogate_loss += surrogate_loss.item()
            mean_dstb_entropy += entropy.mean().item()

        denom = max(valid_updates, 1)
        self._last_dstb_safety_value_loss = mean_dstb_safety_value_loss / denom
        self._last_dstb_surrogate_loss = mean_dstb_surrogate_loss / denom
        self._last_dstb_entropy = mean_dstb_entropy / denom
        self.dstb_storage.clear()

        return {
            "value": 0.0,
            "safety_value": self._last_dstb_safety_value_loss,
            "surrogate": self._last_dstb_surrogate_loss,
            "entropy": self._last_dstb_entropy,
            "lagrangian": self.lagrangian,
            "safety_return_mean": self._last_safety_return_mean,
        }

    def update(self) -> dict[str, float]:
        phase = self._active_phase
        if phase == "ctrl":
            self.learning_rate = self._ctrl_lr
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self._ctrl_lr
            loss_dict = super().update()
            self._ctrl_lr = float(self.learning_rate)
        else:
            loss_dict = self._update_dstb()
            self.learning_rate = self._ctrl_lr

        self._rollouts_done += 1

        cycle_len = self.dstb_rollouts_per_cycle + self.ctrl_rollouts_per_cycle
        if (
            self._leaderboard is not None
            and self._rollouts_done > self.dstb_pretrain_rollouts
            and (self._rollouts_done - self.dstb_pretrain_rollouts) % (cycle_len * self.leaderboard_freq_cycles) == 0
        ):
            self._leaderboard.prune(self._rollouts_done, self._raw_dstb_actor)

        loss_dict["adv2p_phase_is_dstb"] = float(phase == "dstb")
        loss_dict["adv2p_ctrl_lr"] = self._ctrl_lr
        loss_dict["adv2p_dstb_lr"] = self._dstb_lr
        loss_dict["adv2p_dstb_safety_return_mean"] = self._last_dstb_safety_return_mean
        loss_dict["adv2p_dstb_surrogate"] = self._last_dstb_surrogate_loss
        loss_dict["adv2p_dstb_safety_value"] = self._last_dstb_safety_value_loss
        loss_dict["adv2p_dstb_entropy"] = self._last_dstb_entropy
        if self._leaderboard is not None:
            for k, v in self._leaderboard.current_metrics().items():
                loss_dict[f"adv2p_{k}"] = v

        return loss_dict

    # --- modes / persistence / compilation / multi-gpu -----------------------

    def train_mode(self) -> None:
        super().train_mode()
        self.dstb_actor.train()
        self.dstb_safety_critic.train()

    def eval_mode(self) -> None:
        super().eval_mode()
        self.dstb_actor.eval()
        self.dstb_safety_critic.eval()

    def save(self) -> dict:
        saved_dict = super().save()
        saved_dict["dstb_actor_state_dict"] = self._raw_dstb_actor.state_dict()
        saved_dict["dstb_safety_critic_state_dict"] = self._raw_dstb_safety_critic.state_dict()
        saved_dict["dstb_optimizer_state_dict"] = self.dstb_optimizer.state_dict()
        saved_dict["rollouts_done"] = self._rollouts_done
        saved_dict["ctrl_lr"] = self._ctrl_lr
        saved_dict["dstb_lr"] = self._dstb_lr
        if self._leaderboard is not None:
            saved_dict["leaderboard_state_dict"] = self._leaderboard.state_dict()
        return saved_dict

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        if load_cfg is None:
            load_cfg = {
                "actor": True,
                "critic": True,
                "safety_critic": True,
                "dstb_actor": True,
                "dstb_safety_critic": True,
                "optimizer": True,
                "lagrangian": True,
                "leaderboard": True,
                "iteration": True,
                "rnd": True,
            }
        res = super().load(loaded_dict, load_cfg, strict)
        if load_cfg.get("dstb_actor", False) and "dstb_actor_state_dict" in loaded_dict:
            self._raw_dstb_actor.load_state_dict(loaded_dict["dstb_actor_state_dict"], strict=strict)
        if load_cfg.get("dstb_safety_critic", False) and "dstb_safety_critic_state_dict" in loaded_dict:
            self._raw_dstb_safety_critic.load_state_dict(loaded_dict["dstb_safety_critic_state_dict"], strict=strict)
        if load_cfg.get("optimizer", False):
            if "dstb_optimizer_state_dict" in loaded_dict:
                self.dstb_optimizer.load_state_dict(loaded_dict["dstb_optimizer_state_dict"])
            if "ctrl_lr" in loaded_dict:
                self._ctrl_lr = float(loaded_dict["ctrl_lr"])
            if "dstb_lr" in loaded_dict:
                self._dstb_lr = float(loaded_dict["dstb_lr"])
        if load_cfg.get("iteration", False) and "rollouts_done" in loaded_dict:
            self._rollouts_done = int(loaded_dict["rollouts_done"])
        if load_cfg.get("leaderboard", False) and self._leaderboard is not None and "leaderboard_state_dict" in loaded_dict:
            self._leaderboard.load_state_dict(loaded_dict["leaderboard_state_dict"])
        return res

    def compile(self, mode: str | None = None) -> None:
        super().compile(mode)
        self.dstb_actor = compile_model(self._raw_dstb_actor, mode)  # type: ignore
        self.dstb_safety_critic = compile_model(self._raw_dstb_safety_critic, mode)  # type: ignore

    @staticmethod
    def _reduce_params_list(params_iter, gpu_world_size: int | None = None) -> None:
        all_params = list(params_iter)
        grads = [param.grad.view(-1) for param in all_params if param.grad is not None]
        if not grads:
            return
        all_grads = torch.cat(grads)
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        world_size = gpu_world_size if gpu_world_size is not None else torch.distributed.get_world_size()
        all_grads /= world_size
        offset = 0
        for param in all_params:
            if param.grad is not None:
                numel = param.numel()
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                offset += numel

    def broadcast_parameters(self) -> None:
        super().broadcast_parameters()
        dstb_params = [
            self._raw_dstb_actor.state_dict(),
            self._raw_dstb_safety_critic.state_dict(),
        ]
        torch.distributed.broadcast_object_list(dstb_params, src=0)
        self._raw_dstb_actor.load_state_dict(dstb_params[0])
        self._raw_dstb_safety_critic.load_state_dict(dstb_params[1])
        scalars = torch.tensor([float(self._rollouts_done), self._ctrl_lr, self._dstb_lr], device=self.device)
        torch.distributed.broadcast(scalars, src=0)
        self._rollouts_done = int(round(scalars[0].item()))
        self._ctrl_lr = float(scalars[1].item())
        self._dstb_lr = float(scalars[2].item())

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> SafetyBellmanPPO2P:
        alg_class: type[SafetyBellmanPPO2P] = resolve_callable(cfg["algorithm"].pop("class_name"))  # type: ignore
        actor_class: type[MLPModel] = resolve_callable(cfg["actor"].pop("class_name"))  # type: ignore
        critic_class: type[MLPModel] = resolve_callable(cfg["critic"].pop("class_name"))  # type: ignore
        safety_critic_class: type[MLPModel] = resolve_callable(cfg["safety_critic"].pop("class_name"))  # type: ignore
        dstb_actor_class: type[MLPModel] = resolve_callable(cfg["dstb_actor"].pop("class_name"))  # type: ignore
        dstb_critic_class: type[MLPModel] = resolve_callable(cfg["dstb_critic"].pop("class_name"))  # type: ignore

        if "safety_critic" not in cfg["obs_groups"]:
            cfg["obs_groups"]["safety_critic"] = cfg["obs_groups"].get("critic", ("critic",))
        if "dstb_actor" not in cfg["obs_groups"]:
            cfg["obs_groups"]["dstb_actor"] = cfg["obs_groups"].get("critic", ("critic",))
        if "dstb_critic" not in cfg["obs_groups"]:
            cfg["obs_groups"]["dstb_critic"] = cfg["obs_groups"].get("critic", ("critic",))

        default_sets = ["actor", "critic", "safety_critic", "dstb_actor", "dstb_critic"]
        if "rnd_cfg" in cfg["algorithm"] and cfg["algorithm"]["rnd_cfg"] is not None:
            default_sets.append("rnd_state")
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)

        cfg["algorithm"] = resolve_rnd_config(cfg["algorithm"], obs, cfg["obs_groups"], env)
        cfg["algorithm"] = resolve_symmetry_config(cfg["algorithm"], env)
        alg_cfg = dict(cfg["algorithm"])

        ctrl_action_dim = int(alg_cfg.pop("ctrl_action_dim"))
        dstb_action_dim = int(env.num_actions) - ctrl_action_dim
        if dstb_action_dim <= 0:
            raise ValueError(
                f"Expected env.num_actions ({env.num_actions}) > ctrl_action_dim ({ctrl_action_dim}) for 2P game."
            )

        actor: MLPModel = actor_class(obs, cfg["obs_groups"], "actor", ctrl_action_dim, **cfg["actor"]).to(device)
        print(f"Residual Ctrl Actor Model: {actor}")
        if alg_cfg.pop("share_cnn_encoders", None):
            cfg["critic"]["cnns"] = actor.cnns  # type: ignore
        critic: MLPModel = critic_class(obs, cfg["obs_groups"], "critic", 1, **cfg["critic"]).to(device)
        print(f"Reward Critic Model: {critic}")
        safety_critic: MLPModel = safety_critic_class(
            obs, cfg["obs_groups"], "safety_critic", 1, **cfg["safety_critic"]
        ).to(device)
        print(f"Ctrl Safety Bellman Critic Model: {safety_critic}")

        dstb_actor: MLPModel = dstb_actor_class(
            obs, cfg["obs_groups"], "dstb_actor", dstb_action_dim, **cfg["dstb_actor"]
        ).to(device)
        print(f"Adversarial Dstb Actor Model: {dstb_actor}")
        dstb_safety_critic: MLPModel = dstb_critic_class(
            obs, cfg["obs_groups"], "dstb_critic", 1, **cfg["dstb_critic"]
        ).to(device)
        print(f"Adversarial Dstb Safety Critic Model: {dstb_safety_critic}")

        storage = SafetyRolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [ctrl_action_dim], device)
        dstb_storage = SafetyRolloutStorage(
            "rl", env.num_envs, cfg["num_steps_per_env"], obs, [dstb_action_dim], device
        )

        alg = alg_class(
            actor=actor,
            critic=critic,
            safety_critic=safety_critic,
            storage=storage,
            dstb_actor=dstb_actor,
            dstb_safety_critic=dstb_safety_critic,
            dstb_storage=dstb_storage,
            ctrl_action_dim=ctrl_action_dim,
            dstb_action_dim=dstb_action_dim,
            device=device,
            **alg_cfg,
            multi_gpu_cfg=cfg["multi_gpu"],
        )
        alg.compile(cfg.get("torch_compile_mode"))
        return alg
