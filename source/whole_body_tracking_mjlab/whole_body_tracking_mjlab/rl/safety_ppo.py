from __future__ import annotations

from itertools import chain

import torch
import torch.nn as nn
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.extensions import resolve_rnd_config, resolve_symmetry_config
from rsl_rl.models import MLPModel
from rsl_rl.utils import compile_model, resolve_callable, resolve_obs_groups, resolve_optimizer
from tensordict import TensorDict

from .safety_storage import SafetyRolloutStorage


class SafetyBellmanPPO(PPO):
    """PPO-Lagrangian with a contractive Hamilton-Jacobi Safety Bellman Critic."""

    safety_critic: MLPModel
    storage: SafetyRolloutStorage

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        safety_critic: MLPModel,
        storage: SafetyRolloutStorage,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        learning_rate: float = 0.001,
        max_grad_norm: float = 1.0,
        optimizer: str = "adam",
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        normalize_advantage_per_mini_batch: bool = False,
        device: str = "cpu",
        # Safety Bellman Critic parameters
        safety_gamma: float = 0.99,
        safety_lam: float = 0.95,
        safety_value_loss_coef: float = 1.0,
        lagrangian_init: float = 1.0,
        lagrangian_lr: float = 0.05,
        lagrangian_max: float = 15.0,
        safety_threshold: float = 0.0,
        safety_adv_std_floor: float = 0.5,
        fall_termination_safety_cost: float = 1.0,
        residual_kl_coef: float = 0.0,
        residual_kl_prior_std: float = 0.2,
        residual_init_gain: float | None = 0.01,
        advantage_combination_mode: str = "lagrangian",
        # RND / Symmetry / Multi-GPU parameters
        rnd_cfg: dict | None = None,
        symmetry_cfg: dict | None = None,
        multi_gpu_cfg: dict | None = None,
    ) -> None:
        if advantage_combination_mode not in ("lagrangian", "safety_only", "naive_avg", "reward_only"):
            raise ValueError(
                f"Unsupported advantage_combination_mode '{advantage_combination_mode}'; "
                "expected 'lagrangian', 'safety_only', 'naive_avg', or 'reward_only'."
            )
        if residual_init_gain is not None and hasattr(actor, "mlp"):
            last_linear: nn.Linear | None = None
            for module in actor.mlp:
                if isinstance(module, nn.Linear):
                    last_linear = module
            if last_linear is not None:
                nn.init.orthogonal_(last_linear.weight, gain=residual_init_gain)
                if last_linear.bias is not None:
                    nn.init.zeros_(last_linear.bias)

        super().__init__(
            actor=actor,
            critic=critic,
            storage=storage,
            num_learning_epochs=num_learning_epochs,
            num_mini_batches=num_mini_batches,
            clip_param=clip_param,
            gamma=gamma,
            lam=lam,
            value_loss_coef=value_loss_coef,
            entropy_coef=entropy_coef,
            learning_rate=learning_rate,
            max_grad_norm=max_grad_norm,
            optimizer=optimizer,
            use_clipped_value_loss=use_clipped_value_loss,
            schedule=schedule,
            desired_kl=desired_kl,
            normalize_advantage_per_mini_batch=normalize_advantage_per_mini_batch,
            device=device,
            rnd_cfg=rnd_cfg,
            symmetry_cfg=symmetry_cfg,
            multi_gpu_cfg=multi_gpu_cfg,
        )

        self.safety_critic = safety_critic.to(self.device)
        self._raw_safety_critic = self.safety_critic
        self.advantage_combination_mode = str(advantage_combination_mode)

        self._optimizer_name = optimizer
        self.optimizer = resolve_optimizer(optimizer)(
            self._trainable_parameters(),
            lr=learning_rate,
        )  # type: ignore

        self.transition = SafetyRolloutStorage.Transition()

        self.safety_gamma = float(safety_gamma)
        self.safety_lam = float(safety_lam)
        self.safety_value_loss_coef = float(safety_value_loss_coef)
        if self.advantage_combination_mode in ("safety_only", "reward_only"):
            self.lagrangian = 0.0
        elif self.advantage_combination_mode == "naive_avg":
            self.lagrangian = 1.0
        else:
            self.lagrangian = float(lagrangian_init)
        self.lagrangian_lr = float(lagrangian_lr)
        self.lagrangian_max = float(lagrangian_max)
        self.safety_threshold = float(safety_threshold)
        self.safety_adv_std_floor = float(safety_adv_std_floor)
        self.fall_termination_safety_cost = float(fall_termination_safety_cost)
        self.residual_kl_coef = float(residual_kl_coef)
        self.residual_kl_prior_std = float(residual_kl_prior_std)
        if self.residual_kl_coef > 0.0 and self.residual_kl_prior_std <= 0.0:
            raise ValueError("residual_kl_prior_std must be > 0 when residual_kl_coef > 0.")
        self._last_safety_return_mean = 0.0
        self._last_safety_cost_max = 0.0

    def _trainable_parameters(self):
        if self.advantage_combination_mode == "safety_only":
            return chain(self.actor.parameters(), self.safety_critic.parameters())
        if self.advantage_combination_mode == "reward_only":
            return chain(self.actor.parameters(), self.critic.parameters())
        return chain(self.actor.parameters(), self.critic.parameters(), self.safety_critic.parameters())

    def act(self, obs: TensorDict) -> torch.Tensor:
        actions = super().act(obs)
        self.transition.safety_values = (
            torch.zeros_like(self.transition.values)
            if self.advantage_combination_mode == "reward_only"
            else self.safety_critic(obs).detach()
        )
        return actions

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        if self.advantage_combination_mode != "reward_only":
            self.safety_critic.update_normalization(obs)

        rewards = torch.nan_to_num(rewards, nan=0.0, posinf=0.0, neginf=0.0)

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

        self.transition.safety_costs = safety_cost_tensor
        self.transition.time_outs = time_outs_tensor

        super().process_env_step(obs, rewards, dones, extras)
        self.safety_critic.reset(dones)

    def compute_returns(self, obs: TensorDict) -> None:
        if self.advantage_combination_mode != "safety_only":
            super().compute_returns(obs)
        st = self.storage
        assert isinstance(st, SafetyRolloutStorage)

        if self.advantage_combination_mode == "reward_only":
            st.safety_returns.zero_()
            st.safety_advantages.zero_()
            self._last_safety_return_mean = 0.0
            self._last_safety_cost_max = float(st.safety_costs.max(dim=0).values.mean().item())
            return

        safety_hidden_state = self.safety_critic.get_hidden_state()
        last_safety_values = self.safety_critic(obs).detach()
        self.safety_critic.reset(hidden_state=safety_hidden_state)

        num_steps = st.num_transitions_per_env
        for step in reversed(range(num_steps)):
            h_t = st.safety_costs[step]
            done_t = st.dones[step].float()
            timeout_t = st.time_outs[step].float()
            terminated_t = (done_t * (1.0 - timeout_t)).clamp(0.0, 1.0)

            next_v = last_safety_values if step == num_steps - 1 else st.safety_values[step + 1]
            next_ret = last_safety_values if step == num_steps - 1 else st.safety_returns[step + 1]

            # On timeouts, obs[step+1] is post-auto-reset; bootstrap from current-step value.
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
        self._last_safety_return_mean = float(st.safety_returns.mean().item())
        self._last_safety_cost_max = float(st.safety_costs.max(dim=0).values.mean().item())

        if not self.normalize_advantage_per_mini_batch:
            s_std = st.safety_advantages.std().clamp(min=self.safety_adv_std_floor)
            st.safety_advantages = (st.safety_advantages - st.safety_advantages.mean()) / s_std

    def update(self) -> dict[str, float]:
        mean_value_loss = 0.0
        mean_safety_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_residual_kl = 0.0
        mean_rnd_loss = 0.0 if self.rnd else None
        mean_symmetry_loss = 0.0 if self.symmetry else None
        valid_updates = 0

        if self.actor.is_recurrent or self.critic.is_recurrent or self.safety_critic.is_recurrent:
            raise ValueError("SafetyBellmanPPO does not support recurrent models.")

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for batch in generator:
            assert isinstance(batch, SafetyRolloutStorage.Batch)
            original_batch_size = batch.observations.batch_size[0]  # type: ignore[union-attr]

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)  # type: ignore
                    s_std = batch.safety_advantages.std().clamp(min=self.safety_adv_std_floor)  # type: ignore
                    batch.safety_advantages = (batch.safety_advantages - batch.safety_advantages.mean()) / s_std  # type: ignore

            if self.symmetry:
                self.symmetry.augment_batch(batch, original_batch_size)

            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore
            values = (
                self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
                if self.advantage_combination_mode != "safety_only"
                else None
            )
            safety_values = (
                self.safety_critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
                if self.advantage_combination_mode != "reward_only"
                else None
            )
            distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
            entropy = self.actor.output_entropy[:original_batch_size]

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                    kl_mean = torch.mean(kl)

                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    if self.gpu_global_rank == 0:
                        if not torch.isfinite(kl_mean) or kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            if self.advantage_combination_mode == "safety_only":
                combined_adv = -torch.squeeze(batch.safety_advantages)  # type: ignore[arg-type]
            elif self.advantage_combination_mode == "reward_only":
                combined_adv = torch.squeeze(batch.advantages)  # type: ignore[arg-type]
            elif self.advantage_combination_mode == "naive_avg":
                combined_adv = 0.5 * (
                    torch.squeeze(batch.advantages) - torch.squeeze(batch.safety_advantages)  # type: ignore[arg-type]
                )
            else:
                combined_adv = (
                    torch.squeeze(batch.advantages) - self.lagrangian * torch.squeeze(batch.safety_advantages)
                ) / (1.0 + self.lagrangian)  # type: ignore[arg-type]

            log_ratio = torch.clamp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob), -10.0, 10.0)  # type: ignore
            ratio = torch.exp(log_ratio)
            surrogate = -combined_adv * ratio
            surrogate_clipped = -combined_adv * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.advantage_combination_mode == "safety_only":
                value_loss = torch.zeros((), device=self.device)
            elif self.use_clipped_value_loss:
                assert values is not None
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)  # type: ignore
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                assert values is not None
                value_loss = (batch.returns - values).pow(2).mean()

            if self.advantage_combination_mode == "reward_only":
                safety_value_loss = torch.zeros((), device=self.device)
            elif self.use_clipped_value_loss:
                assert safety_values is not None
                sv_clipped = batch.safety_values + (safety_values - batch.safety_values).clamp(  # type: ignore
                    -self.clip_param, self.clip_param
                )
                sv_losses = (safety_values - batch.safety_returns).pow(2)
                sv_losses_clipped = (sv_clipped - batch.safety_returns).pow(2)
                safety_value_loss = torch.max(sv_losses, sv_losses_clipped).mean()
            else:
                assert safety_values is not None
                safety_value_loss = (batch.safety_returns - safety_values).pow(2).mean()

            loss = surrogate_loss - self.entropy_coef * entropy.mean()
            if self.residual_kl_coef > 0.0:
                res_mean = self.actor.output_mean[:original_batch_size]
                res_std = self.actor.output_std[:original_batch_size].clamp(min=1e-6)
                prior_std = self.residual_kl_prior_std
                prior_var = prior_std * prior_std
                residual_kl = (
                    torch.log(prior_std / res_std)
                    + (res_std.pow(2) + res_mean.pow(2)) / (2.0 * prior_var)
                    - 0.5
                ).sum(dim=-1).mean()
                loss = loss + self.residual_kl_coef * residual_kl
            else:
                residual_kl = None
            if self.advantage_combination_mode != "safety_only":
                loss = loss + self.value_loss_coef * value_loss
            if self.advantage_combination_mode != "reward_only":
                loss = loss + self.safety_value_loss_coef * safety_value_loss

            rnd_loss = self.rnd.compute_loss(batch.observations[:original_batch_size]) if self.rnd else None  # type: ignore
            if self.symmetry:
                symmetry_loss = self.symmetry.compute_loss(self.actor, batch, original_batch_size)
                if self.symmetry.use_mirror_loss:
                    loss = loss + self.symmetry.mirror_loss_coeff * symmetry_loss

            if not torch.isfinite(loss):
                self.optimizer.zero_grad()
                continue

            self.optimizer.zero_grad()
            loss.backward()
            if self.rnd:
                self.rnd.optimizer.zero_grad()
                rnd_loss.backward()  # type: ignore[union-attr]

            if self.is_multi_gpu:
                self.reduce_parameters()

            actor_grad_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            critic_grad_norm = (
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                if self.advantage_combination_mode != "safety_only"
                else torch.zeros((), device=self.device)
            )
            safety_grad_norm = (
                nn.utils.clip_grad_norm_(self.safety_critic.parameters(), self.max_grad_norm)
                if self.advantage_combination_mode != "reward_only"
                else torch.zeros((), device=self.device)
            )
            if not (
                torch.isfinite(actor_grad_norm)
                and torch.isfinite(critic_grad_norm)
                and torch.isfinite(safety_grad_norm)
            ):
                self.optimizer.zero_grad()
                continue
            self.optimizer.step()
            if self.rnd:
                self.rnd.optimizer.step()
            valid_updates += 1

            mean_value_loss += value_loss.item()
            mean_safety_value_loss += safety_value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            if residual_kl is not None:
                mean_residual_kl += residual_kl.item()
            if mean_rnd_loss is not None and rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()  # type: ignore[possibly-undefined]

        denom = max(valid_updates, 1)
        mean_value_loss /= denom
        mean_safety_value_loss /= denom
        mean_surrogate_loss /= denom
        mean_entropy /= denom
        mean_residual_kl /= denom
        if mean_rnd_loss is not None:
            mean_rnd_loss /= denom
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= denom

        safety_violation_metric = self._last_safety_return_mean
        if self.is_multi_gpu:
            metric_tensor = torch.tensor(safety_violation_metric, device=self.device)
            torch.distributed.all_reduce(metric_tensor, op=torch.distributed.ReduceOp.SUM)
            safety_violation_metric = float((metric_tensor / self.gpu_world_size).item())

        if self.advantage_combination_mode == "lagrangian":
            self.lagrangian = float(
                max(
                    0.0,
                    min(
                        self.lagrangian_max,
                        self.lagrangian + self.lagrangian_lr * (safety_violation_metric - self.safety_threshold),
                    ),
                )
            )

        loss_dict = {
            "value": mean_value_loss,
            "safety_value": mean_safety_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "lagrangian": self.lagrangian,
            "safety_return_mean": safety_violation_metric,
        }
        if self.residual_kl_coef > 0.0:
            loss_dict["residual_kl"] = mean_residual_kl
        if self.rnd and mean_rnd_loss is not None:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry and mean_symmetry_loss is not None:
            loss_dict["symmetry"] = mean_symmetry_loss

        self.storage.clear()
        return loss_dict

    def train_mode(self) -> None:
        super().train_mode()
        self.safety_critic.train()

    def eval_mode(self) -> None:
        super().eval_mode()
        self.safety_critic.eval()

    def save(self) -> dict:
        saved_dict = super().save()
        saved_dict["safety_critic_state_dict"] = self._raw_safety_critic.state_dict()
        saved_dict["lagrangian"] = self.lagrangian
        return saved_dict

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        if load_cfg is None:
            load_cfg = {
                "actor": True,
                "critic": True,
                "safety_critic": True,
                "optimizer": True,
                "lagrangian": True,
                "iteration": True,
                "rnd": True,
            }

        res = super().load(loaded_dict, load_cfg, strict)
        if load_cfg.get("safety_critic", load_cfg.get("critic", False)) and "safety_critic_state_dict" in loaded_dict:
            self._raw_safety_critic.load_state_dict(loaded_dict["safety_critic_state_dict"], strict=strict)
        if load_cfg.get("lagrangian", load_cfg.get("optimizer", False)) and "lagrangian" in loaded_dict:
            self.lagrangian = float(loaded_dict["lagrangian"])
        return res

    def compile(self, mode: str | None = None) -> None:
        super().compile(mode)
        self.safety_critic = compile_model(self._raw_safety_critic, mode)  # type: ignore

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> SafetyBellmanPPO:
        alg_class: type[SafetyBellmanPPO] = resolve_callable(cfg["algorithm"].pop("class_name"))  # type: ignore
        actor_class: type[MLPModel] = resolve_callable(cfg["actor"].pop("class_name"))  # type: ignore
        critic_class: type[MLPModel] = resolve_callable(cfg["critic"].pop("class_name"))  # type: ignore
        safety_critic_class: type[MLPModel] = resolve_callable(cfg["safety_critic"].pop("class_name"))  # type: ignore

        if "safety_critic" not in cfg["obs_groups"]:
            cfg["obs_groups"]["safety_critic"] = cfg["obs_groups"].get("critic", ("critic",))

        default_sets = ["actor", "critic", "safety_critic"]
        if "rnd_cfg" in cfg["algorithm"] and cfg["algorithm"]["rnd_cfg"] is not None:
            default_sets.append("rnd_state")
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)

        cfg["algorithm"] = resolve_rnd_config(cfg["algorithm"], obs, cfg["obs_groups"], env)
        cfg["algorithm"] = resolve_symmetry_config(cfg["algorithm"], env)

        actor: MLPModel = actor_class(obs, cfg["obs_groups"], "actor", env.num_actions, **cfg["actor"]).to(device)
        print(f"Residual Actor Model: {actor}")
        if cfg["algorithm"].pop("share_cnn_encoders", None):
            cfg["critic"]["cnns"] = actor.cnns  # type: ignore
        critic: MLPModel = critic_class(obs, cfg["obs_groups"], "critic", 1, **cfg["critic"]).to(device)
        print(f"Reward Critic Model: {critic}")
        safety_critic: MLPModel = safety_critic_class(
            obs, cfg["obs_groups"], "safety_critic", 1, **cfg["safety_critic"]
        ).to(device)
        print(f"Safety Bellman Critic Model: {safety_critic}")

        storage = SafetyRolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)

        alg = alg_class(
            actor,
            critic,
            safety_critic,
            storage,
            device=device,
            **cfg["algorithm"],
            multi_gpu_cfg=cfg["multi_gpu"],
        )
        alg.compile(cfg.get("torch_compile_mode"))
        return alg

    def broadcast_parameters(self) -> None:
        model_params = [
            self._raw_actor.state_dict(),
            self._raw_critic.state_dict(),
            self._raw_safety_critic.state_dict(),
        ]
        if self.rnd:
            model_params.append(self.rnd.predictor.state_dict())
        torch.distributed.broadcast_object_list(model_params, src=0)
        self._raw_actor.load_state_dict(model_params[0])
        self._raw_critic.load_state_dict(model_params[1])
        self._raw_safety_critic.load_state_dict(model_params[2])
        if self.rnd:
            self.rnd.predictor.load_state_dict(model_params[3])
        lag_tensor = torch.tensor(self.lagrangian, device=self.device)
        torch.distributed.broadcast(lag_tensor, src=0)
        self.lagrangian = float(lag_tensor.item())

    def reduce_parameters(self) -> None:
        all_params = self._trainable_parameters()
        if self.rnd:
            all_params = chain(all_params, self.rnd.parameters())
        all_params = list(all_params)
        grads = [param.grad.view(-1) for param in all_params if param.grad is not None]
        all_grads = torch.cat(grads)
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size
        offset = 0
        for param in all_params:
            if param.grad is not None:
                numel = param.numel()
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                offset += numel
