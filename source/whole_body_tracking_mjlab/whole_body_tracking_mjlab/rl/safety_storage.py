from __future__ import annotations

from collections.abc import Generator

import torch
from rsl_rl.modules import HiddenState
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict


class SafetyRolloutStorage(RolloutStorage):
    """Rollout storage extended with safety violation costs, safety values, and timeouts."""

    class Transition(RolloutStorage.Transition):
        def __init__(self) -> None:
            super().__init__()
            self.safety_costs: torch.Tensor | None = None
            self.safety_values: torch.Tensor | None = None
            self.time_outs: torch.Tensor | None = None

        def clear(self) -> None:
            self.__init__()

    class Batch(RolloutStorage.Batch):
        def __init__(
            self,
            observations: TensorDict | None = None,
            actions: torch.Tensor | None = None,
            values: torch.Tensor | None = None,
            advantages: torch.Tensor | None = None,
            returns: torch.Tensor | None = None,
            old_actions_log_prob: torch.Tensor | None = None,
            old_distribution_params: tuple[torch.Tensor, ...] | None = None,
            hidden_states: tuple[HiddenState, HiddenState] = (None, None),
            masks: torch.Tensor | None = None,
            privileged_actions: torch.Tensor | None = None,
            dones: torch.Tensor | None = None,
            safety_values: torch.Tensor | None = None,
            safety_returns: torch.Tensor | None = None,
            safety_advantages: torch.Tensor | None = None,
        ) -> None:
            super().__init__(
                observations=observations,
                actions=actions,
                values=values,
                advantages=advantages,
                returns=returns,
                old_actions_log_prob=old_actions_log_prob,
                old_distribution_params=old_distribution_params,
                hidden_states=hidden_states,
                masks=masks,
                privileged_actions=privileged_actions,
                dones=dones,
            )
            self.safety_values = safety_values
            self.safety_returns = safety_returns
            self.safety_advantages = safety_advantages

    def __init__(
        self,
        training_type: str,
        num_envs: int,
        num_transitions_per_env: int,
        obs: TensorDict,
        actions_shape: tuple[int, ...] | list[int],
        device: str = "cpu",
    ) -> None:
        super().__init__(
            training_type=training_type,
            num_envs=num_envs,
            num_transitions_per_env=num_transitions_per_env,
            obs=obs,
            actions_shape=actions_shape,
            device=device,
        )
        self.safety_costs = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.safety_values = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.safety_returns = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.safety_advantages = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.time_outs = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)

    def add_transition(self, transition: Transition) -> None:
        if self.step >= self.num_transitions_per_env:
            raise OverflowError("Rollout buffer overflow! You should call clear() before adding new transitions.")

        if transition.safety_costs is not None:
            self.safety_costs[self.step].copy_(transition.safety_costs.view(-1, 1))
        else:
            self.safety_costs[self.step].zero_()

        if transition.safety_values is not None:
            self.safety_values[self.step].copy_(transition.safety_values.view(-1, 1))
        else:
            self.safety_values[self.step].zero_()

        if transition.time_outs is not None:
            self.time_outs[self.step].copy_(transition.time_outs.view(-1, 1))
        else:
            self.time_outs[self.step].zero_()

        super().add_transition(transition)

    def mini_batch_generator(self, num_mini_batches: int, num_epochs: int = 8) -> Generator[Batch, None, None]:
        if self.training_type != "rl":
            raise ValueError("This function is only available for reinforcement learning training.")
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(num_mini_batches * mini_batch_size, requires_grad=False, device=self.device)

        observations = self.observations.flatten(0, 1)
        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_distribution_params = tuple(p.flatten(0, 1) for p in self.distribution_params)  # type: ignore
        safety_values = self.safety_values.flatten(0, 1)
        safety_returns = self.safety_returns.flatten(0, 1)
        safety_advantages = self.safety_advantages.flatten(0, 1)

        for _ in range(num_epochs):
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                stop = (i + 1) * mini_batch_size
                batch_idx = indices[start:stop]

                yield SafetyRolloutStorage.Batch(
                    observations=observations[batch_idx],  # type: ignore
                    actions=actions[batch_idx],
                    values=values[batch_idx],
                    advantages=advantages[batch_idx],
                    returns=returns[batch_idx],
                    old_actions_log_prob=old_actions_log_prob[batch_idx],
                    old_distribution_params=tuple(p[batch_idx] for p in old_distribution_params),
                    safety_values=safety_values[batch_idx],
                    safety_returns=safety_returns[batch_idx],
                    safety_advantages=safety_advantages[batch_idx],
                )
