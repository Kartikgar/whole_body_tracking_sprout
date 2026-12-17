from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn

# Opponent slot codes matching safety_sb3's SafetyPPO2P league convention.
OPP_ZERO = -3
OPP_RANDOM = -2
OPP_CURRENT = -1


def _clone_state_dict_cpu(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


class OpponentLeaderboard:
    """In-memory opponent league for two-player on-policy adversarial safety RL.

    Mirrors ``safety_sb3.leaderboard.Leaderboard`` (ISAACS / SafetyPPO2P):
      - Rows ``0..kc-1`` track archived ctrl checkpoints; row ``-1`` is current ctrl.
      - Cols ``0..kd-1`` track archived dstb checkpoints; col ``-2`` is current dstb;
        col ``-1`` is the zero-disturbance (nominal) opponent.
      - ``board[i, j]`` stores the EMA safe-completion rate of ctrl ``i`` vs dstb ``j``
        (higher = better for ctrl / weaker for dstb).
      - Archived disturbance actors are sampled across env slices with softmax probability
        ``p ∝ exp(-rationality * avg_metric)`` so stronger adversaries are faced more often.
    """

    def __init__(
        self,
        save_top_k_ctrl: int = 5,
        save_top_k_dstb: int = 5,
        softmax_rationality: float = 3.0,
        seed: int = 0,
    ) -> None:
        self.kc = int(save_top_k_ctrl)
        self.kd = int(save_top_k_dstb)
        self.rationality = float(softmax_rationality)
        self.rng = np.random.default_rng(seed)

        self.ctrl_steps: list[int] = []
        self.dstb_steps: list[int] = []
        self.dstb_state_dicts: list[dict[str, torch.Tensor]] = []
        self.board = np.full((self.kc + 1, self.kd + 2), np.nan, dtype=np.float64)

    @property
    def num_archived_dstb(self) -> int:
        return len(self.dstb_steps)

    def ema_score(self, ctrl_idx: int, dstb_idx: int, metric: float, beta: float = 0.1) -> None:
        """Update board cell with exponential moving average of rollout safe-completion rate."""
        if not np.isfinite(metric):
            return
        old = self.board[ctrl_idx, dstb_idx]
        if np.isnan(old):
            self.board[ctrl_idx, dstb_idx] = float(metric)
        else:
            self.board[ctrl_idx, dstb_idx] = (1.0 - beta) * old + beta * float(metric)

    def prune(self, step: int, dstb_actor: nn.Module) -> None:
        """Admit current ctrl/dstb into the archive, evicting the weakest performer when full."""
        # --- Control (maximizer): evict lowest-average-metric archived row ---
        if self.kc > 0:
            if len(self.ctrl_steps) == self.kc:
                with np.errstate(invalid="ignore"):
                    ctrl_avg = np.nanmean(self.board, axis=1)
                if np.isfinite(ctrl_avg).any():
                    worst = int(np.nanargmin(ctrl_avg))
                    if worst != self.kc:
                        self.ctrl_steps[worst] = int(step)
                        self.board[worst] = self.board[-1]
            else:
                slot = len(self.ctrl_steps)
                self.ctrl_steps.append(int(step))
                self.board[slot] = self.board[-1]

        # --- Disturbance (minimizer): evict highest-average-metric (weakest) archived col ---
        if self.kd > 0:
            if len(self.dstb_steps) == self.kd:
                with np.errstate(invalid="ignore"):
                    dstb_avg = np.nanmean(self.board[:, :-1], axis=0)  # exclude ZERO col
                if np.isfinite(dstb_avg).any():
                    worst = int(np.nanargmax(dstb_avg))
                    if worst != self.kd:
                        self.dstb_steps[worst] = int(step)
                        self.board[:, worst] = self.board[:, -2]
                        self.dstb_state_dicts[worst] = _clone_state_dict_cpu(dstb_actor)
            else:
                slot = len(self.dstb_steps)
                self.dstb_steps.append(int(step))
                self.board[:, slot] = self.board[:, -2]
                self.dstb_state_dicts.append(_clone_state_dict_cpu(dstb_actor))

    def sample_dstb_slices(self, n_slices: int) -> list[int]:
        """Assign an opponent code to each environment slice for a ctrl-phase rollout.

        Slices 0 and 1 are always ``OPP_ZERO`` (nominal) and ``OPP_RANDOM`` (exploratory);
        remaining slices are softmax-sampled over ``{archived dstbs, OPP_CURRENT}`` with
        probability ``p ∝ exp(-rationality * avg_metric)``.
        """
        if n_slices <= 0:
            return []
        if n_slices == 1:
            return [OPP_CURRENT]
        out = [OPP_ZERO, OPP_RANDOM]
        n_free = max(n_slices - 2, 0)
        n_arch = len(self.dstb_steps)
        if n_arch == 0:
            return (out + [OPP_CURRENT] * n_free)[:n_slices]

        cur_col = self.board.shape[1] - 2
        cols = list(range(n_arch)) + [cur_col]
        with np.errstate(invalid="ignore"):
            logit = np.nanmean(self.board[:, cols], axis=0)
            fill = float(np.nanmean(self.board)) if np.isfinite(self.board).any() else 0.5
        logit = np.nan_to_num(logit, nan=fill)
        scaled = -self.rationality * logit
        scaled = scaled - float(np.max(scaled))
        p = np.exp(scaled)
        p = p / float(np.sum(p))
        for _ in range(n_free):
            pick = int(self.rng.choice(len(cols), p=p))
            out.append(OPP_CURRENT if cols[pick] == cur_col else pick)
        return out[:n_slices]

    def load_dstb_into(self, target_actor: nn.Module, archive_idx: int) -> None:
        target_actor.load_state_dict(self.dstb_state_dicts[archive_idx], strict=True)

    def current_metrics(self) -> dict[str, float]:
        zero_col = self.board.shape[1] - 1
        cur_col = self.board.shape[1] - 2
        zero_val = self.board[-1, zero_col]
        cur_val = self.board[-1, cur_col]
        return {
            "archived_dstb": float(len(self.dstb_steps)),
            "board_zero_succ": float(zero_val) if np.isfinite(zero_val) else 0.0,
            "board_cur_dstb_succ": float(cur_val) if np.isfinite(cur_val) else 0.0,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "kc": self.kc,
            "kd": self.kd,
            "rationality": self.rationality,
            "ctrl_steps": list(self.ctrl_steps),
            "dstb_steps": list(self.dstb_steps),
            "dstb_state_dicts": [copy.deepcopy(sd) for sd in self.dstb_state_dicts],
            "board": self.board.copy(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.ctrl_steps = list(state.get("ctrl_steps", []))
        self.dstb_steps = list(state.get("dstb_steps", []))
        self.dstb_state_dicts = [copy.deepcopy(sd) for sd in state.get("dstb_state_dicts", [])]
        board = state.get("board")
        if board is not None:
            arr = np.asarray(board, dtype=np.float64)
            if arr.shape == self.board.shape:
                self.board = arr.copy()
