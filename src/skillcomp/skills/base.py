"""SkillLearner interface shared by DIAYN, METRA and random skills.

Everything downstream (pretraining loop, diagnostics, termination rules,
can-follow, high-level controller) talks to skills only through this class.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class SkillLearner(ABC):
    n_skills: int
    # If True, the pretraining loop computes rewards BEFORE update(batch), i.e. with
    # networks that have not been trained on this rollout. DIAYN needs this: a
    # discriminator scored on transitions it just fit pays for memorization.
    reward_before_update: bool = False

    def sample_skill(self, n: int) -> torch.Tensor:
        """z ~ p(z): uniform over skill indices."""
        return torch.randint(0, self.n_skills, (n,))

    @abstractmethod
    def intrinsic_reward(self, obs, next_obs, skills) -> torch.Tensor:
        """Per-transition reward from the CURRENT networks. Shapes: (B, ...) -> (B,)."""

    @abstractmethod
    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """Train the learner's own networks on a fresh rollout (plus its buffer)."""

    @abstractmethod
    def skill_done(self, obs_history: list[torch.Tensor], skills: torch.Tensor) -> torch.Tensor:
        """Intrinsic termination. obs_history: observations since the skill started,
        each (B, C, W, H), oldest first. Returns a bool tensor (B,)."""

    @abstractmethod
    def success(self, start_obs, end_obs, skills) -> torch.Tensor:
        """Did the skill do its job between start_obs and end_obs? bool (B,)."""

    @abstractmethod
    def state_dict(self) -> dict: ...

    @abstractmethod
    def load_state_dict(self, sd: dict) -> None: ...

    def reward_fn(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        """Recompute intrinsic rewards for a whole rollout, (T, E)."""
        T, E = b["skills"].shape
        f = lambda x: x.reshape((T * E,) + x.shape[2:])
        with torch.no_grad():
            r = self.intrinsic_reward(f(b["obs"]), f(b["next_obs"]), f(b["skills"]))
        return r.reshape(T, E)
