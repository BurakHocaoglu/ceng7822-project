"""When does a running skill stop? Used by SkillOptionEnv (call-and-return).

Every rule is also capped at `k_max` low-level steps, and the option always
ends when the episode ends.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from skillcomp.skills.base import SkillLearner


@dataclass
class TerminationRule:
    kind: str = "fixed"       # "fixed" | "intrinsic"
    k: int = 10               # fixed: option length
    k_max: int = 50           # cap for every rule (default: pretraining episode length)
    k_min: int = 1            # intrinsic: never stop before this many steps

    def __post_init__(self):
        assert self.kind in ("fixed", "intrinsic"), self.kind

    def done(self, t: int, history: list[torch.Tensor], skill: torch.Tensor,
             learner: SkillLearner | None) -> bool:
        """t: steps taken in this option so far (>= 1). history: observations since
        the option started, oldest first, each (1, C, W, H), goal-masked."""
        if t >= self.k_max:
            return True
        if self.kind == "fixed":
            return t >= self.k
        if t < self.k_min:
            return False
        assert learner is not None, "intrinsic termination needs the skill learner"
        return bool(learner.skill_done(history, skill)[0])
