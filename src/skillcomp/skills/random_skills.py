"""Random-skills baseline: randomly initialized, frozen skill-conditioned policies.

There is nothing to learn. The policy network itself is created and frozen by
the pretraining script (`--algo random` saves an untrained ActorCritic).
Intrinsic reward is zero; termination is fixed-k only.
"""
from __future__ import annotations

import torch

from skillcomp.skills.base import SkillLearner


class RandomSkills(SkillLearner):
    def __init__(self, n_skills: int):
        self.n_skills = n_skills

    def intrinsic_reward(self, obs, next_obs, skills):
        return torch.zeros(obs.shape[0], device=obs.device)

    def update(self, batch):
        return {}

    def skill_done(self, obs_history, skills):
        return torch.zeros(skills.shape[0], dtype=torch.bool, device=skills.device)

    def success(self, start_obs, end_obs, skills):
        # No notion of success; random skills are only run with fixed-k termination.
        return torch.zeros(skills.shape[0], dtype=torch.bool, device=skills.device)

    def state_dict(self):
        return {"n_skills": self.n_skills}

    def load_state_dict(self, sd):
        self.n_skills = sd["n_skills"]
