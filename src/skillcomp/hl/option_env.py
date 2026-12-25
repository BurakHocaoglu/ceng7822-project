"""SkillOptionEnv: turns a primitive-action env into a skill-level env.

The high-level action is a skill index z. The frozen skill policy pi(a | s, z)
then acts until the termination rule fires or the episode ends. The wrapper
returns the discounted reward summed over the option and, in info, the number
of primitive steps `tau` taken, so PPO can discount the next value by gamma**tau
(SMDP). Every primitive step still passes through StepCounter, so logged steps
are true environment samples.

The low-level policy and the skill learner never saw the goal tile during
reward-free pretraining, so the goal is masked out (drawn as an empty cell)
before observations reach them. The high level sees the full observation.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from minigrid.core.constants import OBJECT_TO_IDX

from skillcomp.hl.termination import TerminationRule
from skillcomp.nets.heads import ActorCritic
from skillcomp.skills.base import SkillLearner

GOAL, EMPTY = OBJECT_TO_IDX["goal"], OBJECT_TO_IDX["empty"]
N_OBJ = len(OBJECT_TO_IDX)


def mask_goal(obs: np.ndarray) -> np.ndarray:
    """Replace goal cells by empty cells in a (C, W, H) OneHotFullObs observation.
    Empty cells encode as object 'empty', colour index 0, no door state."""
    is_goal = obs[GOAL] > 0.5
    if not is_goal.any():
        return obs
    out = obs.copy()
    out[GOAL][is_goal] = 0.0
    out[EMPTY][is_goal] = 1.0
    col = slice(N_OBJ, N_OBJ + 6)
    out[col][:, is_goal] = 0.0
    out[N_OBJ][is_goal] = 1.0
    return out


class SkillOptionEnv(gym.Wrapper):
    def __init__(self, env: gym.Env, agent: ActorCritic, learner: SkillLearner | None,
                 rule: TerminationRule, gamma: float = 0.99, greedy: bool = False, device="cpu"):
        super().__init__(env)
        assert agent.n_skills > 0
        if env.action_space.n != agent.pi[-1].out_features:
            raise ValueError(f"skill policy has {agent.pi[-1].out_features} actions, env has "
                             f"{env.action_space.n}: use the env config the skills were trained with")
        self.agent, self.learner, self.rule = agent, learner, rule
        self.gamma, self.greedy, self.device = gamma, greedy, torch.device(device)
        self.action_space = spaces.Discrete(agent.n_skills)
        self._obs = None

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self._obs = obs
        info["tau"] = 0
        return obs, info

    def _t(self, obs):
        return torch.as_tensor(mask_goal(obs), device=self.device)[None]

    @torch.no_grad()
    def step(self, z):
        z_t = torch.tensor([int(z)], device=self.device)
        history = [self._t(self._obs)]
        ret, disc, t = 0.0, 1.0, 0
        while True:
            logits = self.agent.pi(self.agent._features(history[-1], z_t))
            a = int(logits.argmax(-1)) if self.greedy else int(torch.distributions.Categorical(logits=logits).sample())
            obs, r, term, trunc, info = self.env.step(a)
            t += 1
            ret += disc * float(r)
            disc *= self.gamma
            self._obs = obs
            if term or trunc:
                break
            history.append(self._t(obs))
            if self.rule.done(t, history, z_t, self.learner):
                break
        info["tau"] = t
        info["skill"] = int(z)
        return obs, ret, term, trunc, info
