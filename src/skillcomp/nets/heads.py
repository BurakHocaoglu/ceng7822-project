"""Policy/value network and the skill-learner heads."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from skillcomp.nets.encoder import GridEncoder, mlp


class ActorCritic(nn.Module):
    """pi(a | s, z) and V(s, z). With n_skills=0 it is an ordinary policy.

    Skills are passed as integer indices and one-hot encoded inside.
    """

    def __init__(self, obs_shape, n_actions: int, n_skills: int = 0, hidden: int = 256):
        super().__init__()
        c, w, h = obs_shape
        self.n_skills = n_skills
        self.encoder = GridEncoder(c, w, h, hidden)
        self.pi = mlp(hidden + n_skills, hidden, n_actions)
        self.v = mlp(hidden + n_skills, hidden, 1)
        # Small init on the policy output gives a near-uniform starting policy.
        nn.init.orthogonal_(self.pi[-1].weight, 0.01)
        nn.init.zeros_(self.pi[-1].bias)

    def _features(self, obs, skill):
        f = self.encoder(obs)
        if self.n_skills > 0:
            f = torch.cat([f, F.one_hot(skill.long(), self.n_skills).float()], dim=-1)
        return f

    def value(self, obs, skill=None):
        return self.v(self._features(obs, skill)).squeeze(-1)

    def act(self, obs, skill=None, action=None):
        f = self._features(obs, skill)
        dist = Categorical(logits=self.pi(f))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.v(f).squeeze(-1)


class StateHead(nn.Module):
    """Encoder + MLP mapping a state to `out_dim` numbers.

    Used as the DIAYN discriminator (logits over skills), METRA's phi(s),
    and the can-follow head (one logit per skill).
    """

    def __init__(self, obs_shape, out_dim: int, hidden: int = 256):
        super().__init__()
        c, w, h = obs_shape
        self.encoder = GridEncoder(c, w, h, hidden)
        self.head = mlp(hidden, hidden, out_dim)

    def forward(self, obs):
        return self.head(self.encoder(obs))
