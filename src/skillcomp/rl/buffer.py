"""FIFO transition buffer for skill-learner updates (obs, skill, next_obs)."""
from __future__ import annotations

import torch


class TransitionBuffer:
    def __init__(self, capacity: int, obs_shape, device="cpu"):
        self.capacity, self.device = capacity, torch.device(device)
        # uint8 storage: observations are one-hot, so this is lossless and 4x smaller.
        self.obs = torch.zeros((capacity,) + tuple(obs_shape), dtype=torch.uint8, device=self.device)
        self.next_obs = torch.zeros_like(self.obs)
        self.skills = torch.zeros(capacity, dtype=torch.long, device=self.device)
        self.ptr, self.size = 0, 0

    def add(self, obs, skills, next_obs):
        n = obs.shape[0]
        idx = (torch.arange(n, device=self.device) + self.ptr) % self.capacity
        self.obs[idx] = obs.to(torch.uint8)
        self.next_obs[idx] = next_obs.to(torch.uint8)
        self.skills[idx] = skills
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def add_rollout(self, b):
        f = lambda x: x.reshape((-1,) + x.shape[2:])
        self.add(f(b["obs"]), f(b["skills"]), f(b["next_obs"]))

    def sample(self, n: int):
        i = torch.randint(0, self.size, (n,), device=self.device)
        return self.obs[i].float(), self.skills[i], self.next_obs[i].float()
