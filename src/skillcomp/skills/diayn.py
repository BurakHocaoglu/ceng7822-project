"""DIAYN for discrete MiniGrid.

Discriminator q(z | s') on the next state; reward log q(z|s') - log p(z).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from skillcomp.nets.heads import StateHead
from skillcomp.rl.buffer import TransitionBuffer
from skillcomp.skills.base import SkillLearner


@dataclass
class DIAYNConfig:
    n_skills: int = 4
    lr: float = 3e-4
    buffer_size: int = 10_000
    batch_size: int = 256
    grad_steps: int = 16          # discriminator steps per iteration (16 x 256 = 2 passes over a 2048-step rollout)
    reward_clip_low: float = -10.0
    done_threshold: float = 0.9   # skill_done / success: q(z|s) >= this
    done_patience: int = 2        # ... for this many consecutive steps
    # What the discriminator sees:
    #   "position": agent cell only (1 channel) - DIAYN's x-y prior; cannot memorize layouts
    #   "agent":    agent cell + heading (the 4 direction planes)
    #   "objects":  agent + key + door planes (DoorKey: sees pickup / unlock, not walls)
    #   "full":     the whole one-hot grid (memorizes random layouts in FourRooms)
    disc_input: str = "position"


class DIAYN(SkillLearner):
    reward_before_update = True

    def __init__(self, obs_shape, cfg: DIAYNConfig, device="cpu"):
        self.cfg, self.n_skills, self.device = cfg, cfg.n_skills, torch.device(device)
        c, w, h = obs_shape
        n_in = {"position": 1, "agent": 4, "objects": 9, "full": c}[cfg.disc_input]
        self.disc = StateHead((n_in, w, h), cfg.n_skills).to(self.device)
        self.opt = torch.optim.Adam(self.disc.parameters(), lr=cfg.lr)
        self.buffer = TransitionBuffer(cfg.buffer_size, obs_shape, device)
        self.log_p = -math.log(cfg.n_skills)

    def disc_view(self, obs):
        """Slice the one-hot observation down to what the discriminator may see.
        The last 4 channels are the agent-direction planes (see OneHotFullObs)."""
        if self.cfg.disc_input == "position":
            return obs[:, -4:].sum(1, keepdim=True)
        if self.cfg.disc_input == "agent":
            return obs[:, -4:]
        if self.cfg.disc_input == "objects":
            # door (4) and key (5) object planes, door state open/closed/locked
            # (17-19), agent direction planes (20-23): sees where the key is (or
            # that it is carried), whether the door is open, and the agent, but
            # not the wall layout.
            return torch.cat([obs[:, 4:6], obs[:, 17:20], obs[:, -4:]], 1)
        return obs

    def logits(self, obs):
        return self.disc(self.disc_view(obs))

    def log_q(self, obs, skills):
        return F.log_softmax(self.logits(obs), -1).gather(1, skills.long()[:, None]).squeeze(1)

    def intrinsic_reward(self, obs, next_obs, skills):
        r = self.log_q(next_obs, skills) - self.log_p
        return r.clamp(self.cfg.reward_clip_low, -self.log_p)

    def update(self, batch):
        # Accuracy on the fresh rollout BEFORE training on it: the honest number.
        # Accuracy on the buffer overstates it once q starts memorizing layouts.
        with torch.no_grad():
            s2 = batch["next_obs"].reshape((-1,) + batch["next_obs"].shape[2:])
            z = batch["skills"].reshape(-1)
            fresh_acc = (self.logits(s2).argmax(-1) == z).float().mean().item()
        self.buffer.add_rollout(batch)
        tot_loss, tot_acc = 0.0, 0.0
        for _ in range(self.cfg.grad_steps):
            _, z, s2 = self.buffer.sample(self.cfg.batch_size)
            logits = self.logits(s2)
            loss = F.cross_entropy(logits, z)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            tot_loss += loss.item()
            tot_acc += (logits.argmax(-1) == z).float().mean().item()
        n = self.cfg.grad_steps
        return {"disc_loss": tot_loss / n, "disc_acc": tot_acc / n, "disc_acc_fresh": fresh_acc}

    @torch.no_grad()
    def q_prob(self, obs, skills):
        return self.log_q(obs, skills).exp()

    @torch.no_grad()
    def skill_done(self, obs_history, skills):
        k = self.cfg.done_patience
        if len(obs_history) < k:
            return torch.zeros(skills.shape[0], dtype=torch.bool, device=skills.device)
        ok = [self.q_prob(o, skills) >= self.cfg.done_threshold for o in obs_history[-k:]]
        return torch.stack(ok).all(0)

    @torch.no_grad()
    def success(self, start_obs, end_obs, skills):
        return self.q_prob(end_obs, skills) >= self.cfg.done_threshold

    def state_dict(self):
        return {"disc": self.disc.state_dict(), "cfg": self.cfg.__dict__}

    def load_state_dict(self, sd):
        self.disc.load_state_dict(sd["disc"])
