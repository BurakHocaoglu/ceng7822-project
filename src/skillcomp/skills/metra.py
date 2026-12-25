"""METRA for discrete MiniGrid (Park, Rybkin & Levine, ICLR 2024), on PPO.

phi: S -> R^N, constrained so ||phi(s) - phi(s')|| <= 1 on adjacent states.
Skills are zero-centred one-hot vectors z_i = e_i - 1/N.
Reward (phi(s') - phi(s))^T z, recomputed from the current phi every iteration.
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
class METRAConfig:
    n_skills: int = 4
    lr: float = 1e-4              # phi and lambda (METRA Table 1)
    eps: float = 1e-3             # constraint slack (METRA Table 1)
    lambda_init: float = 30.0     # (METRA Table 1)
    buffer_size: int = 100_000
    batch_size: int = 256
    grad_steps: int = 50          # phi/lambda steps per iteration
    stall_window: int = 3         # skill_done: mean of last k rewards ...
    stall_threshold: float = 0.1  # ... below this
    success_frac: float = 0.5     # success: progress >= frac * reference progress


class METRA(SkillLearner):
    def __init__(self, obs_shape, cfg: METRAConfig, device="cpu"):
        self.cfg, self.n_skills, self.device = cfg, cfg.n_skills, torch.device(device)
        self.phi = StateHead(obs_shape, cfg.n_skills).to(self.device)
        self.opt = torch.optim.Adam(self.phi.parameters(), lr=cfg.lr)
        # lambda = softplus(rho) keeps lambda >= 0; rho starts at softplus^-1(lambda_init).
        rho0 = cfg.lambda_init + math.log(-math.expm1(-cfg.lambda_init))
        self.rho = torch.tensor(rho0, device=self.device, requires_grad=True)
        self.opt_lam = torch.optim.Adam([self.rho], lr=cfg.lr)
        self.buffer = TransitionBuffer(cfg.buffer_size, obs_shape, device)
        # Reference progress per skill for success(); set by calibrate().
        self.ref_progress = torch.ones(cfg.n_skills, device=self.device)

    @property
    def lam(self) -> torch.Tensor:
        return F.softplus(self.rho)

    def z_vec(self, skills):
        return F.one_hot(skills.long(), self.n_skills).float() - 1.0 / self.n_skills

    def intrinsic_reward(self, obs, next_obs, skills):
        return ((self.phi(next_obs) - self.phi(obs)) * self.z_vec(skills)).sum(-1)

    def update(self, batch):
        self.buffer.add_rollout(batch)
        c = self.cfg
        stats = {"phi_obj": 0.0, "constraint": 0.0, "lambda": 0.0, "viol_frac": 0.0}
        for _ in range(c.grad_steps):
            s, z, s2 = self.buffer.sample(c.batch_size)
            d = self.phi(s2) - self.phi(s)
            cons = torch.clamp(1.0 - (d ** 2).sum(-1), max=c.eps)   # min(eps, 1 - ||dphi||^2)
            obj = (d * self.z_vec(z)).sum(-1)
            phi_loss = -(obj + self.lam.detach() * cons).mean()
            self.opt.zero_grad()
            phi_loss.backward()
            self.opt.step()
            lam_loss = (self.lam * cons.detach()).mean()
            self.opt_lam.zero_grad()
            lam_loss.backward()
            self.opt_lam.step()
            stats["phi_obj"] += obj.mean().item()
            stats["constraint"] += cons.mean().item()
            stats["lambda"] += self.lam.item()
            stats["viol_frac"] += ((d ** 2).sum(-1) > 1.05 ** 2).float().mean().item()
        return {k: v / c.grad_steps for k, v in stats.items()}

    @torch.no_grad()
    def progress(self, start_obs, end_obs, skills):
        return self.intrinsic_reward(start_obs, end_obs, skills)

    @torch.no_grad()
    def skill_done(self, obs_history, skills):
        k = self.cfg.stall_window
        if len(obs_history) < k + 1:
            return torch.zeros(skills.shape[0], dtype=torch.bool, device=skills.device)
        rs = [self.intrinsic_reward(a, b, skills) for a, b in zip(obs_history[-k - 1:-1], obs_history[-k:])]
        return torch.stack(rs).mean(0) < self.cfg.stall_threshold

    @torch.no_grad()
    def success(self, start_obs, end_obs, skills):
        ref = self.ref_progress[skills.long()]
        return self.progress(start_obs, end_obs, skills) >= self.cfg.success_frac * ref

    def calibrate(self, median_progress: torch.Tensor):
        """Set each skill's reference progress, e.g. its median progress from random starts."""
        self.ref_progress = median_progress.to(self.device).clamp(min=1e-3)

    def state_dict(self):
        return {"phi": self.phi.state_dict(), "rho": self.rho.detach().clone(),
                "ref_progress": self.ref_progress, "cfg": self.cfg.__dict__}

    def load_state_dict(self, sd):
        self.phi.load_state_dict(sd["phi"])
        with torch.no_grad():
            self.rho.copy_(sd["rho"])
        self.ref_progress = sd["ref_progress"].to(self.device)
