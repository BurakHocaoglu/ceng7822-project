"""PPO (CleanRL-style) with a reward hook, skill conditioning and SMDP discounts.

Loop per iteration:
    batch = ppo.collect()                # env rewards only, skills stored
    learner.update(batch)                # DIAYN discriminator / METRA phi, lambda
    rewards = reward_fn(batch)           # recomputed with the updated networks
    ppo.update(batch, rewards)

Truncation is handled by bootstrapping from V(s') of the true final observation:
GAE uses next-state values for every step, and cuts the recursion at any
episode end. Terminal (not truncated) transitions get no bootstrap.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from skillcomp.nets.heads import ActorCritic


@dataclass
class PPOConfig:
    num_envs: int = 16
    n_steps: int = 128
    lr: float = 2.5e-4
    anneal_lr: bool = True
    update_epochs: int = 4
    n_minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    norm_adv: bool = True
    normalize_rewards: bool = False   # divide rewards by the running std of discounted returns


class RunningStd:
    def __init__(self, eps: float = 1e-4):
        self.mean, self.var, self.count = 0.0, 1.0, eps

    def update(self, x: torch.Tensor):
        x = x.detach().flatten().double()
        bm, bv, bc = x.mean().item(), x.var(unbiased=False).item(), x.numel()
        delta, tot = bm - self.mean, self.count + bc
        self.mean += delta * bc / tot
        m2 = self.var * self.count + bv * bc + delta**2 * self.count * bc / tot
        self.var, self.count = m2 / tot, tot

    @property
    def std(self) -> float:
        return float(np.sqrt(self.var) + 1e-8)


SkillSampler = Callable[[int], torch.Tensor]


class PPO:
    def __init__(self, envs, agent: ActorCritic, cfg: PPOConfig, device="cpu",
                 skill_sampler: SkillSampler | None = None, total_iters: int | None = None):
        self.envs, self.agent, self.cfg, self.device = envs, agent, cfg, torch.device(device)
        self.opt = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)
        self.skill_sampler = skill_sampler
        self.total_iters = total_iters
        self.iter = 0
        self.rstd = RunningStd()
        obs, info = envs.reset()
        self.obs = torch.as_tensor(obs, device=self.device)
        self.pos = np.asarray(info["agent_pos"])
        E = cfg.num_envs
        self.skills = self._sample_skills(E)
        self.ep_ret = np.zeros(E)
        self.ep_len = np.zeros(E, dtype=np.int64)
        self.finished: list[tuple[float, int]] = []   # (return, length) of finished episodes

    def _sample_skills(self, n):
        if self.skill_sampler is None:
            return torch.zeros(n, dtype=torch.long, device=self.device)
        return self.skill_sampler(n).to(self.device)

    @torch.no_grad()
    def collect(self) -> dict[str, torch.Tensor]:
        T, E, dev = self.cfg.n_steps, self.cfg.num_envs, self.device
        obs_shape = self.obs.shape[1:]
        b = {
            "obs": torch.zeros((T, E) + obs_shape, device=dev),
            "next_obs": torch.zeros((T, E) + obs_shape, device=dev),
            "actions": torch.zeros((T, E), dtype=torch.long, device=dev),
            "logprobs": torch.zeros((T, E), device=dev),
            "values": torch.zeros((T, E), device=dev),
            "ext_rewards": torch.zeros((T, E), device=dev),
            "terminated": torch.zeros((T, E), device=dev),
            "dones": torch.zeros((T, E), device=dev),
            "skills": torch.zeros((T, E), dtype=torch.long, device=dev),
            "pos": torch.zeros((T, E, 2), dtype=torch.long, device=dev),
            "next_pos": torch.zeros((T, E, 2), dtype=torch.long, device=dev),
            # primitive steps per transition: 1 for flat envs, option length for SkillOptionEnv
            "tau": torch.ones((T, E), device=dev),
        }
        for t in range(T):
            b["obs"][t] = self.obs
            b["skills"][t] = self.skills
            b["pos"][t] = torch.as_tensor(self.pos)
            a, logp, _, v = self.agent.act(self.obs, self.skills if self.agent.n_skills else None)
            b["actions"][t], b["logprobs"][t], b["values"][t] = a, logp, v
            o, r, term, trunc, info = self.envs.step(a.cpu().numpy())
            done = np.logical_or(term, trunc)
            nxt = np.array(o, copy=True)
            npos = np.asarray(info["agent_pos"]).copy()
            tau = np.asarray(info["tau"], dtype=np.float32).copy() if "tau" in info else None
            if done.any():
                for i in np.flatnonzero(done):
                    nxt[i] = info["final_obs"][i]
                    npos[i] = info["final_info"]["agent_pos"][i]
                    if tau is not None:
                        tau[i] = info["final_info"]["tau"][i]
            if tau is not None:
                b["tau"][t] = torch.as_tensor(tau, device=dev)
            b["next_obs"][t] = torch.as_tensor(nxt, device=dev)
            b["next_pos"][t] = torch.as_tensor(npos)
            b["ext_rewards"][t] = torch.as_tensor(r, dtype=torch.float32, device=dev)
            b["terminated"][t] = torch.as_tensor(term, dtype=torch.float32, device=dev)
            b["dones"][t] = torch.as_tensor(done, dtype=torch.float32, device=dev)
            self.ep_ret += r
            self.ep_len += 1
            for i in np.flatnonzero(done):
                self.finished.append((float(self.ep_ret[i]), int(self.ep_len[i])))
                self.ep_ret[i], self.ep_len[i] = 0.0, 0
            if done.any():
                idx = torch.as_tensor(np.flatnonzero(done), device=dev)
                self.skills[idx] = self._sample_skills(len(idx))
            self.obs = torch.as_tensor(o, device=dev)
            self.pos = np.asarray(info["agent_pos"])
        return b

    def pop_episode_stats(self):
        out, self.finished = self.finished, []
        return out

    def update(self, b: dict[str, torch.Tensor], rewards: torch.Tensor,
               gammas: torch.Tensor | None = None) -> dict[str, float]:
        """rewards: (T, E). gammas: optional per-step discount (SMDP: gamma**tau)."""
        cfg = self.cfg
        T, E = rewards.shape
        if cfg.normalize_rewards:
            # Scale by the running std of discounted returns (as in CleanRL /
            # gym's NormalizeReward), so value targets stay near unit scale.
            ret = torch.zeros(E, device=rewards.device)
            rets = []
            for t in range(T):
                ret = ret * cfg.gamma + rewards[t]
                rets.append(ret.clone())
                ret = ret * (1 - b["dones"][t])
            self.rstd.update(torch.stack(rets))
            rewards = rewards / self.rstd.std
        if gammas is None:
            gammas = torch.full_like(rewards, cfg.gamma)
        sk = b["skills"] if self.agent.n_skills else None
        with torch.no_grad():
            flat = lambda x: x.reshape((T * E,) + x.shape[2:])
            next_v = self.agent.value(flat(b["next_obs"]), flat(sk) if sk is not None else None).reshape(T, E)
            adv = torch.zeros_like(rewards)
            last = torch.zeros(E, device=self.device)
            for t in reversed(range(T)):
                delta = rewards[t] + gammas[t] * (1 - b["terminated"][t]) * next_v[t] - b["values"][t]
                last = delta + gammas[t] * cfg.gae_lambda * (1 - b["dones"][t]) * last
                adv[t] = last
            returns = adv + b["values"]

        if cfg.anneal_lr and self.total_iters:
            frac = 1.0 - self.iter / self.total_iters
            self.opt.param_groups[0]["lr"] = max(frac, 0.0) * cfg.lr
        self.iter += 1

        N = T * E
        f = lambda x: x.reshape((N,) + x.shape[2:])
        obs, act, oldlp = f(b["obs"]), f(b["actions"]), f(b["logprobs"])
        skills = f(b["skills"]) if sk is not None else None
        adv_f, ret_f = f(adv), f(returns)
        mb = N // cfg.n_minibatches
        stats = {"pg_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "clipfrac": 0.0}
        n_updates = 0
        for _ in range(cfg.update_epochs):
            perm = torch.randperm(N, device=self.device)
            for s in range(0, N, mb):
                i = perm[s:s + mb]
                _, lp, ent, v = self.agent.act(obs[i], skills[i] if skills is not None else None, act[i])
                ratio = (lp - oldlp[i]).exp()
                a = adv_f[i]
                if cfg.norm_adv:
                    a = (a - a.mean()) / (a.std() + 1e-8)
                pg = torch.max(-a * ratio, -a * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)).mean()
                vl = 0.5 * ((v - ret_f[i]) ** 2).mean()
                loss = pg + cfg.vf_coef * vl - cfg.ent_coef * ent.mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.agent.parameters(), cfg.max_grad_norm)
                self.opt.step()
                stats["pg_loss"] += pg.item()
                stats["v_loss"] += vl.item()
                stats["entropy"] += ent.mean().item()
                stats["clipfrac"] += ((ratio - 1).abs() > cfg.clip).float().mean().item()
                n_updates += 1
        return {k: v / n_updates for k, v in stats.items()}
