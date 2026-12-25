"""Evaluate a policy on a vector env for exactly n complete episodes.

Works for flat envs (one primitive step per action) and SkillOptionEnv
(info["tau"] primitive steps per decision). Use an env built on the EVAL
layout seeds with its own SharedCounter, so evaluation steps never count as
training samples.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch


@torch.no_grad()
def evaluate(envs, act_fn: Callable[[torch.Tensor], torch.Tensor], n_episodes: int, device="cpu") -> dict:
    E = envs.num_envs
    obs, _ = envs.reset()
    ret = np.zeros(E)
    steps = np.zeros(E, dtype=np.int64)
    decisions = np.zeros(E, dtype=np.int64)
    rows = []
    while len(rows) < n_episodes:
        a = act_fn(torch.as_tensor(obs, device=device)).cpu().numpy()
        obs, r, term, trunc, info = envs.step(a)
        tau = np.asarray(info["tau"]) if "tau" in info else np.ones(E, dtype=np.int64)
        for i in range(E):
            done = term[i] or trunc[i]
            t_i = info["final_info"]["tau"][i] if (done and "tau" in info) else tau[i]
            ret[i] += r[i]
            steps[i] += t_i
            decisions[i] += 1
            if done:
                fi = info["final_info"]
                key = bool(fi["ep_key_picked"][i]) if "ep_key_picked" in fi else False
                door = bool(fi["ep_door_opened"][i]) if "ep_door_opened" in fi else False
                rows.append((ret[i], bool(term[i] and r[i] > 0), steps[i], decisions[i], key, door))
                ret[i], steps[i], decisions[i] = 0.0, 0, 0
    rows = rows[:n_episodes]
    r, s, st, d, key, door = map(np.array, zip(*rows))
    return {"eval_return": float(r.mean()), "eval_success": float(s.mean()),
            "eval_key_rate": float(key.mean()), "eval_door_rate": float(door.mean()),
            "eval_env_steps_per_ep": float(st.mean()), "eval_decisions_per_ep": float(d.mean()),
            "eval_episodes": len(rows)}


def policy_act_fn(agent, greedy: bool = False):
    """act_fn for an ActorCritic without skills (flat agent or high-level controller)."""
    def act(obs):
        logits = agent.pi(agent._features(obs, None))
        return logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()
    return act
