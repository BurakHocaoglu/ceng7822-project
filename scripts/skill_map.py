"""Quick look at frozen skills: per-skill terminal-position heatmaps on eval layouts.

The full three-level JS diagnostic (week 2) lives in diagnose.py; this is the
week-1 check that skills end up in different places.

Example:
    python scripts/skill_map.py runs/pretrain_diayn_fourrooms_N4_s0/final.pt --episodes 100
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from skillcomp.envs.make_env import EnvConfig, make_vec_env
from skillcomp.envs.wrappers import SharedCounter
from skillcomp.nets.heads import ActorCritic
from skillcomp.utils import config as C


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--episodes", type=int, default=100, help="per skill")
    p.add_argument("--greedy", action="store_true")
    args = p.parse_args()

    ck = torch.load(args.ckpt, weights_only=False)
    ecfg = C.env_cfg(ck["env"])
    N = ck["n_skills"]
    agent = ActorCritic(ck["obs_shape"], ck["n_actions"], N)
    agent.load_state_dict(ck["agent"])
    agent.eval()
    E = 16
    envs = make_vec_env(EnvConfig(ecfg["env_id"], max_steps=ecfg["pretrain_T"], actions=ecfg.get("actions"), kwargs=ecfg.get("kwargs") or {}), E,
                        tuple(C.seeds()["eval_layout_seeds"]), 123, SharedCounter(), True)
    W, H = envs.single_observation_space.shape[1:]
    term = np.zeros((N, W, H))
    visit = np.zeros((N, W, H))
    for z in range(N):
        obs, info = envs.reset()
        skills = torch.full((E,), z, dtype=torch.long)
        done_eps = 0
        while done_eps < args.episodes:
            with torch.no_grad():
                f = agent._features(torch.as_tensor(obs), skills)
                logits = agent.pi(f)
                a = logits.argmax(-1) if args.greedy else torch.distributions.Categorical(logits=logits).sample()
            obs, _, te, tr, info = envs.step(a.numpy())
            for i in range(E):
                x, y = info["agent_pos"][i]
                if te[i] or tr[i]:
                    fx, fy = info["final_info"]["agent_pos"][i]
                    term[z, fx, fy] += 1
                    visit[z, fx, fy] += 1
                    done_eps += 1
                else:
                    visit[z, x, y] += 1
    out = Path(args.ckpt).parent
    fig, ax = plt.subplots(2, N, figsize=(3 * N, 6), squeeze=False)
    for z in range(N):
        ax[0, z].imshow(term[z].T, cmap="viridis"); ax[0, z].set_title(f"skill {z}: terminal")
        ax[1, z].imshow(np.log1p(visit[z]).T, cmap="magma"); ax[1, z].set_title(f"skill {z}: visits (log)")
        for a_ in ax[:, z]:
            a_.set_xticks([]); a_.set_yticks([])
    fig.tight_layout()
    fig.savefig(out / "skill_map.png", dpi=110)
    np.savez(out / "skill_map.npz", terminal=term, visits=visit)
    # Room-level summary for FourRooms (rooms split at the middle walls).
    if W == 19:
        for z in range(N):
            t = term[z]
            rooms = [t[:9, :9].sum(), t[10:, :9].sum(), t[:9, 10:].sum(), t[10:, 10:].sum()]
            tot = max(t.sum(), 1)
            mean = np.array(np.unravel_index(np.arange(W * H), (W, H))).T
            cx, cy = (mean * t.reshape(-1, 1)).sum(0) / tot
            print(f"skill {z}: terminal room share TL/TR/BL/BR = "
                  + "/".join(f"{r / tot:.2f}" for r in rooms) + f"   mean end (x,y)=({cx:.1f},{cy:.1f})")
    print(f"saved {out / 'skill_map.png'}")


if __name__ == "__main__":
    main()
