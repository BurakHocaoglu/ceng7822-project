"""Reward-free skill pretraining: DIAYN, METRA, or random (untrained) skills.

Example:
    python scripts/pretrain.py --algo diayn --env fourrooms --n-skills 4 --seed 0 --total-steps 5e6
"""
from __future__ import annotations

import argparse
import dataclasses
import time
from pathlib import Path

import numpy as np
import torch

from skillcomp.envs.make_env import EnvConfig, make_vec_env
from skillcomp.envs.wrappers import SharedCounter
from skillcomp.nets.heads import ActorCritic
from skillcomp.rl.ppo import PPO, PPOConfig
from skillcomp.skills.diayn import DIAYN, DIAYNConfig
from skillcomp.skills.metra import METRA, METRAConfig
from skillcomp.skills.random_skills import RandomSkills
from skillcomp.utils import config as C
from skillcomp.utils.logging import Logger


def build_learner(algo: str, obs_shape, n_skills: int, device, cfg_name: str | None = None):
    acfg = C.algo_cfg(cfg_name or algo)
    ppo_over = acfg.pop("ppo", {})
    acfg["n_skills"] = n_skills
    if algo == "diayn":
        return DIAYN(obs_shape, DIAYNConfig(**acfg), device), ppo_over, acfg
    if algo == "metra":
        return METRA(obs_shape, METRAConfig(**acfg), device), ppo_over, acfg
    if algo == "random":
        return RandomSkills(n_skills), ppo_over, acfg
    raise ValueError(algo)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["diayn", "metra", "random"], required=True)
    p.add_argument("--algo-cfg", default=None,
                   help="config name under configs/algo/ (default: same as --algo), e.g. diayn_doorkey")
    p.add_argument("--env", default="fourrooms")
    p.add_argument("--n-skills", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-steps", type=float, default=5e6)
    p.add_argument("--log-every", type=int, default=5, help="iterations")
    p.add_argument("--ckpt-every", type=int, default=100, help="iterations")
    p.add_argument("--out", default="runs")
    p.add_argument("--device", default="cpu")
    p.add_argument("--random-gain", type=float, default=None,
                   help="random algo only: re-init the policy output layer with this orthogonal gain. "
                        "The default 0.01 init makes every random skill the same uniform random walk; "
                        "100 gives logits with std ~1.5, i.e. distinct random skills.")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    seeds = C.seeds()
    ecfg = C.env_cfg(args.env)
    env_conf = EnvConfig(ecfg["env_id"], max_steps=ecfg["pretrain_T"], actions=ecfg.get("actions"), kwargs=ecfg.get("kwargs") or {})
    counter = SharedCounter()

    # Build one env just to read shapes.
    probe = make_vec_env(env_conf, 1, tuple(seeds["train_layout_seeds"]), args.seed, SharedCounter(), True)
    obs_shape, n_actions = probe.single_observation_space.shape, probe.single_action_space.n
    probe.close()

    learner, ppo_over, acfg = build_learner(args.algo, obs_shape, args.n_skills, args.device, args.algo_cfg)
    pcfg = PPOConfig(**C.ppo_cfg(ppo_over))
    envs = make_vec_env(env_conf, pcfg.num_envs, tuple(seeds["train_layout_seeds"]), args.seed, counter, True)
    agent = ActorCritic(obs_shape, n_actions, args.n_skills).to(args.device)

    tag = f"_gain{args.random_gain:g}" if args.algo == "random" and args.random_gain is not None else ""
    run_dir = Path(args.out) / f"pretrain_{args.algo}{tag}_{args.env}_N{args.n_skills}_s{args.seed}"
    log = Logger(run_dir, {"args": vars(args), "ppo": dataclasses.asdict(pcfg), "algo": acfg, "env": ecfg})

    def save(name):
        torch.save({"agent": agent.state_dict(), "learner": learner.state_dict(), "algo": args.algo,
                    "n_skills": args.n_skills, "obs_shape": obs_shape, "n_actions": n_actions,
                    "env": args.env, "global_env_steps": counter.value}, run_dir / name)

    if args.algo == "random":
        if args.random_gain is not None:
            torch.nn.init.orthogonal_(agent.pi[-1].weight, args.random_gain)
        save("final.pt")  # untrained, frozen skill policies; no env steps spent
        print(f"saved random skills to {run_dir}")
        return

    steps_per_iter = pcfg.num_envs * pcfg.n_steps
    n_iters = int(args.total_steps // steps_per_iter)
    ppo = PPO(envs, agent, pcfg, args.device, skill_sampler=learner.sample_skill, total_iters=n_iters)
    t0 = time.time()
    for it in range(1, n_iters + 1):
        b = ppo.collect()
        if learner.reward_before_update:
            rewards = learner.reward_fn(b)
            lstats = learner.update(b)
        else:
            lstats = learner.update(b)
            rewards = learner.reward_fn(b)
        pstats = ppo.update(b, rewards)
        if it % args.log_every == 0 or it == n_iters:
            cells = {tuple(x) for x in b["next_pos"].reshape(-1, 2).tolist()}
            row = {"iter": it, "intr_reward": rewards.mean().item(), "cells_visited": len(cells),
                   "sps": int(counter.value / (time.time() - t0)), **lstats, **pstats}
            log.log(counter.value, row)
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in {"steps": counter.value, **row}.items()), flush=True)
        if it % args.ckpt_every == 0:
            save("latest.pt")
    save("final.pt")
    log.close()
    envs.close()


if __name__ == "__main__":
    main()
