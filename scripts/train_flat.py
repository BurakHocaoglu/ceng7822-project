"""Flat PPO on primitive actions with the extrinsic reward (baseline + sanity check).

Example:
    python scripts/train_flat.py --env empty8 --total-steps 5e5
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
from skillcomp.eval.evaluate import evaluate, policy_act_fn
from skillcomp.nets.heads import ActorCritic
from skillcomp.rl.ppo import PPO, PPOConfig
from skillcomp.utils import config as C
from skillcomp.utils.logging import Logger


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="empty8")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-steps", type=float, default=5e5)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--eval-every", type=int, default=20, help="iterations; 0 disables")
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--eval-env", default=None, help="env config for evaluation (default: --env)")
    p.add_argument("--out", default="runs")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    seeds, ecfg = C.seeds(), C.env_cfg(args.env)
    env_conf = EnvConfig(ecfg["env_id"], max_steps=ecfg["downstream_max_steps"], actions=ecfg.get("actions"), kwargs=ecfg.get("kwargs") or {})
    pcfg = PPOConfig(**C.ppo_cfg())
    counter = SharedCounter()
    envs = make_vec_env(env_conf, pcfg.num_envs, tuple(seeds["train_layout_seeds"]), args.seed, counter, False)
    obs_shape, n_actions = envs.single_observation_space.shape, envs.single_action_space.n
    agent = ActorCritic(obs_shape, n_actions, 0).to(args.device)
    eecfg = C.env_cfg(args.eval_env or args.env)
    eval_envs = make_vec_env(EnvConfig(eecfg["env_id"], max_steps=eecfg["downstream_max_steps"],
                                       actions=eecfg.get("actions"), kwargs=eecfg.get("kwargs") or {}),
                             pcfg.num_envs, tuple(seeds["eval_layout_seeds"]), args.seed + 777,
                             SharedCounter(), False)
    n_iters = int(args.total_steps // (pcfg.num_envs * pcfg.n_steps))
    ppo = PPO(envs, agent, pcfg, args.device, total_iters=n_iters)
    run_dir = Path(args.out) / f"flat_{args.env}_s{args.seed}"
    log = Logger(run_dir, {"args": vars(args), "ppo": dataclasses.asdict(pcfg), "env": ecfg})
    t0 = time.time()
    for it in range(1, n_iters + 1):
        b = ppo.collect()
        pstats = ppo.update(b, b["ext_rewards"])
        eps = ppo.pop_episode_stats()
        row = None
        if (it % args.log_every == 0 or it == n_iters) and eps:
            rets = np.array([r for r, _ in eps])
            row = {"iter": it, "total_env_steps": counter.value,
                   "ep_return": float(rets.mean()), "success": float((rets > 0).mean()),
                   "ep_len": float(np.mean([l for _, l in eps])),
                   "sps": int(counter.value / (time.time() - t0)), **pstats}
        if args.eval_every and (it % args.eval_every == 0 or it == n_iters):
            res = evaluate(eval_envs, policy_act_fn(agent), args.eval_episodes, args.device)
            row = (row or {"iter": it, "total_env_steps": counter.value}) | res
        if row:
            log.log(counter.value, row)
            print(f"steps={counter.value} "
                  + (f"ret={row['ep_return']:.3f} succ={row['success']:.2f} len={row['ep_len']:.1f} "
                     f"ent={pstats['entropy']:.3f} sps={row['sps']} " if "success" in row else "")
                  + (f"EVAL succ={row['eval_success']:.2f} key={row['eval_key_rate']:.2f} door={row['eval_door_rate']:.2f}"
                      if "eval_success" in row else ""), flush=True)
    torch.save({"agent": agent.state_dict(), "global_env_steps": counter.value, "env": args.env,
                "n_skills": 0, "obs_shape": obs_shape, "n_actions": n_actions}, run_dir / "final.pt")
    log.close()


if __name__ == "__main__":
    main()
