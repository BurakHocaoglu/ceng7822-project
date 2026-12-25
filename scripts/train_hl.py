"""Train a high-level controller that picks frozen skills (call-and-return, SMDP PPO).

Each decision runs the chosen skill until the termination rule fires:
  --termination fixed --k 10     every skill runs 10 steps (capped by episode end)
  --termination intrinsic        stop when the skill learner says the skill is done
                                 (DIAYN: q(z|s) >= 0.9 twice; METRA: progress stalled),
                                 capped at --k-max steps (default: pretraining T)

Logged x-axis is high-level-phase env steps; `total_env_steps` adds the
pretraining steps stored in the skill checkpoint (RQ3 accounting). Evaluation
runs on EVAL layouts with a separate step counter.

Examples:
    python scripts/train_hl.py runs/pretrain_diayn_fourrooms_fixedstart_N4_s0/final.pt \
        --env fourrooms_fixedstart --termination fixed --k 10 --seed 0 --total-steps 1e6
    python scripts/train_hl.py runs/pretrain_diayn_fourrooms_fixedstart_N4_s0/final.pt \
        --termination intrinsic --seed 0
    # generalization, no training: random start instead of (4, 4)
    python scripts/train_hl.py <skills.pt> --eval-only runs/hl_.../final.pt --eval-env fourrooms
"""
from __future__ import annotations

import argparse
import dataclasses
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from skillcomp.envs.make_env import EnvConfig, make_env
from skillcomp.envs.wrappers import SharedCounter
from skillcomp.eval.evaluate import evaluate, policy_act_fn
from skillcomp.hl.option_env import SkillOptionEnv
from skillcomp.hl.termination import TerminationRule
from skillcomp.nets.heads import ActorCritic
from skillcomp.rl.ppo import PPO, PPOConfig
from skillcomp.skills.load import load_skills
from skillcomp.utils import config as C
from skillcomp.utils.logging import Logger


def make_option_vec_env(env_name, n, seed_range, rng_seed, counter, agent, learner, rule, gamma, device,
                        greedy_skills=False):
    ecfg = C.env_cfg(env_name)
    conf = EnvConfig(ecfg["env_id"], max_steps=ecfg["downstream_max_steps"],
                     actions=ecfg.get("actions"), kwargs=ecfg.get("kwargs") or {})
    lo, hi = seed_range

    def thunk(i):
        return lambda: SkillOptionEnv(make_env(conf, lo, hi, rng_seed * 1000 + i, counter, reward_free=False),
                                      agent, learner, rule, gamma, greedy_skills, device)

    return gym.vector.SyncVectorEnv([thunk(i) for i in range(n)],
                                    autoreset_mode=gym.vector.AutoresetMode.SAME_STEP), ecfg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("skills", help="skill checkpoint from pretrain.py (final.pt)")
    p.add_argument("--env", default=None, help="downstream env config (default: the skills' env)")
    p.add_argument("--termination", choices=["fixed", "intrinsic"], default="fixed")
    p.add_argument("--k", type=int, default=10, help="fixed option length")
    p.add_argument("--k-max", type=int, default=None, help="cap for every rule (default: pretrain T)")
    p.add_argument("--k-min", type=int, default=1, help="intrinsic: minimum option length")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-steps", type=float, default=1e6, help="env steps in this phase")
    p.add_argument("--eval-every", type=int, default=20, help="iterations")
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--eval-env", default=None, help="env config for evaluation (default: --env)")
    p.add_argument("--eval-only", default=None, help="path to a trained high-level final.pt; just evaluate")
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--out", default="runs")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = args.device
    skill_agent, learner, sck = load_skills(args.skills, dev)
    env_name = args.env or sck["env"]
    eval_env = args.eval_env or env_name
    k_max = args.k_max or C.env_cfg(sck["env"])["pretrain_T"]
    rule = TerminationRule(args.termination, args.k, k_max, args.k_min)
    if args.termination == "intrinsic" and sck["algo"] == "random":
        raise SystemExit("random skills have no intrinsic termination; use --termination fixed")
    pcfg = PPOConfig(**C.ppo_cfg(C.load_yaml("hl.yaml")))
    seeds = C.seeds()

    eval_envs, _ = make_option_vec_env(eval_env, pcfg.num_envs, tuple(seeds["eval_layout_seeds"]),
                                       args.seed + 777, SharedCounter(), skill_agent, learner, rule,
                                       pcfg.gamma, dev)
    obs_shape = eval_envs.single_observation_space.shape
    hl = ActorCritic(obs_shape, sck["n_skills"], 0).to(dev)

    if args.eval_only:
        hl.load_state_dict(torch.load(args.eval_only, weights_only=False, map_location=dev)["agent"])
        res = evaluate(eval_envs, policy_act_fn(hl), args.eval_episodes, dev)
        print(f"eval on {eval_env} (eval layouts): " + " ".join(f"{k}={v:.4g}" for k, v in res.items()))
        return

    counter = SharedCounter()
    envs, ecfg = make_option_vec_env(env_name, pcfg.num_envs, tuple(seeds["train_layout_seeds"]), args.seed,
                                     counter, skill_agent, learner, rule, pcfg.gamma, dev)
    ppo = PPO(envs, hl, pcfg, dev)
    pre_steps = int(sck.get("global_env_steps", 0))
    term_tag = f"fixed{args.k}" if args.termination == "fixed" else "intrinsic"
    sk_tag = Path(args.skills).parent.name.removeprefix("pretrain_")
    run_dir = Path(args.out) / f"hl_{sk_tag}_on_{env_name}_{term_tag}_s{args.seed}"
    log = Logger(run_dir, {"args": vars(args), "ppo": dataclasses.asdict(pcfg), "env": ecfg,
                           "rule": dataclasses.asdict(rule), "pretrain_steps": pre_steps})
    print(f"skills: {args.skills} ({sck['algo']}, N={sck['n_skills']}, pretrain steps {pre_steps})")
    print(f"logging to {run_dir}")

    t0, it, best = time.time(), 0, -1.0
    while counter.value < args.total_steps:
        it += 1
        b = ppo.collect()
        gammas = pcfg.gamma ** b["tau"]
        pstats = ppo.update(b, b["ext_rewards"], gammas)
        eps = ppo.pop_episode_stats()
        row = None
        if it % args.log_every == 0 and eps:
            rets = np.array([r for r, _ in eps])
            usage = torch.bincount(b["actions"].flatten(), minlength=sck["n_skills"]).float()
            usage = (usage / usage.sum()).tolist()
            row = {"iter": it, "total_env_steps": pre_steps + counter.value,
                   "train_success": float((rets > 0).mean()), "train_return": float(rets.mean()),
                   "decisions_per_ep": float(np.mean([l for _, l in eps])),
                   "mean_option_len": float(b["tau"].mean()),
                   **{f"use_skill{z}": u for z, u in enumerate(usage)},
                   "sps": int(counter.value / (time.time() - t0)), **pstats}
        if it % args.eval_every == 0:
            res = evaluate(eval_envs, policy_act_fn(hl), args.eval_episodes, dev)
            row = (row or {"iter": it, "total_env_steps": pre_steps + counter.value}) | res
            if res["eval_success"] >= best:
                best = res["eval_success"]
                torch.save({"agent": hl.state_dict(), "skills": args.skills, "rule": dataclasses.asdict(rule),
                            "env": env_name, "global_env_steps": counter.value}, run_dir / "best.pt")
        if row:
            log.log(counter.value, row)
            msg = (f"steps={counter.value} it={it} "
                   + (f"train_succ={row['train_success']:.2f} dec/ep={row['decisions_per_ep']:.1f} "
                      f"opt_len={row['mean_option_len']:.1f} ent={pstats['entropy']:.3f} sps={row['sps']} "
                      if "train_success" in row else "")
                   + (f"EVAL succ={row['eval_success']:.2f} key={row['eval_key_rate']:.2f} door={row['eval_door_rate']:.2f}"
                      if "eval_success" in row else ""))
            print(msg, flush=True)
    res = evaluate(eval_envs, policy_act_fn(hl), args.eval_episodes, dev)
    log.log(counter.value, {"iter": it, "total_env_steps": pre_steps + counter.value, **res})
    print("final eval: " + " ".join(f"{k}={v:.4g}" for k, v in res.items()))
    torch.save({"agent": hl.state_dict(), "skills": args.skills, "rule": dataclasses.asdict(rule),
                "env": env_name, "global_env_steps": counter.value}, run_dir / "final.pt")
    log.close()


if __name__ == "__main__":
    main()
