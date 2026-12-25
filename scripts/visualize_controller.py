"""GIFs of a trained high-level controller solving the task with frozen skills.

The trail is coloured by the skill that produced each step, the header shows the
decision number, the active skill and the primitive action, and a summary table
lists the skill sequence of every episode (e.g. "z2(10) z0(10) z3(7)").

Examples:
    python scripts/visualize_controller.py runs/hl_diayn_doorkey8_N4_s0_on_doorkey8_intrinsic_s0/final.pt --episodes 3
    python scripts/visualize_controller.py runs/hl_.../best.pt --greedy --skills-ckpt runs/pretrain_.../final.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from skillcomp.envs.make_env import EnvConfig, make_env
from skillcomp.envs.wrappers import SharedCounter
from skillcomp.hl.option_env import mask_goal
from skillcomp.hl.termination import TerminationRule
from skillcomp.nets.heads import ActorCritic
from skillcomp.skills.load import load_skills
from skillcomp.utils import config as C
from visualize_rollout import ACTION_NAMES, SKILL_COLOURS, frame, save_gif


@torch.no_grad()
def run_episode(env, hl, skill_agent, learner, rule, greedy, tile, ep, hold):
    obs, info = env.reset()
    layout = env.get_wrapper_attr("last_layout_seed")
    try:
        amap = list(env.get_wrapper_attr("action_map"))
    except AttributeError:
        amap = list(range(7))
    path, cols = [tuple(int(v) for v in info["agent_pos"])], [(200, 200, 200)]
    frames = [frame(env, path, cols, tile, f"ep {ep} | step 0\nlayout {layout}")]
    seq, t, ret, dec, success = [], 0, 0.0, 0, False
    pick = lambda logits: int(logits.argmax(-1)) if greedy else int(torch.distributions.Categorical(logits=logits).sample())
    while True:
        z = pick(hl.pi(hl._features(torch.as_tensor(obs)[None], None)))
        dec += 1
        zt = torch.tensor([z])
        hist = [torch.as_tensor(mask_goal(obs))[None]]
        k = 0
        while True:
            a = pick(skill_agent.pi(skill_agent._features(hist[-1], zt)))
            obs, r, term, trunc, info = env.step(a)
            t += 1; k += 1; ret += float(r)
            success |= bool(term and r > 0)
            path.append(tuple(int(v) for v in info["agent_pos"]))
            cols.append(SKILL_COLOURS[z % len(SKILL_COLOURS)])
            hdr = f"ep {ep} | step {t} | decision {dec}: skill {z}\n{ACTION_NAMES[amap[a]]} | R {ret:.2f}"
            frames.append(frame(env, path, cols, tile, hdr))
            if term or trunc:
                break
            hist.append(torch.as_tensor(mask_goal(obs))[None])
            if rule.done(k, hist, zt, learner):
                break
        seq.append(f"z{z}({k})")
        if term or trunc:
            label = f"SUCCESS in {t} steps" if success else "TIMEOUT"
            frames += [frame(env, path, cols, tile, hdr, label)] * hold
            return frames, {"episode": ep, "layout": layout, "steps": t, "decisions": dec, "success": success,
                            "key": bool(info["ep_key_picked"]), "door": bool(info["ep_door_opened"]),
                            "sequence": " ".join(seq)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpt", help="high-level final.pt or best.pt from train_hl.py")
    p.add_argument("--skills-ckpt", default=None, help="override the skill checkpoint path stored in ckpt")
    p.add_argument("--env", default=None, help="env config (default: the one it was trained on)")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--greedy", action="store_true", help="argmax for both levels")
    p.add_argument("--tile", type=int, default=24)
    p.add_argument("--fps", type=int, default=6)
    p.add_argument("--hold", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    ck = torch.load(args.ckpt, weights_only=False, map_location="cpu")
    skill_agent, learner, sck = load_skills(args.skills_ckpt or ck["skills"])
    rule = TerminationRule(**ck["rule"])
    env_name = args.env or ck["env"]
    ecfg = C.env_cfg(env_name)
    lo, hi = C.seeds()["eval_layout_seeds"]
    env = make_env(EnvConfig(ecfg["env_id"], max_steps=ecfg["downstream_max_steps"], actions=ecfg.get("actions"),
                             kwargs=ecfg.get("kwargs") or {}), lo, hi, args.seed, SharedCounter(), reward_free=False)
    hl = ActorCritic(env.observation_space.shape, sck["n_skills"], 0)
    hl.load_state_dict(ck["agent"])
    hl.eval()
    out = Path(args.out) if args.out else Path(args.ckpt).parent / "rollouts"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ep in range(args.episodes):
        frames, row = run_episode(env, hl, skill_agent, learner, rule, args.greedy, args.tile, ep, args.hold)
        name = f"{Path(args.ckpt).parent.name}_ep{ep}.gif"
        save_gif(frames, out / name, args.fps)
        rows.append(row)
        print(f"saved {out / name}")
    print("\nep  layout  steps  dec  success  key   door  skill sequence (steps)")
    for r in rows:
        print(f"{r['episode']:>2}  {r['layout']:>6}  {r['steps']:>5}  {r['decisions']:>3}  {str(r['success']):>7}  "
              f"{str(r['key']):>5} {str(r['door']):>5}  {r['sequence']}")
    print(f"\nsuccess {np.mean([r['success'] for r in rows]):.2f} over {len(rows)} episodes")


if __name__ == "__main__":
    main()
