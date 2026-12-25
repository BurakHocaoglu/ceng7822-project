"""Record rollouts of a trained agent as annotated GIFs (evaluation layouts only).

Works with:
  * flat PPO checkpoints (train_flat.py): the agent solving the task;
  * skill checkpoints (pretrain.py): one skill (--skill z) or every skill
    side by side (--all-skills), reward-free by default, or on the real task
    with --task (goal kept, episode ends when it is reached).

Each frame shows the full grid, the path so far, and a header with episode,
step, action, reward, return and skill. The last frame of each episode is held
and labelled SUCCESS or TIMEOUT. A summary table is printed at the end.

Examples:
    python scripts/visualize_rollout.py runs/flat_fourrooms_s0/final.pt --episodes 3
    python scripts/visualize_rollout.py runs/pretrain_metra_fourrooms_N4_s0/final.pt --all-skills
    python scripts/visualize_rollout.py runs/pretrain_diayn_fourrooms_N4_s0/final.pt --skill 2 --task --greedy
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from minigrid.core.actions import Actions
from PIL import Image, ImageDraw, ImageFont

from skillcomp.envs.make_env import EnvConfig, make_env
from skillcomp.envs.wrappers import SharedCounter
from skillcomp.nets.heads import ActorCritic
from skillcomp.utils import config as C

ACTION_NAMES = [a.name for a in Actions]
# Colour-blind-safe palette for skill trails (Okabe-Ito).
SKILL_COLOURS = [(230, 159, 0), (86, 180, 233), (0, 158, 115), (240, 228, 66),
                 (0, 114, 178), (213, 94, 0), (204, 121, 167), (255, 255, 255)]
HEADER = 34  # two text lines


def load_policy(ck_path: str, env_override: str | None):
    ck = torch.load(ck_path, weights_only=False, map_location="cpu")
    n_skills = int(ck.get("n_skills", 0) or 0)
    env_name = env_override or ck.get("env")
    if env_name is None:
        raise SystemExit("This checkpoint does not record its env; pass --env (e.g. --env fourrooms).")
    return ck, n_skills, env_name


def build_env(env_name: str, skill_mode: bool, task: bool, max_steps: int | None, rng_seed: int):
    ecfg = C.env_cfg(env_name)
    reward_free = skill_mode and not task
    if max_steps is None:
        max_steps = ecfg["pretrain_T"] if reward_free else ecfg["downstream_max_steps"]
    lo, hi = C.seeds()["eval_layout_seeds"]
    env = make_env(EnvConfig(ecfg["env_id"], max_steps=max_steps, actions=ecfg.get("actions"), kwargs=ecfg.get("kwargs") or {}), lo, hi, rng_seed,
                   SharedCounter(), reward_free=reward_free)
    return env


def frame(env, path, colour, tile, header_text, footer_text=None):
    img = env.unwrapped.get_frame(highlight=False, tile_size=tile)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    r = max(2, tile // 6)
    # colour: one RGB tuple for the whole trail, or a list with one colour per path point
    cols = colour if isinstance(colour, list) else [colour] * len(path)
    for (x, y), c in zip(path[:-1], cols[:-1]):
        cx, cy = x * tile + tile // 2, y * tile + tile // 2
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c)
    canvas = Image.new("RGB", (im.width, im.height + HEADER), (20, 20, 20))
    canvas.paste(im, (0, HEADER))
    d = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for k, line in enumerate(header_text.split("\n")):
        d.text((4, 4 + 14 * k), line, fill=(235, 235, 235), font=font)
    if footer_text:
        w = d.textlength(footer_text, font=font)
        x0 = (canvas.width - w) / 2
        d.rectangle([x0 - 8, canvas.height / 2 - 12, x0 + w + 8, canvas.height / 2 + 12], fill=(0, 0, 0))
        d.text((x0, canvas.height / 2 - 6), footer_text,
               fill=(0, 220, 120) if footer_text.startswith("SUCCESS") else (255, 120, 80), font=font)
    return canvas


@torch.no_grad()
def run_episode(env, agent, skill, greedy, tile, ep_idx, hold):
    obs, info = env.reset()
    layout = env.get_wrapper_attr("last_layout_seed")
    path = [tuple(int(v) for v in info["agent_pos"])]
    colour = SKILL_COLOURS[(skill or 0) % len(SKILL_COLOURS)] if skill is not None else (255, 80, 80)
    sk_txt = f" | skill {skill}" if skill is not None else ""
    frames = [frame(env, path, colour, tile, f"ep {ep_idx} | step 0{sk_txt}\nlayout {layout}")]
    ret, t, success = 0.0, 0, False
    sk = torch.tensor([skill]) if skill is not None else None
    while True:
        o = torch.as_tensor(obs)[None]
        logits = agent.pi(agent._features(o, sk))
        a = int(logits.argmax(-1)) if greedy else int(torch.distributions.Categorical(logits=logits).sample())
        try:
            a_name = ACTION_NAMES[env.get_wrapper_attr("action_map")[a]]
        except AttributeError:
            a_name = ACTION_NAMES[a]
        obs, r, term, trunc, info = env.step(a)
        t += 1
        ret += float(r)
        path.append(tuple(int(v) for v in info["agent_pos"]))
        success = success or bool(term and r > 0)
        hdr = f"ep {ep_idx} | step {t}{sk_txt}\n{a_name} | r {r:.2f} | R {ret:.2f}"
        frames.append(frame(env, path, colour, tile, hdr))
        if term or trunc:
            label = f"SUCCESS in {t} steps" if success else ("TIMEOUT" if trunc else "ENDED")
            frames += [frame(env, path, colour, tile, hdr, label)] * hold
            return frames, {"episode": ep_idx, "skill": skill, "layout_seed": layout, "steps": t,
                            "return": ret, "success": success,
                            "end_pos": path[-1], "cells_visited": len(set(path))}


def montage(columns: list[list[Image.Image]], gap=4):
    """Side-by-side frames, shorter columns padded with their last frame."""
    n = max(len(c) for c in columns)
    w, h = columns[0][0].size
    out = []
    for i in range(n):
        im = Image.new("RGB", (len(columns) * (w + gap) - gap, h), (0, 0, 0))
        for j, col in enumerate(columns):
            im.paste(col[min(i, len(col) - 1)], (j * (w + gap), 0))
        out.append(im)
    return out


def save_gif(frames, path: Path, fps: int):
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0,
                   optimize=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpt")
    p.add_argument("--env", default=None, help="env config name; read from the checkpoint if stored")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--skill", type=int, default=None, help="skill checkpoints: which skill to run")
    p.add_argument("--all-skills", action="store_true", help="skill checkpoints: every skill, side by side")
    p.add_argument("--task", action="store_true", help="skill checkpoints: keep the goal and the reward")
    p.add_argument("--greedy", action="store_true", help="argmax actions instead of sampling")
    p.add_argument("--max-steps", type=int, default=None, help="override episode length")
    p.add_argument("--tile", type=int, default=24, help="pixels per grid cell")
    p.add_argument("--fps", type=int, default=6)
    p.add_argument("--hold", type=int, default=8, help="frames to hold the final frame")
    p.add_argument("--seed", type=int, default=0, help="picks which eval layouts are drawn")
    p.add_argument("--out", default=None, help="output dir (default: <ckpt dir>/rollouts)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    ck, n_skills, env_name = load_policy(args.ckpt, args.env)
    skill_mode = n_skills > 0
    if skill_mode and args.skill is None and not args.all_skills:
        args.all_skills = True
    if not skill_mode and (args.skill is not None or args.all_skills or args.task):
        print("note: flat checkpoint; --skill/--all-skills/--task ignored")

    out = Path(args.out) if args.out else Path(args.ckpt).parent / "rollouts"
    out.mkdir(parents=True, exist_ok=True)

    probe = build_env(env_name, skill_mode, args.task, args.max_steps, args.seed)
    obs_shape = ck.get("obs_shape", probe.observation_space.shape)
    n_actions = ck.get("n_actions", probe.action_space.n)
    agent = ActorCritic(obs_shape, n_actions, n_skills)
    agent.load_state_dict(ck["agent"])
    agent.eval()

    skills = (list(range(n_skills)) if args.all_skills else [args.skill]) if skill_mode else [None]
    tag = Path(args.ckpt).parent.name
    mode = "task" if (args.task or not skill_mode) else "rewardfree"
    rows = []
    for ep in range(args.episodes):
        cols = []
        for z in skills:
            # Same layout for every skill in an episode: reseed the env's layout RNG.
            env = build_env(env_name, skill_mode, args.task, args.max_steps, args.seed * 1000 + ep)
            frames, row = run_episode(env, agent, z, args.greedy, args.tile, ep, args.hold)
            cols.append(frames)
            rows.append(row)
            env.close()
        frames = montage(cols) if len(cols) > 1 else cols[0]
        name = f"{tag}_{mode}_ep{ep}" + (f"_skill{skills[0]}" if len(skills) == 1 and skills[0] is not None else "")
        save_gif(frames, out / f"{name}.gif", args.fps)
        print(f"saved {out / (name + '.gif')}  ({len(frames)} frames)")

    print("\nepisode  skill  layout   steps  return  success  end_pos   cells")
    for r in rows:
        print(f"{r['episode']:>7}  {str(r['skill']):>5}  {r['layout_seed']:>6}  {r['steps']:>6}  "
              f"{r['return']:>6.2f}  {str(r['success']):>7}  {str(r['end_pos']):>8}  {r['cells_visited']:>5}")
    if mode == "task":
        print(f"\nsuccess rate: {np.mean([r['success'] for r in rows]):.2f} over {len(rows)} episodes")


if __name__ == "__main__":
    main()
