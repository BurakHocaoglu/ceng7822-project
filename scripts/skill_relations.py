"""Skill relations: can-follow and must-come-before (prerequisites), measured by rollouts.

For every evaluation layout, each skill B is run (a) alone from the start state and
(b) right after each skill A (A runs to termination, then B). Per run we record B's
own success and which task effects (key picked up, door opened, goal reached) were
GAINED while B ran, plus which effects already held when B started.

Outputs (in --out):
  relations.json   all matrices below, with sample counts
  relations.png    can-follow lift and, per effect, P(B gains effect | A first)
  relations.md     readable tables + the prerequisite verdicts

Definitions
  can-follow[A,B]      P(B succeeds | A ran first)          (needs a skill success signal)
  can-follow lift      can-follow[A,B] - P(B succeeds alone)
  gain_e[A,B]          P(B gains effect e | A ran first);  gain_e_alone[B] the same from the start
  prerequisite lift    gain_e[A,B] - gain_e_alone[B]: A enables B to produce e
  effect conditioning  P(B gains e | effect p already held at B's start) vs (p not held),
                       pooled over every run of B (alone, after A, and after A1 -> A2). This is the "must-come-before" test at
                       the level of EFFECTS ("needs the key"), so two skills that can both
                       fetch the key do not hide the prerequisite from each other.
  verdict              p must come before e for skill B when P(gain e | p) >= --min-with and
                       P(gain e | not p) <= --max-without, each with >= --min-n runs.

Examples:
    # sanity check: hand-written DoorKey skills only (should give key -> door -> goal)
    python scripts/skill_relations.py --scripted --env doorkey8 --out results/doorkey8/relations_scripted
    # learned skills, plus the scripted ones appended (can a learned skill stand in for get_key?)
    python scripts/skill_relations.py --skills runs/pretrain_diayn_doorkey8_N4_s0/final.pt --scripted
    # FourRooms can-follow (no object effects there, so only the can-follow part is informative)
    python scripts/skill_relations.py --skills runs/pretrain_diayn_fourrooms_fixedstart_N4_s0/final.pt
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from skillcomp.envs.make_env import EnvConfig, make_env
from skillcomp.envs.wrappers import SharedCounter
from skillcomp.hl.skill_runner import EFFECTS, LearnedSkills, ScriptedDoorKeySkills, effect_state
from skillcomp.hl.termination import TerminationRule
from skillcomp.skills.load import load_skills
from skillcomp.utils import config as C


def build_sets(args, device="cpu"):
    """Skill list [(runner, z)], names, env name. Rebuilt inside each worker."""
    sets, names = [], []
    env_name = args.env
    if args.skills:
        agent, learner, ck = load_skills(args.skills, device)
        env_name = env_name or ck["env"]
        kind = args.termination or ("fixed" if ck["algo"] == "random" else "intrinsic")
        k_max = C.env_cfg(ck["env"])["pretrain_T"]
        ls = LearnedSkills(agent, learner, TerminationRule(kind, args.k, k_max), device=device)
        sets += [(ls, z) for z in range(ls.n)]
        names += [f"{ck['algo']}:{nm}" for nm in ls.names]
    n_learned = len(sets)
    env_name = env_name or "doorkey8"
    ecfg = C.env_cfg(env_name)
    if args.scripted:
        if "DoorKey" not in ecfg["env_id"]:
            raise SystemExit("scripted skills are written for DoorKey")
        ss = ScriptedDoorKeySkills(k_max=ecfg["pretrain_T"] or 60, seed=args.seed)
        sets += [(ss, z) for z in range(ss.n)]
        names += [f"script:{nm}" for nm in ss.names]
    if hasattr(args, "_want_sets"):
        return sets, names, env_name, ecfg
    return names, env_name, n_learned


def count_relations(args, layouts):
    """Run every single, pair (and triple) on the given layouts; return count arrays."""
    torch.set_num_threads(1)        # batch-1 forwards: extra threads only add overhead
    torch.manual_seed(args.seed + layouts[0])
    args._want_sets = True
    sets, names, env_name, ecfg = build_sets(args)
    n = len(sets)
    # Long episode cap: a chain of skills must never be cut by truncation.
    conf = EnvConfig(ecfg["env_id"], max_steps=10_000, actions=ecfg.get("actions"), kwargs=ecfg.get("kwargs") or {})
    lo, hi = C.seeds()["eval_layout_seeds"]
    env = make_env(conf, lo, hi, args.seed, SharedCounter(), reward_free=False)
    succ_after = np.zeros((n, n)); succ_alone = np.zeros(n)
    gain_after = {e: np.zeros((n, n)) for e in EFFECTS}; gain_alone = {e: np.zeros(n) for e in EFFECTS}
    cnt_after = np.zeros((n, n)); cnt_alone = np.zeros(n)
    cond = np.zeros((n, len(EFFECTS), 2, len(EFFECTS), 2))   # [b, p, held, e] -> (gains, runs)

    def run_b(b, obs, info, goal_before):
        before = effect_state(info, goal_before)
        s, z = sets[b]
        res = s.run(env, obs, info, z)
        after = effect_state(res.info, goal_before or res.goal)
        gained = {e: (after[e] and not before[e]) for e in EFFECTS}
        for pi, pe in enumerate(EFFECTS):
            held = int(before[pe])
            for ei, e in enumerate(EFFECTS):
                cond[b, pi, held, ei] += (gained[e], 1)
        return res, gained

    for k, layout in enumerate(layouts):
        for b in range(n):
            obs, info = env.reset(seed=layout)
            res, gained = run_b(b, obs, info, False)
            succ_alone[b] += res.success; cnt_alone[b] += 1
            for e in EFFECTS:
                gain_alone[e][b] += gained[e]
        for a in range(n):
            for b in range(n):
                obs, info = env.reset(seed=layout)
                ra = sets[a][0].run(env, obs, info, sets[a][1])
                if ra.done:      # A finished the episode (e.g. reached the goal): B cannot run
                    break
                res, gained = run_b(b, ra.obs, ra.info, ra.goal)
                succ_after[a, b] += res.success; cnt_after[a, b] += 1
                for e in EFFECTS:
                    gain_after[e][a, b] += gained[e]
        if args.prefix_len >= 2:
            for a1 in range(n):
                for a2 in range(n):
                    for b in range(n):
                        obs, info = env.reset(seed=layout)
                        r1 = sets[a1][0].run(env, obs, info, sets[a1][1])
                        if r1.done:
                            break
                        r2 = sets[a2][0].run(env, r1.obs, r1.info, sets[a2][1])
                        if r2.done:
                            break
                        run_b(b, r2.obs, r2.info, r1.goal or r2.goal)
        if layouts[0] == lo and (k + 1) % 5 == 0:
            print(f"  worker 0: {k + 1}/{len(layouts)} layouts", flush=True)
    out = {"succ_after": succ_after, "succ_alone": succ_alone, "cnt_after": cnt_after,
           "cnt_alone": cnt_alone, "cond": cond, "has_succ": np.array([s.has_success for s, _ in sets], float)}
    out.update({"gain_after_" + e: gain_after[e] for e in EFFECTS})
    out.update({"gain_alone_" + e: gain_alone[e] for e in EFFECTS})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skills", default=None, help="skill checkpoint (pretrain.py final.pt)")
    p.add_argument("--scripted", action="store_true", help="add the hand-written DoorKey skills")
    p.add_argument("--env", default=None, help="env config (default: the skills' env, else doorkey8)")
    p.add_argument("--termination", choices=["fixed", "intrinsic"], default=None,
                   help="for learned skills (default: intrinsic, fixed for random skills)")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--prefix-len", type=int, default=2, choices=[1, 2],
                   help="2 also runs every A1 -> A2 -> B triple (feeds only the effect conditioning), "
                        "so chains like key -> door -> goal show up; costs n^3 runs per layout")
    p.add_argument("--episodes", type=int, default=60, help="eval layouts; every cell gets this many runs")
    p.add_argument("--min-with", type=float, default=0.2)
    p.add_argument("--max-without", type=float, default=0.02)
    p.add_argument("--min-n", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                   help="parallel processes over layouts (CPU)")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if not args.skills and not args.scripted:
        raise SystemExit("give --skills and/or --scripted")

    names, env_name, n_learned = build_sets(args)
    n = len(names)
    lo, hi = C.seeds()["eval_layout_seeds"]
    layouts = list(range(lo, lo + args.episodes))
    workers = max(1, min(args.workers, len(layouts)))
    print(f"{n} skills, {len(layouts)} layouts, {workers} worker(s), prefix length {args.prefix_len}", flush=True)
    chunks = [layouts[i::workers] for i in range(workers)]
    if workers == 1:
        parts = [count_relations(args, chunks[0])]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            parts = pool.starmap(count_relations, [(args, c) for c in chunks])
    acc = {k: sum(pt[k] for pt in parts) for k in parts[0]}
    succ_after, succ_alone, cnt_after, cnt_alone, cond = (acc[k] for k in
        ("succ_after", "succ_alone", "cnt_after", "cnt_alone", "cond"))
    gain_after = {e: acc["gain_after_" + e] for e in EFFECTS}
    gain_alone = {e: acc["gain_alone_" + e] for e in EFFECTS}
    has_succ = np.array(parts[0]["has_succ"]).astype(bool)

    div = lambda x, c: np.divide(x, c, out=np.full_like(x, np.nan, dtype=float), where=c > 0)
    cf = div(succ_after, cnt_after); cf0 = div(succ_alone, cnt_alone)
    G = {e: div(gain_after[e], cnt_after) for e in EFFECTS}
    G0 = {e: div(gain_alone[e], cnt_alone) for e in EFFECTS}

    verdicts = []
    cond_out = {}
    for b in range(n):
        cond_out[names[b]] = {}
        for pi, pe in enumerate(EFFECTS):
            for ei, e in enumerate(EFFECTS):
                if pe == e:
                    continue
                (gw, nw), (go, no) = cond[b, pi, 1, ei], cond[b, pi, 0, ei]
                pw = gw / nw if nw else float("nan"); po = go / no if no else float("nan")
                cond_out[names[b]][f"{e}|{pe}"] = {"with": pw, "n_with": int(nw), "without": po, "n_without": int(no)}
                if nw >= args.min_n and no >= args.min_n and pw >= args.min_with and po <= args.max_without:
                    verdicts.append((names[b], pe, e, pw, po, int(nw), int(no)))

    out = Path(args.out or ("results/" + env_name + "/relations_" + (Path(args.skills).parent.name if args.skills else "scripted")))
    out.mkdir(parents=True, exist_ok=True)
    tolist = lambda m: np.where(np.isnan(m), None, np.round(m, 4)).tolist()
    (out / "relations.json").write_text(json.dumps({
        "skills": names, "env": env_name, "episodes": args.episodes,
        "can_follow": tolist(cf), "can_follow_alone": tolist(cf0), "has_success": has_succ.tolist(),
        "gain_after": {e: tolist(G[e]) for e in EFFECTS}, "gain_alone": {e: tolist(G0[e]) for e in EFFECTS},
        "runs_after": cnt_after.astype(int).tolist(), "conditional": cond_out,
        "verdicts": [dict(zip(["skill", "prerequisite", "effect", "p_with", "p_without", "n_with", "n_without"], v))
                     for v in verdicts]}, indent=1))

    # Markdown summary
    L = [f"# Skill relations on {env_name} ({args.episodes} eval layouts)", ""]
    if has_succ.any():
        L += ["## Can-follow: P(B succeeds | A first) - P(B succeeds alone)", "",
              "| A \\ B | " + " | ".join(names) + " |", "|" + " --- |" * (n + 1)]
        for a in range(n):
            L.append(f"| {names[a]} | " + " | ".join("-" if not has_succ[b] or np.isnan(cf[a, b])
                                                   else f"{cf[a, b] - cf0[b]:+.2f}" for b in range(n)) + " |")
        L += ["| alone | " + " | ".join("-" if not has_succ[b] else f"{cf0[b]:.2f}" for b in range(n)) + " |", ""]
    for e in EFFECTS:
        if np.nanmax(np.r_[G[e].ravel(), G0[e]]) <= 0:
            continue
        L += [f"## P(B gains '{e}' | A first)", "", "| A \\ B | " + " | ".join(names) + " |", "|" + " --- |" * (n + 1)]
        for a in range(n):
            L.append(f"| {names[a]} | " + " | ".join("-" if np.isnan(G[e][a, b]) else f"{G[e][a, b]:.2f}" for b in range(n)) + " |")
        L += ["| alone | " + " | ".join(f"{G0[e][b]:.2f}" for b in range(n)) + " |", ""]
    L += ["## Must-come-before verdicts (effect level)", ""]
    L += [f"- **{s}**: '{pe}' must come before '{e}' (P = {pw:.2f} with, {po:.2f} without; n = {nw}, {no})"
          for s, pe, e, pw, po, nw, no in verdicts] or ["- none at the current thresholds"]
    (out / "relations.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # Figure
    panels = ([("can-follow lift", np.where(has_succ[None, :], cf - cf0[None, :], np.nan), -1, 1, "RdBu")]
              if has_succ.any() else [])
    panels += [(f"P(B gains {e} | A first)", G[e], 0, 1, "Blues") for e in EFFECTS
               if np.nanmax(np.r_[G[e].ravel(), G0[e]]) > 0]
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels) + 0.5, 3.6), squeeze=False)
        for ax, (title, M, vmin, vmax, cmap) in zip(axes[0], panels):
            im = ax.imshow(M, vmin=vmin, vmax=vmax, cmap=cmap)
            ax.set_xticks(range(n), names, rotation=60, ha="right", fontsize=7)
            ax.set_yticks(range(n), names, fontsize=7)
            ax.set_xlabel("B (runs second)"); ax.set_ylabel("A (runs first)"); ax.set_title(title, fontsize=9)
            for i in range(n):
                for j in range(n):
                    if not np.isnan(M[i, j]):
                        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6,
                                color="white" if abs(M[i, j]) > 0.6 else "black")
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out / "relations.png", dpi=130)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
