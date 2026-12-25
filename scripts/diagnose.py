"""Phase B diagnostic: three-level JS divergence between frozen skills.

For each checkpoint, roll out every skill for --episodes reward-free episodes on
EVALUATION layouts, build terminal / visitation / action histograms, and write
    <out>/<run>/histograms.npz    per-episode counts (for the permutation null)
    <out>/<run>/summary.json      matrices, noise floors, effective counts, threshold curves
    <out>/<run>/heatmaps.png      the three JSD matrices side by side
    <out>/<run>/profiles.png      per-skill terminal / visitation maps and action mix
With several checkpoints it also writes the side-by-side comparison figures
    <out>/compare_heatmaps.png    one row per run, one column per level
    <out>/compare_thresholds.png  effective count vs threshold, one panel per run
    <out>/compare_summary.csv

Examples:
    python scripts/diagnose.py runs/pretrain_diayn_fourrooms_N4_s0/final.pt --episodes 500
    python scripts/diagnose.py runs/pretrain_{diayn,random}_fourrooms_N4_s0/final.pt \
        --labels "DIAYN s0" "random" --out diagnostics/week2
    python scripts/diagnose.py ... --reuse      # re-plot from saved histograms, no rollouts
"""
from __future__ import annotations

import argparse
import re
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from skillcomp.envs.make_env import EnvConfig, make_vec_env
from skillcomp.envs.wrappers import SharedCounter
from skillcomp.eval.diagnostics import LEVELS, SkillHistograms, collect_histograms, drop_direction, summarize
from skillcomp.nets.heads import ActorCritic
from skillcomp.utils import config as C

# One-hue sequential ramp (light -> dark blue) and categorical slots for the levels.
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
LEVEL_COLOURS = {"terminal": "#257de0", "visitation": "#f47230", "actions": "#00b894"}
LEVEL_TITLES = {"terminal": "Terminal state (x, y, dir)", "visitation": "State visitation (x, y, dir)",
                "actions": "Action frequency"}
TEXT, TEXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT})


def rollout(ckpt_path: str, episodes: int, greedy: bool, num_envs: int, rng_seed: int) -> tuple[SkillHistograms, dict]:
    ck = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    ecfg = C.env_cfg(ck["env"])
    N = ck["n_skills"]
    agent = ActorCritic(ck["obs_shape"], ck["n_actions"], N)
    agent.load_state_dict(ck["agent"])
    agent.eval()
    envs = make_vec_env(
        EnvConfig(ecfg["env_id"], max_steps=ecfg["pretrain_T"], actions=ecfg.get("actions"), kwargs=ecfg.get("kwargs") or {}),
        num_envs, tuple(C.seeds()["eval_layout_seeds"]), rng_seed, SharedCounter(), True)
    h = collect_histograms(agent, envs, N, episodes, greedy)
    envs.close()
    meta = {"ckpt": str(ckpt_path), "algo": ck.get("algo"), "env": ck["env"], "env_id": ecfg["env_id"],
            "pretrain_T": ecfg["pretrain_T"], "actions": ecfg.get("actions"),
            "pretrain_env_steps": ck.get("global_env_steps"), "greedy": greedy, "rng_seed": rng_seed}
    return h, meta


def draw_matrix(ax, D, title, sig):
    n = D.shape[0]
    im = ax.imshow(D, cmap=BLUES, vmin=0.0, vmax=1.0)
    for i in range(n):
        for j in range(n):
            if i != j and n <= 16:
                ax.text(j, i, f"{D[i, j]:.2f}" + ("" if sig[i][j] or n > 4 else "\nn.s."), ha="center",
                        va="center", fontsize=8 if n <= 4 else 5.5,
                        color="#ffffff" if D[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xlabel("skill"); ax.set_ylabel("skill")
    ax.set_title(title, fontsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def level_title(s, lvl):
    L = s["levels"][lvl]
    return (f"{LEVEL_TITLES[lvl]}\nmean {L['mean_corrected']:.2f} bits (raw {L['mean_raw']:.2f})\n"
            f"effective skills {L['effective_count']}/{s['n_skills']} (raw {L['effective_count_raw']})")


def heatmap_figure(summaries, labels, path, threshold):
    rows = len(summaries)
    fig, axes = plt.subplots(rows, 3, figsize=(11.5, 3.9 * rows), squeeze=False)
    for r, (s, lab) in enumerate(zip(summaries, labels)):
        for c, lvl in enumerate(LEVELS):
            L = s["levels"][lvl]
            im = draw_matrix(axes[r, c], np.array(L["corrected"]), level_title(s, lvl), L["significant"])
        axes[r, 0].annotate(lab, xy=(-0.42, 0.5), xycoords="axes fraction", rotation=90, ha="center",
                            va="center", fontsize=10, fontweight="bold", color=TEXT)
    top = 1.0 - 1.15 / (3.9 * rows)
    fig.subplots_adjust(top=top, hspace=0.75, right=0.88)
    cax = fig.add_axes([0.91, top - 0.6 * (top - 0.1) / max(1, rows) ** 0.3, 0.015, 0.6 * (top - 0.1) / max(1, rows) ** 0.3])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("JS divergence minus permutation-null mean (bits)", color=TEXT2)
    cb.outline.set_visible(False)
    fig.suptitle(f"Pairwise JS divergence between skills · effective count at {threshold} bits, "
                 f"average linkage · {summaries[0]['episodes_per_skill']} eval episodes per skill · "
                 f"n.s. = not above the null's 95th percentile (marked for N <= 4)",
                 fontsize=10, color=TEXT, x=0.45, y=1.0 - 0.25 / (3.9 * rows))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def short_label(lab: str) -> str:
    """'pretrain_diayn_fourrooms_fixedstart_N4_s0' -> 'DIAYN N4 s0'; other labels unchanged."""
    m = re.match(r"(?:pretrain_)?(diayn|metra|random)(?:_gain[\d.]+)?_.*_N(\d+)_s(\d+)$", lab)
    if not m:
        return lab
    algo, n, seed = m.groups()
    return f"{ {'diayn': 'DIAYN', 'metra': 'METRA', 'random': 'random'}[algo]} N{n} s{seed}"


def threshold_figure(summaries, labels, path, threshold, cols=None):
    """Grid of panels (default: as square as possible, e.g. 9 runs -> 3x3), shared axes."""
    n = len(summaries)
    cols = cols or int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.7 * rows), squeeze=False,
                             sharex=True, sharey=True)
    nmax = max(s["n_skills"] for s in summaries)
    for i, (s, lab) in enumerate(zip(summaries, labels)):
        ax = axes[i // cols, i % cols]
        t = np.array(s["thresholds"])
        for k, lvl in enumerate(LEVELS):
            # Small vertical offsets keep coincident step lines visible.
            y = np.array(s["levels"][lvl]["curve"]) + (k - 1) * 0.06
            ax.step(t, y, where="post", lw=2, color=LEVEL_COLOURS[lvl], label=f"{lvl}")
            yr = np.array(s["levels"][lvl]["curve_raw"]) + (k - 1) * 0.06
            ax.step(t, yr, where="post", lw=1, ls=":", color=LEVEL_COLOURS[lvl])
        ax.axvline(threshold, color="#9c9c9c", lw=1, ls="--")
        ax.set_title(short_label(lab), fontsize=10)
        ax.set_xlim(0, 1); ax.set_ylim(0.5, nmax + 0.5)
        ax.set_yticks(range(1, nmax + 1))
        ax.grid(axis="y", color="#ececec", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if i // cols == rows - 1 or i + cols >= n:
            ax.set_xlabel("threshold (bits)")
            ax.tick_params(labelbottom=True)
        if i % cols == 0:
            ax.set_ylabel("effective skill count")
    for j in range(n, rows * cols):
        axes[j // cols, j % cols].axis("off")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(LEVELS), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Effective skill count vs threshold\n(solid: null-corrected, dotted: raw JSD, dashed: fixed threshold)",
                 fontsize=10, color=TEXT)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def profile_figure(h: SkillHistograms, action_names, label, path):
    N = h.n_skills
    term, visit = drop_direction(h.terminal.sum(1)), drop_direction(h.visitation.sum(1))
    actions = h.actions.sum(1)
    fig, axes = plt.subplots(N, 3, figsize=(7.5, 2.3 * N), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for z in range(N):
        a0, a1, a2 = axes[z]
        a0.imshow(term[z].T / h.episodes, cmap=BLUES, vmin=0)
        a1.imshow(np.log1p(visit[z].T), cmap=BLUES, vmin=0)
        for a in (a0, a1):
            a.set_xticks([]); a.set_yticks([])
        a0.set_ylabel(f"skill {z}", color=TEXT, fontsize=9)
        frac = actions[z] / actions[z].sum()
        a2.barh(range(len(frac)), frac, color="#257de0", height=0.6)
        for i, f in enumerate(frac):
            a2.text(f + 0.02, i, f"{f:.2f}", va="center", fontsize=8, color=TEXT)
        a2.set_yticks(range(len(frac)), action_names); a2.set_xlim(0, 1.15); a2.invert_yaxis()
        for sp in ("top", "right"):
            a2.spines[sp].set_visible(False)
        if z == 0:
            a0.set_title("terminal cell", fontsize=9); a1.set_title("visits (log)", fontsize=9)
            a2.set_title("action share", fontsize=9)
    fig.suptitle(label, fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--labels", nargs="+", help="one per checkpoint (default: run dir name)")
    p.add_argument("--episodes", type=int, default=500, help="per skill")
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--threshold", type=float, default=0.1, help="bits; fixed BEFORE looking at results")
    p.add_argument("--method", default="average", help="scipy linkage method")
    p.add_argument("--n-perm", type=int, default=50, help="permutations for the finite-sample null")
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--rng-seed", type=int, default=123)
    p.add_argument("--out", default="diagnostics")
    p.add_argument("--reuse", action="store_true", help="load saved histograms instead of rolling out")
    p.add_argument("--cols", type=int, default=None, help="threshold figure columns (default: square grid)")
    args = p.parse_args()

    labels = args.labels or [Path(c).parent.name for c in args.ckpts]
    assert len(labels) == len(args.ckpts)
    out = Path(args.out)
    thresholds = np.round(np.linspace(0, 1, 201), 4)
    summaries = []
    for ck_path, lab in zip(args.ckpts, labels):
        d = out / Path(ck_path).parent.name
        d.mkdir(parents=True, exist_ok=True)
        if args.reuse and (d / "histograms.npz").exists():
            h = SkillHistograms.load(d / "histograms.npz")
            meta = json.loads((d / "summary.json").read_text())["meta"]
        else:
            h, meta = rollout(ck_path, args.episodes, args.greedy, args.num_envs, args.rng_seed)
            h.save(d / "histograms.npz")
        s = summarize(h, args.threshold, thresholds, args.method, args.n_perm)
        s["meta"], s["label"] = meta, lab
        (d / "summary.json").write_text(json.dumps(s, indent=1))
        heatmap_figure([s], [lab], d / "heatmaps.png", args.threshold)
        names = ["left", "right", "forward", "pickup", "drop", "toggle", "done"]
        acts = meta.get("actions") or list(range(7))
        profile_figure(h, [names[a] for a in acts], lab, d / "profiles.png")
        summaries.append(s)
        print(f"{lab}: " + "  ".join(
            f"{lvl} raw={s['levels'][lvl]['mean_raw']:.3f} null={s['levels'][lvl]['mean_null']:.3f} "
            f"corr={s['levels'][lvl]['mean_corrected']:.3f} eff={s['levels'][lvl]['effective_count']}"
            f"(raw {s['levels'][lvl]['effective_count_raw']})" for lvl in LEVELS), flush=True)
        ev = s.get("events")
        if ev and (max(ev["key_picked"]) > 0 or max(ev["door_opened"]) > 0 or "DoorKey" in meta.get("env_id", "")):
            print("    per skill: key picked " + " ".join(f"{x:.2f}" for x in ev["key_picked"])
                  + " | door opened " + " ".join(f"{x:.2f}" for x in ev["door_opened"]), flush=True)

    if len(summaries) > 1:
        heatmap_figure(summaries, labels, out / "compare_heatmaps.png", args.threshold)
        threshold_figure(summaries, labels, out / "compare_thresholds.png", args.threshold, args.cols)
        with open(out / "compare_summary.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run", "level", "mean_jsd_raw", "mean_null", "mean_jsd_corrected", "frac_pairs_significant",
                        f"effective_at_{args.threshold}", f"effective_raw_at_{args.threshold}"])
            for s in summaries:
                for lvl in LEVELS:
                    L = s["levels"][lvl]
                    w.writerow([s["label"], lvl, f"{L['mean_raw']:.4f}", f"{L['mean_null']:.4f}",
                                f"{L['mean_corrected']:.4f}", f"{L['frac_pairs_significant']:.2f}",
                                L["effective_count"], L["effective_count_raw"]])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
