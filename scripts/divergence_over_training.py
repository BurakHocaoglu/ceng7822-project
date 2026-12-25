"""Three-level divergence across pretraining checkpoints of one run.

Does terminal-state divergence appear before (or without) action divergence?
Give the run's intermediate checkpoints (any order; sorted by their global_env_steps).

Example:
    python scripts/divergence_over_training.py runs/pretrain_diayn_fourrooms_N4_s0/snaps/*.pt \
        runs/pretrain_diayn_fourrooms_N4_s0/final.pt --episodes 300 --out diagnostics/week2/progress_s0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from diagnose import LEVEL_COLOURS, TEXT, TEXT2, rollout
from skillcomp.eval.diagnostics import LEVELS, summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--threshold", type=float, default=0.1)
    p.add_argument("--n-perm", type=int, default=30)
    p.add_argument("--label", default="")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    steps = {c: torch.load(c, weights_only=False, map_location="cpu")["global_env_steps"] for c in args.ckpts}
    rows = []
    for c in sorted(args.ckpts, key=steps.get):
        h, _ = rollout(c, args.episodes, False, 16, 123)
        s = summarize(h, args.threshold, [args.threshold], n_perm=args.n_perm)
        row = {"ckpt": c, "steps": steps[c]}
        for lvl in LEVELS:
            row[f"{lvl}_mean"] = s["levels"][lvl]["mean_corrected"]
            row[f"{lvl}_eff"] = s["levels"][lvl]["effective_count"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    (out / "progress.json").write_text(json.dumps(rows, indent=1))

    n = len(rows) and int(max(r["terminal_eff"] for r in rows))
    x = np.array([r["steps"] for r in rows]) / 1e6
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for lvl in LEVELS:
        axes[0].plot(x, [r[f"{lvl}_mean"] for r in rows], "-o", lw=2, ms=4, color=LEVEL_COLOURS[lvl], label=lvl)
        axes[1].plot(x, [r[f"{lvl}_eff"] for r in rows], "-o", lw=2, ms=4, color=LEVEL_COLOURS[lvl], label=lvl)
    axes[0].set_ylabel("mean corrected JSD (bits)"); axes[0].set_ylim(0, 1)
    axes[1].set_ylabel(f"effective skills at {args.threshold} bits")
    axes[1].set_yticks(range(1, max(n, 1) + 1))
    for ax in axes:
        ax.set_xlabel("pretraining env steps (millions)")
        ax.grid(axis="y", color="#ececec", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Skill divergence during pretraining {args.label}".strip(), color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "divergence_over_training.png", dpi=130, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
