"""Collect high-level and flat runs into a results table and learning curves.

Runs are grouped into arms by dropping the seed tags (`_s<seed>`) from their
directory names, e.g.
    hl_diayn_fourrooms_fixedstart_N4_s0_on_fourrooms_fixedstart_fixed10_s0  ->  hl_diayn_..._N4_on_..._fixed10
For each arm it writes, from the EVALUATION rows of progress.csv (held-out layouts):
    final_table.csv / final_table.md   final eval success per seed, mean, IQM, 95% bootstrap CI,
                                       key/door rates, decisions per episode, total env steps
    curves_total_steps.png             eval success vs env steps INCLUDING pretraining (RQ3)
    curves_phase_steps.png             eval success vs env steps of the downstream phase only

Examples:
    python scripts/collect_results.py --runs runs --env fourrooms_fixedstart --out results/fourrooms_fixedstart
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = re.compile(r"_s\d+(?=_|$)")


def read_rows(path: Path) -> list[dict]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        out.append({k: (float(v) if v not in ("", None) and _isnum(v) else v) for k, v in r.items()})
    return out


def _isnum(v):
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def read_tb_eval_rows(d: Path) -> list[dict]:
    """Evaluation rows rebuilt from TensorBoard events. Runs logged before the
    19-21 Dec logger fix lost their eval_* columns in progress.csv (the CSV header
    was fixed by the first row), but TensorBoard kept every scalar."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return []
    by_step: dict[int, dict] = defaultdict(dict)
    for f in sorted(d.glob("events.out.tfevents.*")):
        ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags().get("scalars", []):
            if tag.startswith("eval_") or tag == "total_env_steps":
                for ev in ea.Scalars(tag):
                    by_step[ev.step][tag] = float(ev.value)
    return [{"global_env_steps": float(s), **v} for s, v in sorted(by_step.items()) if "eval_success" in v]


def iqm(x: np.ndarray) -> float:
    """Interquartile mean (mean of the middle 50%; with <4 values, the trimmed mean of what is left)."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


def bootstrap_ci(x, stat=np.mean, n=5000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    s = [stat(rng.choice(x, len(x), replace=True)) for _ in range(n)]
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def arm_label(arm: str) -> str:
    """Short readable label: 'DIAYN N4 fixed10', 'random N8 fixed10', 'flat'."""
    if arm.startswith("flat_"):
        return "flat PPO"
    m = re.match(r"hl_(\w+?)(?:_gain[\d.]+)?_.*_N(\d+)_on_.*_(fixed\d+|intrinsic)$", arm)
    if not m:
        return arm
    algo, n, rule = m.groups()
    name = {"diayn": "DIAYN", "metra": "METRA", "random": "random"}.get(algo, algo)
    return f"{name} N{n} {rule.replace('fixed', 'fixed k=')}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs")
    p.add_argument("--env", required=True, help="downstream env config the runs were trained on")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = Path(args.out or f"results/{args.env}")
    out.mkdir(parents=True, exist_ok=True)

    arms: dict[str, list[tuple[str, list[dict], int]]] = defaultdict(list)
    for d in sorted(Path(args.runs).iterdir()):
        if not d.is_dir() or not (d / "progress.csv").exists():
            continue
        name = d.name
        if not ((name.startswith("hl_") and name.split("_on_")[-1].startswith(args.env + "_"))
                or name == f"flat_{args.env}_s{name.rsplit('_s', 1)[-1]}"):
            continue
        rows = [r for r in read_rows(d / "progress.csv") if isinstance(r.get("eval_success"), float)]
        if not rows:
            rows = read_tb_eval_rows(d)
            if rows:
                print(f"[info] {name}: eval rows recovered from TensorBoard events")
        if not rows:
            print(f"[warn] {name}: no evaluation rows yet")
            continue
        pre = 0
        cfg = d / "config.json"
        if cfg.exists():
            pre = int(json.loads(cfg.read_text()).get("pretrain_steps", 0) or 0)
        finished = (d / "final.pt").exists()
        arms[SEED.sub("", name)].append((name, rows, pre, finished))

    if not arms:
        raise SystemExit(f"no runs with evaluation rows for env '{args.env}' under {args.runs}")

    table = []
    for arm, runs in sorted(arms.items(), key=lambda kv: arm_label(kv[0])):
        last = [r[1][-1] for r in runs]
        succ = np.array([l["eval_success"] for l in last])
        get = lambda k: np.array([l.get(k, np.nan) if isinstance(l.get(k), float) else np.nan for l in last])
        lo, hi = bootstrap_ci(succ)
        table.append({
            "arm": arm_label(arm), "run_group": arm, "seeds": len(runs),
            "unfinished": sum(not r[3] for r in runs),
            "success_per_seed": " ".join(f"{s:.2f}" for s in succ),
            "success_mean": float(succ.mean()), "success_iqm": iqm(succ),
            "ci95_low": lo, "ci95_high": hi,
            "key_rate": float(np.nanmean(get("eval_key_rate"))),
            "door_rate": float(np.nanmean(get("eval_door_rate"))),
            "decisions_per_ep": float(np.nanmean(get("eval_decisions_per_ep"))),
            "env_steps_per_ep": float(np.nanmean(get("eval_env_steps_per_ep"))),
            "pretrain_steps": int(np.mean([r[2] for r in runs])),
            "phase_steps": int(np.mean([l["global_env_steps"] for l in last])),
        })
        table[-1]["total_steps"] = table[-1]["pretrain_steps"] + table[-1]["phase_steps"]

    keys = list(table[0].keys())
    with open(out / "final_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(table)
    md = ["| Arm | Seeds | Success (per seed) | Mean | IQM | 95% CI | Key | Door | Decisions/ep | Total steps |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for t in table:
        ci = "n/a" if np.isnan(t["ci95_low"]) else f"[{t['ci95_low']:.2f}, {t['ci95_high']:.2f}]"
        seeds = f"{t['seeds']}" + (f" ({t['unfinished']} running)" if t["unfinished"] else "")
        md.append(f"| {t['arm']} | {seeds} | {t['success_per_seed']} | {t['success_mean']:.2f} | "
                  f"{t['success_iqm']:.2f} | {ci} | {t['key_rate']:.2f} | {t['door_rate']:.2f} | "
                  f"{t['decisions_per_ep']:.1f} | {t['total_steps'] / 1e6:.2f}M |")
    (out / "final_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # Learning curves: mean over seeds on a common grid, band = min..max across seeds.
    colours = ["#2a78d6", "#e07b00", "#1a9e77", "#c44e8a", "#7a5bd1", "#8c8c8c", "#b5a400", "#d14b3c"]
    for xkey, fname, xlabel in [("total", "curves_total_steps.png", "env steps incl. pretraining (M)"),
                                ("phase", "curves_phase_steps.png", "downstream-phase env steps (M)")]:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for i, (arm, runs) in enumerate(sorted(arms.items(), key=lambda kv: arm_label(kv[0]))):
            curves = []
            for _, rows, pre, _ in runs:
                x = np.array([r["global_env_steps"] for r in rows]) + (pre if xkey == "total" else 0)
                y = np.array([r["eval_success"] for r in rows])
                curves.append((x, y))
            # Common grid over the union of the seeds' ranges; a seed contributes only
            # inside its own range (unfinished seeds simply end early).
            pts = np.unique(np.concatenate([cx for cx, _ in curves]))
            grid = pts if len(pts) <= 100 else np.linspace(pts[0], pts[-1], 100)
            Y = np.stack([np.interp(grid, cx, cy, left=np.nan, right=np.nan) for cx, cy in curves])
            with np.errstate(all="ignore"):
                mean, lo, hi = np.nanmean(Y, 0), np.nanmin(Y, 0), np.nanmax(Y, 0)
            c = colours[i % len(colours)]
            few = len(grid) < 15
            ax.plot(grid / 1e6, mean, color=c, lw=1.8, marker="o" if few else None, ms=3,
                    label=f"{arm_label(arm)} (n={len(curves)})")
            if len(curves) > 1:
                ax.fill_between(grid / 1e6, lo, hi, color=c, alpha=0.15, lw=0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("eval success (held-out layouts)")
        ax.set_ylim(-0.02, 1.02)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, frameon=False, loc="best")
        ax.set_title(f"{args.env}: mean over seeds, band = min to max", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=130)
        plt.close(fig)
    print(f"\nwrote {out}/final_table.csv, final_table.md, curves_total_steps.png, curves_phase_steps.png")


if __name__ == "__main__":
    main()
