"""Redraw compare_thresholds.png from saved diagnostics, without new rollouts.

Reads <dir>/*/summary.json written by diagnose.py (one per skill set) and draws the
effective-count-vs-threshold panels as a grid (default: as square as possible).

    python scripts/plot_thresholds.py diagnostics/fourrooms_fixedstart
    python scripts/plot_thresholds.py diagnostics/doorkey8 --cols 3 --out thresholds_doorkey.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from diagnose import threshold_figure  # noqa: E402

ORDER = {"diayn": 0, "metra": 1, "random": 2}


def sort_key(d: Path):
    name = d.name.removeprefix("pretrain_")
    algo = name.split("_")[0]
    return ORDER.get(algo, 9), name


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir", help="diagnostics/<env> folder from diagnose.py")
    p.add_argument("--cols", type=int, default=None)
    p.add_argument("--threshold", type=float, default=None, help="default: the one stored in the summaries")
    p.add_argument("--only", nargs="*", default=None, help="keep run dirs containing any of these strings")
    p.add_argument("--out", default=None, help="default: <dir>/compare_thresholds.png")
    args = p.parse_args()

    root = Path(args.dir)
    dirs = sorted((d for d in root.iterdir() if (d / "summary.json").exists()), key=sort_key)
    if args.only:
        dirs = [d for d in dirs if any(o in d.name for o in args.only)]
    if not dirs:
        raise SystemExit(f"no */summary.json under {root}")
    summaries = [json.loads((d / "summary.json").read_text()) for d in dirs]
    labels = [d.name for d in dirs]
    thr = args.threshold if args.threshold is not None else summaries[0].get("threshold", 0.1)
    out = Path(args.out) if args.out else root / "compare_thresholds.png"
    threshold_figure(summaries, labels, out, thr, args.cols)
    print(f"saved {out} ({len(dirs)} panels)")


if __name__ == "__main__":
    main()
