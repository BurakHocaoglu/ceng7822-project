"""End-to-end experiment pipeline for one environment.

For every run seed, in order (so early seeds give results while later ones run):
  1. pretrain skills       DIAYN (and METRA if --algos metra) for each N,
                           plus random skills (no training, --random-gain 100)
  2. high-level controller over each skill set:
                           fixed k=10 for every N; intrinsic for N in --intrinsic-n
  3. flat PPO baseline     on the same downstream task
Then once:
  4. diagnostics           three-level JS diversity + key/door rates over all skill sets
  5. skill relations       can-follow + must-come-before for each N in --intrinsic-n skill set
                           (DoorKey: also the hand-written skills, alone and appended)
  6. collect results       final eval table (mean, IQM, bootstrap CI) and learning curves

Every stage is skipped if its output (final.pt / summary) already exists, so the
same command resumes after a crash or a laptop sleep. Use --dry-run to print
the commands without running them.

Examples:
    python scripts/run_pipeline.py --env fourrooms_fixedstart --seeds 0 1 2 --device cuda
    python scripts/run_pipeline.py --env doorkey8 --seeds 0 1 2 --n-skills 4 --device cuda
    python scripts/run_pipeline.py --env fourrooms_fixedstart --dry-run
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALGO_CFG = {("diayn", "doorkey8"): "diayn_doorkey"}   # env-specific learner configs
DEFAULT_CFG = {"metra": "metra_v2"}                   # METRA retry settings (see configs/algo/metra_v2.yaml)


def fmt(x: float) -> str:
    return f"{x:g}"


class Runner:
    def __init__(self, dry: bool, log: Path):
        self.dry, self.log = dry, log
        self.n_run = self.n_skip = 0

    def __call__(self, name: str, cmd: list[str], done_marker: Path):
        if done_marker.exists():
            print(f"[skip] {name}  ({done_marker} exists)")
            self.n_skip += 1
            return
        line = " ".join(cmd)
        print(f"[run ] {name}\n       {line}", flush=True)
        if self.dry:
            return
        t0 = time.time()
        with open(self.log, "a") as f:
            f.write(f"\n### {time.strftime('%Y-%m-%d %H:%M:%S')} {name}\n{line}\n")
        r = subprocess.run(cmd)
        if r.returncode != 0:
            sys.exit(f"stage failed ({name}), exit code {r.returncode}; rerun the same command to resume")
        print(f"[done] {name} in {(time.time() - t0) / 60:.1f} min", flush=True)
        self.n_run += 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", required=True, help="env config: fourrooms_fixedstart, doorkey8, ...")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--algos", nargs="+", default=["diayn"], help="learned skill methods (diayn, metra)")
    p.add_argument("--n-skills", type=int, nargs="+", default=[4, 8])
    p.add_argument("--intrinsic-n", type=int, nargs="*", default=[4],
                   help="N values that also get an intrinsic-termination arm")
    p.add_argument("--k", type=int, default=10, help="fixed option length")
    p.add_argument("--pretrain-steps", type=float, default=1.5e6)
    p.add_argument("--hl-steps", type=float, default=1e6)
    p.add_argument("--flat-steps", type=float, default=None, help="default: pretrain + hl steps, "
                   "so the flat agent gets the same total budget (RQ3)")
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--diag-episodes", type=int, default=500)
    p.add_argument("--no-random", action="store_true", help="skip the random-skills baseline")
    p.add_argument("--no-flat", action="store_true")
    p.add_argument("--relations-episodes", type=int, default=60, help="eval layouts for skill_relations.py")
    p.add_argument("--relations-seeds", type=int, nargs="*", default=None,
                   help="skill seeds analysed by skill_relations.py (default: the first seed only)")
    p.add_argument("--runs", default="runs")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    py = [sys.executable]
    runs = Path(args.runs)
    runs.mkdir(parents=True, exist_ok=True)
    run = Runner(args.dry_run, runs / f"pipeline_{args.env}.log")
    env, dev = args.env, ["--device", args.device]
    flat_steps = args.flat_steps or (args.pretrain_steps + args.hl_steps)
    skill_ckpts: list[Path] = []
    rel_ckpts: list[Path] = []
    rel_seeds = args.relations_seeds if args.relations_seeds is not None else args.seeds[:1]

    for seed in args.seeds:
        print(f"\n=== seed {seed} ===")
        # 1. pretraining
        sets = []  # (ckpt, algo, n)
        for algo in args.algos:
            for n in args.n_skills:
                d = runs / f"pretrain_{algo}_{env}_N{n}_s{seed}"
                cmd = py + [str(HERE / "pretrain.py"), "--algo", algo, "--env", env, "--n-skills", str(n),
                            "--seed", str(seed), "--total-steps", fmt(args.pretrain_steps), "--out", str(runs)] + dev
                cfg_name = ALGO_CFG.get((algo, env), DEFAULT_CFG.get(algo))
                if cfg_name:
                    cmd += ["--algo-cfg", cfg_name]
                run(f"pretrain {algo} N={n} s{seed}", cmd, d / "final.pt")
                sets.append((d / "final.pt", algo, n))
        if not args.no_random:
            for n in args.n_skills:
                d = runs / f"pretrain_random_gain100_{env}_N{n}_s{seed}"
                run(f"random skills N={n} s{seed}",
                    py + [str(HERE / "pretrain.py"), "--algo", "random", "--random-gain", "100", "--env", env,
                          "--n-skills", str(n), "--seed", str(seed), "--out", str(runs)], d / "final.pt")
                sets.append((d / "final.pt", "random", n))
        skill_ckpts += [c for c, _, _ in sets]
        if seed in rel_seeds:
            rel_ckpts += [c for c, _, n in sets if n in args.intrinsic_n]

        # 2. high-level controller
        for ck, algo, n in sets:
            rules = [("fixed", f"fixed{args.k}")]
            if algo != "random" and n in args.intrinsic_n:
                rules.append(("intrinsic", "intrinsic"))
            for rule, tag in rules:
                d = runs / f"hl_{ck.parent.name.removeprefix('pretrain_')}_on_{env}_{tag}_s{seed}"
                run(f"high level {ck.parent.name} {tag} s{seed}",
                    py + [str(HERE / "train_hl.py"), str(ck), "--env", env, "--termination", rule,
                          "--k", str(args.k), "--seed", str(seed), "--total-steps", fmt(args.hl_steps),
                          "--eval-episodes", str(args.eval_episodes), "--out", str(runs)] + dev,
                    d / "final.pt")

        # 3. flat baseline
        if not args.no_flat:
            d = runs / f"flat_{env}_s{seed}"
            run(f"flat PPO s{seed}",
                py + [str(HERE / "train_flat.py"), "--env", env, "--seed", str(seed),
                      "--total-steps", fmt(flat_steps), "--eval-episodes", str(args.eval_episodes),
                      "--out", str(runs)] + dev, d / "final.pt")

    # 4. diagnostics over every skill set
    diag = Path("diagnostics") / env
    run("diagnostics", py + [str(HERE / "diagnose.py"), *map(str, skill_ckpts),
                             "--episodes", str(args.diag_episodes), "--out", str(diag)],
        diag / "compare_summary.csv" if len(skill_ckpts) > 1 else diag / skill_ckpts[0].parent.name / "summary.json")

    # 5. skill relations
    doorkey = env.startswith("doorkey")
    rel_root = Path("results") / env
    if doorkey:
        d = rel_root / "relations_scripted"
        run("relations: scripted skills", py + [str(HERE / "skill_relations.py"), "--scripted", "--env", env,
                                                "--episodes", str(args.relations_episodes), "--out", str(d)],
            d / "relations.json")
    for ck in rel_ckpts:
        d = rel_root / f"relations_{ck.parent.name}"
        run(f"relations: {ck.parent.name}",
            py + [str(HERE / "skill_relations.py"), "--skills", str(ck), "--env", env,
                  "--episodes", str(args.relations_episodes), "--out", str(d)] + (["--scripted"] if doorkey else []),
            d / "relations.json")

    # 6. results (always rerun: cheap, and picks up everything finished so far)
    print("\n=== collect results ===")
    cmd = py + [str(HERE / "collect_results.py"), "--runs", str(runs), "--env", env, "--out", f"results/{env}"]
    print(" ".join(cmd))
    if not args.dry_run:
        subprocess.run(cmd, check=False)
    print(f"\nstages run: {run.n_run}, skipped (already done): {run.n_skip}")


if __name__ == "__main__":
    main()
