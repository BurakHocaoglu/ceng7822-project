# ceng7822-project: Hierarchical RL with Unsupervised Skill Discovery

This repository contains the `skillcomp` package and experiment scripts for a study of
**unsupervised skill discovery** (DIAYN, METRA) and **skill composition** on MiniGrid.

The study runs in two phases:

1. **Reward-free pretraining.** A skill learner trains a skill-conditioned policy with no
   task reward.
2. **Downstream composition.** The skills are frozen, and a high-level PPO controller
   learns to call them in sequence to solve a goal-reaching task. It is compared against
   a flat PPO agent that gets the same total number of environment steps.

Research questions:

| | Question | Main evidence |
| --- | --- | --- |
| RQ1 | At which level do discovered skills differ: where they end, where they go, or how they act? | `diagnostics/<env>/` |
| RQ2 | Do frozen skills help on a downstream task, and which termination rule works better (fixed vs intrinsic)? | `results/<env>/final_table.md` |
| RQ3 | Does composition still pay off once the pretraining steps are counted? | `results/<env>/curves_total_steps.png` |
| + | Which skills can follow which, and which must come first (key, then door, then goal)? | `results/<env>/relations_*/` |

Environments: **FourRooms** with a fixed start cell (`fourrooms_fixedstart`) and
**DoorKey-8x8** (`doorkey8`).

> **Note:** `runs/` and `diagnostics/` are git-ignored because they hold large checkpoints
> and rollout data. A fresh clone contains only the code, the configs and the small
> summaries in `results/`. Follow [Reproducing the experiments](#reproducing-the-experiments)
> to regenerate `runs/` and `diagnostics/` on your machine.

---

## 1. Installation

You need **Python 3.11 or newer**. A CUDA GPU is optional but strongly recommended for
the full pipeline.

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**Linux / macOS**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

**Install PyTorch first.** For GPU training, install the CUDA build that matches your
driver; the selector at <https://pytorch.org/get-started/locally/> gives the exact command.
For example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

**Then install the package** in editable mode, with the test extras:

```bash
pip install -e ".[dev]"
```

**Check the install:**

```bash
pytest              # fast tests, about 15 s
pytest -m slow      # optional: PPO must solve Empty-8x8, about 1 min on 4 CPU cores
python -c "import torch; print(torch.cuda.is_available())"   # True if the GPU is visible
```

Run every command from the **repository root**.

---

## 2. Reproducing the experiments

`scripts/run_pipeline.py` runs the whole study for one environment. For each seed it runs:

1. **Pretraining:** DIAYN and METRA skills, plus untrained random skills as a baseline.
2. **High-level controller:** trained over each skill set, with fixed (k = 10) and
   intrinsic termination.
3. **Flat PPO baseline:** given the same total step budget as pretraining plus the high level.

After all seeds, it runs once:

4. **Diagnostics:** three-level Jensen-Shannon diversity of the skills, written to `diagnostics/<env>/`.
5. **Skill relations:** can-follow and must-come-before analysis, written to `results/<env>/relations_*/`.
6. **Results:** final evaluation table and learning curves, written to `results/<env>/`.

### 2.1 Preview the plan (no training)

```bash
python scripts/run_pipeline.py --env fourrooms_fixedstart --seeds 0 1 2 --algos diayn metra --n-skills 4 --dry-run
```

### 2.2 Full runs (the configuration behind the reported results)

```bash
# FourRooms (about 10-14 h on one laptop GPU)
python scripts/run_pipeline.py --env fourrooms_fixedstart --seeds 0 1 2 --algos diayn metra --n-skills 4 --device cuda

# DoorKey-8x8 (about 6-8 h on one laptop GPU)
python scripts/run_pipeline.py --env doorkey8 --seeds 0 1 2 --algos diayn metra --n-skills 4 --device cuda
```

- **Resumable:** every stage is skipped once its output exists, so after a crash or a
  laptop sleep, rerun the same command. Turn off sleep on the machine for long runs.
- **Faster smoke test:** shrink the budgets, for example
  `--seeds 0 --pretrain-steps 1e5 --hl-steps 1e5 --diag-episodes 50 --relations-episodes 10`.
  Write these runs somewhere else (`--runs runs_smoke`) so they don't mix with real runs.
- **Several seeds in parallel on one machine:** set `OMP_NUM_THREADS=1`.
- **Other options:** `--n-skills 4 8` adds an N = 8 skill set, `--no-random` and
  `--no-flat` drop baselines, and `--intrinsic-n` chooses which N values get an
  intrinsic-termination arm. `python scripts/run_pipeline.py -h` lists every option.

### 2.3 Rebuild the results only

`collect_results.py` is cheap and can run at any time, even while training is still going:

```bash
python scripts/collect_results.py --runs runs --env fourrooms_fixedstart --out results/fourrooms_fixedstart
python scripts/collect_results.py --runs runs --env doorkey8 --out results/doorkey8
```

---

## 3. What gets produced

### `runs/`: one folder per training run

Run folders are named `<stage>_<skills>_<env>_N<skills>_s<seed>`, for example:

```
runs/
  pretrain_diayn_fourrooms_fixedstart_N4_s0/          # skill pretraining
  pretrain_random_gain100_doorkey8_N4_s1/             # random-skills baseline
  hl_metra_doorkey8_N4_s0_on_doorkey8_fixed10_s0/     # high level, fixed k = 10
  hl_diayn_doorkey8_N4_s2_on_doorkey8_intrinsic_s2/   # high level, intrinsic termination
  flat_fourrooms_fixedstart_s0/                       # flat PPO baseline
  pipeline_<env>.log                                  # every command the pipeline ran
```

Each folder contains:

| File | Contents |
| --- | --- |
| `config.json` | full configuration of the run |
| `progress.csv` | training and evaluation metrics; every row has `global_env_steps` |
| `events.out.tfevents.*` | TensorBoard logs (`tensorboard --logdir runs`) |
| `final.pt`, `latest.pt` | checkpoints (pretraining runs keep both) |
| `best.pt` | high-level runs only: the checkpoint with the best evaluation success |

Useful `progress.csv` columns in high-level runs are `eval_success`, `train_success`,
`decisions_per_ep`, `mean_option_len`, `use_skill0..N-1` and `total_env_steps`
(pretraining steps plus high-level steps, used for RQ3). DoorKey runs also log
`eval_key_rate` and `eval_door_rate`.

### `diagnostics/<env>/`: skill diversity (RQ1)

```
diagnostics/<env>/
  compare_heatmaps.png      # JSD matrices for every skill set: terminal state, visitation, action
  compare_thresholds.png    # effective number of skills vs clustering threshold
  compare_summary.csv       # one row per skill set
  <pretrain run name>/
    histograms.npz          # per-episode counts (reload with diagnose.py --reuse)
    summary.json            # JSD matrices, effective counts, DoorKey key/door rates (`events`)
    heatmaps.png, profiles.png
```

### `results/<env>/`: tables and curves (RQ2, RQ3, relations)

| File | Contents |
| --- | --- |
| `final_table.md`, `final_table.csv` | evaluation success per arm: mean, IQM, 95% bootstrap CI over seeds |
| `curves_total_steps.png` | success vs total env steps, pretraining included (RQ3) |
| `curves_phase_steps.png` | success vs steps of the downstream phase only |
| `relations_<run>/relations.md, .json, .png` | can-follow lift and must-come-before verdicts |
| `relations_scripted/` | DoorKey only: hand-written key, door and goal skills, as a sanity check |

All reported numbers come from **evaluation layouts** (layout seeds 100000-101000).
Training uses seeds 0-10000. The split is set in `configs/seeds.yaml` and must not change
once results exist.

---

## 4. Further analysis with existing runs

Once `runs/` exists, these scripts work on the saved checkpoints and need no retraining.

```bash
# Diversity diagnostic on any set of skill checkpoints
python scripts/diagnose.py runs/pretrain_diayn_fourrooms_fixedstart_N4_s{0,1,2}/final.pt \
    --episodes 500 --out diagnostics/my_analysis
python scripts/diagnose.py <same ckpts> --out diagnostics/my_analysis --reuse --threshold 0.2   # re-plot only
python scripts/plot_thresholds.py diagnostics/fourrooms_fixedstart --only diayn metra          # redraw threshold grid

# Where does each skill end up?
python scripts/skill_map.py runs/pretrain_metra_fourrooms_fixedstart_N4_s0/final.pt --episodes 100

# Does terminal-state divergence appear before action divergence during training?
python scripts/divergence_over_training.py runs/pretrain_diayn_doorkey8_N4_s0/*.pt --out diagnostics/over_training

# Skill relations with different settings
python scripts/skill_relations.py --skills runs/pretrain_diayn_doorkey8_N4_s0/final.pt --scripted --prefix-len 1
python scripts/skill_relations.py --scripted --env doorkey8

# Generalisation without training: evaluate a trained controller with random starts
python scripts/train_hl.py runs/pretrain_diayn_fourrooms_fixedstart_N4_s0/final.pt \
    --eval-only runs/hl_diayn_fourrooms_fixedstart_N4_s0_on_fourrooms_fixedstart_fixed10_s0/final.pt \
    --eval-env fourrooms
```

### Visualisation (GIFs)

```bash
# Every skill side by side on the same layout (reward-free)
python scripts/visualize_rollout.py runs/pretrain_metra_fourrooms_fixedstart_N4_s0/final.pt --all-skills
# One skill on the real task, greedy actions
python scripts/visualize_rollout.py runs/pretrain_diayn_doorkey8_N4_s0/final.pt --skill 2 --task --greedy
# Flat agent
python scripts/visualize_rollout.py runs/flat_doorkey8_s0/final.pt --episodes 3
# Composed agent: trail coloured by the active skill, prints each episode's skill sequence
python scripts/visualize_controller.py runs/hl_diayn_doorkey8_N4_s0_on_doorkey8_fixed10_s0/best.pt --episodes 3 --greedy
```

GIFs are written to `<run dir>/rollouts/` by default (`--out` changes this).

### Running stages by hand

Every stage of the pipeline is a plain script, so you can run single pieces:

```bash
python scripts/pretrain.py --algo diayn --algo-cfg diayn_doorkey --env doorkey8 --n-skills 4 --seed 0 --total-steps 1.5e6 --device cuda
python scripts/pretrain.py --algo metra --algo-cfg metra_v2 --env fourrooms_fixedstart --n-skills 4 --seed 0 --total-steps 1.5e6 --device cuda
python scripts/pretrain.py --algo random --random-gain 100 --env doorkey8 --n-skills 4 --seed 0
python scripts/train_hl.py runs/pretrain_diayn_doorkey8_N4_s0/final.pt --termination intrinsic --seed 0 --device cuda
python scripts/train_flat.py --env doorkey8 --seed 0 --total-steps 2.5e6 --device cuda
```

`docs/RUNBOOK.md` maps each research question to its output file and contains the report outline.

---

## 5. Repository layout

```
configs/
  seeds.yaml          train/eval layout split and run seeds (fixed)
  ppo.yaml, hl.yaml   PPO and high-level controller settings
  env/*.yaml          environments (fourrooms_fixedstart, doorkey8, empty8, multiroom, ...)
  algo/*.yaml         skill learners (diayn, diayn_doorkey, metra, metra_v2, random)
src/skillcomp/
  envs/               wrappers (SeedRange, RewardFree, OneHotFullObs, AgentState, StepCounter), make_env
  nets/               GridEncoder CNN, skill-conditioned ActorCritic, StateHead
  rl/                 PPO with a reward hook and SMDP discounts, transition buffer
  skills/             SkillLearner interface, DIAYN, METRA, RandomSkills, checkpoint loading
  hl/                 termination rules (fixed, intrinsic), SkillOptionEnv (call-and-return)
  eval/               evaluation, per-skill histograms, JSD matrices, permutation null
scripts/              entry points (see above)
tests/                pytest suite (`pytest -m slow` for the training checks)
docs/RUNBOOK.md       run order, result map, report outline
results/              committed summary tables and figures
runs/, diagnostics/   generated, git-ignored
```

---

## 6. Method notes and deviations

- **Fixed start (4, 4) in FourRooms.** With random starts, DIAYN's per-state discriminator
  stayed at chance.
- **Restricted DIAYN discriminator input.** It sees only the agent cell (FourRooms) or the
  agent, key and door planes (DoorKey). With the full grid, it memorised layouts.
- **Restricted action sets.** FourRooms uses 3 actions (left, right, forward); DoorKey
  uses 5 (adds pickup and toggle).
- **DoorKey downstream episodes are capped at 150 steps.** With the default 640 steps, an
  untrained policy reaches the goal in 12% of episodes.
- **METRA runs on PPO** with discrete, zero-centred skills instead of SAC; the settings are
  in `configs/algo/metra_v2.yaml`.
- **Random skills use `--random-gain 100`.** The default initialisation gives near-uniform
  policies, so every random skill would be the same random walk.
- **The JSD estimates are bias-corrected.** Plug-in JSD from finite samples is biased
  upward, so each skill pair is scored against a permutation null, and effective counts
  use `max(0, JSD - null mean)`. Skills are clustered with average linkage, cut at
  0.1 bits by default.
- **The goal tile is hidden from the frozen skills**, which never saw it during
  pretraining. The high level does see it.
- **Statistics:** 3 seeds and 100 evaluation episodes per evaluation; confidence
  intervals are bootstrapped over seeds.
- **Implementation details:** `MultiRoom-N4-S5-v1` (v0 is deprecated in minigrid 3.3.0).
  The CNN uses stride 2 in its last two conv layers. Vector envs use `SAME_STEP`
  autoreset, and truncated episodes bootstrap from `V(final_obs)`. Intrinsic rewards are
  divided by a running standard deviation.
