# Runbook and report map

Everything left is launching runs and writing up. Commands assume the repo root as the
working directory, a CUDA build of PyTorch, and sleep disabled on the machine.

## 1. Runs (in this order)

| # | Command | What it produces | Rough time on one GPU laptop |
| --- | --- | --- | --- |
| 1 | `python scripts/pretrain.py --algo metra --algo-cfg metra_v2 --env fourrooms_fixedstart --seed 0 --total-steps 1.5e6 --device cuda` | METRA retry; decide by the check in `configs/algo/metra_v2.yaml` | ~45 min |
| 2 | `python scripts/run_pipeline.py --env fourrooms_fixedstart --seeds 0 1 2 --device cuda` (add `--algos diayn metra` if step 1 passed) | FourRooms: all arms, diagnostics, can-follow, results | ~10-14 h |
| 3 | `python scripts/run_pipeline.py --env doorkey8 --seeds 0 1 2 --n-skills 4 --device cuda` (same METRA rule) | DoorKey: all arms, key/door rates, prerequisite analysis, results | ~6-8 h |
| 4 | `python scripts/visualize_controller.py runs/hl_<best arm>_s0/best.pt --episodes 3 --greedy` | Report GIF/frames of the composed agent, trail coloured by skill | minutes |

Both pipelines resume where they stopped: rerun the same command. `--dry-run` prints the plan.
If time runs short, the slip order in the plan applies: drop N = 8 (`--n-skills 4`), then the
DoorKey intrinsic arm (`--intrinsic-n` with no values), then go to 2 seeds.

## 2. Where each result lands

| Research question | Evidence | File |
| --- | --- | --- |
| RQ1 At which level do skills differ? | JSD heatmaps (terminal, visitation, action), effective count vs threshold | `diagnostics/<env>/compare_heatmaps.png`, `compare_thresholds.png`, `compare_summary.csv` |
| RQ1 (DoorKey) Did any skill learn an object interaction? | Per-skill key / door rates | printed by `diagnose.py`, `diagnostics/doorkey8/<run>/summary.json` -> `events` |
| RQ2 Do frozen skills help, and which termination? | Eval success per arm, mean / IQM / 95% CI; decisions per episode | `results/<env>/final_table.md` |
| RQ3 Does it pay off counting pretraining? | Success vs total env steps (pretraining included) vs flat PPO with the same budget | `results/<env>/curves_total_steps.png` |
| Can-follow | P(B succeeds after A) - P(B alone) | `results/<env>/relations_<run>/relations.md`, `.png` |
| Must-come-before | Effect-level verdicts; scripted skills must show key -> door -> goal | `results/doorkey8/relations_scripted/`, `relations_<run>/` |
| Qualitative | Skills side by side; composed agent with skill-coloured trail | `visualize_rollout.py --all-skills`, `visualize_controller.py` |

## 3. Report outline

1. **Introduction.** Skills as reusable primitives; the claim is about reuse and sample efficiency.
2. **Background.** DIAYN (state MI), VALOR (trajectory MI, cut), METRA (Wasserstein, temporal distance); options and call-and-return.
3. **Method.**
   - Setup: MiniGrid, fully observed one-hot grid, fixed eval layouts, PPO everywhere.
   - Skill learners as implemented (DIAYN discriminator views, METRA on PPO, random skills).
   - Composition: SMDP PPO over frozen skills; fixed vs intrinsic termination.
   - Relations: can-follow, effect-level must-come-before, scripted sanity check.
4. **Results.**
   - Diversity (RQ1): the low-coverage, high-separability DIAYN result.
   - Composition (RQ2) and total-sample accounting (RQ3).
   - DoorKey: object interactions and prerequisites.
5. **Discussion.**
   - What the objectives reward: distinguishable vs far.
   - Why fixed starts were needed.
   - METRA port outcome.
   - Can-follow vs must-come-before.
6. **Limitations and future work.** Learned termination, a learned relation graph, METRA on continuous control, longer prefixes.

## 4. Known deviations to state in the report

- Fixed start (4, 4) for FourRooms: with random starts, DIAYN's per-state discriminator stayed at chance.
- DIAYN discriminator sees only the agent cell (FourRooms) or agent + key + door (DoorKey): the full grid let it memorize layouts.
- Action sets restricted (3 actions FourRooms, 5 DoorKey).
- DoorKey downstream cap 150 steps (default 640 makes it easy: 12% success untrained).
- METRA on PPO with discrete zero-centred skills, not SAC; settings in `configs/algo/metra_v2.yaml`.
- 3 seeds, 100 eval episodes per evaluation; CIs are bootstrap over seeds.
- Runs from before 21 Dec lost the eval columns in progress.csv; `collect_results.py` recovers them from TensorBoard.
