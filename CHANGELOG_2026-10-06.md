# Changelog 2026-10-06: low level v2 (retrain preparation)

The frozen low level (`lowlevel_diagnostic_lambda0.0_seed1`, "v1") was trained before the basket/deposit start pose, RRTConnect with finer collision checking, the fingers-horizontal roll, the symmetric workspace, failed-pose memory and defer-not-abandon. It also used a flat per-decision discount, while the high level runs on modelled seconds. These changes prepare a retrain on the current env, on the same clock as the high level.

## Env

- **`ClusterFullTreeEnv._get_observation`:** the "fruit remaining" input is now the fraction `un-picked / MAX_TOTAL_FRUIT` (0–1). It was the raw count (0–20), about 20× the scale of every other input.
- **Time model moved down** from `ClusterFullTreeHierEnv` into `ClusterFullTreeEnv`. This covers `SMDP_GAMMA` 0.95, `SMDP_T0` 10 s, `T_DECISION`, `REAL_TRAJ_SCALE`, `T_GRASP_RELEASE`, `T_DEPOSIT_FALLBACK` and `_primitive_dt`. The values are unchanged. The high level inherits them and keeps `TIME_BUDGET`.
- **New `ClusterFullTreeEnv.step`** wraps `ClusterFoliageEnv.step`. It clears the previous timing records, then adds three entries to `info`:
  - `info["dt"]`: the step's modelled real-robot seconds.
  - `info["discount"]`: γ^(dt/T0).
  - `info["action_mask"]`: the next state's 13-dim pose mask. It falls back to all-ones when there is no target (episode over).
  Rewards are unchanged, so counters keyed on reward values still work.
- **High-level option loop:** now sums the primitive steps' `info["dt"]` instead of recomputing it. The behaviour is identical.

## Learner and trainer

- **`orange_rl/training_callbacks.py`:** `ResumeCheckpoint` and `SaveBestModel` moved here from `run_hier_experiments.py`, which now imports them.
- **`run_fulltree_diagnostic.py` rewritten as the low-level v2 trainer:**
  - **Learner:** `replay_buffer_class=SMDPMaskedReplayBuffer`. The TD target therefore uses γ^(dt/T0) per step and a masked DDQN argmax (both were already in `MaskedDQN.train`). `FIXED_GAMMA` is now only the fallback.
  - **Output names:** `lowlevel_v2_lambda0.0_seed{S}` is the best model, and `..._final` is the model at the end of training. Results go to `results_lowlevel_v2.csv/.json` and TensorBoard logs to `tb_lowlevel_v2/`. The old `results_diagnostic_10k.csv` would have marked every seed as done and skipped training.
  - **Resume and save-best:** a checkpoint is written every 500 steps, and a rerun resumes from it. The checkpoint is deleted only after the results row is written, so a wedge during evaluation resumes straight into evaluation.
  - **Evaluation:** "reachable" now uses the env's IK census (`reachable_from_home`) instead of a 0.85 m sphere around the base. New metrics:
    - modelled time per tree;
    - picks per minute;
    - time-discounted picks Σγ^(t/T0);
    - pose-attempt success;
    - plan failures per tree.
    The tensor device bug is fixed.
  - **Flags:** `--seeds 0` trains one seed. `--smoke` runs 300 steps with 3 evaluation trees, starts fresh every time and writes separate files.
- **`run_hier_experiments.py`:** `LOW_LEVEL_CKPT` still points at v1, with a comment. v1 now receives the fractional input it was never trained on, so switch to `lowlevel_v2_lambda0.0_seed0` once it exists.

## Checks

- **`offline_checks/check_lowlevel_v2.py`:** 17/17 pass. It covers:
  - the normalised input;
  - `dt`/discount/mask for a pick, a plan failure, a skip and the clearing step;
  - the high level inheriting the time model;
  - the trainer config;
  - an end-to-end `MaskedDQN` run on a fake 13-action env (only legal poses taken; discounts and masks stored).
- **Existing checks** still pass: `check_learner_fixes`, `check_failure_handling` (38), `check_two_stage` (14), `check_planner_benchmark` (13) and `check_approach_roll` (6).

## Addendum 1: smoke run → file-extension fix

The smoke run trained 300 steps in 28 min and evaluated 3 trees. It surfaced one bug: names like `lowlevel_smoke_lambda0.0_seed0` contain a dot. SB3 adds `.zip`/`.pkl` only when a name has no suffix, and it read `.0_seed0` as one. As a result:
- the checkpoint, buffer and models were saved without extensions;
- the trainer's `.zip` lookups failed, so resume would never have triggered;
- evaluation fell back to the final model and overwrote the best one;
- the checkpoint was never cleaned up.

**Fix:** explicit extensions in `training_callbacks.py` and in every save/load in `run_fulltree_diagnostic.py`. The high-level names have no dot, so they were unaffected and still save to the same files. Regression checks were added to `check_lowlevel_v2.py` (20/20 pass).

**Smoke numbers** (an essentially untrained model; learning starts at step 200):
- 100% of census-reachable fruit picked;
- 44% of spawned fruit picked;
- 267 s modelled per tree;
- 1.12 picks/min;
- 68% pose-attempt success.

## Addendum 2: harvest metrics in TensorBoard

`training_callbacks.HarvestTimeLogger` is now wired into the low-level trainer. Next to SB3's `rollout/*` and `train/*` curves, it logs four per-episode training metrics, averaged per log dump (every 4 episodes):
- `harvest/ep_time_s` (sum of `info["dt"]`);
- `harvest/picks_per_ep`;
- `harvest/picks_per_min`;
- `harvest/pose_success`.

The reward curve alone does not show time. 22/22 checks pass.
