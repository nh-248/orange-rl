# Changelog 2026-10-18: start-state rejection artefact found and fixed; evaluation v2

## Finding (results ledger R20)

- **What it is:** MoveIt rejects a trajectory at once when the simulated arm is more than 0.01 rad from the plan's start ("start point deviates from current robot state", CONTROL_FAILED −4). In Gazebo the arm sometimes has not settled from the previous motion, and the env counted these rejections as failed attempts.
- **How much it varies:** the rate differs by session, from 0.8% (the v5 evaluation, R17) to 19.9% (today's control re-run) of executions, according to the move_group logs.
- **Evidence:** the same v5 model cleared 77.6% and 75.9% within 214 s in two sessions.
- **Consequences:** R17 and R19 are now PROVISIONAL (session confound). R13's "instant rejections" are this artefact.

## Fix

- **Retry:** `ClusterOrangeApproachEnv._move_group_result()` sends every MoveGroup goal (approaches and the deposit move). On CONTROL_FAILED within 0.75 s of the end of planning, it waits 0.5 s for the arm to settle and sends the goal again, up to 2 retries. A failure partway through a motion, or any other error code, is returned unchanged.
- **Time:** the modelled time uses the successful attempt; the retries cost wall-clock time only.
- **New run statistics:** `exec_start_rejected`, `exec_start_retry_ok`, `exec_start_retry_other`, `exec_start_retry_gave_up`.
- **Evaluation v2:** `run_hier_eval_only.py` now writes `eval_baselines_partial_v2*.json` and `eval_curves_v2*.json`, with `eval_version` in the metadata, so results from before and after the fix never mix. The v1 files stay on disk untouched as the evidence for R14/R17/R19.
- **Control files:** the control re-run left `hier_v5ctrl_seed0.zip` (a copy of `hier_v5_seed0.zip`) and `results_hier_v5ctrl.csv`. Keep them with `eval_v5_control.log`.

**Checks:**
- `check_exec_retry.py` 9/9 (new);
- `check_hier_baselines` 24 (one test's metadata updated), `check_eval_snapshots` 7;
- `check_gazebo_guard` 16, `check_perception_env` 30, `check_tree_fallback` 12, `check_deposit_seed` 7, `check_closest_ik` 19.

## Next

1. Re-evaluate everything in one set-up with the fix: the seven rules plus v5 and v6r (best, final, snapshots 1,500 / 2,500), about 9-10 h.
2. Then the perception rules.

No retraining: the models are judged on equal terms. They were trained with the artefact adding noise, which the thesis will state.

## Addendum 1: the real cause (evening)

- **Retry mostly ineffective:** the settle-and-retry fix rescued only 2 of 11 rejection streaks in the v2 run.
- **What the MoveIt log showed:** "Start state appears to be in collision" (forearm against a lateral, or gripper against the forearm). MoveIt's start-state-fix adapter then plans from a jiggled state, and execution rejects it.
- **Live check:** the arm controller showed the shoulder blocked 0.087 rad short of its reference at rest in 6% of samples.
- **Bug:** laterals went to MoveIt at the fixed class length 0.26 m (`ClusterFoliageEnv.BRANCH_LENGTH`) instead of their own random 0.15–0.30 m. Gazebo had the true lengths, so MoveIt had phantom wood beyond short laterals and was missing the tips of long ones.
- **Fix:**
  - `_add_branch_to_scene(..., length, radius)`; `_update_planning_scene` passes each lateral's own size; lateral dicts carry `radius`.
  - The census signature gets `|lat2`; evaluation v3 (`eval_*_v3*.json`, `census_cache_eval_v3.json`); the low-level eval cache also moved to `census_cache_eval_v3.json`.
  - The v2 run was halted; its partial file is kept as a record.
- **Scope:** every MoveIt-based result since the laterals got random lengths used the mismatch (results ledger R20). The settle-and-retry stays as a harmless safety net.
- **Checks:**
  - `check_lateral_scene.py` 4/4 (new);
  - `check_eval_snapshots` 7, `check_exec_retry` 9 (version expectations generalised);
  - `check_census_cache` 9, `check_scene_purge` 7, `check_tree_fallback` 12, `check_perception_env` 30, `check_hier_baselines` 24, `check_camera_mount` 9, `check_deposit_seed` 7.

## Addendum 2: imitation start for the high level (user decision)

- **`orange_rl/imitation.py`** (DQfD-style, Hester et al. 2018):
  - `collect_demos`: nearest-first plays training trees and stores full transitions. It is resumable.
  - `dqfd_pretrain`: masked Double-DQN TD loss plus a margin loss, with DQfD's 0.8 scaled to our reward, i.e. 8.0. Margin-only augmentation (`subset_rule`): each demo state with a random subset of fruit hidden, labelled with nearest-first's choice.
  - `demos_into_buffer`: the demos stay in the replay memory during fine-tuning.
- **Trainer** (`run_hier_experiments.py`):
  - `--collect-demos N`: training seeds 50,000+, never validation or test trees; output `demos_nearest_v7.npz`.
  - `--imitation`: pretrain 6,000 steps, then fine-tune. Exploration starts at 0.2, not 1.0, because the pretrained policy is already competent. The pretrained model is saved as snapshot step 0.
  - `--steps N`.
- **New names:** models trained after the lateral fix are `hier_v7` (from scratch), `hier_v7r` (prior), `hier_v7i` (imitation), with suffix `p` for perception. v5/v6r stay old-environment models (reach them with `--models` / `--also`).
- **Offline evidence** (synthetic set env, `check_imitation.py` 15/15):

  | setting | copies nearest-first (seen states) | on unseen trees | Q vs actual returns |
  |---|---|---|---|
  | ~700 demonstrations, 6,000 pretraining steps | 99% | 93% | correlation 0.94, mean error 19% |
  | ~200 demonstrations | — | 88% | — |
  | ~730 demonstrations | — | 95% | — |
  | TD only, no margin | 78% | — | mean error 42% |
  | TD + margin | — | — | mean error 32% (3,000 steps), 19% (6,000 steps) |

  More pretraining steps improve both the ranking and the values; with TD only, the values carry the usual overestimation bias.
- **Tests updated for the v7 names:** `check_residual_prior`, `check_hier_baselines`, `check_eval_snapshots`.

## Addendum 3: evaluation health monitor, own run folder, TensorBoard (user request)

- **Own folder:** everything one evaluation writes goes to `experiment_results/eval_v3/` (`eval_v3_perception/`, `eval_v3_smoke/`, ...):
  - per-tree results (`eval_baselines_partial_v3.json`) and curves;
  - `health_per_tree.csv`, `health_moveit_per_arm.csv`, `health_alerts.txt`;
  - a TensorBoard log in `tb/`.

  The census cache stays shared in `experiment_results/census_cache_eval_v3.json`.
- **Per tree:** `run_hier_experiments.evaluate` records what the env counted during each tree in `record["health"]`: failed plans by MoveIt code, start-state rejections, retries and give-ups, failed carries, layout rejections, fallback and wall time. It then calls `EVAL_TREE_HOOK`.
- **`Health`** (`run_hier_eval_only.py`) writes the CSV and the TensorBoard scalars (`<arm>/clear_budget`, `failed_plans`, `start_rejected`, `retry_gave_up`, `deposit_failed`, `failed_option_frac`, `wall_s`, and `all_trees/*`).
- **Alerts** (`[HEALTH ALERT]` on screen and in `health_alerts.txt`) are raised for:
  - a tree with 3 or more failed plans;
  - any start-state rejection not resolved by retrying;
  - 2 or more failed carries;
  - a fallback tree;
  - 50% or more failed options.
- **Per arm:** MoveIt's own `move_group` log is counted per arm (executions, start-state rejections, start states in collision). It alerts on any start state in collision or a rejection rate above 2%; this is the check that would have caught the lateral bug.
- **Checks:** `check_eval_health.py` 8/8 (new); `check_eval_snapshots` 7 (now writes to a temp run folder); `check_hier_baselines` 24; `check_exec_retry` 9; `check_lateral_scene` 4; `check_imitation` 15.
