# Changelog 2026-10-07: flat-cluster fallback tracking

When `_spawn_cluster` rejects 8 layouts in a row, it falls back to the old flat cluster (fruit, no tree) for that episode. This was seen at the resume of low-level v2 training. Until now its frequency was unknown, and fallback episodes counted as trees in every metric.

- **`ClusterFullTreeEnv`:**
  - `tree_fallback` (per episode) and `tree_attempts`;
  - `spawn_stats`: cumulative counts of episodes, trees and fallbacks, plus rejections by reason (`reject_home_collision`, `reject_deposit_blocked`, `reject_zero_fruit`, `reject_no_reach`, `reject_trunk`);
  - `info["tree_fallback"]` in `reset()` and every `step()`.
  Behaviour is unchanged.
- **TensorBoard:** `harvest/flat_fallback_frac`, the share of training episodes that were fallbacks.
- **Trainer evaluation** (`run_fulltree_diagnostic.py`):
  - a `[FLAT-CLUSTER FALLBACK]` tag on each affected eval tree;
  - new columns: `fallback_trees`, `trees_only_reachable_clearance`, `trees_only_ep_time_s_mean`, `trees_only_picks_per_min`;
  - `per_episode_fallback` and `spawn_stats_session` in the JSON.
- **`count_tree_fallbacks.py`:** resets only, no training.
  - `--seeds 9000-9029` reproduces the 30 eval trees, because a layout depends only on the reset seed.
  - `--consecutive N` follows a training-like sequence, giving a rate estimate.
  - `--apply-to results_lowlevel_v2.json` recomputes a finished run's eval on real trees only. The in-flight v2 run started before this change, so this is how its eval gets corrected.
- **Checks:** `offline_checks/check_tree_fallback.py` 12/12 (the real `_spawn_cluster` with Gazebo stubbed). Existing checks still pass.
- **Not applied to the running v2 training process:** it loaded the old code. Rebuild only after it finishes.

## Addendum 1: eval-only baselines for the low level

- **`run_fulltree_diagnostic.py --baseline random`:** evaluates a uniformly random LEGAL pose on the same 30 held-out trees, with no training. This measures what the action mask achieves on its own.
- **`--eval-model FILE`:** evaluates any saved model the same way, e.g. the `_final` model against the best one (best = step 2500 in v2 seed 0).
- **Output:** rows go to `results_lowlevel_baselines.csv/.json`; the training results file is untouched.
- **Correcting the v2 eval:** after evaluating, the per-tree fallback flags from that eval recompute `results_lowlevel_v2.json` on real trees only. This replaces the separate `count_tree_fallbacks.py --seeds 9000-9029` pass.
- **Refactor:** `evaluate()` now takes a policy `act(obs, mask)` (`greedy_policy(model)`, `random_policy()`).
- **Checks:** `check_lowlevel_v2.py` 27/27.
- **Why:** v2 seed 0's training curves show no clear trend (picks/min ~2.0 throughout; `rollout/*` are 100-episode moving averages), and random legal poses before learning starts already scored reward ~33–38. Comparing best, final and random on the same trees decides whether low-level training adds anything and whether 5000 steps per seed are needed.

## Addendum 2: deposit-IK seeding bug → low-level v2 seed 0 INVALID; fix; v3

**Symptom (resumed v2 run):** every tree attempt was rejected with "tree blocks the arm at the DEPOSIT pose", so the env fell back to the flat cluster each episode, and every pick logged "deposit move failed". Across the whole v2 run, picks per episode never averaged above 5.00 over 108 TensorBoard points (a flat cluster has exactly 5 fruit). Episodes were ~9 steps, against 16 on real trees in the smoke run. **v2 seed 0 trained on flat clusters, with no carries to the basket. It is invalid and was stopped at ~4k steps.**

**Cause:** the deposit configuration is solved once per process, with IK seeded from the joint record. `_hard_reset_to_home` publishes the home trajectory and sleeps without processing joint states, so in a fresh process the record is still the initial all-zeros. Probed on the live MoveIt, IK for the deposit pose gives:
- seeded from home: `[0.04, -1.18, 1.19, 1.56, 1.57, 1.61]`;
- seeded from zeros: `[-2.53, 4.32, -1.19, -4.70, -1.57, -4.11]`, a reach-around configuration that crosses the canopy side and that planning cannot reach from pick poses.

The outcome depends on timing: the smoke run happened to get a fresh joint state and spawned real trees. The census's first IK seed had the same flaw.

**Fix** (`cluster_full_tree_env.py`):
- `HOME_JOINTS` constant.
- `_solve_deposit_joints()`: IK seeded from `HOME_JOINTS`; rejects a solution that is in collision or deviates more than 2 rad in pan/lift/elbow from home. In that case it logs an error and disables the deposit, instead of silently rejecting every tree. It logs the accepted configuration once. Both solve sites (spawn, reset) use it.
- Census seeds: `HOME_JOINTS`, then the deposit configuration.
- `_hard_reset_to_home` override: after the base publish+sleep, processes joint states until the record is at home (3 s timeout, warns otherwise).
- Carry counter: `deposit_ok` / `deposit_failed` in `spawn_stats`, printed by the trainer.

**Trainer:** outputs renamed to v3 (`lowlevel_v3_*`, `results_lowlevel_v3.*`, `tb_lowlevel_v3/`), so a rerun never resumes the invalid v2 checkpoint. The v2 files stay on disk as a record.

**Basket position kept** at (0.45, 0.15), beside the robot. Between robot and trunk it would obstruct the approach paths (especially low approaches), put the deposit pose at the canopy (more trees blocking it) and occlude the global camera. The user places the real basket to match the sim.

**Checks:** `offline_checks/check_deposit_seed.py` 7/7. It reproduces the bug with the two live IK solutions: home seed used despite a zero record, reach-around and in-collision solutions refused, census seeds, homing waits for joint states, both sites use the helper. `check_failure_handling` stub updated for the explicit home seed (38/38). All other checks pass.

**Possibly affected earlier:** high-level smoke runs since the deposit was introduced (10-05) may also have run on flat clusters, depending on timing. Treat them as unverified. The planner benchmark was not affected (it reported valid deposit starts on 7 of 9 trees).

## Addendum 3: fixed deposit configuration (IK seeding was not enough)

The first test after Addendum 2 caught the sanity check firing: the home-seeded IK still returned the reach-around (`[3.75, -1.49, -1.75, ...]`; 3.75 = -2.53 + 2π), and the deposit was disabled. Probing the live `/compute_ik` 12 times from the home seed gave the reach-around **10 of 12 times**. When it does not converge from the seed, the solver restarts from random guesses, so the seed barely matters.

**Fix:** `DEPOSIT_JOINTS = [0.0369, -1.6532, 1.7463, -1.6639, -1.5708, -1.5339]`, a fixed "taught" drop-off configuration (elbow up, wrist down, near UR's ready posture). IK is no longer used for the deposit.
- **Verified:** live FK puts tool0 at (0.450, 0.150, 0.450) with quat (1, 0, 0, 0); the configuration is collision-free in the scene; an offline UR5e DH forward-kinematics check gives the same pose.
- **Still guarded:** `_solve_deposit_joints` checks it once per process (≤ 2 rad from home, collision-free) and fails loudly otherwise.
- **Real rig:** teach the same joint configuration as the drop-off pose. Moving the basket means re-deriving it.

**Test-run evidence (deposit disabled by the guard):** 7/7 consecutive resets gave real trees (8–16 fruit, 6 of 7 on the first attempt). The tree generator itself is fine; the earlier fallbacks came from the deposit configuration. The fallback rate with the deposit check active still needs confirming.

**Open item noted:** approach goals also come from the same IK. If those land on random arm postures as well, that adds noise to the low level's pose outcomes. To measure: log the joint-space distance of each approach goal from the current configuration inside the env. A first probe with hand-built poses was inconclusive (2 of 3 poses unreachable).

`check_deposit_seed.py` 7/7 (fixed configuration, no IK, DH-FK pose check, reach-around / in-collision refused, census seeds, homing waits for joint states). Other checks pass.

## Addendum 4: smoke passes (trees + carries); IK-goal diagnostic added

**Smoke after the fixed deposit pose:**
- 22/22 episodes were real trees, 0 fallbacks.
- Carries: `deposit_ok` 110, `deposit_failed` 1.
- Layout rejections: 5 no-reach, 2 home collision, none at the deposit pose.
- The deposit fix is confirmed.

Same 3 eval trees as the 10-06 smoke, both models essentially untrained:

| | 10-06 smoke | 10-07 smoke |
|---|---|---|
| reachable fruit picked | 15/15 | 11/15 |
| plan failures per tree | 2.3 | 6.3 |
| pose success | 68% | 37% |

Every attempt after the first now really starts from the deposit configuration. Suspect: approach IK goals landing on distant arm branches (the deposit IK did so 10/12 times). Measured before the v3 training run.

**IK-goal diagnostic:**
- **Base env:** `_execute_approach` records in `_last_exec`:
  - `goal_dist` (sum |q_goal - q_now| over the 6 joints);
  - `goal_maxjoint`;
  - MoveIt's `error_code`.
- **Step info:** `ClusterFullTreeEnv.step` passes on `ik_goal_dist`, `ik_goal_maxjoint`, `plan_ok`, `plan_s`, `traj_s`, or `ik_failed` when live IK found no goal.
- **TensorBoard** (`HarvestTimeLogger`): `ik/goal_dist`, `ik/plan_success`, `ik/goal_dist_success`, `ik/goal_dist_fail`.
- **Eval:** a table of plan success, median motion time, median planning time and the share with a single-joint change > π, by goal distance (0–3, 3–6, 6–10, > 10 rad). New CSV columns: `planned_success_rate`, `ik_failed_attempts`, `goal_dist_median`, `goal_dist_median_success`, `goal_dist_median_fail`. Per-attempt detail goes in the JSON.
- **`--episodes N`** for shorter eval-only runs.

**Checks:** `offline_checks/check_ik_goal_diag.py` 6/6 (real `_execute_approach` with MoveIt stubbed). All other checks pass.
