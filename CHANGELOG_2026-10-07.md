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
