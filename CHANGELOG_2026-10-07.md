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
