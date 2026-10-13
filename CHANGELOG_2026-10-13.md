# Changelog 2026-10-13: time budget set; high-level training prepared

Rule comparison and calibration: see `CHANGELOG_2026-10-12.md` Addendum 3 and `docs/RESULTS_LEDGER.md` R14.

- **`TIME_BUDGET_S = 214.0`** in `run_hier_experiments.py`. Nearest-first reaches 80% of reachable fruit at 214 s on the 30 held-out trees with low level v3. Fixed before any learned result. Recalibrate if the low level changes.
- **`training_callbacks.SequencerLogger`**, wired into the high-level trainer. TensorBoard `hl/*`:
  - `reach_clearance` (share of reachable fruit picked when the episode ends, i.e. within the budget);
  - `picks_per_ep`, `options_per_ep`, `failed_option_frac`;
  - `ep_time_s`, `unlocked_picks`.

  The high-level step info now carries `reach_picked` and `n_reach`.
- **End-of-training model kept.** The high-level trainer also saves `hier_v5_final_seed<N>.zip`, and `run_hier_eval_only.py` reports it as extra rows. "Best by training reward" was partly tree luck at the low level.
- **Plan-failure reasons.** `ClusterFullTreeEnv.step` counts failed plans by MoveIt error code (`plan_fail_code_<code>`) and by instant (< 1 s) versus slow in `spawn_stats`, which every evaluation prints. `info["plan_code"]` is set; the low-level eval detail gets `code`. This is to identify the instant rejections (ledger R13).
- **Checks:** `check_hier_baselines.py` 16/16, `check_ik_goal_diag.py` 8/8; others pass.

**Expected training time:** the rule evaluation took 88 s per tree for 6.9 options. With the budget, about 75 s per tree for about 5.4 options, so about 14 s per decision and 3,000 decisions ≈ 11–12 h. Resumable from 500-step checkpoints.
