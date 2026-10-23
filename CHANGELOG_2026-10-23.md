# Changelog 2026-10-23

- **R26 final** (13 models, run `eval_v7` finished 2026-10-22 21:58, one attempt): see results ledger R26.
  - No learned sequencer beats nearest-first under full knowledge.
  - v7i is tied with nearest-first at every snapshot.
  - v7 starts below and catches up by snapshot 2,000.
  - v7i − v7 for the end-of-training models: +4.3 (+1.6 to +7.2), robust to simulator-fault trees.
  - Analysis: `orange_rl/analyze_eval_v4.py` → `experiment_results/eval_v4/analysis_r26.json`, figure `docs/presentations/snapshot_curve.png`.
  - Deck: results slide finalised, new snapshot-curve slide.
- **env-v5 switched on:** `RETREAT_DIST = 0.06` and `EVAL_VERSION = 5`. Results go to `experiment_results/eval_v5/`, census `census_cache_eval_v5.json`. `run_fulltree_diagnostic.py` now uses the v5 census, so the v4 cache is never overwritten.
- **Stale install found and guarded.**
  - The scripts run from `src/` but import the package `orange_rl` from the colcon install tree, through PYTHONPATH.
  - The install copy dated from commit c09377f (2026-10-19 16:29, env-v4). Without a rebuild, the env-v5 rules run would have executed env-v4 code while writing to the v5 folders.
  - **Effect on past results: none.** Every change since c09377f in the imported modules was either off (retreat), a no-op at 0 (retreat corridor), logging only (`_last_cart_path`), or script-level (`--seeds`, `_same_weights`). v7i/v7 training, R24 and R26 ran genuine env-v4 code.
  - **Fix:** `colcon build --packages-select orange_rl` (install now identical to the source).
  - **Guard:** `run_hier_eval_only.py` and `run_hier_experiments.py` refuse to start if any installed module differs from its source file. The message says to rebuild.
  - **Rule from now on:** after any code change, run `cd ~/agri_ws && colcon build --packages-select orange_rl` before a simulator run.
- **Checks updated for env-v5:**
  - `check_retreat` now expects the retreat on.
  - `check_wood_margin`, `check_two_stage` and `check_lateral_scene` test their own property with the retreat at 0 (the retreat is covered by `check_retreat`).
  - All 27 offline checks pass, and `check_supervise.sh` passes 7/7.
- **Pose-usage log (user request): every run now records which of the 12 approach poses (and skip) the pose selector chose, and which ended in a pick.**
  - Evaluation (`run_hier_experiments.evaluate`): each tree record gets `poses = {chosen[13], picked[13]}`, the delta of the env's cumulative counters, so one tree's numbers never leak into another. `aggregate()` adds the totals `pose_chosen` / `pose_picked`. Records from before today give None.
  - `run_hier_eval_only.py` writes `eval_v<N>/pose_usage_v<N>.csv` after every arm. Per arm it records: % of decisions per pose and skip; the same grouped by side (+x, +y far, −x, −y robot side) and by height (level, above, below); picks and success % per pose. It also prints one line per arm.
  - Training (`SequencerLogger(pose_log=...)`): TensorBoard `ll_pose/share_p0 … share_skip` per episode, plus `pose_usage_<prefix>_seed<N>.json` with running totals that continue across a resume.
  - Low-level evaluation (`run_fulltree_diagnostic.evaluate`, RQ1): the counters are reset per evaluation and returned as `pose_chosen` / `pose_picked`.
  - Checks: `check_pose_usage.py` 14/14 (new); `check_hier_baselines` text match updated. All 28 offline checks pass. Install rebuilt.
- **env-v5 training is "v8"** (`hier_v8`, `hier_v8i`, `hier_v8p` …; demonstrations `demos_nearest_v8.npz`, collected in env-v5). Under the old names, a v7i run in env-v5 would have resumed the env-v4 checkpoint and treated seed 0 as finished. Checks updated (`check_residual_prior`, `check_imitation`, `check_eval_snapshots`, `check_hier_baselines`). All 28 pass; install rebuilt. Empty `tb_hier_v8*` folders made by importing the module in the checks were removed.
- **First env-v5 run stopped (13:15) after a health check; ledger R27.** The unchecked 6 cm retreat dragged the wrist links into laterals and the basket. The carry then failed and the arm stayed stuck for the rest of the tree (nearest-first 56 vs 72 picks on 12 trees).
- **Fix:**
  - The retreat is executed only if MoveIt (`/check_state_validity`) accepts the whole arm at every waypoint after the first 2 cm (`RETREAT_FREE`); otherwise it is skipped (`retreat_skipped`), which is the env-v4 behaviour.
  - A failed carry triggers a validated back-out (`RECOVERY_DISTS` 4 / 8 / 12 cm) and one retry (`recovery_ok` / `recovery_failed`).
  - The retreat corridor extension and the census `|ret` tag are removed (superseded): masks and census are the env-v4 ones.
  - `_cartesian_move` is split into `_cartesian_plan` + `_cartesian_execute`; new `_validated_back_out`.
  - The flawed partial run is archived (`eval_v5_discarded_2026-10-23`, `supervise/rules_v5_discarded_2026-10-23`, `census_cache_eval_v5_discarded_2026-10-23.json`). `census_cache_eval_v5.json` is a copy of the v4 cache (identical signature), so reachable sets match R24/R26 exactly.
  - Checks: `check_retreat.py` rewritten (17 tests); all 28 offline checks pass; install rebuilt.
- **R28 final; time budget re-calibrated 214 → 243 s** (nearest-first's 80% point in env-v5, from the rules only; user agreed). `check_hier_baselines` updated. Analysis: `orange_rl/analyze_rules_v5.py`.
- **Carry recovery: partial retrace of the approach path** (user decision, after the R28 diagnosis showed the stuck arms were self-collisions in folded postures):
  1. Drive back along the recorded approach path only until MoveIt finds `RETRACE_MARGIN` (2) consecutive collision-free waypoints, then plan the carry normally.
  2. If that carry fails: a full retrace to the start of the approach. When that start is the deposit pose, the retrace completes the carry.
  3. No recorded path: the validated back-out as before.
  - Retrace motion uses the approach's own timing reversed and is charged as retreat time (approach speed, ×`REAL_TRAJ_SCALE`).
  - New: `_recover_carry`, `_retrace_approach`, `_execute_joint_path`. The approach records `path_t` and, on success, `_approach_path` (reset per approach).
  - Counters: `recovery_retrace`, `recovery_full_retrace`, `recovery_backout`, `recovery_failed` (replacing `recovery_ok`).
  - Checks: `check_retreat.py` 23/23 (6 new). All 28 offline checks pass; install rebuilt.
  - **Not yet exercised in Gazebo:** the demonstration run is its first live test. Count the `recovery_*` counters afterwards.
