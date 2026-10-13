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

## Addendum 1: vision framework started (offline only; no env changes)

**User decisions:**
- geometric sensor model; foliage modelled;
- global camera first, wrist camera in the main plan;
- the system knows only what the sensor reports; contact penalty live;
- leaves block vision, not motion;
- leaf placement to match a real small orange tree;
- wood known to the planner only as a starting point;
- detection decided once per view (option B);
- no overhead mount; mount low on the left side;
- the YOLO detector to be retrained from fresh data.

**Work done:**
- **`offline_checks/camera_placement_study.py`** (ledger R15): the current real mount would see ~3% of the reachable fruit on the simulated tree; candidate mounts ranked with and without leaves.
- **`orange_rl/vision_model.py`** (new; plain numpy, no ROS):
  - `generate_foliage` (10 × 5 cm leaf ellipses on shoots, count tied to leaves-per-fruit, deterministic per seed);
  - `leaves_block` (ray–ellipse test);
  - `GlobalCamera` (default = the chosen mount; field of view, depth window, visibility share against leaves, wood, other fruit and the arm);
  - `FruitDetector` (option B, fixed position error per view);
  - `tree_geometry(env)`.
- **`offline_checks/check_vision_model.py`**: 30 checks pass.
- **Ledger R16:** with the botanical model at 35 leaves per fruit, the chosen mount detects ~70% of reachable fruit at the start (mid-height mount 55%, 1.2 m tripod 38%).
- **`docs/FOLIAGE_PROPOSAL.md`**: proposal, decisions, the real-tree figures used and the measurements still needed.
- **`run_hier_eval_only.py --trees N`** (c979de3): final RQ2 table fixed at 90 trees.

**Not modelled in Gazebo:** the camera and the leaves exist only in the sensor model.

**Next:** the perception environment (fruit map from detections, masks, planning scene limited to detected fruit, contacts with undetected fruit).
