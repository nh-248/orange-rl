# Changelog 2026-11-07

- **Audit before the first env-v6 run** (user request; ledger R57; commit b5e0676). It covered the time discount, lower → upper feedback, update schedule and class hierarchy. Two fixes:
  - **`run_fulltree_diagnostic.AlignedLowLevel` (direct topology):** after the escape to park, the returned observation and next pose mask were the pre-move ones. They are now recomputed at park.
  - **`ClusterFullTreeHierEnv._ll_pose_mask_for`:** the forecast's mask used the old skip rule. Under v4 (`LL_FREE_SKIP`) drop is always legal, so the forecast is max(best pose, drop). The skip rule is now part of the forecast cache key.
- **Checks:** `check_lowlevel_v4.py` (+1), `check_ll_forecast.py` (+1). Suite passes (46). Install rebuilt and identical to src (nothing running).

- **R58 (commit fb8eebe): audit follow-ups** (user agreed R57 items 1–5).
  - `HL_MAX_STEPS` 60.
  - IK-aware `_census_deadlock_count` (flag + `census_deadlock_fruit` + evaluator health alert).
  - `--test` / `--select-from` (test trees 9100–9189; dwell caps chosen on the validation records).
  - The v4 trainer keeps the best or the final selector by fruit/h as `_selected`; the high level loads `_selected`.
  - New sequencer outcome `dropped` (slot 14, cap 3; `HL_FEATURES` 16, obs 329); the pose selector's skip is classified as blocked / dropped / plan_fail.
  - New `check_audit_r58.py`; suite 47/47; install rebuilt.

- **R59 (commit cc62e40): no old environments; drop cost.**
  - New `orange_rl/provenance.py` and `ClusterFullTreeEnv.ENV_REVISION = "6-R59"`. Stamped on and checked for:
    - the census key, evaluation META and `eval_curves` meta (`--select-from`);
    - HL results rows, checkpoints, model sidecars and demonstrations;
    - the pose selector's meta (checked before the env is built), LL results rows, resume and `--eval-model`;
    - option logs.
  - `--cross-version` overrides.
  - `run_fulltree_diagnostic.py`: stale-install guard.
  - Evaluator: unknown model generations refused.
  - No escape to park after a drop without motion (`info["dropped"]`, `info["moved"]`).
  - New `check_provenance.py`; suite 48/48; install rebuilt.

- **R60 (commit 2ba1745, tag `env6-R59`): one results folder per environment revision.**
  - `env_revision.py` and `paths.py` (`experiment_results/env6-R59/`, `MANIFEST.md`, `RUNS.log`).
  - The runners, option logs, `extend_check` and `supervise.sh` write there; folders are made at run start.
  - Removed 16 empty TensorBoard folders from the flat folder.
  - Added `docs/PIPELINE.md` and `experiment_results/README_FOLDERS.md`.
  - New `check_results_folder.py`; suite 49/49.

- **R62: code with obsolete results moved to `orange_rl/legacy/`.**
  - 35 modules moved with `git mv`; their imports of one another now read `orange_rl.legacy.*`; `legacy/README.md` lists them with reasons.
  - Guard: every legacy file imports `orange_rl.legacy`, which refuses unless `ORANGE_RL_ALLOW_LEGACY=1`; `setup.py` installs the subpackage.
  - `planner_benchmark.py` / `plot_planner_benchmark.py` default to the revision's results folder.
  - `docs/PIPELINE.md` updated; new `check_legacy.py`.

- **R61 escape back-out (fruit to fruit; user decision):** when the direct move to park fails (escape, end stow, final look), retrace the approach paths executed since the arm left park (newest first, park after each), then the validated straight back-out; time charged; basket unchanged. `ESCAPE_BACKOUT`, `ESCAPE_TRAIL_MAX` 8, counters `<stat>_backout_ok`. ENV_REVISION 6-R61 (folder env6-R61). New `check_escape_backout.py` (11). Evidence: direct smoke (env6-R59) 23/88 escapes and 3/24 stows failed.
