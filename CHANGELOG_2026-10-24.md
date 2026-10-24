# Changelog 2026-10-24

- **demos_v8 finished** (2026-10-23 19:32 → 22:57, one attempt): 841 nearest-first decisions on 150 training trees → `demos_nearest_v8.npz`.
  - Against v7 (env-v4): 800 picks vs 775; failed options 4.9% vs 5.6%; trees ended by the budget 51 vs 63 (243 s vs 214 s); median decision duration 36.2 s vs 32.5 s (the retreat).
  - Two carries failed for good (trees 50097 and 50106). Tree 50106 was stuck for the rest of the tree (10 failed options; it was also v7's worst, with 7).
  - move_group log: 65 start states in collision, mostly the forearm / upper arm against a FRUIT.
- **Health counters were not logged by demo collection or training.** Added:
  - `collect_demos` prints each tree's retreat / recovery / failed-carry / failed-plan counters;
  - `SequencerLogger` writes `env/retreat_*`, `env/recovery_*` and `env/deposit_failed` per training episode to TensorBoard.
  - `check_pose_usage` extended. All 28 checks pass; install rebuilt.
- **New `orange_rl/diag_trees.py`:** replays nearest-first on chosen trees and prints their health counters (to diagnose a specific tree).
