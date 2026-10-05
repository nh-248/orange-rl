# Change log — 5 October 2026

Follows `CHANGELOG_2026-10-04.md`. Not yet run in Gazebo.

## Why: the quick planner benchmark (4 Oct, 22 problems × 4 planners)

The outcome was set by the **problem**, not the planner:
- 8 problems solved (6 by every planner);
- 8 problems where no planner found a path in 4 s;
- 6 problems where every planner's path was rejected by MoveIt's own final check (`INVALID_MOTION_PLAN`, −2);
- 4 of the 29 accepted paths collide when re-checked at 0.05 rad.

Two causes:
1. **Coarse path collision checking.** `longest_valid_segment_fraction: 0.005` means a check every ~0.14 rad, about 11 cm of gripper travel, so thin branches fall between checks.
2. **Free-space planning straight to a grasp pose inside the canopy.** The corridor check verifies only the last straight segment, not how the whole arm gets in.

## Changes

**MoveIt config** (`src/Universal_Robots_ROS2_Driver/ur_moveit_config/config/ompl_planning.yaml`, the workspace copy that overrides `/opt`): `longest_valid_segment_fraction` changed from 0.005 to **0.001** (~0.03 rad, ~2–3 cm of gripper travel between checks). Use the same value on the real robot.

**Two-stage approach** (`cluster_foliage_env.py`, `cluster_full_tree_env.py`, `cluster_full_tree_hier_env.py`):
- `TWO_STAGE = True`, `STANDOFF_DIST = 0.15` m. `_standoff_point(pose)` returns the flange position 0.15 m back along the approach line.
- **Execution** (`ClusterFullTreeEnv._execute_approach`):
  1. IK for the stand-off, same orientation as the pre-grasp.
  2. Free-space plan and execute to the stand-off (`_move_to_joints`, shared planner settings).
  3. Straight-line move into the pre-grasp (`_cartesian_move`: `/compute_cartesian_path` with a 1 cm step, collision-checked, ≥ 99% of the line required, then run via `/execute_trajectory`).
- **After the pick** (`_after_pick`): Cartesian retreat back to the stand-off, then plan to the basket.
- **Geometry consistency:**
  - `_pose_in_workspace` requires the stand-off to be in reach as well;
  - the corridor (`_corridor_clear`) and the fruit-blocker check (`_approach_blockers`) start at the stand-off point.

  Offline (300 trees), the share of fruit with a usable approach is unchanged (53%); fruit-only blocking goes from 4% to 5%.
- **Time model:**
  - `_last_exec["exec_s"]` = motion actually executed. It includes the stand-off move even if the straight-in move then fails, and the high level pays for it.
  - The retreat is added to the carry time (×5 real-speed scale).
- `TWO_STAGE = False` restores the single-stage behaviour.

**Planner benchmark** (`planner_benchmark.py`):
- `--mode two_stage` (default) benchmarks planners on reaching the **stand-off**. The straight-in move is checked once per problem (planner-independent); its duration is added to the motion time, and approaches where it's infeasible are counted and dropped. `--mode direct` is the old version, for comparison.
- Also new: the CSV name carries the mode, the arm-capsule model is corrected, and the solvable/timeout/invalid columns from 4 Oct are included.

**Offline checks:** new `check_two_stage.py` (14 pass: geometry, execution flow and timing, retreat, time model). `check_failure_handling.py` runs single-stage (its stub poses are artificial): 38 pass. `check_planner_benchmark.py`: 13 pass. `check_learner_fixes.py`: pass.

## To verify in Gazebo

1. Rebuild **both** packages and **restart MoveIt**, because the OMPL config is read at launch.
2. Run `planner_benchmark.py --quick --mode direct`. Compare with 4 Oct to isolate the effect of the finer checking: expect fewer −2 rejections and recheck collisions, possibly longer planning.
3. Run `planner_benchmark.py --quick` (two-stage). Expect far fewer "no path" problems.
4. Run `sanity_full_tree.py`: it exercises the real two-stage execution and retreat. Watch planning failures per pose attempt, compared with 45–52% before.
