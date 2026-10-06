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

## Addendum: results of the Gazebo checks, and follow-up changes

**Results.**
- **Finer checking (0.001), direct mode:** recheck collisions 12–25% → **0%**; MoveIt self-rejections 27–32% → 10–20%; success 27–36% → 40%.
- **Two-stage:** success unchanged at **40%**. Sanity pose-attempt success 51% → 38%, per-reachable 96% → 89%. Motion time about **+27% per pick** (RRTConnect 19.7 → 25.1 s at real speed). Its only benefit is clearance (median ~11–12 cm vs ~2 cm).
- **Planners:** all solved the same problems. RRTConnect had the fastest successful plans (0.07 s) and the best expected time per pick in both modes.
- **Tree 3 of 3: no problem solvable in either mode.** Suspected cause: the tree blocking the arm at its **deposit pose**, which is the start of every plan.

**Changes.**
- `TWO_STAGE = False` (code kept; revisit on the real robot for its clearance margin).
- `PLANNER_ID = "RRTConnectkConfigDefault"`. Use the same on the real picker, which currently runs RRT* with 15 s, i.e. ~15 s of planning per pick.
- **Deposit pose:**
  - its IK is now solved inside `_spawn_cluster`, right after teardown, with **no tree in the scene**. A tree can no longer make it fail and disable the deposit for a whole run;
  - every new layout is checked with `/check_state_validity` at the deposit configuration and **regenerated if the tree blocks it**, as for the home pose. `_deposit_blocked` counts these;
  - the benchmark prints "deposit start state free/BLOCKED" per tree. Offline stub test: the IK is solved once with 0 branches present, and 2 blocked layouts lead to 2 regenerations.
- **Benchmark:** `--mode` now defaults to `direct` (matches the env). Each problem records `inside` (the pre-grasp is closer to the trunk axis than the fruit, i.e. the approach comes from the trunk side), and the summary prints planning success **inside vs outside**.

**Global vs local approach directions** (`offline_checks/compare_approach_frames.py`, 200 trees, 939 in-reach fruit, geometry only):

| directions | from inside canopy | usable cands | usable / fruit | fruit ≥1 usable (from outside) | fruit ≥1 free of fruit |
|---|---|---|---|---|---|
| world-fixed (today) | **45%** | 70% | 8.4 | 96% (96%) | 94% |
| outward fan | 0% | 75% | 9.0 | 96% (96%) | 88% |
| outward + robot fan | 13% | 81% | 9.8 | 96% (96%) | 91% |

45% of today's candidates come from the trunk side. Coverage is *not* the issue, though: 96% of in-reach fruit already have a usable approach from outside. Local frames add options but not coverage. **Decisive test:** the next benchmark's inside/outside success split. If inside approaches plan far worse, switching to tree-relative directions (a low-level action change, with the low-level retrain) is justified.

## To verify in Gazebo

1. Rebuild **both** packages and **restart MoveIt**, because the OMPL config is read at launch.
2. Run `planner_benchmark.py --quick --mode direct`. Compare with 4 Oct to isolate the effect of the finer checking: expect fewer −2 rejections and recheck collisions, possibly longer planning.
3. Run `planner_benchmark.py --quick` (two-stage). Expect far fewer "no path" problems.
4. Run `sanity_full_tree.py`: it exercises the real two-stage execution and retreat. Watch planning failures per pose attempt, compared with 45–52% before.

## Addendum 2: 15-tree benchmark (direct mode, RRTConnect vs EST, 568 calls, 142 problems)

| planner | success | timeout | invalid | plan s (ok) | motion s (real) | E[s]/pick | collisions |
|---|---|---|---|---|---|---|---|
| **RRTConnect** | 69% | 30% | 0% | 0.08 | 19.0 | **20.9** | **0%** |
| EST | 70% | 30% | 0% | 0.28 | 20.2 | 22.3 | 1% (1 path) |

- **Planner settled: RRTConnect.** Same success, fastest plans, best expected time per pick, and the only planner with zero recheck collisions (EST returned one colliding path, even at 0.001).
- **Approach direction matters.** Problems solvable at all: **outside 71/88 (81%) vs inside (trunk side) 28/54 (52%)**. That's a 29-point gap, ~3.6 standard errors at the problem level. 38% of sampled problems were inside approaches. With world-fixed azimuths, approaches from the trunk side are about **2.5× as likely to be unplannable** (48% vs 19%).
- 0% self-rejections across all 15 trees: the deposit-pose check holds.

## Addendum 3: tree-relative approach directions (setting added, default unchanged)

- `ClusterOrangeApproachEnv._approach_azimuths()`: the 4 approach directions now come from this one method (base: world-fixed 0/90/180/270°, identical to before).
- `ClusterFullTreeEnv.APPROACH_FRAME`: `"world"` (default, unchanged), `"outward"` (fan centred on trunk → fruit) or `"outbot"` (fan centred halfway between outward and fruit → robot). Fan `APPROACH_FAN_DEG = (-67.5, -22.5, 22.5, 67.5)`; same 3 heights. Masks, census and high-level accessibility all use `_get_candidate_pose`, so they follow the frame automatically.
- **A frame other than `world` changes what the low level's 12 actions mean** → adopt it together with the low-level retrain.
- `planner_benchmark.py --approach-frame world|outward|outbot`; the CSV name carries the frame.
- `compare_approach_frames.py` now asserts the env reproduces its geometry for all three frames: OK.
- The fallback options (hard mask, outside-first fallback, letting the low level learn) are pinned in OPEN_ITEMS.md.

## Addendum 4: tree-relative directions benchmarked: worse as implemented

15 trees, RRTConnect, `--approach-frame outbot` vs the world-frame run:

| frame | success | timeout | E[s]/pick | motion s (real) | median joint path |
|---|---|---|---|---|---|
| world | **69%** | 30% | **20.9** | 19.0 | **4.3 rad** |
| outbot | 56% | 44% | 29.8 | 26.6 | 10.4 rad |

By approach slot:
- **World:** from the robot side (−y) 79% / 3.7 rad; from the sides 64–72% / 4.2–6.0 rad; from behind (+y) 22% / 9.4 rad.
- **Outbot:** every fan slot has long paths (median 6.7–12.1 rad), including the central slots that point roughly at the robot.

Trunk-side approaches are still worse in both frames (outbot: 43% vs 61%).

**Likely cause: the gripper ROLL convention, not the directions.** `_get_approach_orientation` uses the minimal rotation from +z onto the approach line, so the roll about the approach axis depends on the azimuth:
- approaches along ±y: tool x horizontal (fingers close sideways);
- approaches along ±x: tool x vertical;
- diagonal approaches: tilted in between.

The 2FG7's fingers close along its base_link x (`onrobot_2fg7.xacro`, prismatic axes ±x). Diagonal approaches therefore demand arbitrary wrist rolls, hence the long joint paths, more timeouts and longer motions. Note that the real picker's frontal orientation (−0.7071, 0, 0, 0.7071) keeps tool x horizontal.

**Decision:** keep `APPROACH_FRAME = "world"`. Next test: a roll convention that keeps the fingers horizontal for every approach direction, benchmarked for both frames.

## Addendum 5: gripper roll setting

- `ClusterFullTreeEnv.APPROACH_ROLL`: `"min_rotation"` (default, unchanged) or `"fingers_horizontal"` (tool x kept horizontal for every approach, so the 2FG7 fingers close sideways). The robot-side case is identical to today and to the real picker's frontal orientation. Used by every IK call through `_get_approach_orientation`.
- `planner_benchmark.py --approach-roll`; the CSV name carries frame and roll.
- `offline_checks/check_approach_roll.py`: 6 checks pass (identical robot-side orientation; gripper points at the fruit, finger axis horizontal and right-handed for 72 directions; smooth roll; confirms min_rotation makes side approaches close vertically).
- **Time-boxed (user):** one unattended run of world+horizontal and outbot+horizontal. Adopt only if one beats 69% success by ≥ 5 points; otherwise keep world + min_rotation and close the topic.

## Addendum 6 (6 Oct): roll benchmark → DECISION, topic closed

| frame | roll | success | E[s]/pick | median joint path | trunk-side solvable | colliding paths |
|---|---|---|---|---|---|---|
| world | min_rotation | 69% | 20.9 | 4.3 rad | 52% | 0 |
| outbot | min_rotation | 56% | 29.8 | 10.4 rad | (43% of calls) | 0 |
| **world** | **fingers_horizontal** | **77%** | 22.0 | 4.5 rad | **76%** | 2 / 230 |
| outbot | fingers_horizontal | 74% | 22.9 | 4.0 rad | 72% | 0 / 228 |

- **Roll hypothesis confirmed.** The trunk-side gap was mostly a ROLL effect: with fingers horizontal it is 76% vs 78% solvable, versus 52% vs 81% before.
- **Decision rule (≥ 74%):** world + fingers_horizontal passes clearly and is best → **`APPROACH_ROLL = "fingers_horizontal"`, `APPROACH_FRAME = "world"`** (defaults; benchmark default updated too). This keeps the low level's 12 actions world-fixed, and the real robot needs **no** trunk position.
- 2 of 230 successful paths collide on the 0.05 rad recheck (0.9%). Noted; options if needed on the real robot: `longest_valid_segment_fraction` 0.0005, or a pre-execution recheck.
- Real robot: confirm how the 2FG7 is mounted on the flange (finger axis = tool0 x?) so that "fingers horizontal" maps correctly.
