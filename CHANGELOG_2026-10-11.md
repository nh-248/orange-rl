# Changelog 2026-10-11: IK-goal diagnostic result → closest IK goal; corridor counts own branches

## Diagnostic result (random legal poses, 15 real trees, no training)

- **Trees and carries:** 0 fallbacks; carries 90 ok / 1 failed.
- **Clearance:** 91 of 93 reachable fruit picked (97%). Clearance is saturated by the mask and retry logic.
- **Time and success:** 54 s modelled per pick; pose success 62%; plan success 71% over 128 planned approaches; 11 attempts where live IK found no goal.

| IK goal distance from current posture | n | plan success | median motion (sim) |
|---|---|---|---|
| < 6 rad | 44 | 95% | 2.0 s |
| 6–10 rad | 22 | 95% | 3.1 s |
| > 10 rad | 62 (48%) | 45% | 5.6 s |

- 34 of the 37 failed plans (92%) had a goal more than 10 rad away; 98% of those goals had one joint moving more than π.
- The largest joint change in the far group clusters at 5–8 rad, which points to full-turn equivalents.
- A successful approach to a far goal costs 35.9 s modelled, against 17.6 s for a near one.
- If every approach behaved like the near ones, about 13% of total modelled time would be saved.
- The carry and grasp take ~29 s per pick, which is not affected.

**Conclusion:** about half the time, the outcome of a pose choice was set by which posture MoveIt's IK happened to return, not by the pose.

## (a) Closest IK goal (`ClusterFullTreeEnv._solve_approach_ik`)

- **Hook:** the base `_execute_approach` now calls `_solve_approach_ik`. The base implementation is the single seeded call as before, so older envs are unchanged.
- **Full-tree override, step 1:** `_nearest_equivalent` shifts each joint by ±2π where that is closer to the current posture and within `JOINT_LIMITS` (elbow ±π, others ±2π). This is the same physical posture, verified by DH forward kinematics.
- **Full-tree override, step 2:** up to `IK_GOAL_SAMPLES` = 12 IK calls, keeping the closest. It stops early once a goal is within `IK_GOAL_NEAR` = 6 rad, and extra calls are capped at `IK_GOAL_BUDGET_S` = 1.0 s (0.1 s timeout each).
- **No goal:** if the first call finds none, the result is `None`, as before.
- **Bookkeeping:** `_last_ik` records `first_dist` (what one call would have given), `best_dist` and `calls`. The step info carries `ik_first_dist` and `ik_calls`. The eval table prints single-call versus used distance, and the CSV gains `goal_dist_first_median`, `goal_far_share`, `goal_far_share_first` and `ik_calls_median`.
- **Limit of the shift:** a wrist-flipped or reach-around posture is a different posture and stays far after shifting. The sampling is what addresses those. The planner benchmark still uses its own single IK call.

## (b) Corridor counts the target's own scaffold and lateral

`CORRIDOR_SKIP_OWN_BRANCHES = False`. Until now `_corridor_clear` skipped the scaffold and lateral the target hangs from, a rule from when fruit sat balled at twig tips. Fruit now hang 5–10 cm below their lateral and a median 17 cm from their scaffold. Measured on 200 sampled trees:
- 7.6% fewer corridor-clear poses (4.99 → 4.61 per fruit);
- 20% of the from-above poses cross the own lateral;
- 1.4% of fruit lose all poses.

MoveIt always treated these branches as obstacles. This makes the mask, census and high-level accessibility consistent with it. It changes which poses are legal and which fruit count as reachable, so results are not comparable with earlier runs; none of those were valid on trees anyway.

## Checks

- `offline_checks/check_closest_ik.py`: 19/19 (shift is exact by FK, within limits, never merges different postures; sampling keeps the nearest, stops early, respects the call and time caps; own lateral and scaffold crossings rejected, old rule reproducible by flag).
- `check_ik_goal_diag.py` updated for the new goal selection: 7/7.
- All other checks pass.

## Next

Rerun `run_fulltree_diagnostic.py --baseline random --episodes 15` and compare plan success and the far-goal share with the table above. Then v3 seed 0.

## Addendum 1: verification run (same 15 trees, random legal poses)

| | before | after (a)+(b) |
|---|---|---|
| IK goals beyond 10 rad | 48% | **0%** (43 of 43 far first answers replaced) |
| plan success | 71% | **98%** |
| pose success | 62% | 83% |
| planned approaches for 91 picks | 128 | 93 |
| modelled time per pick | 54.4 s | **44.5 s** (−18%) |
| time per tree / picks per min | 330 s / 1.10 | 270 s / 1.35 |
| reachable fruit (census) | 93 | 91 (corridor now counts own branches) |
| reachable picked | 97% | 98% |
| carries ok / failed | 90 / 1 | 91 / 0 |

- **Sampling cost:** 49% of approaches used all 12 IK calls. Their best goal was 6–10 rad away, so the 6 rad early stop never fired; that band plans at 96%. Wall-clock eval time still fell (1550 → 1309 s).
- **Unchanged:** 11 attempts where the first live IK call found no goal for a mask-legal pose, about 10% of attempts. A possible small follow-up is to retry the first call once or twice before giving up. Not done, to avoid another verification cycle before v3.
- **Speed:** ~5.2 s wall-clock per step with GUI and RViz, so v3 (5000 steps + 30 eval trees) should take ~8 h.

**Decision:** start low-level v3 seed 0.

## Addendum 2: stale fruit collision objects in MoveIt (found during the first v3 start)

**Symptom:** in the first v3 run, `ik/plan_success` was 1.00 / 0.97 / 1.00 for the first ~165 steps, then 0.74 and 0.63. The failures were at NEAR IK goals, and CPU was not saturated (12 cores).

**Cause (confirmed on the live scene):** the current tree had 13 fruit, but MoveIt still held `col_orange_13..16` from an earlier 17-fruit tree, one of them at (0.51, 0.65, 0.84) inside the working volume.
- Fruit collision objects are named by index.
- `_update_planning_scene` only ADDs or REMOVEs the indices of the CURRENT tree.
- `_teardown_previous` relied on "scene self-heals by stable ID".
- So when a smaller tree follows a bigger one, the old tree's un-picked high-index fruit stay as invisible obstacles until a bigger tree overwrites them. They block IK goals and plans, and also the census, home and deposit validity checks.

Present since fruit counts became variable (full-tree env), so every earlier full-tree run was affected to some degree. It probably contributed to the "degradation over time" and to part of the "no IK goal" attempts.

**Fix:** `ClusterFullTreeEnv._purge_scene_objects()`, called in `_teardown_previous` after the old tree is deleted.
- It asks MoveIt which world objects exist (`/get_planning_scene`) and REMOVEs every `col_orange_*`, `col_feeder_*` and `col_primary_*`. This also catches leftovers from an earlier process or a missed removal.
- If the service is unavailable, it removes the tracked fruit and every possible fruit index blindly.
- Count reported in `spawn_stats["scene_objects_purged"]`.

**Checks:** `offline_checks/check_scene_purge.py` 7/7. It reproduces the bug (17 → 13 fruit leaves 4 stale objects) and shows the purge leaves exactly the current fruit. All other checks pass.

**v3:** the first start (~35 min, ~400 steps) was stopped and its files removed. Restart after a short verification.
