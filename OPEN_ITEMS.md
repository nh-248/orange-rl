# Open items (running list)

Pinned tasks that span sessions. Tick them off here; details of each change stay in the
dated `CHANGELOG_*.md` files.

## 📌 Pinned for the real robot (user)

### 1. Calibrate the time model (pinned 2026-10-04)
Every time-based result (cycle time, picks/min, CLEAR@T, the time budget) depends on these
placeholders in `cluster_full_tree_hier_env.py` / `cluster_full_tree_env.py`:

| constant | placeholder | what it stands for |
|---|---|---|
| `REAL_TRAJ_SCALE` | 5.0 | real approach-move duration ÷ sim planned duration (sim velocity 0.5 vs real 0.1) |
| `REAL_VEL_SCALE` | 0.1 | velocity scaling you will actually run on the real arm |
| `T_GRASP_RELEASE` | 4.0 s | gripper close + open around one pick |
| `T_DECISION` | 0.5 s | compute per low-level decision (feasibility sweep) |
| carry to basket | measured in sim, rescaled to `REAL_VEL_SCALE` | deposit move duration |

**Procedure:** on the real rig, with the planner and velocity scaling you intend to keep,
time about 10 picks and split each into: planning time, approach motion, grasp, carry to
basket, release, return. Compare approach/carry durations with the sim's planned durations
for similar moves to get the real/sim scale. Update the constants, then **re-calibrate
`TIME_BUDGET_S`** (re-run `run_hier_eval_only.py`), since the budget is in modelled seconds.

### 2. Count fruit clustering on the real tree (pinned 2026-10-04)
Number of fruit-bearing nodes carrying 1, 2 or 3 fruit -> sets the cluster parameter `p`
(probability a node bears a touching cluster of 2-3 fruit). Literature: mostly single
fruit, small clusters of 1-3 per node; no published frequency. `p` is not implemented yet
(default would be 0 = today's behaviour).

### 3. Measure the real tree and check it lies inside the sim ranges (pinned 2026-10-04)
Trunk height and diameter; height of the lowest/highest scaffold; number of scaffolds and
their directions; laterals per scaffold and their lengths; canopy width/height; fruit
height range. Compare with `offline_checks/sample_tree_distribution.py` output and widen the
ranges in `cluster_full_tree_env.py` if the tree falls outside.

## Pending (Claude)

- 2026-10-05 (CHANGELOG_2026-10-05.md): finer collision checking KEPT (0 recheck collisions);
  two-stage PARKED (no success gain, +27% motion time); PLANNER_ID = RRTConnect; deposit-pose
  validity check + regeneration added. NEXT: rebuild + `--quick` (direct) -> read the
  "deposit start state" lines and the INSIDE vs OUTSIDE success split.
  RESULT (15 trees): inside approaches solvable 52% vs outside 81% (~3.6 SE) -> decide between
  masking inside approaches (quick, keeps action meaning) and tree-relative directions
  (more options; changes the low level's actions -> with the LL retrain). RRTConnect confirmed.
- 📌 Real robot: same OMPL resolution (0.001) and RRTConnect on the real picker (now RRT* 15 s);
  revisit the two-stage approach there (its ~11-12 cm clearance margin may matter on a real tree).
- Planner benchmark on the current tree (before the overnight budget calibration).
  Script ready: `orange_rl/planner_benchmark.py` (`--quick` first, then full). Then set
  `PLANNER_ID` / `PLANNING_TIME` in `cluster_orange_approach_env.py` AND on the real picker.
- Full baseline eval -> set `TIME_BUDGET_S`.
- Perception stack (offline first; camera-placement study).
- Retrain the low level once the env is final (+ time-discounted LL).

### 📌 To evaluate later: stronger low -> high feedback (pinned 2026-10-04)
What the high level still cannot see is PLANNABILITY (MoveIt fails on ~45-52% of pose
attempts that pass IK + corridor); it only learns about it after a failure.
1. **Low-level Q-value as an affordance feature** -- for each candidate fruit, build the
   low-level observation with that fruit as target (cached IK, current arm state) and take
   the masked max Q: the low level's own estimate of how well an attempt would go from
   here. One batched forward pass for all fruit. Only meaningful AFTER the low level is
   retrained (the frozen one never saw left-side poses).
2. **Per-fruit failed-pose count** -- number of pose attempts on this fruit that failed to
   plan (across options, including options that eventually succeeded, which today leave no
   trace). A direct plannability hint.
Evaluate each as an ablation (with vs without) once the low level is retrained.
- Cluster parameter `p` (when the user has counted).
