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
  RESULT (15 trees): inside approaches solvable 52% vs outside 81% (~3.6 SE). RRTConnect confirmed.
  DECIDED: test tree-relative directions -- `planner_benchmark.py --trees 15 --planners
  RRTConnectkConfigDefault --approach-frame outbot` vs the world-frame run (69%). If better ->
  set APPROACH_FRAME and retrain the low level with it. Fallbacks pinned below.
  OUTBOT RESULT: worse (56% vs 69%, joint paths 2.4x longer) -> suspected gripper ROLL.
  CLOSED 2026-10-06: world + fingers_horizontal = 77% (best) -> adopted as default. Main line next.
- 📌 Real robot: check the 2FG7 mounting (finger axis vs tool0 x) so 'fingers horizontal' maps
  correctly; 0.9% of paths still collide on a dense recheck -> consider 0.0005 or a pre-execution
  recheck there.
- 📌 Real robot: same OMPL resolution (0.001) and RRTConnect on the real picker (now RRT* 15 s);
  revisit the two-stage approach there (its ~11-12 cm clearance margin may matter on a real tree).
- Planner benchmark on the current tree (before the overnight budget calibration).
  Script ready: `orange_rl/planner_benchmark.py` (`--quick` first, then full). Then set
  `PLANNER_ID` / `PLANNING_TIME` in `cluster_orange_approach_env.py` AND on the real picker.
- Full baseline eval -> set `TIME_BUDGET_S`.
- Perception stack (offline first; camera-placement study).
- Retrain the low level once the env is final (+ time-discounted LL).

### 📌 Fallback options for trunk-side approaches (pinned 2026-10-05)
Chosen first: TREE-RELATIVE approach directions (`APPROACH_FRAME`, benchmark first). If they
don't deliver, or as complements, the alternatives discussed:
1. **Hard mask** -- trunk-side approaches (pre-grasp closer to the trunk axis than the fruit)
   always forbidden. Simplest; loses a fallback that plans ~52% of the time.
2. **Outside-first fallback** -- trunk-side approaches masked WHILE any outside approach is
   still available; allowed once the outside ones are infeasible / have failed (reuses the
   failed-pose masking). Keeps every fruit reachable, no extra learning burden.
3. **Let the low level learn it** -- no mask; give it the information it currently lacks
   (it does not know where the trunk is): a per-pose "trunk-side" flag (12 values) or the
   fruit's position relative to the trunk axis (2-3 values) in its observation. Principled,
   but slower to learn and it pays for 52%-odds attempts while learning.
All need the trunk position (real robot: measure the pot centre, or estimate from depth).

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

## Approach-IK randomness (noted 2026-10-07)
MoveIt's IK for the deposit pose returned a reach-around arm configuration 10 of 12 times, even seeded from home (random restarts). Approach goals come from the same IK, seeded from the current configuration. If they also often land on distant branches, the outcome of a low-level pose choice is partly an IK coin toss: longer motions, more plan failures, noisier learning. Measure inside the env: per approach, the joint distance |q_goal - q_now| and how many solutions per pose differ by branch. Possible fixes: several IK calls per pose keeping the closest, or a consistency constraint (e.g. elbow-up). Check before concluding that "the low level learns nothing beyond the mask".

## >>> RESUME HERE (updated 2026-10-11): verify the closest-IK fix, then v3 training
State (last commit 55ba73a):
- The deposit pose is fixed. Trees spawn with 0 fallbacks; carries work.
- IK diagnostic (15 trees, random legal poses): 48% of approach goals were > 10 rad away and planned at 45% (vs 95% nearer). Baseline numbers: plan success 71%, pose success 62%, 54 s per pick, 330 s per tree.
- Implemented: (a) closest IK goal (full-turn shift + up to 12 IK samples); (b) corridor counts the target's own scaffold and lateral.

Steps:
1. Rebuild, then rerun `run_fulltree_diagnostic.py --baseline random --episodes 15`. Compare with the baseline numbers above. The "closest-IK goal" line shows single-call vs used distance. (b) changes the reachable counts per tree, so compare rates, not fruit counts.
2. If plan success is clearly up and the far-goal share is down: start v3 (`--seeds 0`, overnight, gui:=false). If many far goals remain: look at which poses have no near solution.
   **REMINDER (user, 2026-10-11): once v3 is running or done, circle back to the VISION-INCORPORATED framework** (simulated D435i, leaves, fruit map; global camera first). The user considers this the real test. Everything so far, v3 included, runs on a PERFECT SENSOR: exact positions of every fruit and branch, far side and hidden fruit included.
3. After v3: `--baseline random` (30 trees) and `--eval-model ..._final.zip`. Then switch `LOW_LEVEL_CKPT` in run_hier_experiments.py to v3 and re-verify the high-level smoke runs.

## Results by difficulty band (pinned 2026-10-11, LOW priority, optional)
Split evaluation results (pick success, time per pick) by how hard the fruit is: distance band from the shoulder, or number of usable poses. The trees already contain the hard-but-feasible cases (300 sampled trees):
- 30% of fruit sit 0.75-1.05 m from the shoulder, with 2-5 usable poses instead of ~9.
- 14% of usable fruit have only 1-2 usable poses.

Evaluation-output change only; no env change. Do it only if a result needs explaining (e.g. where a policy loses time). It is not needed for the main claim.

## Harder-tree robustness test (pinned 2026-10-11, after the main comparison)
Evaluate the trained policies WITHOUT retraining on a harder tree distribution, e.g. the trunk at 0.80-0.90 m instead of 0.70-0.80 m, so that most reachable fruit land in the boundary band. This gives a generalisation result. Not for training. Today 41% of fruit are beyond reach (far side of the tree), which is realistic and unchanged.
