# Open items (running list)

Pinned tasks that span sessions. Tick them off here; details of each change stay in the
dated `CHANGELOG_*.md` files.

## ▶ 2026-10-31: anchor test running, fruit-to-fruit condition agreed

- **Running tonight:** `train_v8if_s0` = imitation start WITHOUT the DQfD margin in fine-tuning (`--free-finetune`, full knowledge; ledger R38). Then: `run_hier_eval_only.py --models hier_v8if --snapshots --snapshot-steps 1250` vs the R28 rules + R38-style agreement with nearest-first.
- **Fruit-to-fruit ("direct") condition:** framework in `docs/FRUIT_TO_FRUIT_PLAN.md` (user approved the comparison). D0 code DONE 2026-10-31 (flag `--direct`; checks green). Next, after `train_v8if_s0` and its eval: smoke `run_hier_eval_only.py --direct --smoke`, then D1 = `supervise.sh rules_v5d python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py --direct` (8 rules incl. `tsp`, no budget yet -> set `TIME_BUDGET_S_DIRECT` from its 80% point). Low-level retrain only by the decision rule in §3.
- Still queued: 848 × 480 walkthrough and camera calibration (below).

## ▶ PICK UP 2026-10-28 (user asked to be reminded)

1. **Look at the v8ip seed 0 training results** (`train_v8ip_s0`, started 2026-10-27 14:36, expected to finish about 02:00–03:00). Check the supervisor log, the final reward and recovery counts in `tb_hier_v8ip/`, and pose usage (skip was 12.6% at 433 decisions vs 8–9% in R34; watch it). Log the training diagnostics in the ledger (R36). Then **evaluate v8ip against the R34 perception rules** on the validation trees (RQ3).
2. **848 × 480 walkthrough** for the real detection node (next section).
3. **Camera calibration:** IMU tilt/roll node + point-pair script (next section; docs/RIG_SETUP.md section 5).

## ▶ REAL CAMERA TO-DO (user asked to be walked through it)

- **Switch the real detection node to 848 × 480 colour (16:9) + aligned depth** (user decision 2026-10-27; it currently streams 640 × 480, which crops to about 55°). The perception runs (R34 rules, demonstrations, v8ip) already use 848 × 480 (69.4 × 42.5°, stored in META), so nothing changes in the sim. Walk the user through: realsense2_camera launch parameters (`rgb_camera.color_profile:=848,480,30`, matching depth profile, `align_depth.enable:=true`), the node's own resolution assumptions (intrinsics from `camera_info`, any hard-coded 640 × 480), then verify FOV = 2·atan(w / 2·fx) from `/camera/camera/color/camera_info` and put it into `config/rig.yaml`.
- Then: IMU node + point-pair calibration (docs/RIG_SETUP.md section 5). Re-run the perception rules only if the calibration is off by more than about 5 cm / 5° or the FOV differs clearly.

## ▶ PICK UP 2026-10-27

1. `rules_v5p` (no-leak perception rules, started 2026-10-26 17:03, ETA about 22:15–22:45): check `supervise/rules_v5p/supervisor.log` for "job finished successfully".
2. Analyse (no simulator), comparing with the leak run (R33) and full knowledge (R28):
   - all 7 rules at 243 s; detection;
   - **what the remaining failed attempts are:** the pose selector's skip share (leak run 8–10%), contacts per tree, "plan_fail" outcomes. The early 15 trees showed throughput the same as the leak run (61.2% vs 60.4%) but failed attempts not reduced (14.0% vs 9.5% per-tree mean). Some failures moved to fruit that look reachable from the estimate but are not; the hard trees (9003 / 9004 / 9010) are unchanged;
   - the budget check under perception;
   - ledger R34.
3. Then: perception demonstrations (`--perception --collect-demos 150`, a new demo file is needed; check the name: DEMO_FILE is shared, so make it perception-specific) → train v8ip seed 0.
4. Camera calibration with the user (IMU node + point-pair script): docs/RIG_SETUP.md section 5.

## ▶ DONE 2026-10-26 (commit 12e69f0): truth leak removed; restart bug fixed; leak run archived (R33). NEXT: re-run the perception rules (`rules_v5p`), then demonstrations, then v8ip.

### (history) AFTER `rules_v5p` FINISHES (2026-10-26): user decision, realism first

"it makes more sense to go with whatever is applicable in real life which is the ur5e does not know the truth".
1. Confirm from the logs that the perception "plan_fail" outcomes (about 17%; the pose selector skips 8–10% vs about 1% in full knowledge) come from the mismatch: high-level accessibility from the census at TRUE positions vs the low-level live check at DETECTED positions.
2. If confirmed, fix: in the perception env, compute the decision-side accessibility (the per-pose feasibility the sequencer's mask and features use) at the DETECTED position, when a fruit is first detected and whenever its estimate changes. **Scoring stays on the truth:** the reachable-fruit denominator is evaluation, not decision.
3. Re-run the rules under perception (~5.5 h; the current rules_v5p results become the "truth-leak" variant, archived), then perception demonstrations, then v8ip training.
Do NOT edit the code while rules_v5p is running: a supervisor restart would hit the stale-install guard.

## ▶ NEXT SESSION (from 2026-10-26)

Decided 2026-10-25: tree = short tree ON THE DESK, y-axis, trunk at 0.75 m (matches the sim); camera = the adopted side mount (−0.57, −0.19, 0.07), pan −30°, tilt 30–35° (fine-tune from the live image); perception first; 0.5 cm fruit clearance in the perception env only (done, 448a25e). Generalisation (bearing invariance, robustness test) deferred.
1. **Perception smoke test: DONE 2026-10-25 19:41, clean** (one attempt, no errors; camera mount printed and stored in META; separate census file; no misses). Detected at the first look 8/11, 7/10, 10/13 fruit; reachable clearance 0.78–0.86 across rules (3 trees, plumbing only). **To look at before the full run:** contacts with undetected fruit are high on the FIRST smoke tree (3–12 per rule, against 0–4 on the others). Check whether they come from the env-v5 retreat/carry paths (counted since 2026-10-20) or from `CONTACT_CLEARANCE` 0.09 being generous; one tree, so possibly just that tree.
   Original item: **Perception smoke test** (`supervise/percept_smoke`, started 2026-10-25 19:06; 3 trees per rule): check it finished cleanly. Check the per-tree health, contacts/misses, retreat/recovery, the pose table, and that the camera mount was printed and stored. If clean: run the full **rules under perception** (`--perception --models none`, ~5–6 h). Wait for the user's go.
2. **Camera calibration with the user (they asked for help):**
   - an IMU node: realsense `enable_accel:=true` → average the accelerometer while still → tilt + roll; position + pan from `config/rig.yaml` → publish a static TF `base_link` → colour optical frame, once at start-up;
   - a point-pair calibration script: 4–6 points touched with the gripper (`tf2_echo base_link tool0` + gripper length) vs the camera's detections → best-fit rotation + translation (pan, tilt, position);
   - then the live view check (about 70% of hung fruit visible) and the calibrated numbers into `config/rig.yaml`.
3. Then: perception demonstrations (~3.5 h) → train v8ip seed 0 overnight.

## ▶ Decision rule agreed 2026-10-24: fruit clearance margin

When `train_v8i_s0` finishes, read the per-episode counters (TensorBoard `env/*`, plus `[recovery]` lines in the job log):
- **Stuck-arm trees** (a recovery failed and failed options followed) in **≤ 2% of training episodes**, and the training failed-option share no higher than the rules' (≤ ~9%) → **no change**: keep env-v5 and move on (seeds 1–2, then perception).
- **Above that** → add a **0.5 cm** fruit clearance in MoveIt (user's value), bundled into ONE env-v6 together with anything else pending, then rules + demonstrations once.
- RQ3 is unaffected either way: fruit are visual-only in Gazebo in the perception env, and contacts are penalised geometrically (contact model A).

## ▶ Next (from 2026-10-23 evening)

Done 2026-10-23: R28 final (env-v5 rules); budget 243 s; partial-retrace recovery (commit 4833454).
1. `demos_v8` (150 training trees, ~3–3.5 h). Afterwards count the `recovery_*` counters in the job log: it is the first live test of the retrace.
2. `train_v8i_s0`, `_s1`, `_s2` (~10 h each, one per night).
3. Evaluate the v8i seeds on the validation trees (best + end of training; snapshots optional).
4. Perception (RQ3): check the `--perception` options in env-v5 first, then rules, then v8ip training.

## ▶ Resume here (2026-10-23)

1. Check `experiment_results/supervise/eval_v7/supervisor.log` for "job finished successfully".
2. Finalise R26 with v7 snapshots 1,500 and 2,000 (all 30 trees / without 9007 / without alerted trees; v7i − v7). Run `make_deck_results.py`, rebuild the deck, and add the snapshot-curve chart.
3. Flip env-v5: `RETREAT_DIST = 0.06` and `EVAL_VERSION = 5`. The retreat corridor is already in (commit 2a9114b). Update the default assertion in `check_retreat.py`, then give the user the supervisor command for the 7 rules (one night).
4. Decision B (provisional): the "v7i ≈ nearest-first, v7i > v7" row. Carry v7i forward; drop v7i seed 1 (env-v4); seeds 0–2 in env-v5; then perception.
5. User: introduction and background writing for 2 weeks (`docs/LITERATURE_NOTES.md`, reading order in section 3). In the lab: check the camera view with the tree at a reachable distance (trunk 0.70–0.80 m).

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
| post-grasp retreat (env-v5) | sim Cartesian time × `REAL_TRAJ_SCALE` (≈ 0.8 s → ≈ 4 s) | the 6 cm straight back-out. **Time it separately** (2026-10-23): short moves are acceleration-dominated, so the ×5 scale from long moves may be wrong for them |
| carry recovery | as above | validated back-out + retried carry after a failed carry; compare with a real protective-stop recovery |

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

## >>> RESUME HERE (end of 2026-10-11): read the v3 result, then baseline and decide the low level
State (code at 7b8d3e5 plus docs):
- **Low-level v3 seed 0 is training** (started 15:12, ~5.2 s/step, training ends ~22:30, then a 30-tree eval). Launched headless: T1 `gui:=false`, T2 `launch_rviz:=false`, T3 `run_fulltree_diagnostic.py --seeds 0`.
- **Fixed today:** closest IK goal (plan success 71% -> 98% on 15 trees); corridor counts the target's own scaffold and lateral; stale fruit collision objects purged from MoveIt between trees.
- **Run health at step ~2200:** 0 fallbacks; MoveIt and Gazebo scenes match; plan success mean 0.95 with four transient dips (0.86 / 0.52 / 0.50 / 0.69), cause not identified.
- **Early RQ1 signal:** training picks/min flat at ~1.4 while exploration fell from 68% to 5%. Points to a tie with random feasible poses; the eval decides.

Steps:
1. Check T3 for `ALL DONE`; read `results_lowlevel_v3.csv` and the IK-goal table. If it wedged, relaunch T1 + T2 and rerun the same T3 command (it resumes from the 500-step checkpoint).
2. On a fresh Gazebo + MoveIt: `run_fulltree_diagnostic.py --baseline random` (30 trees), then `--eval-model ~/agri_ws/experiment_results/lowlevel_v3_lambda0.0_seed0_final.zip`. Compare best / final / random on time per pick and picks/min.
3. Decide the low level. Keep the learned one in the hierarchy unless it is worse than the rule (the user wants the framework to remain a hierarchical DDQN); report a tie as a finding. Then train seeds 1-2, or go straight on.
4. Switch `LOW_LEVEL_CKPT` in run_hier_experiments.py to v3. Calibrate the time budget (one overnight `run_hier_eval_only.py`, heuristics only). Train the high level.
5. **Circle back to the VISION-INCORPORATED framework** (user reminder: this is the real test).
6. Look at the transient plan-success dips using the per-attempt data in the v3 eval JSON.

Writing: see THESIS_PLAN.md (start with Chapter 3 and the formulation part of Chapter 5) and docs/LITERATURE_NOTES.md (database search and five full-text reads still to do).

## Results by difficulty band (pinned 2026-10-11, LOW priority, optional)
Split evaluation results (pick success, time per pick) by how hard the fruit is: distance band from the shoulder, or number of usable poses. The trees already contain the hard-but-feasible cases (300 sampled trees):
- 30% of fruit sit 0.75-1.05 m from the shoulder, with 2-5 usable poses instead of ~9.
- 14% of usable fruit have only 1-2 usable poses.

Evaluation-output change only; no env change. Do it only if a result needs explaining (e.g. where a policy loses time). It is not needed for the main claim.

## Harder-tree robustness test (pinned 2026-10-11, after the main comparison)
Evaluate the trained policies WITHOUT retraining on a harder tree distribution, e.g. the trunk at 0.80-0.90 m instead of 0.70-0.80 m, so that most reachable fruit land in the boundary band. This gives a generalisation result. Not for training. Today 41% of fruit are beyond reach (far side of the tree), which is realistic and unchanged.

## Low-level follow-ups for RQ1 (pinned 2026-10-12, after the high level is running)
- **PINNED BY USER 2026-10-12: retrain ALL THREE low-level seeds (0, 1, 2) at 3,000 steps, one protocol.** Seed 0 at 5,000 steps showed no gain after ~2,000 steps, and its final model was no better than its best (185 vs 191 picks on the 30 trees). About 5 h per seed including evaluation (~15 h in total, two nights). Code changes to make first (not made yet):
  - `--steps` option on `run_fulltree_diagnostic.py`, default 3,000;
  - exploration period FIXED at 1,500 steps (today it is 30% of the total, which would become 900 at 3,000 steps);
  - a new output prefix, so the 5,000-step seed-0 files are neither resumed nor overwritten;
  - failed-plan reason (timeout vs no valid path) logged to TensorBoard, to diagnose the plan-success dips.
  After retraining, point `LOW_LEVEL_CKPT` at the chosen 3,000-step model and state in the thesis which low level the high-level runs used.
- **Optional third arm: a hand-written pose rule.** Among feasible poses, take the one whose IK goal is nearest to the current posture; evaluate on the same 30 trees. Gives random / rule / learned at the pose level. Needs a small addition (IK for each feasible pose per step).
- **Repeat random-versus-learned pose choice under perception.** The tie was measured with ground-truth knowledge only.
- Done 2026-10-12: final-model evaluation of seed 0 (see CHANGELOG_2026-10-12.md, Addendum 2).

Note: lambda belongs to the FRUIT-ORDER heuristic (distance minus lambda x distance from wood). There is no lambda at the pose level. The lambda rules are evaluated at the high level (`run_hier_eval_only.py`: lam0.5, lam1.0).

## Vision (partial-knowledge) framework: decisions so far (2026-10-13)
**User decisions:**
- **Sensor model:** geometric (line of sight, miss rate, position noise). No rendered images in the training loop.
- **Foliage:** modelled. Without it the camera would see nearly everything; only ~7% of reachable fruit are blocked by fruit.
- **Cameras:** GLOBAL camera first (priority); wrist camera later, for refinement.
- **Knowledge:** the policy and the planner know ONLY what the sensor reported. No ground-truth counts or hints.
- **Contact penalty:** live (unseen fruit are not in the planning scene and can be touched).

**Real rig** (from `src/oranges26/oranges26/orange_detection_node.py`):
- Global D435i position in base_link: (0.00, 0.30, 0.055) m, i.e. 30 cm in front of the base toward the tree, 5.5 cm above the base plane.
- Orientation: looking along +y, tilted UP 37 deg (R = R_tilt(37 deg about x) @ Rx(-90 deg)); image right = base +x.
- Stream 640x480, depth accepted 0.2-3.0 m.
- Detector: YOLOv8m (`runs/yolov8m_proper_split/weights/best.pt`), confidence threshold 0.25, box area 400-100,000 px. The user reports >90% success and is open to retraining.
- The node publishes only the single best detection; a fruit map needs all detections (`orange_detection_all.py` exists).
- The real tree has leaves.

**Design consequences to check in the offline study:**
- The camera looks up into the canopy from below. Near, high fruit may fall outside its vertical field of view.
- The arm reaches over the camera. The clean moment to observe is when the arm is at the basket (after each carry).
- The old draft `cluster_full_tree_vis_env.py` (Oct 2) leaks ground truth and predates the basket cycle. Do not use as-is.

**Still needed from the rig:** the camera intrinsics (field of view at 640x480); the detection rate on partly hidden fruit (to calibrate the miss model).

**Camera-placement study, no foliage (2026-10-13; ledger R15):** the current mount would see 3% of the reachable fruit on the SIMULATED tree, because the canopy is almost overhead of it. Finalists:
- (A) high behind the robot, (0, -0.8, 1.5), looking down ~40 deg: 92% seen;
- (B) low on the left side, (-0.9, -0.3, 0.10), looking up 25 deg, panned 50 deg toward the tree: 88% seen.

Choose between them AFTER the foliage model exists (downward views lose more to leaves). The user can move the camera and the tree; the simulated tree stays the reference (trunk 0.70-0.80 m in front of the base, fruit 0.3-1.0 m above the base plane) and the lab layout is matched to it.

**Detector data:** `oranges26/dataset` (Roboflow orange26 v1) has 4,725 training images but only 23 validation and 18 test images, and three class names ('1', 'Orange', 'orange'). The recorded recall of 0.97 rests on 23 images. For the miss model, collect 30-50 images of the real leafy tree from the CHOSEN camera position and tag each fruit as clear, partly hidden or mostly hidden.

**Next:** offline visibility study on sampled trees (field of view, wood/fruit occlusion, foliage density against share seen, reveals per pick), then a one-page design proposal for approval.

## Final RQ2 comparison on 90 trees (DECIDED by the user 2026-10-13, before any learned result)
- The final learned-versus-rules table uses 90 held-out trees (reset seeds 9000-9089), whatever the 30-tree result shows.
- Command: `run_hier_eval_only.py --trees 90`. The 30 trees already evaluated per rule are reused; only trees 30-89 are run (about 44 min per rule per 30 trees, so ~10 h for the seven rules), then pooled.
- **AMENDED by the user 2026-10-14, after R17:** reset seeds 9000-9029 have now informed a method decision, so they are VALIDATION trees from here on. The final RQ2 (and RQ3) tables use **90 fresh test trees, reset seeds 9100-9189**, which are not used for any decision before the final runs. Code needed when the final table is run: a test-set switch in `run_hier_eval_only.py` (seed base 9100, its own partial-results and census-cache files, no reuse of the validation records). The rules must be run on the test trees too, about 10 h for the seven rules.
- The pooling is valid only with the same code, the same low level and the same 214 s budget for every batch. If the low level is replaced (3,000-step retrain), rerun all 90.
- The time budget stays at 214 s (calibrated on the first 30 trees; not readjusted).
- The 30-tree comparison is still run first as a quick look.

## Vision framework: decisions of 2026-10-13 (evening) and pins
- **Approved:**
  - Foliage as leaves that block the camera but not the arm.
  - Leaf size and count matched to a real small orange tree (ellipse ~10 x 5 cm; at least ~30-40 leaves per fruit; leaves on short shoots along the laterals and at the fruit). Final numbers come from the user's tree measurements listed in `docs/FOLIAGE_PROPOSAL.md`.
  - Mount: low on the left side, (-0.9, -0.3, 0.10), up ~25 deg, turned ~50 deg toward the tree.
  - No overhead mount.
- **PIN: wood from the camera.** Stage 1 assumes the planner knows all wood. Next: the planner knows only the branch segments the camera has seen (same visibility test as for fruit); unseen wood can be touched. On the real robot this would come from the depth image (occupancy map), with leaves filtered out because they must not block motion.
- **PIN: wrist camera is part of the main plan**, right after the global-camera stage. With a fixed global camera and still leaves, hidden fruit stay hidden, so acting to see more only becomes possible with the wrist camera.
- **PIN: detector retrain from fresh data**, after the mount is fixed: one class, split by scene, at least 100 validation and 100 test images, each fruit tagged clear / partly hidden / mostly hidden; report recall per level.
- **To confirm:** detection fixed per view (no re-rolling at each look).

## Resume point 2026-10-15 (set 2026-10-14 evening)
- Overnight: `run_hier_experiments.py --prior` (v6r, residual nearest-first prior, full knowledge), seed 0 started 18:18, about 11-12 h; continues into seed 1 automatically. Snapshots every 500 decisions (`hier_v6r_snap_seed0_step*.zip`).
- Next, in order:
  1. Add `--snapshots` to `run_hier_eval_only.py`; evaluate v6r seed 0 (best, final, snapshots 1,500 / 2,000 / 2,500 / 3,000) on validation trees 9000-9029 against nearest-first and v5 seed 0 (R17). Ledger entry.
  2. Rules under perception on the 30 validation trees (`run_hier_eval_only.py --perception`, about 5 h).
  3. DECIDED 2026-10-15: option A, strict (a touched undetected fruit stays unknown). Global camera moved to the fixed angled mount (R18).
  4. Choose the training length from the snapshots; then the remaining v6r seeds. Finish v5 seed 1 (checkpoint 2,000, about 4 h) as the from-scratch comparison.
  5. Later: test-set switch (trees 9100-9189) for the final tables.

## Resume point 2026-10-16 (set 2026-10-15 evening; PC switched off, nothing ran overnight)
- State:
  - v6r seed 0 finished: best model = snapshot 2,000 (byte-identical); final = 3,000; snapshots 500-3,000; results row written.
  - `train_seconds` in `results_hier_v6r.csv` (20,914 s) counts only the part after the resume. The true total is about 12 h; correct it in the ledger.
  - v6r seed 1 was started and stopped at once; ignore or delete its files.
  - The new camera mount, the evaluation options and the guard fix are committed but NOT yet built.
- Start with:
  1. `colcon build --packages-select orange_rl`; fresh Gazebo (gui:=false) and MoveIt.
  2. `run_hier_eval_only.py --prior --snapshots --snapshot-steps 1500,2500 --also hier_v5 | tee eval_v6r_seed0.log` (about 3-4 h): v6r best (2,000), final (3,000), snapshots 1,500 / 2,500 against the rules and v5; paired differences printed. Ledger entry R19.
  3. `run_hier_eval_only.py --perception | tee eval_perception_rules.log` (about 5 h): the seven rules under perception, new mount, contact model A. Ledger entry.
  4. Then decide: v6r seeds 1-2 (and their training length from the snapshots); finish v5 seed 1 (checkpoint 2,000) as the from-scratch comparison.

## Resume point 2026-10-18 (set 2026-10-17)
- Done 2026-10-17: v6r seed 0 evaluated (ledger R19). Best (2,000) 78.3% vs nearest 80.3%, −2.1 (−5.4 to +1.2); no gain over v5 best (+0.7); training drifts away from the nearest-first start (final 73.1%). The build with the new camera mount and the evaluation options IS installed now.
- Next, in order:
  1. Control: re-run v5 best in a fresh session (about 45 min). The current session had 253 failed plans in 121 trees, against 11 in 61 for v5, so this checks the cross-session comparison and measures run-to-run noise:
     `cp hier_v5_seed0.zip hier_v5ctrl_seed0.zip; printf 'seed,train_seconds\n0,0\n' > results_hier_v5ctrl.csv; run_hier_eval_only.py --models hier_v5ctrl | tee eval_v5_control.log`
  2. Perception rules (about 5 h): `run_hier_eval_only.py --perception | tee eval_perception_rules.log`. Ledger entry.
  3. Decide: finish v5 seed 1 (checkpoint 2,000, about 4 h) for two from-scratch seeds; v6r seeds 1-2 only if wanted.
  4. Before perception training: deal with the drift away from the starting policy (stop at about 2,000 decisions / choose by validation snapshots; lower learning rate as a candidate).

## Resume point 2026-10-19 (set 2026-10-18 evening)
- Running overnight: the v3 evaluation (`eval_v3/`, 13 arms, finish about 02:30). It has its own health log. Alerts so far: nearest-first trees 9005 and 9029 (arm oscillation at rest, start rejections; 0 start states in collision, so the lateral bug is gone). Nearest-first 80.0% within 214 s; the budget recalibrates to 216 s, so 214 s stays.
- Tomorrow:
  1. Analyse v3: redo R14 / R17 / R19 on the clean numbers, with and without the trees flagged in any arm; read the alerts and `health_moveit_per_arm.csv`. Ledger.
  2. Investigate the oscillation (trees 9005 / 9029): does the wrist rest against a fruit collision sphere in Gazebo? Fix options: start tolerance, no Gazebo collision on fruit in the full-knowledge env.
  3. Collect nearest-first demonstrations: `run_hier_experiments.py --collect-demos 100` (about 2-3 h, training seeds 50000+). Then `--imitation --steps 2000` overnight (v7i), and from-scratch v7 (`--steps 2000`) the next night.
  4. Perception rules (`run_hier_eval_only.py --perception`, about 5 h) when Gazebo is free.
  5. YOLO retraining: the user will find a labelled Roboflow orange dataset. THIS PC HAS NO GPU (CPU only, 7 GB RAM) -> train on Colab/Kaggle/lab GPU or Roboflow-hosted. Single class `orange`, unaugmented val/test, split by scene. The detection curve still needs our own tagged photos from the real mount.
- Real rig (user): angled bracket; detection node at 848x480 for both streams; pan in the camera-to-base transform; print the colour intrinsics.
- Later: test-set switch (trees 9100-9189) before the final tables; RQ4 real-robot time calibration; wrist-camera stage (orange + branch segmentation); thesis writing.

## Addendum to the 2026-10-19 resume point (set 2026-10-18 evening)
- R21 found: the arm still makes physical contact with tree objects in Gazebo (forearm vs laterals); sustained contact makes it shake, and then start rejections follow (trees 9005, 9029). USER TO DECIDE tomorrow, both options have framework consequences:
  A. tree visual-only in Gazebo for full-knowledge runs (MoveIt the sole collision authority; reachability unchanged; recommended);
  B. (optionally on top) a 1-2 cm clearance padding around wood in MoveIt (more realistic; changes reachability -> another full re-run).
- The decision is needed BEFORE the demonstration collection and the v7 training.
- The v3 run is left to finish. Report each comparison with all trees and excluding trees flagged in any arm.
- Colab YOLO walkthrough and licence notes were given in chat. The user will pick a CC BY (or more permissive) Roboflow dataset and record name/author/URL/version/licence.

## Resume point 2026-10-21 (set 2026-10-20 evening)
- Running: v7i (imitation + DQfD, seed 0, env-v4) training, resumed from 750 at 14:39; at 1,244 at 16:36; ETA about 21:30; then it starts seed 1 on its own (stop with Ctrl-C or keep it as a second seed). If it froze overnight, resume with the same command (or use the supervisor).
- Tomorrow, in order:
  1. Check v7i finished (`[seed 0] TRAINED`, `results_hier_v7i.csv`, snapshots step 0-2500). Note any further freeze in the changelog.
  2. Start the from-scratch v7 run under the supervisor (stop any manual Gazebo/MoveIt first):
     `scripts/supervise.sh train_v7 python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_experiments.py --seeds 0 --steps 2500` (about 10 h). First live test of supervise.sh: confirm Gazebo/MoveIt start and `job.log` fills.
  3. Meanwhile (no Gazebo needed): prepare the v7i snapshot evaluation command; v7i pretraining stats into the ledger; YOLO on Colab (Roboflow dataset, CC BY or more permissive, single class `orange`).
  4. After v7: evaluate v7i and v7 snapshots (0..2500 every 250) on the validation trees in env-v4, paired against R24 (`run_hier_eval_only.py --models hier_v7i --snapshots --also hier_v7`, run under the supervisor). Choose the best snapshot per method (early stopping). Ledger.
  5. Then env-v5: switch on RETREAT_DIST = 0.06, EVAL_VERSION 5; re-run the rules; check that the R25 start-in-collision events are gone; final pipeline (more seeds, test trees 9100-9189 switch still to code).
- Pending decisions / later: perception rules in the final env; wrist-camera stage; RQ4 real-robot timing; consequence-based contact penalties (wrist stage); thesis writing (Methods: DQfD differences in LITERATURE_NOTES.md).

## Agenda from 2026-10-22: decisions and the road to the draft (set 2026-10-21 evening)
State: rules measured in env-v4 (R24). v7i seed 0 trained (snapshots 0-2500); v7 seed 0 training (ETA about 00:15-01:00 under the supervisor). No learned model has been EVALUATED in env-v4 yet.

1. Morning: confirm v7 finished. Then the snapshot evaluation under the supervisor (about 10 h): v7i steps 0, 500, 1000, 1500, 2000, 2500 + best; v7 steps 500 ... 2500 + best; paired against R24 on the validation trees. DECISION A: subset (about 13 models, about 10 h) or all (about 24 models, about 18 h).
2. After the evaluation, DECISION B (RQ2 path):
   - v7i > nearest (interval excluding 0): learning beats the best rule -> env-v5, 3 seeds of v7i (+ v7 for the ablation), test trees.
   - v7i ~ nearest and v7i > v7: imitation helps, learning matches the best rule -> RQ2 written as "matches"; weight shifts to RQ3.
   - neither: RQ2 negative -> RQ3.
   - Close call: finish v7i seed 1 (resume from 750) + v7 seed 1 in env-v4 before choosing.
3. Switch to env-v5 (RETREAT_DIST 0.06, EVAL_VERSION 5): rules on validation (5 h); check that the R25 start-in-collision events are gone.
4. RQ3: perception rules in env-v5 (5 h); train the chosen method under perception (`--perception`), 1-3 seeds.
5. Final: test-tree switch (9100-9189, still to code); rules + chosen models on the test trees, full knowledge and perception.
6. RQ1 re-measure in the final env (low level v3 vs random feasible pose; R1 was env-v1).
7. RQ4 (NOT optional): lab day(s) on the real UR5e: timed picks, carry, plan/exec times, protective-stop recovery; compare with the time model.
8. In parallel: YOLO retrain on Colab; thesis writing (Methods: environment, SMDP, DQfD differences; Results skeleton from R22/R24).
- 2026-10-22: make the SUPERVISOR-MEETING deck (.pptx) after the v7/v7i evaluation results are in: rules (R24), v7i vs v7 vs nearest, simulation-validity story (R20/R21/R25 + fixes), roadmap. Ask the user about length and template.
- PINNED (user, 2026-10-21): when the user buys the real small tree, walk them through the detector-dataset capture step by step (D435i at the fixed mount, 848x480, sessions, negatives, per-tree held-out test set, visibility tags). Offer the capture script (saves a frame every few s into date/session folders).
- 2026-10-22: supervisor deck built (docs/presentations/supervisor_meeting_2026-10.pptx, generator build_supervisor_deck.js). TODO after the eval_v7 run: replace slide 19 "evaluation running" (early-peek panel) with the final v7i/v7 vs nearest results + snapshot curve; re-run fitcheck.py + validate.py.
