# Change log — working session of 1–2 October 2026

Project: hierarchical DQN for UR5e orange harvesting (`orange_rl`).
High level = which fruit to harvest next (sequencer, trained). Low level = which of
12 approach poses to use for that fruit (frozen MaskedDQN checkpoint
`lowlevel_diagnostic_lambda0.0_seed1`).

## 1. Summary

The v3 evaluation showed the learned sequencer beating nearest-first but losing to
the occlusion heuristic (λ = 0.5). Before planning another overnight run we audited
the network logic. The audit found several flaws that handicapped the learner,
including one bug that fed the frozen low level wrong inputs in every hierarchical
run. All of them are now fixed. We also replaced the flat discount with a time-based
SMDP discount, replaced the network with a shared per-fruit (Deep Sets) network, and
added a collection basket. Finally, we agreed the direction for the next phase:
simulated perception with the global D435i, where the robot only knows what its
camera sees.

Everything is verified offline (25 + 5 checks). **Nothing has run in Gazebo yet.**
Code is now under git in `src/orange_rl` (four commits, section 3).

## 2. Problems found

| # | Problem | Where | Effect | Status |
|---|---|---|---|---|
| 1 | **Low level received the wrong mask.** Inside the hierarchical env, `self.action_masks()` returns the HIGH-level fruit mask. Two low-level paths called it: the low-level observation's 12 "per-pose feasibility" inputs, and the "no pose left" check in `_should_abandon`. | `cluster_full_tree_env.py` (obs), `cluster_foliage_env.py` (`_should_abandon`) | In every hierarchical run (v1–v3, learned AND heuristic arms), 12 of the low level's 28 inputs held "are fruit slots 0–11 selectable". Its masking was still correct, so it never chose an infeasible pose, but its choice among feasible poses was corrupted. | Fixed (`_pose_masks()`) |
| 2 | **Double DQN target ignored the action mask in the next state.** The argmax ran over all 20 slots, including empty/picked/deferred ones whose Q-values are never trained. | `masked_dqn.py` | Bootstrapping from untrained values; a plausible cause of the peak-then-regress training curves. | Fixed |
| 3 | **High-level observation had no arm state**, while nearest-first uses the gripper (`tool0`) position. | `cluster_full_tree_hier_env.py` | An information gap in the heuristic's favour. | Fixed |
| 4 | **Slot-indexed network.** Slot *i* = "i-th orange spawned" (arbitrary). The plain MLP had to learn the same per-fruit logic separately for each of 20 slots. | `run_hier_experiments.py` (`MlpPolicy`) | Poor sample efficiency. | Fixed (Deep Sets network) |
| 5 | **Flat γ per decision.** A 0.5 s skip and a 30 s pick were discounted the same, and nothing in the objective charged for time. | hier env / `masked_dqn.py` | No pressure against wasted options (learned used 9.49 options per episode vs 7.53 for heuristics). | Fixed (time-based SMDP discount) |
| 6 | **Same failing pose retried.** After a planning failure the arm hasn't moved, so the deterministic low level sees an identical input and re-picks the same pose, up to `FAIL_BUDGET = 6` times. | `cluster_foliage_env.py` | Wasted attempts, inflated plan-fail rate. | Fixed (failed-pose masking) |
| 7 | **Failure types indistinguishable.** "No feasible pose", "planner failed" and "contact" all collapsed into "not picked". Any pick anywhere revived every deferred fruit, under one `DEFER_CAP = 3`. | hier env | Pointless retries, e.g. unreachable back fruit. | Fixed (per-type rules) |
| 8 | **Collision ended the whole episode.** The branch is effectively dead code anyway: IK is collision-aware, so in-collision goals count as plan failures (`collisions_per_episode = 0` in all CSVs). | `cluster_foliage_env.py` | Would matter once there's contact with unseen fruit. | Fixed (penalty, no termination) |
| 9 | **Frozen low level trained on the old env** (~3.6 fruit per episode; trained 2026-09-03, after the seqbias fix, as a Double DQN). Its observation includes a raw `n_remaining` count, which reaches 20 now. | low-level checkpoint | Out-of-distribution inputs. | Open: retrain once the env is final |
| 10 | **Draft partial-observability env leaked ground truth.** Its sector hint counted the real hidden fruit. | `cluster_full_tree_vis_env.py` | Not transferable to the real robot. | Superseded; also now layout-incompatible. Do not use. |
| 11 | **`opt_len` was mislabelled.** It means high-level decisions per episode, not option length. | eval output | Interpretation only. | Relabelled `options/ep` |
| 12 | **Planner mismatch.** Sim uses EST (4 s, 3 attempts), chosen from an open-space test. The real picker uses RRT* (15 s, 20 attempts); RRT* optimizes until its time limit, so about 15 s planning per real pick. | sim vs `oranges26/orange_picker_node.py` | Time-model and sim-to-real mismatch. | Open: planner benchmark in the tree |

## 3. Code changes by commit

### Before version control (included in snapshot `19684b3`)

- **Save-best checkpoint** (`run_hier_experiments.py`). `SaveBestModel` callback: every 500 steps it saves the model if the recent rollout mean reward improved. A `_bestreward.txt` sidecar survives a resume-after-wedge. It runs alongside `ResumeCheckpoint` through `CallbackList`. The end-of-training save is now a fallback only. Caveat: selection uses training reward (ε ≈ 0.05), because a separate greedy eval isn't possible on one shared Gazebo.
- **Output names bumped v3 → v4** (`results_hier_sequencer_v4.*`, `tb_hier_v4`). v3 final models backed up in `experiment_results/v3_models_backup/`. *Todo: the next real run uses a very different learner, so rename to v5 before launching.*
- **Collision → penalty** (`cluster_foliage_env.py`). Still −10, so the sanity/diagnostic counters still detect it, but it no longer terminates. It counts toward the failure budget and defers the fruit.
- **Draft `cluster_full_tree_vis_env.py`** (superseded; see problem 10).

### `19684b3` — git initialised in `src/orange_rl`
`.gitignore` excludes `__pycache__`, `*.zip`, `*.pkl`, `*.pt`. The rest of `src/` (third-party repos, datasets, YOLO weights) is deliberately not included.

### `f979acd` — learner fixes
- **Timing capture** (`cluster_orange_approach_env.py`). `_execute_approach` records `self._last_exec = {planned, plan_s, traj_s}`: whether MoveIt planned, MoveIt's reported planning time, and the planned trajectory's duration.
- **Time-based SMDP discount** (`cluster_full_tree_hier_env.py`). Each option's duration Δt is built from its low-level steps (section 5). The pick reward and the bootstrap are both discounted by γ^(Δt/T₀). `info` carries `dt`, `discount`, `action_mask` (next state), `tau`, `ep_time`.
- **`SMDPMaskedReplayBuffer`** (`masked_dqn.py`). Stores each transition's discount and next-state mask. `MaskedDQN.train()` masks illegal next actions in the Double DQN argmax and uses the per-transition discount. Envs that don't supply these fall back to the old behaviour, so the frozen low level is unaffected.
- **`SetDQNPolicy`** (new `set_policy.py`). A permutation-equivariant Q-network: a shared encoder φ per fruit, a context pooled over alive fruit (mean + max) plus global features, and a shared head scoring each fruit. Hidden size 128.
- **Runner wiring.** `replay_buffer_class=SMDPMaskedReplayBuffer`; `make_policy_kwargs(env)` reads the slot layout from the env. `FIXED_GAMMA` is now only a fallback.
- **Eval.** Adds modelled time per episode and picks per minute.

### `c65ec62` — failure handling, arm state, low-level mask bug
- **Bug fix (problem 1).** `ClusterFoliageEnv.action_masks()` now delegates to `_pose_masks(apply_failed=True)`. Low-level code calls `_pose_masks()` explicitly.
- **Failed-pose masking.** `_record_failure()` remembers failed poses per fruit, together with the arm configuration and scene version. They stay masked until either changes.
- **Outcome tagging.** `_defer_target(outcome)` records why an attempt ended: `blocked` / `plan_fail` / `contact`.
- **High-level bookkeeping.** Per-type revival rules and caps (section 6). `info["outcome"]` is reported per option. `DEFER_CAP` is removed.
- **Observation 180 → 289** (section 4).
- **Eval.** Adds outcome fractions (what options were spent on).

### `49979f8` — collection basket
- **Basket** (`cluster_full_tree_env.py`). Static model spawned once (`deposit_basket`, which the episode cleanup sweep doesn't delete), plus planning-scene box `col_basket`. 0.32 × 0.26 × 0.20 m, centred at (0.45, 0.15, 0.10): at the robot's side, behind the camera plane (camera at y = 0.30 looks +y). It holds about 24 fruit of 8 cm laid flat, 20+ dropped in.
- **Spawn gate.** No tree part may spawn within 5 cm of the basket (`_clears_basket`, called from `_clears_robot_column`).
- **Deposit move.** After every pick (`_after_pick` hook), the arm moves to a deposit configuration: tool0 at (0.45, 0.15, 0.45), pointing down. Its IK is solved once from home and cached. If that IK fails, deposit is disabled and an error is logged. The move runs at velocity 1.0 in sim; the modelled time is rescaled to the real 0.1.
- **Shared planner constants:** `PLANNER_ID`, `PLANNING_ATTEMPTS`, `PLANNING_TIME` (used by both approach and deposit moves).
- **Revival with a fixed start pose.** Every attempt now starts from the same deposit pose, so "arm moved" alone would never revive a plan-failed fruit. Revival and the failed-pose memory now reset on arm motion **or** a scene change (any pick).

### Uncommitted at time of writing
This change log and `offline_checks/` (committed together with this file).

## 4. Spaces after these changes

**High level:** action = `Discrete(20)`, masked. Observation = 20 slots × 14 features + 9 global = **289**.

| index | per-fruit feature |
|---|---|
| 0–2 | x, y, z (base frame) |
| 3 | reach-sphere proxy (from the base) |
| 4 | corridor clearance fraction (geometric occlusion) |
| 5 | woody openness |
| 6 | was deferred |
| 7 | last true feasibility (IK + corridor fraction when last targeted; −1 = never) |
| 8–10 | last failure type one-hot: blocked / plan_fail / contact |
| 11 | retries left, in [0, 1] |
| 12 | distance from the current gripper position |
| 13 | alive (**must stay last**; the network reads it) |

Global features: tool0 xyz (3) + 6 joint angles.

**Low level:** unchanged (28-dim observation, 12 poses + skip). Its 12 feasibility inputs are now the correct per-pose mask (including failed-pose masking).

## 5. Time model (modelled real-robot seconds)

Per low-level step:
Δt = `T_DECISION` + planning time (if MoveIt planned) + [if picked: approach duration × `REAL_TRAJ_SCALE` + carry (planning time + duration × 1.0 / `REAL_VEL_SCALE`) + `T_GRASP_RELEASE`]

Discount per option: γ^(Δt / T₀). Rewards are positive only (+10 per pick, no per-second cost), so time is prioritised without any incentive to give up on reachable fruit.

| constant | value | basis | calibrate? |
|---|---|---|---|
| `SMDP_GAMMA` / `SMDP_T0` | 0.95 per 10 s | value halves after ~135 s | tune |
| `T_DECISION` | 0.5 s | measured masking overhead ~0.42 s | — |
| `REAL_TRAJ_SCALE` | 5 | sim velocity 0.5 vs real 0.1 (velocity-limited approximation) | yes |
| `REAL_VEL_SCALE` | 0.1 | real picker setting | — |
| `T_GRASP_RELEASE` | 4 s | real picker sleeps total 3.5 s | yes |
| `T_DEPOSIT_FALLBACK` | 4 s | used only if deposit is disabled | — |

## 6. Failure-handling rules

| outcome | cause | becomes selectable again when | cap before abandon |
|---|---|---|---|
| blocked | no geometrically feasible pose | a pick happens within `R_LOCAL = 0.25 m` (its occluder may be gone) | 3 |
| plan_fail | infeasible pose or MoveIt planning failure | arm moved **or** any pick changed the scene | 3 |
| contact | collision | as plan_fail | 2 |

The episode ends when no fruit is selectable.

## 7. Decisions agreed

- **Perception direction (next phase, not yet built).**
  - Pipeline: ground-truth world (read only by the evaluator) → simulated D435i sensor model → belief map → policy.
  - The sensor model uses the real extrinsics from `oranges26/orange_detection_node.py`: camera at (0, 0.30, 0.055) in `base_link`, looking +y and tilted up 37°, 640×480 with depth aligned to colour, range 0.2–3 m, depth taken at the bbox centre pixel, YOLO confidence threshold 0.25, picker acts at ≥ 0.5.
  - Leaves are perception-only geometry (they block camera rays, not the arm), shown as RViz markers, not Gazebo models.
  - The belief map is the transferable component: the same code runs on the real robot.
  - The real detection node must publish **all** detections, not just the best one.
  - Global camera only at first, in landscape. The wrist camera comes later as a second sensor instance.
  - The perception env gets a "perfect sensor" switch, which serves as the full-observability control condition.
- **Objective:** time first (discounted throughput), without heavily compromising reachable clearance. Report both reachable clearance and picks per minute.
- **Contact with unseen fruit:** a penalty, not knock-off, for now.
- **Basket:** placement as above.
- **Real tree:** move the trunk from 0.98 m to about 0.75 m, matching the sim.
- **Low level on the real robot:** keep the 12-pose scheme. Verify each approach direction physically on a hanging ball.
- **Time budget for the order-sensitivity check:** the best heuristic should clear 75–85% of reachable fruit.
- **Don't retrain the v1–v3 learned runs.** The perfect-sensor condition re-runs the comparison with the fixed learner.
- **Retrain the low level once**, after the env is final.
- **Process:** commit before every run, record the commit hash with results, run the offline checks before long jobs.
- **Tree geometry (approved for 3 Oct):** 4–5 primaries spaced evenly around the trunk, more short twigs, 1–3 fruit per twig hanging on short stems on the outer canopy. Hang the real foam balls by the same rule.

## 8. Status of earlier results

- **Still valid:** the low-level findings (masking solves pose selection; masked-random clears 86%), the λ-sweep variance result, the 3-seed low-level baseline (65.5% ± 1.8, in the seqbias env, unaffected by problem 1), and the env diagnostics.
- **Inconclusive:** all learned high-level results (v1–v3). The learner had problems 1–5 and 9. The earlier "boundary result — accept and write up" conclusion is **retracted**. Heuristic-vs-learned comparisons in those runs were like-for-like, but absolute high-level clearance was depressed by problem 1.
- **v3 evaluation** (step-3000 final models, 20-fruit canopy, 30 held-out trees):

| arm | front-180 | reachable | overall | defer-return | options/ep |
|---|---|---|---|---|---|
| learned (3 seeds) | 65.6 ± 1.4 | 63.4 ± 1.6 | 35.4 ± 1.0 | 0.26 | 9.49 |
| nearest | 60.6 | 57.3 | 33.4 | 0.33 | 7.53 |
| λ = 0.5 | **68.4** | **65.7** | **37.3** | **0.40** | 7.57 |
| λ = 1.0 | 66.7 | 63.6 | 36.4 | 0.27 | 7.53 |

The eval script's printed verdict ("learned sequencing wins") is wrong: it only compares against nearest.

## 9. Verification

- `offline_checks/check_learner_fixes.py` (dummy env, no ROS): permutation equivariance; buffer stores discounts and masks; masked target exactly matches a hand computation; save/load with `SetDQNPolicy`; learns to pick good fruit first (100% vs 57% random). **5/5 pass.**
- `offline_checks/check_failure_handling.py` (real env logic, simulator calls stubbed): pose-mask fix; observation layout; blocked / plan_fail / pick outcomes; failed-pose masking (pose 3 → 4, not 3 twice); time and discounted reward exact; local vs far revival; caps; deposit pose; revival from the same deposit pose; failed-pose memory reset on scene change; basket spawn gate. **25/25 pass.**
- **Not yet verified in Gazebo/MoveIt:** basket spawn, deposit IK and motion, timing fields from real MoveIt results, failed-pose masking with real IK, reset time, end-to-end smoke training.

## 10. Real rig facts recorded

- Artificial tree, 1.90 m tall, with orange-covered foam balls hung from it.
- UR5e on a 0.75 m platform. The sim assumed 0.6 m and models only the part of the tree above the platform.
- Trunk currently 0.98 m from the robot base; the UR5e reaches 0.85 m.
- Global camera position on the platform plane and its tilt about x are adjustable. Portrait mounting is possible but not wanted for now.
- Two-finger 2FG7 gripper, one fruit per pick. Fruit goes to a collection basket.

## 11. Next steps (3 October)

1. **User:** `cd ~/agri_ws && colcon build --packages-select orange_rl && source install/setup.bash`, start Gazebo and MoveIt, then run `sanity_full_tree.py` and `run_hier_experiments.py --smoke`. Check for:
   - the basket appearing;
   - no `deposit pose IK FAILED` error;
   - a carry move after each pick, with few `deposit move failed` warnings;
   - reset time not much worse;
   - smoke printing time per episode and outcome fractions.
2. **Claude:** tree geometry change (section 7), then the planner benchmark on the new tree.
3. Perception stack, offline. First deliverable: the camera-placement study.
4. Retrain the low level on the final env → order-sensitivity check (with the time budget above) → training (save-best on, outputs renamed to v5).
