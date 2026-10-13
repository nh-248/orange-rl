# Thesis plan

Written 2026-10-11. Full draft due mid-November 2026. Companion files:
- `docs/RESULTS_LEDGER.md`: every significant result and comparison, with statistics, sources and status.
- `docs/LITERATURE_NOTES.md`: literature search and the novelty gap.
- `docs/framework_block_diagram.pdf`: the framework figure.
- `OPEN_ITEMS.md`: pinned tasks and the current resume note.
- `CHANGELOG_*.md`: what changed and why.

## 1. Research question

**Main question.** To what extent can a learned, hierarchical decision policy reduce the cycle time of robotic citrus harvesting on a single-arm manipulator, compared with heuristic picking orders, when fruit occlude one another and the canopy is only partially observed?

| | Sub-question | Answered by |
|---|---|---|
| RQ1 | Given feasibility masking (reach, IK, collision corridor), does learning which approach pose to use reduce time per pick compared with choosing any feasible pose? | Low-level v3 against the random-feasible-pose baseline, same 30 trees |
| RQ2 | With all fruit positions known, does a learned picking order harvest more fruit within a fixed time budget per tree than nearest-first, occlusion-weighted and keystone heuristics? | High-level training and evaluation, perfect sensor |
| RQ3 | When fruit are known only through a camera (missed and noisy detections, fruit revealed as others are picked), does the answer to RQ2 change? | Perception environment |
| RQ4 | How well does the simulated cycle-time model match the real UR5e? | About 10 timed picks on the real rig. **Not optional** (decided 2026-10-11). |

**Thesis statement (draft).** Formulating harvest sequencing as a semi-Markov decision process over temporally extended "harvest fruit i" options, with time-based discounting and feasibility-masked actions, allows a learned policy to trade travel, unblocking and information gain. This thesis quantifies when that yields a throughput advantage over heuristic orders, and when it does not.

## 2. Contributions

Phrased so they hold whichever way the results fall. None claims a new learning algorithm.

1. **Formulation.** Harvest sequencing as an SMDP:
   - options are "harvest fruit i";
   - discounting is by elapsed time;
   - action sets are masked by feasibility;
   - the representation is permutation-invariant over a variable number of fruit.
2. **Benchmark.** A procedurally generated, botanically structured citrus tree with a UR5e and MoveIt; a cycle-time model; fixed held-out trees; heuristic baselines; time-based metrics.
3. **Empirical characterisation.** When learned sequencing helps and when it does not, with full knowledge and under perception (RQ2, RQ3).
4. **Finding on masking.** With IK and corridor masking, a random feasible pose already clears about 97% of reachable fruit, so learning can only add value in time (RQ1).
5. **Validation against the real robot** of the cycle-time model (RQ4).

**Status:** 1 and 2 exist. 3 and 5 depend on runs not yet done. 4 has its first result, below.

**RQ1 result so far (2026-10-12; one training seed, 30 paired held-out trees):**

| | learned pose selector (v3) | random feasible pose |
|---|---|---|
| fruit picked | 191 | 191 |
| time per pick | 42.1 s | 43.3 s |
| picks per minute | 1.43 | 1.39 |
| plan success | 95% | 95% |

- Paired difference in time per pick: −0.8 s, 95% interval −3.1 to +1.4 s; v3 faster on 14 of 30 trees. A tie.
- The learned selector does prefer poses near the current arm posture (51% against 41% of approaches needed one IK call), but the approach is a small part of the ~42 s cycle.
- The learned selector stays in the hierarchy (as good as the alternative; the framework remains a hierarchical DDQN). The tie is reported as the finding.

**SCOPE OF THIS RESULT. State it wherever the result is quoted:** it holds under GROUND-TRUTH knowledge of every fruit and branch. The mask, the IK check and the planner all see the exact scene, so any pose they allow is almost always executable. Under camera-based perception, the mask is computed from what was detected; a pose can then look feasible and still meet an unseen fruit or branch. Whether pose choice matters more there is UNTESTED. Repeat the comparison in the perception environment before generalising.

**Not contributions (methods and validation instead):** the planner choice, the collision-check resolution, the gripper roll convention, the nearest-IK-goal selection, the fixed deposit pose, and the planning-scene purge. Report them briefly for reproducibility.

**Novelty:** see `docs/LITERATURE_NOTES.md`. Hierarchical RL for harvesting and occlusion-aware ordering rules both exist already. The distinguishing points are:
- what the high level decides (the order among fruit);
- the time-based SMDP formulation;
- the full-versus-partial observation comparison.

A database search is still required before any "to our knowledge" claim.

## 3. Milestones and what can be reported

**Done:**
- Cluster-harvesting study with Double DQN and action masking (submitted to NILES2026).
- Botanical full-tree environment with a basket and a carry cycle.
- Hierarchical framework: Deep Sets sequencer over a frozen masked-DDQN pose selector, SMDP time discounting, masked DDQN target.
- Cycle-time model and time-budget evaluation tooling.
- Planner benchmark and the settings it decided.
- Simulator validation: ten offline test suites, and a live consistency check between MoveIt and Gazebo.

**Reportable now:**
- The NILES-paper results (fixed 5 fruit, no basket; not expected to be affected by the October bugs).
- The planner benchmark, as methodology.
- The IK-goal result (plan success 71% to 98%) and the random-feasible-pose baseline (97–98% of reachable fruit, about 44.5 s per pick). Both were measured on 15 trees before the planning-scene fix; rerun before quoting.

**Not reportable:** every earlier full-tree learning result (low-level baseline 65.5%, hierarchical "null result" at 67%, v2). They ran with bugs found since: stale fruit obstacles in MoveIt, the mask that excluded the left half of the canopy, the deposit pose, random IK branches. All full-tree experiments are being rerun.

## 4. Plan to the draft

| Order | Step | Answers | Time |
|---|---|---|---|
| 1 | Low-level v3 seed 0 (running 2026-10-11); then the random baseline and final-model evaluation on the same 30 trees | RQ1 | 1–2 days |
| 2 | Decide the low level: learned (train seeds 1–2) if it beats random on time; otherwise a fixed rule | RQ1 | 0–2 days |
| 3 | Calibrate the time budget (one overnight heuristic evaluation); train the high level, 3 seeds; evaluate | RQ2 | about 1 week |
| 4a | Perception, global camera: foliage model + geometric sensor model (low left-side mount); rules and sequencer under partial knowledge | RQ3 | about 2 weeks |
| 4b | Perception, wrist camera: the stage where acting reveals fruit. Part of the main plan (decided 2026-10-13) | RQ3 | about 1 week |
| 5 | Real-robot time calibration, about 10 timed picks; any day the simulations are busy | RQ4 | 1 day on the rig |
| 6 | Writing, in parallel from now | | continuous |

**Definitions used above:**
- **Fixed-rule low level:** among the feasible poses, take the one whose IK goal is nearest to the current arm posture (or a random feasible one). No training.
- **Time budget:** a per-tree time limit set where the best heuristic has cleared 75–85% of reachable fruit. It is fixed before any learned result is seen.

**Open decisions:**
- **Flat baseline.** One Double DQN choosing fruit and pose jointly (240 actions), to measure what the hierarchy buys. Not built. Without it, present the hierarchy as a design choice motivated by the task structure, not as a demonstrated advantage.
- **Perception depth:** DECIDED 2026-10-13. Geometric sensor model with foliage; see `docs/FOLIAGE_PROPOSAL.md`. Wood is assumed known at first, then restricted to what the camera has seen.

**Pinned for later:** results by difficulty band (optional), harder-tree robustness test, DQN-versus-Double-DQN ablation (optional).

## 5. Thesis outline

| Chapter | Content | Can start now? |
|---|---|---|
| 1. Introduction | Motivation, problem (cycle time, occlusion), research questions, contributions, outline | Yes |
| 2. Background and literature | Harvesting robots; sequencing and task planning; RL for manipulation and harvesting; action masking; options and semi-MDPs; set networks; active perception; motion planning and IK | Yes |
| 3. System and simulation environment | Robot, gripper, MoveIt pipeline, tree generator, basket cycle, time model, simulator validation | Yes |
| 4. Feasibility-masked pose selection | The NILES study, extended to the full tree (RQ1) | Paper part now |
| 5. Hierarchical sequencing as an SMDP | Formulation, options, time discount, masked target, set network, baselines, metrics, full-knowledge results (RQ2) | Formulation now |
| 6. Sequencing under perception | Sensor model, fruit map, partial observability, results (RQ3) | Later |
| 7. Real-robot validation | Cycle-time measurements against the model (RQ4) | After the rig session |
| 8. Discussion | When learning helps, limits, threats to validity | Later |
| 9. Conclusion and future work | | Last |

**Write first:** Chapter 3 and the formulation part of Chapter 5. They depend on nothing still running.
