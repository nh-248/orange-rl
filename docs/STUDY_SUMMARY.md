# Study summary: hierarchical RL for UR5e citrus harvesting (state on 2026-11-23)

> **STALE since 23 Nov 2026 (kept as a record).** For the current state read `docs/STATUS_2026-12-17.md` (summary and map) and `docs/HANDOVER_2026-12-16.md` (how to resume). `RESULTS_LEDGER.md` stays the source of truth. Only the "Next free ID" line below is kept current.

Handover summary for a new chat. Sources of truth: `docs/RESULTS_LEDGER.md` (every result, glossary G1–G4 at the top), `docs/THESIS_RESULTS.md` (quotable results), `docs/ROBUSTNESS_PLAN.md` (run queue, agreed trials, pre-set rules). All live in `~/agri_ws/src/orange_rl/`.

---

## 1. The study

- **Who.** A PhD student in agricultural robotics.
- **Deadlines.** Thesis draft due **1 Dec 2026**; final submission **10 Mar 2027**.
- **Earlier paper.** NILES2026 (UR5e orange-cluster harvesting, Double DQN with action masking for pre-grasp pose selection), submitted Aug 2026. Its methodological constraints no longer bind.

**Main question** (framing agreed 2026-11-02): *which single-arm harvesting-cycle design gives the greatest throughput, and what does each element contribute?* The factors studied:
1. pose selection (the low level);
2. fruit handling: **basket** vs **fruit to fruit** (direct);
3. fruit order: hand-written **rules** vs a **learned** sequencer (the high level);
4. knowledge: **full knowledge** vs a fixed global **camera**;
5. a real-robot check of the time and contact model.

**Non-negotiable framework.** A two-level hierarchy:
- a high-level sequencer chooses *which fruit next, and when to leave the tree*;
- a low-level pose selector chooses *which approach pose*.

**Priorities.**
- **Realism over simulated throughput.** The system must transfer to the real UR5e; accept costs such as the retreat and re-calibrate metrics instead of tuning the environment.
- **An examiner-proof, robust analysis** (ROBUSTNESS_PLAN: openings O1–O13, experiments E1–E11). The aim is not merely a draft.

**Lab rig.**
- The UR5e is bolted to its desk; the D435i global camera and the tree can be moved.
- An artificial tree comes first (foam oranges); a real tree only after that.
- The final thesis will include a wrist camera; the global-camera stage is the draft scope.

---

## 2. The system

**Stack.**
- ROS 2 Iron, Gazebo classic, MoveIt 2 (OMPL RRTConnect, fingers horizontal), Stable-Baselines3.
- CPU-only workstation (12 cores, 7 GB RAM, no GPU).
- CycloneDDS is pinned to loopback (`~/cyclonedds_lo.xml`).
- Scripts import the installed copy: after any code change, run `colcon build --packages-select orange_rl`.

**Environment env-v6, current revision 6-R88** (`orange_rl/env_revision.py`; outputs in `~/agri_ws/experiment_results/env6-R88/`). It has:
- **Botanical trees:** trunk → 2–3 primary branches → feeders → fruit, with clusters of 2–3 touching fruit (about 39%). About 16 fruit per tree, about 6.3 reachable.
- **Fruit and gripper:** 65 mm fruit (the OnRobot 2FG7 grips at most 73 mm). Fruit-to-fruit blocking uses the gripper envelope.
- **Speed:** the arm runs at 0.6 of maximum (REAL_VEL_SCALE 0.6), with a single speed for now. Speed per fruit or path difficulty is pinned for later (P2).
- **Catch net:** a catch net plus apron in the MoveIt scene, both cycles (the desk becomes 0.25 m high).
- **Fruit to fruit only:** the fruit is released at the tree onto the net, with a 30 cm carry-down before release.
- **Gripper-validity fix (R88).**
- **Rule:** bump ENV_REVISION on ANY environment change. Never mix revisions or env versions; older revisions are a record only.

**The two cycles** (never conflate them):
- **Basket:** after every pick the arm carries the fruit to a basket, so every approach starts from the deposit pose.
- **Fruit to fruit (direct):** the fruit is released at the tree, and the next approach starts from where the arm is.

**The two knowledge levels** (never pool them; label every result):
- **[full knowledge]:** every fruit and branch is known exactly.
- **[camera]:** a modelled fixed D435i (69.4° × 42.5° field of view).
  - Only detected fruit are known, at noisy positions.
  - Hidden fruit are found by contact, with a severity rule: push depth vs stem length decides brush or firm, and a firm contact fails the attempt.
  - **Wood is currently KNOWN to the planner.** This is a stage-1 assumption, not transferable; N11 fixes it.

**Low level (pose selector).**
- **Actions:** 12 approach poses (4 sides × 3 heights) + skip.
- **Learner:** masked Double DQN (SB3 subclass, `masked_dqn.py`), network 2 × 128.
- **28-dim observation:** target xyz, 6 joints, 12 pose-feasibility bits, offsets to the 2 nearest fruit, fraction remaining.
- **Reward:** 10·(pick − ρ·dt), with an SMDP discount.
- **Training:** 5,000 attempts, seed 0.
- **Models:** `lowlevel_v4` (basket) and `lowlevel_v4d_ft` (fruit to fruit, fine-tuned, ρ fixed).
- **Heuristic rivals:** **shortest** (the legal pose whose IK goal needs the smallest total joint change), **fixed** (a preference order), **random**.

**High level (sequencer).**
- **Learner:** masked DDQN over fruit slots (Deep Sets style).
- **Objective:** average reward 10·(picks − ρ·dt), with a LEAVE action.
- **Inputs:** include the pose selector's forecast per fruit (R53).
- **Recipe:** imitation of nearest-first, then free fine-tuning. 5,000 decisions; extend to 10,000 if P(rising) ≥ 0.8 (R55).
- **Settings:** basket ρ 170.2 fruit/h, cap 399 s; fruit to fruit ρ 203.2, cap 232 s; demonstrations' leaving rule "never".
- **Model names:** `hier_v9if` (basket), `hier_v9ifd` (fruit to fruit).

**Order rules.**
- **nearest:** nearest-first, the reference rule and the imitation demonstrator.
- **quickest:** basket, nearest the deposit pose; fruit to fruit, nearest the gripper, ties broken by more free approaches.
- **easiest:** the most free approaches right now.
- **lam0.5, lam1.0:** minimise (straight-line distance − λ × distance from the fruit to the nearest wood), which prefers fruit away from branches.
- **keystone:** the fruit that frees the most blocked fruit.
- **random:** the floor.
- **tsp:** fruit to fruit only. Takes the first fruit of the exact shortest open tour (straight-line distance, Held–Karp for up to 10 fruit, nearest-neighbour + 2-opt above that) from the gripper through all selectable fruit, re-planned after every attempt. In the basket cycle it reduces to nearest-first.
  - **Caveat:** it is on straight-line gripper distance, not on joint motion or move time. A joint-space or time-based TSP would be a stronger baseline (suggested, not agreed).

**Metric.**
- **Formula:** fruit/h = Σ picks × 3600 / Σ (tree time + τ), with travel time τ = 30 s as the headline and a sweep over 0–180 s.
- **Statistics:** paired percentile bootstrap over the 30 validation trees (9000–9029), 20,000 resamples.
- **Leaving rule:** headline "until done"; others are cap_nominal, best_cap, no_fresh, slower, oracle.
- **Test trees:** 9100–9189 (90 trees) are reserved for the final claims, after the methods are frozen.

**Infrastructure.**
- `scripts/supervise.sh` runs jobs, restarts Gazebo/MoveIt on crashes and stalls, and resumes from checkpoints.
- Chain scripts live in `env6-R88/supervise/chain_*.sh`.
- `GazeboLinkLost` is the guard against simulator stalls.

---

## 3. Results (6-R88 unless stated; validation trees; ledger IDs in brackets)

### Full knowledge
- **Cycle comparison:** fruit to fruit beats basket.
  - Best vs best +33.2 fruit/h (+24.0 to +41.6), **+19.5%** (tsp 203.2 vs lam1.0 170.0) [R98].
  - With the earlier fruit-to-fruit selector: +36.6, +21.5% [R92].
- **Order rules, basket:** no rule beats nearest-first (166.6). lam1.0 +3.5 (−2.0 to +9.6), not significant; all rules within −7 to +4 [R91/R92].
- **Order rules, fruit to fruit:**
  - nearest 203.9; no rule beats it.
  - **6-R88 (OLD):** random was clearly worse, −16.1 (−29.3 to −4.0), read as "order matters in this cycle" (seen three times).
  - **6-R124 (NEW, fixed):** random − nearest −5.4 (−13.3 to +3.7), not significant; no rule differs from nearest in either cycle. The 6-R88 effect did not survive the simulator fix (random had the most start-state failures in 6-R88) [R133].
  - tsp − nearest −0.3 (−9.7 to +9.3).
- **Pose level:**
  - The learned selector ≈ shortest ≈ random. Selector − random +1.9 (−4.1 to +7.4), not significant [R93].
  - The shortest pose rule is no worse at system level (V1h): +3.2 (−0.9 to +7.3) [R101].
  - **[oracle] N9**, perfect pose choice vs shortest: basket +3.4 (−6.6 to +13.4), fruit to fruit −0.1 (−4.9 to +5.1), inconclusive by the pre-set rule.
    - Per decision, shortest already picks the oracle's pose in 68% / 77% of contested decisions, losing about 0.2 s otherwise. Headroom is about 1–1.5 fruit/h.
    - **Closed under full knowledge**; open under the camera (N9p) [R103].
- **Carry-down** (S1): it costs nothing measurable, so it is kept and S1 is closed [R102]. R96's stuck-arm claim is not significant (6 vs 2 of 240).
- **V5 demonstrations and smokes:** clean. 852 / 841 demonstration decisions; imitation agreement 0.99 [R105].
- **V7 basket, the MAIN comparison** [R106]:
  - The learned sequencer (best saved model) scores 168.7 fruit/h.
  - vs nearest +2.2 (−3.6 to +7.7); vs the best rule lam1.0 −1.3 (−7.0 to +4.2).
  - The mid-training and end models are also not significant. It only beats easiest (+9.2) and keystone (+5.9).
  - **No gain.** The training curve is flat and the extend rule said STOP.
  - It leaves 3/30 trees early, picking fewer fruit in shorter trees. Its edge over nearest falls with τ (+6.9 at τ 0, −0.9 at τ 180, never significant).
  - One seed; seed 1 is queued.
- **V7 fruit to fruit, the MAIN comparison** [R107]:
  - The extend rule fired at 5,000 (P 0.81), so training ran to 10,000 decisions; the extension's curve is flat.
  - **No gain.** The end model (10,000) scores 200.8: vs nearest −1.4 (−10.0 to +6.6), vs tsp −2.5 (−10.7 to +5.1).
  - The save-best model (chosen by training reward, the evaluator's designated "learned" arm) is significantly WORSE: 183.7, vs nearest −18.4 (−42.0 to −0.3), vs tsp −19.5 (−38.9 to −4.2). A few trees drive this, where it keeps attempting fruit that fail to plan.
  - Every learned model beats random only.
  - With learned sequencers, fruit to fruit still beats basket: +35.3 (+25.9 to +45.6), end vs end.
  - **Decided 2026-11-23 (R111):** "the learned sequencer" = the snapshot scoring the highest fruit/h on 30 separate selection trees (9200–9229, snapshots every 1,000 decisions), reported on the validation trees beside the end model and save-best. Until that scoring runs (after seed 1, before the camera revision bump), quote the end model and say so.

### Camera
- **6-R124 (NEW), 60 trees:** V4 basket rules: nearest 139.8; no rule differs from nearest (best lam1.0 +4.4, −1.7 to +10.3). The camera costs −25.4 (−39.1 to −12.1), −15%, vs full knowledge in 6-R124 [R134].
- **6-R124:** V3 fruit-to-fruit rules: nearest 158.5; no deterministic rule differs from nearest. **Fruit to fruit − basket under the camera +19.1 (+9.2 to +28.9), +13%**, best vs best; narrower than under full knowledge by −13.4 (n.s.). Random −11.5 is not robust (one stuck-arm tree) [R135].
- **N5 (6-R137):** a pose selector TRAINED under the camera does not beat shortest-move in either cycle (basket +4.1, fruit to fruit −9.3, both n.s.), so the camera low level becomes SHORTEST in both [R142].
- **6-R137 pose level (the reference):** under the camera, shortest-move is at least as good as the full-knowledge-trained selector in both cycles, and better in fruit to fruit (−11.1, −22.0 to −0.7; borderline). No measurable ceiling [R140].
- **6-R124 pose level (PREVIEW, re-run in 6-R137):** the full-knowledge-trained selector does not beat shortest or random under the camera (selector − shortest −4.7 basket, +0.8 fruit to fruit, n.s.); no measurable ceiling [R139]. Noise floors ±5.6 / ±9 [R136, R138].
- **6-R88 (OLD), 30 trees, below:**
- **V4 basket rules:** nearest 140.8, lam0.5 141.3; quickest, lam1.0 and keystone are worse than nearest [R97].
- **V3 fruit-to-fruit rules:** best quickest 160.2, nearest 151.3; no rule beats nearest [R99].
- **Cycle comparison under the camera:** fruit to fruit − basket +18.9 (+3.5 to +33.9), **+13%**.
  - That is probably smaller than under full knowledge: the change is −14.3 (−31.8 to +3.1) best vs best, and significant for nearest vs nearest.
  - **Likely mechanism (inference):** the final look and extra escapes. The basket's deposit trips clear the camera's view for free.
- **Camera cost:** basket −17%, fruit to fruit −21%.
- **Switching policy by first-look difficulty:** not worth building in either cycle [R97, R100].

### Earlier environments (record only; never compare with env-v6)
In env-v5 and before, the learned sequencer ≈ nearest-first everywhere (R37–R41). The pose finding: masking + IK nearly solves pose selection.

### The emerging thesis story (inference so far)
- Fruit handling (the cycle) is the big lever (about +20%).
- Order matters only against random, and only in fruit to fruit.
- Learned pose selection and learned sequencing match, but do not beat, simple rules under full knowledge.
- The camera costs about 17–21% and narrows the cycle lead.

---

## 4. Why the learner may be weak (discussed 2026-11-19), and what follows

1. **Little to learn.** The N9 headroom is small. N9p measures it under the camera.
2. **Information gap.** The pose selector does not see the per-pose joint travel that the shortest rule uses. **Agreed:** the camera-trained selector gets 12 joint-travel inputs (|q_goal − q_now| per pose, computed exactly as in `pose_rules.goal_distance`) [R104]. The patch is written by peer session agri-ws-e1: `env6-R88/supervise/ll_travel_input.patch`.
3. **Weak reward signal.** Pose time differences are about 0.2 s against large per-attempt noise. Brushes are not penalised; they are reported as a secondary metric until the rig test.
4. **Training amount and drift.** Snapshot selection already keeps the best model; a second seed checks luck.
5. **The algorithm.** A contextual bandit (DQN with discount 0, or regressing attempt time) would be an alternative; only consider it if 1–4 don't explain a tie. The network size is not the bottleneck.
6. **Statistical power.** 30 trees resolve only about 5–10 fruit/h. **Agreed:** all camera evaluations use **60 trees** (9000–9059).

Reward and learner stay unchanged; the full-knowledge selectors are untouched [R104].

---

## 5. Decisions in force (selected)

- **Full knowledge first.** Finish ALL full-knowledge runs before any camera run. The camera block runs as one automatic chain on 60 trees.
- **N9p** (pose oracle under the camera, **[oracle]** tag on every oracle result):
  - plan-only probes of every legal pose's path;
  - a truth check against the hidden fruit with the env's own contact model, **including the straight-in segment**;
  - firm contacts make a pose ineligible; brushes are logged;
  - it logs what the learned selectors would pick at each decision.
  - **It is a GATE before N5:** if its headroom over shortest is surely below 5 fruit/h, training the camera selector becomes optional.
- **N11 hidden wood:** the planner knows only branches the camera has seen, and an unseen branch hit is a firm contact. This is an environment change before the camera runs.
- **N12 backed fruit:**
  - A fruit with wood or another fruit just behind it in the push direction can't swing away, so a contact counts as firm.
  - Thresholds come from the rig test.
  - Bundled with N11 into one revision bump.
  - Full-knowledge code paths must stay unchanged, with an offline check.
- **N8 occlusion grade** (green share of the crown seen by the camera): coding agreed, output only.
- **Q21d rig contact test:**
  - straight passes of the gripper, then the forearm, past a hanging orange at depths 0 / 1 / 2 / 3 / 4 / 6 cm;
  - free-hanging and backed, 5 repeats each, 0.6 speed;
  - log the F/T wrench, joint states and safety mode, plus video and rind inspection after 2–7 days.
  - It calibrates the brush/firm rule and N12.
  - **Rind marks** = scuffs, cuts, dents, oleocellosis (oil-gland damage, which spots 1–3 days later).
  - The UR5e flange F/T sensor is ±3.5 N precision.
  - Rough estimate: a free-hanging brush is about 2–5 N peak; a backed fruit reaches tens of N.
- **The carry-down is kept** (S1 closed). The catch net is kept.
- **The low-level choice** for the camera sequencer is decided by N9p / N5.

---

## 6. Run queue (next first)

1. **chain_n8_r88: DONE** (2026-11-22 19:11; R105–R107).
2. **Decision pending:** apply the waiting patches in the agreed order (ROBUSTNESS_PLAN "PATCH APPLY ORDER"), each followed by its offline checks and a commit, then one rebuild:
   1. joint-travel input (it also fixes three stale offline checks: budgets 106/73, the oracle tuple); put its hash into R104;
   2. E11 flag + V6b;
   3. N9p;
   4. N11 + N12 (revision bump);
   5. N8.

   Patches other than #1 are still to be written.
3. **Seed 1 of V6 + V7** (both cycles): RUNNING (chain_n9, from 2026-11-23). Then, still in 6-R88: nearest-first replicate runs (noise floor) and, if the details are confirmed, selection-tree scoring of the snapshots (seeds 9200–9229). E11 / V6b: dropped under full knowledge, kept as camera-sequencer ablations (ROBUSTNESS_PLAN "DECISIONS 2026-11-23").
4. **Camera block** (new revision after N11 + N12, 60 trees):
   1. V3/V4 re-run;
   2. the shortest and random pose rules under the camera, then **N9p** (gate);
   3. if open: **N5**, the camera-trained selectors with travel input (`train_ll4pt_s0`, `train_ll4dpt_s0`), then their comparison arms;
   4. the camera sequencer (#19);
   5. finally the test trees.
5. **Rig test Q21d**, pinned for 22 Nov (pending). The user needs a walkthrough:
   - UR5e bring-up: network/IP, pendant payload + TCP, `ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur5e robot_ip:=…`, the External Control program;
   - zeroing the F/T sensor;
   - `ros2 bag record` of the wrench, joint states and safety mode on a separate ROS_DOMAIN_ID while the simulator runs.

   Verify topic and service names against the installed driver first.
6. **Parked or pinned:**
   - P2: speed per fruit;
   - Q21b: drop test;
   - E7b: offline low-level fine-tuning;
   - RW: release on the way;
   - the rest of the robustness experiments (E1 data scaling, E2 surrogate, E3 lam1.0 imitation, E4 budget-aware, E8 denser trees, E9 second algorithm in its own folder `orange_rl/e9/`, E10 planner check): see the ROBUSTNESS_PLAN rows for their status.
   - A joint-space TSP baseline was suggested, not agreed.

---

## 7. Working rules (standing instructions)

**Ledger.** Log every significant result in `RESULTS_LEDGER.md` **the same turn**. Each needs:
- an index row, a summary row, a full section and a THESIS_RESULTS row (§6d full knowledge, §6e camera);
- a **Setting** line spelling out the code in words and every variable: knowledge, cycle, order, pose, carry-down, leaving rule, trees;
- tags [basket] / [direct], [full knowledge] / [camera], and **[oracle]** for oracle runs;
- a row in the G4 run register.

Next free ID: **R153** (R153–R156 are RESERVED for the chain_o3 results: fgreedy, the shortest execution ablation, F-CF on 9400–9459, the 2×2 cell; none ran yet, so the first NEW result takes R157). Camera revision **6-R137** (R137, from 2026-12-04; full knowledge = 6-R124). Current revision **6-R124** (both conditions, R124; 6-R119 kept no result). In the ledger, 6-R124 entries are Part A0 (NEW) and 6-R88 entries Part A (OLD); in THESIS_RESULTS, 6-R124 rows are §6f (full knowledge) and §6g (camera), and §6d / §6e are the 6-R88 record.

**Plan.** Document every agreed trial in `ROBUSTNESS_PLAN.md` the same turn.

**Analysis discipline.**
- Set pre-set numeric decision rules before reading results.
- Avoid fix spirals.
- Heuristic baselines go in every evaluator, not just random.
- Copy the comparison run's flags (`--seeds`, `--steps`).
- Never conflate basket and fruit to fruit, or the two knowledge levels.
- "Don't write any runs that aren't real." Prefer the strict side (export quality).

**Code and runs.**
- Never edit `orange_rl/*.py` or rebuild while a chain runs; write patch files.
- Rebuild after changes. Bump ENV_REVISION on env changes.
- Launch runs only on the user's go.
- Overnight permission: if a chain stops on an infrastructure failure after supervise's restarts are exhausted, its remaining steps may be relaunched once, with the same flags.

**Git.**
- Commit only your own paths: `git commit -- <paths>`.
- End messages with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

**Peer session.** agri-ws-e1 coordinates on shared docs, ledger numbers, patches, rebuilds and the simulator.

**Communication.** The user wants plain explanations of new terms. They ask when unsure, so explain step by step with examples.
