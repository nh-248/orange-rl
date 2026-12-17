# Thesis results (consolidated, valid runs only)

> **Codes and terms (V1, N9, E11, [camera], ...):** see the glossary at the top of [RESULTS_LEDGER.md](RESULTS_LEDGER.md), "Glossary and run register" (G1 variables, G2 order and leaving rules, G3 codes and what the letters mean, G4 run register).

Compiled 2026-10-31 from `docs/RESULTS_LEDGER.md` (R1–R42), for writing the thesis. Every number below comes from a run whose ledger status is VALID (or CURRENT), unless it is marked otherwise. The ledger stays the master record: it has the full tables, run IDs, file paths, commits and the reasoning behind each entry. **Update this file whenever a new result is logged.**

> ### OLD vs NEW environment: read this before quoting any env-v6 number (added 2026-12-01 at the user's request)
>
> User, 2026-12-01: "make sure you clearly separate results in the old environment from those in the new environment that we fixed so i know what to log in the thesis".
>
> | | **NEW (fixed) environment: 6-R124** | **OLD environment: 6-R88** |
> |---|---|---|
> | dates | from 2026-11-29 (R124) | 2026-11-16 → 2026-11-29 |
> | what differs | the simulated arm must be still before every move (the settle safety net; wall time only, no modelled time), so the start-state glitch is gone; under the camera, the arm reverses out after a firm contact before the touched object is mapped | the simulated UR5e sometimes **oscillates while holding still** (R122, R130); MoveIt then plans from a stale start, so moves fail at random (R121: up to 58 failures per arm on 30 trees, up to 3.6% of an arm's time). Under the camera, plans also failed after every contact (R120) |
> | results folder | `experiment_results/env6-R124/` | `experiment_results/env6-R88/` |
> | sections here | **§6f [full knowledge]** and **§6g [camera]** | §6d [full knowledge] and §6e [camera] |
>
> **What to log in the thesis:**
> 1. **Where a 6-R124 number exists, quote the 6-R124 number** and write "(6-R124)". Each 6-R88 row in §6d / §6e is marked **REPLACED → §6f** (don't quote the old number) or **6-R88 ONLY** (not re-measured; quote it as "(6-R88)" and note it was measured before the fix).
> 2. **Never mix the two in one comparison** (e.g. a 6-R124 rule against a 6-R88 learned model). A 6-R88 → 6-R124 difference is reported only as its own paired contrast (R125–R131).
> 3. **6-R88-only results that used the simulator** (the pose-level studies, V1h, S1, the N9 oracle, the noise floor, model selection) carry the glitch. R121 measured it as small for most arms (≤ 0.3% of time; nearest-first barely hit) but large for a few (easiest, random, and save-best in fruit to fruit). Offline analyses of policies (R110) and geometry (R86) are not affected.
> 4. **Models in 6-R124 still come from 6-R88**: the pose selectors (`lowlevel_v4`, `lowlevel_v4d_ft`) and the learned sequencers were TRAINED in 6-R88 and are EVALUATED in 6-R124 (`--policies-from 6-R88`). The sequencers will be retrained in 6-R124 after the whole camera programme (R132). Until then, a learned-sequencer number in §6f says "6-R88-trained, evaluated in 6-R124".
> 5. **A conclusion that changed:** under fruit to fruit, random − nearest-first was −16.1 (−29.3 to −4.0) in 6-R88 (significant, "order matters under fruit to fruit") and is **−5.4 (−13.3 to +3.7), not significant, in 6-R124**. The glitch hit random hardest (44 failures in 6-R88, 0 in 6-R124). In 6-R124 no rule differs measurably from nearest-first in either cycle. Earlier revisions (6-R61, env-v5) ran on the same simulator and may carry the same glitch (not measured).
> 6. **Every number so far is on the VALIDATION trees.** The final thesis claims come from the 90 test trees (9100–9189), run once the methods are frozen, in the final revision.
>
> Older revisions (6-R61 §6c, env-v5 and before) are the development record, as before.

## 0. How to read this file

**Status labels used here**
- **QUOTE**: valid in the current environment; can go in the thesis as is.
- **QUOTE (env-vN)**: valid, but measured in an earlier environment version; quote with that context (e.g. as a methods-development step) or re-measure.
- **RE-MEASURE**: measured before a simulator bug was fixed; the pattern is informative, the numbers must not be quoted.
- **PROVISIONAL**: geometry or a model not yet calibrated against the real rig.

**Conventions (state these once in the Methods chapter)**
- **Trees.** Procedurally generated botanical trees (trunk, scaffolds, laterals, fruit on laterals), rejection-sampled: a layout is rejected if no fruit is within 0.85 m, the home pose collides, or the deposit pose is blocked (R7). Validation trees = reset seeds 9000–9029 (30 trees, 195 reachable fruit). Training trees = seeds 50000+. Test trees 9100–9189 are reserved and have **not** been used yet.
- **Reachable fruit** = fruit with at least one approach pose that is inside the workspace, IK-feasible and clear of wood (the census). All clearance percentages are per reachable fruit. The census is cached, so every arm of a comparison is scored on exactly the same reachable fruit.
- **Main metric.** Share of reachable fruit picked within the per-tree time budget, in modelled real-robot seconds (planning time + trajectory time rescaled to the real velocity scaling 0.1 + 4 s grasp/release per pick).
- **Budget.** Set from the rules only, before any learned result: nearest-first's 80% point. env-v4: 214 s; env-v5: **243 s** (R28). Under perception the same 243 s is kept so the two conditions are compared at one budget (R34).
- **Statistics.** Paired by tree; 95% percentile bootstrap intervals over trees (20,000 resamples in R24–R34, 10,000 in R37). "Tied" = interval includes 0.
- **Noise floor.** Re-running the same rule gives a per-tree SD of about 10 points (R28). Two nearly identical networks scored 5.4 points apart (R37). **Differences of about 5 points from one run on 30 trees are not interpretable**; about 90 trees are needed to detect a 5-point effect (R37).

**Two task conditions — never mix them (user, 2026-11-01).** Both are thesis conditions; fruit to fruit does not replace the basket, it is compared with it.

| condition | label | what happens after a pick | results | models | demos | budget | eval folder |
|---|---|---|---|---|---|---|---|
| **A. Basket** (star) | `[basket]` | retreat → carry to the deposit pose → release | **R1–R39 (every result before 2026-11-01)** | `hier_v*` without `d` (v8i, v8if, v8ip, …) | `demos_nearest_v8.npz`, `…v8p.npz` | 243 s | `eval_v5/`, `eval_v5_perception/` |
| **B. Fruit to fruit** (direct) | `[direct]` | retreat → release in place (catch net) → next approach from there; after a failed attempt, back to park | from R40 | `hier_v*d*` (v8ifd, v8ifdp, …) | `demos_nearest_v8d.npz`, `…v8dp.npz` | 161 s (nearest-first's 80% point in D1, R40) | `eval_v5_direct/`, `eval_v5_direct_perception/` |

Shared on purpose, so A and B are paired by tree: trees, reachable-fruit census, low level v3, rules, learner, time model, perception model. Every result row from R40 on carries its condition label; sections 1–6 below are all **[basket]**. Basket–direct comparisons go only in §6b, always as paired differences on the same trees, each at its own condition's budget (and also at no time limit). In code, the evaluator refuses a model of the other condition (`--cross-topology` overrides it on purpose) and never reuses saved records across conditions (`check_direct_topology.py`).

**Two knowledge levels — never pool or rank them together (user, 2026-11-13: "makes a drastic difference").** Every section and row says which one it is.

| knowledge level | label | what the robot knows | runs | results so far |
|---|---|---|---|---|
| **Full knowledge** | `[full knowledge]` | every fruit's true position and every branch (ground truth, a perfect sensor) | the default of every runner | §3 (except the perception row), §4, §6b, §6c: **everything in env-v6 so far** |
| **Camera only** | `[camera]` | only the fruit the fixed global camera has detected, at their reported (noisy) positions; hidden fruit are found by contact; the wood is known to the planner (stage-1 assumption) | `--perception`; folders and files `*_perception*`, camera-trained pose selectors `*pt*` | §5 (R33–R37, env-v5, basket only). env-v6 camera runs not yet made (V3/V4, L1p) |

The gap is large: in env-v5, nearest-first picked 80.5% of reachable fruit within budget with full knowledge and 51.0% with the camera (R34). A full-knowledge number is an upper bound on what the camera robot can do, not an estimate of it.

**Environment versions (what changed and why)**

| version | dates | change | why |
|---|---|---|---|
| env-v1 | before 2026-10-18 | — | **bug:** laterals in MoveIt at a fixed 0.26 m, in Gazebo 0.15–0.30 m (R20) |
| env-v3 | 2026-10-18 | laterals at true length; start-rejection retry; health monitor | fixes R20 |
| env-v4 | 2026-10-19 | + 1 cm clearance around wood in MoveIt | removes most arm–wood contact (R21, R23, R24) |
| **env-v5** | 2026-10-23 → | + 6 cm post-grasp retreat, executed only if MoveIt validates the whole arm; carry recovery (partial retrace of the approach path, then back-out) | realism (real harvesters back out); first unchecked version failed (R27) |
| env-v5 + perception | 2026-10-26 → | + global D435i camera model, botanical foliage, contacts with unseen fruit, 0.5 cm fruit clearance; decisions from detected positions only | RQ3 |
| **env-v6** | 2026-11-04 → | **65 mm fruit** (ORANGE_RADIUS 0.0325; was 80 mm); fruit spacing, contact clearance, census key, Gazebo and MoveIt spheres follow; **arm speed 60%**, planned and executed at the real scaling (no rescaling; env-v5 rescaled from 0.1); arm skeleton on the real UR5e tubes (the parked arm hides 11–16% of visible fruit, R49); perception contact rule = severity (Q17: brush vs firm, firm contacts discover the fruit) | real fruit and gripper: small sweet oranges 50–60 mm, 2FG7 external grip ≤ 73 mm. Every env-v6 result is re-measured (ROBUSTNESS_PLAN, env-v6 re-baseline); env-v5 results stay as the 80 mm record |

Low level throughout: **v3 seed 0, frozen** (`lowlevel_v3_lambda0.0_seed0`).

**Primary metric and learner objective from env-v6 on (R51, user decision 2026-11-05).**
- **Primary metric:** orchard throughput, **fruit per hour** = picks / (time on the tree + τ), where τ is the travel time to the next tree.
  - Each policy is scored at its best leaving rule.
  - Results are given over τ = 0–180 s, with 30 s as the headline.
  - **Clearance per reachable fruit at the same operating point** is reported beside it.
- **Secondary:** clearance within a fixed budget, the env-v5 headline (R28, R40). Kept for comparison only.
- **Learner:** average reward, 10·(picks − ρ·dt) per decision, no discount, plus a LEAVE action. ρ is the best achievable rate, starting from the best rule's rate.
  - The time budget is only a safety cap.
  - The γ^(dt/T0) learner is an ablation.
- **Assumption to state in the thesis:** a stop-and-go platform with one arm, which decides itself when to leave. A platform on a fixed schedule would make clearance within the budget the right metric.
- **Fair comparison over τ (R52):**
  - Rules are reported over the continuous sweep τ 0–180 s, with the τ ranges where a ranking is significant or flips.
  - Headline = **matched tuning**: the rules' dwell cap is chosen once at τ 30 s, as the learner is trained at 30 s. Re-tuned-per-τ caps are a reference only.
  - Leaving rules leave at decision points, like the learner.
  - Every fruit-to-fruit tree ends with the arm stowed at park, and early leaves read off the records pay that move.
  - env-v5 illustration: fruit to fruit − basket +37 fruit/h at τ 30 s, significant for every τ 0–180 s.
- **Lower → upper feedback (R53):** the sequencer's input includes, per fruit, the frozen pose selector's own forecast: its best Q over the poses still available from the current arm posture. The E11 ablation removes it. Within-option failed attempts cost < 1% of tree time (indicative, basket); persistence across options is the sequencer's decision.
- **One currency at both levels (R54):** the pose selector (low level v4) is retrained in env-v6 with the sequencer's reward 10·(pick − ρ·dt), scored per attempt, with "drop this fruit" always allowed and ρ learned from its own rate. There is one selector per cycle design (basket / fruit to fruit).
- **Training recipe (R55):** 4 gradient steps per decision, target sync every 100, 5,000 decisions per seed (extended to 10,000 by a pre-set rule if still improving), replay memory 20,000.
- **Fruit clusters (R56, env-v6 definition):** touching clusters of 2–3 (39% of fruit), allowed by a gripper-envelope model of fruit-fruit blocking (body box + finger slabs) in place of the 5 cm tube. Fruit that need another fruit picked first: 1.25 per tree (was 0.23). No deadlocks.
- Full justification: ledger R51 (metric, objective), R52 (τ sweep, fairness), R53 (feedback), R54 (low level v4), R55 (training recipe) and R56 (clusters).

---

## 1. The simulated task (Methods / Experimental set-up)

| what | result | status | ledger |
|---|---|---|---|
| Validation trees | 30 trees, 395 fruit (13.2 per tree), 194–195 reachable (49%), 2–10 reachable per tree (mean 6.5, SD 2.1) | QUOTE | R7 |
| Reachability by distance from the shoulder (300 trees, geometry) | < 0.60 m: 95% usable; 0.60–0.75: 96%; 0.75–0.90: 94%; 0.90–1.05: 75%; > 1.05: 0% (41% of fruit) | QUOTE | R7 |
| Layout rejection | 35% of generated layouts rejected (no fruit in reach 131, home collision 39, deposit blocked 17 of 533); 0 fallbacks in 346 trees | QUOTE | R7, R13 |
| Fruit blocking fruit (300 trees, geometry) | 7.4% of usable fruit fully blocked by other fruit at the start (0.47 per tree; 63% of trees none); 70% partly blocked (35% of their approaches lost) | QUOTE | R12 |
| Rules are distinct | quickest-first and easiest-first make the same first pick on only 44% of trees; first three picks overlap 63% | QUOTE | R10 |
| Census repeatability | ±1 fruit on 2 of 30 trees between runs (IK restarts) → census cached from 2026-10-12 | QUOTE | R8 |
| Cost of a wood clearance margin | 0.5 cm: none measurable; 1 cm: about 1 of 194 fruit and 3% of approach poses | QUOTE (env-v3 census) | R23 |

## 2. Simulator validity (Methods: lessons, threats to validity)

These are diagnostics, not performance claims. They justify the environment versions above and are good material for a "threats to validity" section.

| finding | numbers | ledger |
|---|---|---|
| Stale collision objects in MoveIt | plan success 1.00 → 0.63 within 300 steps; fixed by purging the scene; 0.95–0.99 after | R9 |
| Start-state rejections vary by session (Gazebo settling) | 0.8–19.9% of executions per session; the same model scored 77.6% vs 75.9% across sessions | R20 |
| **Root cause: lateral length mismatch between MoveIt and Gazebo** | phantom wood / unmodelled wood tips; fixed in env-v3. Every MoveIt result before 2026-10-18 must be re-measured | R20 |
| Residual arm–tree contact in Gazebo (rigid branches) | forearm against laterals; sustained contact makes the arm shake and cascades rejections on a few trees | R21 |
| Start states in collision in env-v4 | ~5% of executions in training; mostly gripper vs a neighbouring fruit (72 of 90) | R25 |
| **An unchecked retreat is unsafe** | first env-v5: 56 vs 72 picks on 12 trees, 3 trees collapse; the wrist (off the tool axis) hit laterals and the basket. Lesson: validate unchecked motions with the full robot geometry | R27 |
| Stuck arms in env-v5 | self-collisions in folded reaching postures (gripper vs own forearm/upper arm); motivated the partial retrace | R28 |

## 3. [full knowledge] RQ1: pose selection (low level)

| result | numbers | status | ledger |
|---|---|---|---|
| Learned pose selector vs random feasible pose (nearest-first order, 30 trees) | 97.3% vs 97.8% of reachable fruit; 42.1 vs 43.3 s per pick; paired time per pick −0.84 s (−3.13 to +1.42); **no measurable difference** | **RE-MEASURE** (env-v1) | R1 |
| Final vs best low-level model | final (step 5,000) not better than best (3,500): picks −0.20 per tree (−0.50 to +0.07) | RE-MEASURE (env-v1) | R2 |
| Training curve | picks/min flat while exploration fell 0.68 → 0.05 | RE-MEASURE (env-v1) | R3 |
| Nearest-posture IK goal | plan success 71% → 98%; time per pick 54.4 → 44.5 s (15 trees) | PROVISIONAL (env-v1, pre-purge) | R5 |
| Planner benchmark | RRTConnect chosen; world frame with fingers horizontal 77% plan success vs 69%; collision-check resolution 0.001 | PROVISIONAL (env-v1) | R11 |
| Per-fruit planner choice (R44) | oracle best planner per problem 70% vs RRTConnect 69% (142 problems); no problem solved by another planner but not by RRTConnect; RRTConnect repeats agree on 141/142, motion time median difference 1% | QUOTE (planner question; env-v1 geometry, deposit starts) | R44 |
| **Pose usage in env-v5** (every rule) | robot side (−y) 58–66%, +x 19–25%, −x 13–18%, far side 0–2%; from below 59–67%; pose 11 (robot side, from below) 46–56%. Independent of the order rule | **QUOTE** | R28, R30 |
| **[camera]** Pose usage under perception | pose 11 25–30% (vs 51%); skip 8–9.5% (vs ~1%) | QUOTE | R34 |

**Gap for the thesis:** RQ1's main comparison (R1) is from env-v1. It needs one re-measurement in env-v5 (learned vs random feasible pose, 30 trees, about 5 h) before it can be quoted.

## 4. [full knowledge] RQ2: learned order vs hand-written rules

### 4.1 Rules (the baselines)

**env-v5 (current), R28, 30 validation trees, 195 reachable fruit:**

| rule | within 243 s | vs nearest (95%) | no limit | failed options | s per pick |
|---|---|---|---|---|---|
| **nearest-first** | **80.5%** | — | 96.0% | 8.8% | 42.9 |
| quickest | 79.8% | −0.7 (−3.3 to +2.2) | 97.3% | 8.3% | 44.0 |
| easiest | 76.9% | −3.6 (−8.4 to +1.0) | 94.5% | 7.1% | 44.8 |
| lam0.5 | 81.0% | +0.5 (−3.3 to +4.3) | 96.9% | 7.4% | 43.2 |
| lam1.0 | 78.5% | −1.9 (−7.9 to +2.3) | 93.6% | 11.7% | 44.1 |
| keystone | 80.2% | −0.2 (−3.6 to +3.2) | 97.4% | 6.4% | 43.6 |
| random | 73.8% | **−6.7 (−13.3 to −0.6)** | 95.0% | 12.0% | 45.4 |

- Every sensible rule ties nearest-first; only random is significantly worse. Order changes **when** fruit are picked, not how many: with no time limit every rule clears 94–97%.
- The same ranking held in env-v3 (R22: nearest 80.0%, random −5.9) and env-v4 (R24: nearest 78.8%, easiest −4.3 and random −5.6 significant). **QUOTE** (R28); R22/R24 as robustness across environment versions.
- **Cost of the retreat** (env-v5 − env-v4 at 214 s, paired): nearest −4.4 (−7.1 to −2.0); about +1.9 s per pick; 0 to −7 fruit of 195 with no limit. Accepted for real-robot realism. **QUOTE** (R28).
- **Health:** retreat executed on 88% of carries, skipped as unsafe 6%, no straight path 6%; carries 1,294 ok / 7 failed. **QUOTE** (R28).

### 4.2 Learned sequencers

| model | environment | training | vs nearest-first (95%) | status | ledger |
|---|---|---|---|---|---|
| v5 best (from scratch) | env-v3 eval (trained env-v1) | 3,000 dec. | −3.9 (−7.4 to −0.5) | QUOTE (env-v3), one seed | R22 |
| v6r best (residual nearest-first prior) | env-v3 eval | 3,000 dec. | +0.5 (−2.4 to +3.6); **beats v5 best by +4.5 (+1.4 to +7.6)** | QUOTE (env-v3), one seed | R22 |
| v7i (imitation start), 7 snapshots | env-v4 | 2,500 dec. | −2.1 to +1.8 at every snapshot; end +1.8 (−0.9 to +4.6) | QUOTE (env-v4), one seed | R26 |
| v7 (from scratch), 6 snapshots | env-v4 | 2,500 dec. | starts below (−6.2 at 1,000), −0.7 at 2,000; end −2.4 (−6.3 to +1.4) | QUOTE (env-v4), one seed | R26 |
| v7i − v7 (imitation vs scratch) | env-v4 | | end of training **+4.3 (+1.6 to +7.2)**, robust to fault trees | QUOTE (env-v4) | R26 |
| **v8i best (= snapshot 1,250)** | **env-v5** | 2,500 dec. | **81.1%, +0.6 (−4.0 to +4.8)** | **QUOTE**, one seed | R30 |
| v8i end of training | env-v5 | | 78.3%, −2.2 (−6.1 to +1.5) | QUOTE, one seed | R30 |
| v8if (imitation start, fine-tuning WITHOUT the margin), best / snapshot 1,750 / end | env-v5 | 2,500 dec. | 79.3%, −1.2 (−6.7 to +3.6) / 80.0%, −0.5 (−4.2 to +3.2) / 79.0%, −1.4 (−5.7 to +2.3); **mean of 3 −1.0 (−4.7 to +2.3)** | QUOTE, one seed | R39 |
| v8if − v8i (no margin vs margin) | env-v5 | | −0.3 (−2.6 to +2.1) | QUOTE, one seed | R39 |

- **v8i training diagnostics** (R29): pretraining agreement with nearest-first 0.25 → 0.99 on 841 demonstrations; training reward 38.8 → 40.9 per tree; failed options 6.0%; 47 failed carries, partial retrace rescued 60%; failed recoveries in 4% of episodes.
- **Finding for RQ2:** across three environment versions, no learned sequencer beats nearest-first; the imitation start matches it, from scratch catches up. **QUOTE**, one seed per method. Removing the margin (v8if) changes the policy (71–91% agreement with nearest-first) but not the score (R39).

## 5. [camera] RQ3: perception (global camera)

### 5.1 Camera placement (geometry, botanical foliage model)

| result | numbers | status | ledger |
|---|---|---|---|
| Camera in front of the robot, on its y-axis | 21–42% of reachable fruit detected (the reachable canopy is overhead); worse for a shorter tree (13% at 0.7× height) | PROVISIONAL | R31 |
| Behind the robot, tilt only | 69–71% (0, −0.5 to −0.9), tilt 25–30° | PROVISIONAL | R31 |
| **Adopted mount** (−0.57, −0.19, 0.07), tilt 35°, pan −30°, 16:9 | **75.8%** (72.4% for a 15% shorter tree); best position found | PROVISIONAL | R32 |
| Field of view matters more than distance | with 848 × 480 (69.4°) the camera can come to ~0.6 m and match a 1 m mount | PROVISIONAL | R18 |
| Arm occlusion | about 1–2 points | PROVISIONAL | R31 |
| Camera field-of-view test verified (2026-11-03) | `GlobalCamera.in_view` vs an independent pinhole projection (848 × 480, 69.4° × 42.5°, depth 0.2–3.0 m along the optical axis, rig.yaml mount): 200,000 random points, 100% agreement; `check_vision_model.py` 13/13 pass. Leaves exist only in this geometric camera model (not in Gazebo, not obstacles for the arm or MoveIt; decision 2026-10-13) | QUOTE (methods check) | — |
| Camera model vs D435i datasheet; tree coverage (2026-11-04) | Datasheet: colour 69.4° × 42.5° (±3°, 16:9, OmniVision OV2740), depth 87° × 58° (±3°), range ≈ 0.3–3 m. Model: colour 69.4° × 42.5° (the narrower colour stream is the binding limit), depth window 0.2–3.0 m along the optical axis. Coverage (230 trees, geometry): 95.3% of all fruit and **97.9% of fruit within 0.85 m of the arm** are fully inside the view; every fruit in view on 64% of trees; the fruit outside are almost all above or below the frame (122 of 133), none beyond the depth window. Real intrinsics still to be read from the camera | QUOTE (methods check); intrinsics PROVISIONAL | — |

PROVISIONAL because the foliage density and the detection curve are not yet calibrated against the real rig.

**Contact rule (2026-11-04, Q17).** Every perception result in §5.2–5.3 (R34–R37) was made under the OLD contact rule: a contact with an undetected fruit only failed the attempt; the fruit stayed unknown. From 2026-11-04 the rule is: **the contact fails the attempt AND discovers the touched fruit** (known at true position + a PROVISIONAL touch error, avoided by the planner from then on). New-rule results live in `eval_v5_perception_touch*/` and models `hier_v8*pt`; the basket rows below are re-measured under the new rule (run queue Q18, Q19) before basket and fruit to fruit are compared under perception.

### 5.2 Rules under perception (R34, the RQ3 baselines)

| rule | within 243 s | vs nearest (95%) | full knowledge (R28) | perception − full (95%) | no limit | failed options |
|---|---|---|---|---|---|---|
| **nearest-first** | **51.0%** | — | 80.5% | **−29.5 (−38.0 to −21.8)** | 58.7% | 26.0% |
| quickest | 46.5% | −4.5 (−9.8 to +0.6) | 79.8% | −33.4 | 56.6% | 32.3% |
| easiest | 49.1% | −1.9 (−7.5 to +3.6) | 76.9% | −27.8 | 59.0% | 22.4% |
| lam0.5 | 48.3% | −2.7 (−8.6 to +2.7) | 81.0% | −32.7 | 59.6% | 24.2% |
| lam1.0 | 51.8% | +0.8 (−4.0 to +5.8) | 78.5% | −26.8 | 60.4% | 25.9% |
| keystone | 53.7% | +2.7 (−1.7 to +7.0) | 80.2% | −26.6 | 60.0% | 27.0% |
| random | 52.3% | +1.3 (−4.5 to +7.5) | 73.8% | −21.5 | 59.2% | 25.0% |

- **Perception costs 21–33 points** for every rule. 66% of all fruit detected at the first look; 76% of reachable fruit ever detected (24% never); 0 misses. **QUOTE.**
- **No rule beats nearest-first, and random ties it.** **QUOTE.**
- Failures: plan_fail 16–23% of options (vs 6–9% with full knowledge), 2.3–3.5 contacts with unseen fruit per tree, low-level skips 8–9% (vs ~1%). **QUOTE.**
- Removing the truth leak (R33 → R34) changed nothing measurable (nearest +0.3, −4.8 to +5.7). **QUOTE** (as a methods note).

### 5.3 Learned sequencer under perception (v8ip)

| item | numbers | status | ledger |
|---|---|---|---|
| Demonstrations | 706 nearest-first decisions on 150 training trees; reward 0.63× full knowledge (lower on 129 of 150 trees, Wilcoxon p = 3e-20), same ratio as on the validation trees (51.0/80.5) | QUOTE (data) | R35 |
| Training | pretraining agreement 0.35 → 0.99; reward 23.2 → 25.3 → 23.8 per tree (nearest demos 27.0); failed options 23%; failed recoveries 1.4% of episodes | QUOTE (diagnostics) | R36 |
| **v8ip best (= snapshot 2,500)** | 46.3%, −4.7 (−11.3 to +1.3) | QUOTE, one seed | R37 |
| **v8ip end of training** | **51.7%, +0.7 (−5.1 to +6.5)** | QUOTE, one seed | R37 |
| v8ip snapshot 1,250 | 49.5%, −1.4 (−5.5 to +2.5) | QUOTE, one seed | R37 |

- **Finding for RQ3 (one seed):** the learned sequencer ties nearest-first under perception, as every rule (and random) does.

## 6. [full knowledge] + [camera] Why learned = nearest-first (analysis; Discussion chapter)

From R38 (offline, saved models on the demonstration states), R37 and R28:

1. **The imitation start anchors the policy.** After 2,500 RL decisions, the imitation-started sequencers still choose nearest-first's fruit on **97–99%** of its states (v8i 98–99%, v8ip 97–98%), with a large Q gap (median 7–9 reward units) held by the DQfD margin loss. The from-scratch v7 agrees only **67%** and still does not beat nearest-first. **QUOTE.**
2. **With a basket return after every pick, the order has little room to matter.** Every attempt starts and ends at the basket (star topology), so a fruit's cost hardly depends on when it is picked; the order only decides which picks fit in the budget, where shortest-first (≈ nearest-first) is optimal for independent fruit. Fruit hardly interact (0.07–0.10 fruit per tree become reachable by removing another; 7.4% fully blocked at the start, R12). **QUOTE.**
3. **Ceiling from the data.** No order can pick more within the budget than with unlimited time. Full knowledge: 80.5% vs 96.0%; observed spread random −6.7, every sensible rule within ±1. Perception: 51.0% vs 58.7% (best arm 61.2%): at most about +8–10 points; observed spread ≈ 0. Under perception the robot runs out of known fruit before it runs out of time. **QUOTE.**
4. **The anchor is the margin, confirmed (R39).** v8if (same imitation start, fine-tuning WITHOUT the margin) leaves nearest-first steadily: agreement 99.0% → 91.3% at 1,250 decisions → **70.9%** at the end (66.5% on states with more than one choice), median top-2 Q gap 19.1 → **0.75**, close to the from-scratch v7. With the margin (v8i) agreement never fell below 97.6%. Training reward, picks and failed options are the same as v8i throughout (e.g. last 500 decisions 41.5 vs 40.9 reward per tree): the freed learner finds a different order but not a better training score, and its near-flat Q values say it sees many targets as about equally good, as finding 2 predicts. On the 30 validation trees it **ties** nearest-first (mean of 3 models −1.0, −4.7 to +2.3) and v8i (−0.3, −2.6 to +2.1): **a different policy, the same score.** So the ties are not only an artefact of the anchor; under the basket topology many orders are about equally good (supports point 2). **QUOTE, one seed.**
5. **Noise floor.** v8ip best and end-of-training differ by 0.4% in their weights (relative L2) but score 5.4 points apart (−13.6 to +2.3; per-tree SD 22). Paired-difference SD ≈ 17 points per tree → ~90 trees to detect 5 points, ~250 for 3 points at 80% power. **QUOTE.**

**Consequence (motivates the fruit-to-fruit condition and the wrist camera):** a learner can only gain where fruit interact, where there is travel between fruit, or where actions change what the robot sees.

**Reward alignment and signal size (R42).** The training objective (time-discounted picks) ranks all arms like the evaluation metric (Spearman 0.87 direct, 0.95 basket): the reward is not mis-specified. In objective units the best rule's advantage is +1.5 discounted picks per tree (≈ 4%), equal to the gap between two runs of the same rule (quickest = nearest under direct, +1.47). The headroom is therefore the size of the execution noise, and the learner's flat Q values reflect that. QUOTE (offline re-analysis).

## 6b. [full knowledge] Fruit-to-fruit condition [direct] and the basket–direct comparison (env-v5)

Plan, hypotheses (H1: the order spread is larger under direct; H2: the learned gain over nearest-first is larger under direct) and analysis fixed in advance: `docs/FRUIT_TO_FRUIT_PLAN.md`. Rules: ledger **R40** (D1, 2026-11-01). Learned: ledger **R41** (D2–D4, 2026-11-03).

**[direct] budget = 161 s** (nearest-first's 80% point; basket 243 s). Under direct, "quickest" chooses exactly as nearest-first (both measure from the arm), so it is a **replicate** of nearest-first; their gap (+5.0, per-tree SD 17.7) measures the noise, about twice basket's. Comparisons below use "pooled nearest" = the mean of the two.

| what | [basket] | [direct] | direct − basket (paired) | status | ledger |
|---|---|---|---|---|---|
| nearest-first within its budget | 80.5% at 243 s | 80.4% at 161 s | (80% by construction) | QUOTE | R28 / R40 |
| seconds per pick (nearest-first) | 42.9 | 29.3 | −32% | QUOTE | R28 / R40 |
| nearest-first at a common 243 s | 80.5% | 93.9% | **+13.5 (+7.5 to +19.6)** | QUOTE | R40 |
| nearest-first, no time limit | 96.0% | 96.0% | −0.1 (−4.3 to +3.6) | QUOTE | R40 |
| best rule − nearest | +0.5 (lam0.5, n.s.) | **lam1.0 +8.3 (+2.7 to +14.0); vs pooled +5.8 (+1.5 to +10.3)** | lam1.0 contrast +10.2 (+3.4 to +17.3) | QUOTE, one run; confirm on test trees | R28 / R40 |
| range of the sensible rules | 76.9–81.0% | 79.6–88.7% | wider under direct | QUOTE | R40 |
| random − nearest | −6.7 (−13.2 to −0.5) | −6.7 (−14.5 to +0.8); vs pooled −9.2 (−16.3 to −2.7) | +0.0 (−7.8 to +7.8) | QUOTE | R28 / R40 |
| routing: tsp − pooled nearest | (reduces to nearest-first) | 0.0 (−6.5 to +6.0) | — | QUOTE | R40 |
| failed options (nearest-first) | 8.8% | 12.7% (replicate 5.9%) | LL rule (+5): keep v3 frozen | QUOTE | R40 |
| MoveIt start rejections per rule | 0.4–3% | 0–37% | arm left in the canopy | QUOTE | R40 |
| learned − nearest | +0.6 (v8i), −1.0 (v8if, mean of 3) | **+1.0 (−4.2 to +6.3)** (v8ifd, mean of 3; vs pooled −1.5) | **H2 contrast +2.1 (−4.5 to +8.9), p = 0.55: not supported** | QUOTE, one seed | R30, R39 / R41 |
| learned − best rule | (no rule beats nearest) | **−7.2 (−11.9 to −2.4) vs lam1.0**, p = 0.003; −5.2 (−11.1 to +0.9) without the 10 alert trees | — | QUOTE, one seed; lam1.0 picked after D1 | R41 |
| learned at own budget (same recipe, v8ifd − v8if) | 79.5% (v8if mean of 3) | 81.5% | +2.0 (−1.9 to +5.9); both at 243 s +14.1 (+8.4 to +20.0) | QUOTE, one seed | R39 / R41 |
| agreement with nearest-first on demo states, end of training | 70.9% (v8if) | 67.2% (seed 0), 67.7% (seed 1) | same drift, flat Q values (top-2 gap ≈ 1 vs pick reward 10) | QUOTE (diagnostic) | R39 / R41 |

- **Findings so far [direct]:** (1) Dropping the basket trip makes each pick about a third faster (catch net assumed). (2) **The order now matters for the right rule:** the occlusion-aware lam1.0 beats nearest-first (the first rule to do so in either condition), while random is as bad as under basket. H1 holds for lam1.0 (picked after the run, so confirm on the test trees), not for the random floor. (3) Shortest-tour routing gives nothing on trees with 5–7 reachable fruit 0.1–0.3 m apart: pick time is planning, grasping and retreating, not travel. (4) Working inside the canopy doubles the execution noise (stuck postures, start-state rejections), a real cost of this condition. (5) **The learned sequencer does not capture that headroom (R41):** imitation start + free fine-tuning ties nearest-first (+1.0) and stays 7 points below lam1.0, in all three saved models; it drifts from nearest-first (agreement 67%) without scoring better, exactly as under basket. **H2 not supported.** In both conditions the throughput gain comes from the cycle (fruit to fruit: +13.5 at a common budget) and from a simple occlusion-aware rule, not from learning the order.
- **Caveat (R43, 2026-11-04): findings (2) and (5) are specific to the 161 s budget.** lam1.0 − nearest-first falls from +8.3 at 161 s to +1.5 (n.s.) at 243 s; against nearest-first's replicate (quickest) it is +3.3 (−1.5 to +8.4) at 161 s. Threshold-free (area under the clearance curve, 0–300 s): lam1.0 +1.6 (−0.9 to +4.0) vs pooled nearest, lam1.0 − learned +2.3 (−0.7 to +5.1), both tied. Do not quote "lam1.0 beats nearest-first" or "learned is 7 points below lam1.0" without the budget; confirm on the test trees with AUC as a co-primary metric. Random being worse holds in both conditions.

## 6c. [full knowledge] env-v6, revision 6-R61 (previous revision): results so far

**Revision note (2026-11-15, R79):** the current environment is 6-R79 = 6-R61 + the catch net under the canopy. R76 measured that the net costs no reachable fruit and no plan success, so the rows below are the best current evidence; the final thesis numbers are re-measured in 6-R79 (re-measure queue in ROBUSTNESS_PLAN.md). Quote these with "(6-R61)".

All on the 30 validation trees with full knowledge; test-tree numbers come later (queue #21). Metric: fruit per hour at τ 30 s (R51); quote system fruit/h only from the hierarchical evaluator (R69).

| result | [basket] | [direct] | status | ledger |
|---|---|---|---|---|
| pose selector vs random legal pose | +10.9 fruit/h (+4.4 to +17.9), through time, not picks | +5.7 (−1.4 to +13.4), not above 0 | QUOTE (validation) | R64, R66 |
| pose selector vs best pose heuristic (shortest joint move) | +2.2 (−2.2 to +6.6) | +4.2 (−5.3 to +14.6) | QUOTE (validation): a simple heuristic captures the gain | R67 |
| rules: nearest-first | 177.9 fruit/h | 212.4 | QUOTE (validation) | R69, R70 |
| rules: best rule − nearest-first | quickest +3.6 (−3.9 to +11.8) | lam1.0 +11.6 (−0.8 to +24.6) | QUOTE (validation) | R69, R70 |
| rules: random − nearest-first | +0.4 (−8.4 to +8.3) | **−18.7 (−34.6 to −0.0)** | QUOTE (validation): order matters only under fruit to fruit | R69, R70 |
| fruit to fruit − basket, best rule vs best rule | — | **+41.3 (+28.0 to +55.2), +23%**, through time per tree (70.8 vs 95.7 s), not picks | QUOTE (validation), one run per condition | R70 |
| leaving early (no_fresh − until done, nearest) | +0.7 (−0.4 to +2.6) | −1.5 (−5.4 to +0.5) | QUOTE (validation): leaving early does not pay | R69, R70 |
| leaving rules run online vs the offline reading (nearest) | — (not run; leaving barely matters, R48/R69) | no_fresh +0.7%, cap 107 s +4.5% (tolerance 5%): offline reading ACCEPTED; re-run noise ≈ ± 10 fruit/h on 30 trees | QUOTE (validation) | R71 |
| leaving rule "slower" (leave once no pick for 3600/ρ s), nearest / best rule vs until done | +1.3 (+0.0 to +3.9) / −0.5 | +2.9 (+0.0 to +8.5) / +0.0 | QUOTE (validation): a safety net for stuck rules (basket keystone +7.8), no gain for the best rules | R75 |
| per-tree SD of fruit/h (single trees) / paired SD vs nearest-first | 22–41 / 23–43 | 28–57 / 19–51 | QUOTE (descriptive) | R72 |
| same rule run twice (simulator noise) | — | 20 of 26 trees identical; ± 1.2 picks per tree | QUOTE | R74 |
| whole system with the shortest-joint-move pose rule instead of the learned selector (V1h / V2h, new runs; V1 / V2 kept): best rule vs best rule, shortest − learned | **+1.7 (−4.1 to +7.1)**; every rule n.s. except keystone +21.0 (V1's stuck-arm trees not recurring) | **−1.4 (−16.3 to +11.4)**; every rule n.s.; random − nearest −23.8 again (order effect replicates), lam1.0's lead does not | QUOTE (validation): under full knowledge the low level's choice does not change system throughput | R77, R78 |
| catch net under the canopy (MoveIt box 0–25 cm above the desk) | no reachable fruit lost up to 25 cm; plan success within noise; arm kept above it | (shared census) | QUOTE (method / rig design); net not adopted | R76 |
| releasing the fruit (offline geometry, 6-R79) | drop ≈ 22 cm onto the empty basket floor (released ≈ 2 cm above the rim) | fall path clear of wood / fruit (≤ 0.2%) but **23–26% of releases miss the net** (robot side); drop to the net median 36–37 cm; stems cut by < 1% of poses | QUOTE (method / rig design): release design to be decided | R82 |
| camera mount re-check (V2b; offline geometry with the 6-R79 net, corrected arm) [camera set-up] | first look, both cycles: old mount 53.6% (arm at park) / 56.5% (home) of usable fruit detected; **adopted (−0.985, +0.174, 0.15), 30° / −65°: 63.5% / 63.7%, +9.9 (+6.8 to +12.9) / +7.2 (+4.2 to +10.3)**; 98% of the canopy in frame | looks after a pick (arm in the canopy): 51.4 → 56.4%, +5.0 (+3.3 to +6.8) | PROVISIONAL (geometry); ADOPTED in 6-R79 | R80, R81 |
| learned sequencer | not trained yet (V5–V7) | not trained yet | — | — |

## 6d. [full knowledge] env-v6, revision 6-R88: OLD environment (before the fix; superseded by 6-R124, §6f)

6-R88 = 6-R61 + the stepped catch net (R79, R84, R86) + the release rule, drop ≤ 30 cm onto a padded surface (R85) + the state-validity check that sees the gripper (R88). Same 30 validation trees and metric as §6c (fruit/h at τ 30 s). **It has the start-state glitch** (see the box in §0). Every row's status starts with **REPLACED → §6f** (re-measured in 6-R124: quote the §6f number) or **6-R88 ONLY** (not re-measured: quote as "(6-R88)", measured before the fix).

| result | [basket] | [direct] | status | ledger |
|---|---|---|---|---|
| **fruit to fruit − basket (the thesis comparison)** | best vs best (quickest 206.6 vs lam1.0 170.0): **+36.6 fruit/h (+27.8 to +44.8), +21.5%**; nearest vs nearest +37.4 (+24.3 to +51.9) | (same) | **REPLACED → §6f.** QUOTE (validation): unchanged from 6-R61 (+41.3; change −4.7, −20.0 to +9.7); fruit to fruit with the strict 30 cm carry-down | R92 |
| fruit to fruit − basket, re-paired with the fine-tuned fruit-to-fruit selector | best vs best (tsp 203.2 vs lam1.0 170.0): **+33.2 (+24.0 to +41.6), +19.5%**; nearest vs nearest +35.6 (+25.0 to +47.2); every rule above 0 | (same) | **REPLACED → §6f.** QUOTE (validation) if the fine-tuned selector is kept (user's choice at the hold point); change from 6-R61 −8.1 (−21.8 to +5.3), n.s. | R98 |
| ρ check (selector ρ vs best rule, pre-set 25%) | 8.1% PASS | 25.6%: failed by 0.6 points → fine-tune (user) → **−2.0% PASS** with the fine-tuned selector (best rule tsp 203.2 vs ρ 207.3) | **6-R88 ONLY.** QUOTE (method) | R95, R98 |
| fine-tuned fruit-to-fruit selector (1,000 primitives, ρ fixed 207.3) | — | pose level 178.3 vs 180.8 (−2.6, −10.4 to +4.3); V2 re-run: every rule within ±7.3 of V2, n.s.; random − nearest −15.8 (−29.3 to −4.3) | **6-R88 ONLY.** (this selector is the one 6-R124 uses) QUOTE (method): changes nothing measurable | R98 |
| pose selector vs heuristics (N2p), validation fruit/h | selector 162.1, shortest 161.9, random 160.2: selector − random **+1.9 (−4.1 to +7.4)** (6-R61 +10.9, above 0 → class changed → V1h due), − shortest +0.2 | selector 180.8, shortest 182.1, random 175.8: − random +5.0 (−2.7 to +12.2), − shortest −1.3 (classes as 6-R61) | **6-R88 ONLY.** QUOTE (validation): no pose choice beats another measurably | R93 |
| stepped net: reachable fruit vs a bare desk | −3.0% (elbow-down approaches); plan success −0.7 (n.s.) | (shared census) | **6-R88 ONLY.** QUOTE (method / rig design) | R86 |
| pose selector retrained (N1), validation fruit/h | **162.1** (152.5–171.0); vs 6-R61 −8.1 (−12.5 to −4.0) | **180.9** (169.3–191.9); vs 6-R61 −8.7 (−16.5 to −0.8) | **6-R88 ONLY.** (these selectors are the ones 6-R124 uses) QUOTE (validation): the loss is fewer reachable fruit (6.33 vs 7.37 per tree), not slower picks | R90 |
| releases above 30 cm (fruit to fruit) | none (≈ 22 cm into the basket) | 23% of releases (training + evaluation), 31% in the smoke | **6-R88 ONLY.** QUOTE (method): open issue for the export aim | R85, R89, R90 |
| rules: nearest-first | **166.6 fruit/h** (6-R61 177.8: −11.3, −21.6 to −1.0); fewer picks (157 vs 185) | **203.9 fruit/h** (6-R61 211.6: −7.7, n.s.); 16% fewer picks, 17% shorter trees | **REPLACED → §6f.** QUOTE (validation) | R91, R92 |
| rules: best rule − nearest-first | lam1.0 +3.5 (−2.0 to +9.6), all rules within −7 to +4, n.s.: order does not matter in the basket cycle | quickest +2.7 (−6.3 to +11.7); **lam1.0 −2.1 (6-R61 +11.1): its lead does not reproduce**; no rule above nearest at any τ | **REPLACED → §6f.** QUOTE (validation) | R91, R92 |
| rules: random − nearest-first | −0.3 (−5.9 to +5.4) | **−16.1 (−29.3 to −4.0)**; −13.3 without the 2 stuck trees: order effect replicates (3rd time) | **REPLACED → §6f.** **The fruit-to-fruit conclusion changed in 6-R124 (n.s.).** QUOTE (validation) | R91, R92 |
| carry-down cost (descent before release, R85) | — | **+0.57 s per pick** (retreat + descent 1.01 vs 0.50 s; estimate was 1.4 s), ≈ −3% fruit/h | **6-R88 ONLY.** QUOTE (method) | R91 |
| without the carry-down (S1 offline estimate) | — | every rule +5.7 to +7.2 fruit/h | **6-R88 ONLY.** **SUPERSEDED by R96** (do not quote) | R94 |
| without the carry-down (S1, measured; nearest + quickest, both selectors) | — | **no gain**: on non-stuck trees every gain within ±3.1 fruit/h; full-tree gains −13.6 (−36.7 to +5.1), −0.9, −3.8, −5.0; stuck-arm trees 5/120 vs 4/480 (p 0.019); the next approach gives the saved 0.5 s back; drops above 30 cm 77% vs 23% of in-place releases | **6-R88 ONLY.** QUOTE (sensitivity): the strict drop rule is free; the cycle conclusion does not depend on it. Pre-set escalation (other six rules, ≈ 4 h) triggered, user's go | R96 |
| without the carry-down, all eight rules (S1 complete) | — | every rule within −5.3 to +5.4 (n.s.); best vs best +2.3 (−8.1 to +12.5); cycle lead +35.6 without vs +33.2 with; stuck-arm runs 6 vs 2 of 240 (p 0.14, n.s.); 77% vs 25% of in-place releases above 30 cm → **keep the carry-down** | **6-R88 ONLY.** QUOTE (sensitivity): the drop rule is free and the cycle conclusion does not depend on it | R102 |
| system with the shortest-move pose rule (V1h) | best vs best +3.2 (−0.9 to +7.3) vs the learned selector (R77 6-R61: +1.7); six-rule mean +5.8 (+1.6 to +9.2, descriptive), −0.76 s per pick; start rejections 527 vs 136 | (V2h, 6-R61: R78, no change) | **6-R88 ONLY.** QUOTE (validation): the learned basket pose selector does not beat the heuristic at system level; cycle lead with the shortest basket +30.0 (+19.3 to +40.0) | R101 |
| **[oracle]** pose oracle (N9): headroom of a perfect pose choice over the shortest rule, pose level | H = +3.4 (−6.6 to +13.4); shortest = oracle's pose in 68% of contested decisions, +0.23 s when not | H = −0.1 (−4.9 to +5.1); 77%, +0.20 s | **6-R88 ONLY.** QUOTE (method) with care: **pre-set rule INCONCLUSIVE** in both; per-decision headroom ≈ 1–1.5 fruit/h (inference); closed under full knowledge only (user), open under the camera (N9p) | R103 |
| **learned sequencer vs the rules (V7, the main comparison; seed 0)** | selected model 168.7: − nearest-first +2.2 (−3.6 to +7.7), − lam1.0 −1.3 (−7.0 to +4.2); mid / end 167.3 / 165.5, n.s.: **no gain**; leaves 3/30 trees early, extend rule STOP | save-best model 183.7: − nearest **−18.4 (−42.0 to −0.3)**, − tsp −19.5 (−38.9 to −4.2): worse; end model (10,000 decisions) 200.8: − nearest −1.4 (−10.0 to +6.6), − tsp −2.5 (−10.7 to +5.1); **no gain**; extend rule fired, flat after | **REPLACED → §6f.** QUOTE (validation, one seed; seed 1 running); report all three models; **headline from seed 1 on = the end model** (user 2026-11-23) | R106, R107 |
| nearest-first replicate (same rule, same trees, re-run) | +0.4 (−5.6 to +6.7); per-tree noise SD 13.3 per run | −1.3 (−10.8 to +7.5); per-tree noise SD 16.0 per run | **6-R88 ONLY.** (a basket run-to-run check in 6-R124 agrees: +0.2, −5.7 to +6.0, R131) QUOTE (method): the noise floor for ties | R114 |
| **learned sequencer, HEADLINE (R111 winners on the validation trees, mean of 2 seeds; V7w)** | **166.2: − nearest −0.3 (−6.2 to +5.0), − lam1.0 −3.8 (−9.3 to +1.7): no gain** | **198.6: − nearest −3.6 (−8.4 to +1.7), − tsp −4.7 (−12.6 to +3.7): no gain** | **REPLACED → §6f.** QUOTE (validation, 2 seeds): the learned order does not beat the rules under full knowledge | R118 |
| learned sequencer: headline model chosen on selection trees 9200–9229 (R111) | winners s0@3000 (165.5) and s1@4000 (168.6); every snapshot ties nearest-first (164.3; −5.6 to +4.3); snapshot spread SD 3.0 / 2.4 < evaluation noise ≈ 4.1 / 6.3 | winners s0@1000 (199.7) and s1@3000 (193.8); 14 of 15 snapshots below nearest-first (198.5), grid means −6.0 / −9.5; spread SD 4.6 / 3.0 ≤ noise ≈ 5.9 / 6.5 | **6-R88 ONLY.** (selection was done in 6-R88; the winners are re-evaluated in §6f) QUOTE (method): selection cannot separate the snapshots; **validation numbers of the winners PENDING (V7w)**; selection-tree scores are not performance | R116, R117 |
| high-level headroom check with the TRUE noise (R108 re-run, replicate noise) | ceiling +12.1 vs null median +16.8 (95th pct +21.2); 97% of null draws ≥ observed | ceiling +17.3 vs null median +21.5 (95th pct +26.9); 92% ≥ observed | **6-R88 ONLY.** QUOTE (diagnostic): no evidence of order headroom under full knowledge | R115 |
| high-level headroom check (offline): per-tree best rule − nearest vs a noise-only null | +11.8 (+7.2 to +16.9) vs null +23.0 | +18.4 (+12.3 to +25.0) vs null +25.8 | **6-R88 ONLY.** DIAGNOSTIC: no evidence of order headroom (null biased high; not proof of none) | R108 |
| model selection by training reward (save-best) | picked the best of three (168.7) | picked the worst: ≈ decision 5,250, 183.7 vs 200.8 at the end; the gap sits on three trees (−2.1 without them) | **6-R88 ONLY.** (R121: the fruit-to-fruit save-best gap on tree 9008 was the glitch) QUOTE (method): basis for the end-model headline rule | R109 |
| learned sequencer, seed 1 and the mean over seeds 0 + 1 (end models; the headline is R118) | seed 1 end 169.5: − nearest +3.0 (−2.5 to +8.1); **two-seed mean 167.5: − nearest +1.0 (−4.1 to +5.6), − lam1.0 −2.5 (−8.4 to +3.0)**; seed 0's result repeats | seed 1 end 192.9: − nearest **−9.3 (−17.4 to −1.3)**, − tsp −10.3 (−16.8 to −3.7); **two-seed mean 196.8: − nearest −5.3 (−12.2 to +1.1), − tsp −6.4 (−11.8 to −0.7)**: no gain, slightly behind the rules (early leaves) | **REPLACED → §6f.** QUOTE (validation, 2 seeds) | R112, R113 |
| sequencer choices through training (offline, on nearest-first's states) | agreement with nearest 0.99 → 0.5–0.6; ≈ 20% of choices change every 250 decisions, no settling | the same: 0.54–0.64; ≈ 20% change to 10,000 decisions | **6-R88 ONLY.** (offline on the policies; not affected by the glitch) QUOTE (diagnostic): drifts but never settles while fruit/h is flat | R110 |
| run health, fruit to fruit | — | failed escapes 14 (6-R61 59), start rejections 187 (524), end-stow failures 4 / 240 trees | **REPLACED → §6f.** QUOTE (diagnostic) | R91 |

## 6e. [camera] env-v6, revision 6-R88: OLD environment (before the camera fixes; to be replaced by 6-R124, §6g)

The robot knows only what the fixed global camera detects (hidden fruit found by contact; the wood is known to the planner). Same 30 validation trees and metric. **Never pooled or ranked with §6d.** **These runs carry both glitches:** the start-state glitch (§0 box) and, more often, plans failing after every contact because the touched object entered MoveIt's scene with the arm against it (R120: 20% / 18% of rule-trees). They also lack hidden wood and backed fruit (6-R119, N11 / N12). The camera block in 6-R124 (60 trees, running since 2026-12-01) replaces every row; until then quote them only as the earlier record, "(6-R88)".

| result | [basket] | [direct] | status | ledger |
|---|---|---|---|---|
| rules (V4 / V3), fruit/h | lam0.5 141.3, **nearest-first 140.8** (129.2–151.6), random 139.5; quickest −11.2 (−23.3 to −0.9), lam1.0 −7.3 (−17.1 to −0.3), keystone −6.4 (−13.0 to −0.0) vs nearest; nearest picks 108 of 182 reachable (59%) | V3: see the V3 row below | **REPLACED → §6g (R134, R135).** OLD (6-R88 camera) | R97, R99 |
| switching by first-look difficulty (pre-set rule) | not worth building: observable features' cross-validated gains −1.6 to +2.3, all intervals contain 0 | not worth building (N7): −2.5 to −2.9, all intervals contain 0; hidden-share bound −3.1 | **OLD (6-R88 camera; to be REPLACED → §6g).** QUOTE (method) | R97, R100 |
| V3: fruit-to-fruit rules under the camera | — | best quickest **160.2** (143.0–175.3); nearest 151.3; no rule beats nearest measurably (quickest +8.9, −3.6 to +22.2); random −8.5 (n.s.); 60% of reachable picked | **REPLACED → §6g (R135).** OLD (6-R88 camera). QUOTE (validation) | R99 |
| **fruit to fruit − basket under the camera (the thesis comparison, [camera])** | best vs best (quickest 160.2 vs lam0.5 141.3): **+18.9 (+3.5 to +33.9), +13%**; nearest vs nearest +10.5 (−3.0 to +22.3) | (same) | **REPLACED → §6g (R135).** OLD (6-R88 camera). QUOTE (validation): probably smaller than under full knowledge (+33.2; change −14.3, −31.8 to +3.1 best vs best; significant for nearest −25.1, lam0.5, keystone) | R99 |
| the camera's cost (paired with §6d, same trees) | best vs best −28.7 (−40.9 to −18.3), −17% | −43.0 (−63.2 to −24.2), −21%; + final look and escapes ≈ +1.6 s per pick (inference: the basket's deposit trips clear the view for free) | **REPLACED → §6g (R135).** OLD (6-R88 camera). QUOTE (validation), as paired contrasts only | R99 |

## 6f. [full knowledge] env-v6, revision 6-R124: NEW (fixed) environment, the numbers to quote

6-R124 = 6-R88 + the settle safety net (the simulated arm must be still before every move; wall time only) + the camera reverse-out (camera only) + an onset recorder (R124). Same 30 validation trees (9000–9029) and metric (fruit/h at τ 30 s, rules until done, learner with its LEAVE action, 95% paired bootstrap over trees). Pose choice: `lowlevel_v4` (basket), `lowlevel_v4d_ft` (fruit to fruit), carry-down on, both **trained in 6-R88**. Learned sequencers: `hier_v9if` / `hier_v9ifd`, **trained in 6-R88, evaluated here** (`--policies-from 6-R88`); retraining in 6-R124 is planned (R132). Quote with "(6-R124)".

| result | [basket] | [direct] | status | ledger |
|---|---|---|---|---|
| start-state failures (the glitch) | 0–2 per arm on 30 trees (6-R88: 0–58) | 0–4 per arm (6-R88: 0–45) | QUOTE (method): the fix works; safety-net cost is wall time only | R125, R128 |
| rules: nearest-first | **167.4 fruit/h** (6-R88 166.6: +0.9, −5.7 to +7.8) | **197.0 fruit/h** (6-R88 202.2: −5.2, −15.9 to +5.2) | QUOTE (validation) | R125, R128 |
| rules: each rule − nearest-first | lam0.5 +2.2 (−3.5 to +8.5), lam1.0 +1.7 (−3.3 to +6.6), keystone +1.4, quickest −2.6, easiest −3.1: **all n.s.** | tsp +2.8 (−6.6 to +12.5), lam1.0 +0.7, quickest +0.5, keystone +0.5, lam0.5 +0.1, easiest −4.8: **all n.s.** | QUOTE (validation): no rule beats nearest-first in either cycle | R125, R128, R133 |
| rules: random − nearest-first | −3.8 (−9.8 to +2.2), n.s. | **−5.4 (−13.3 to +3.7), n.s.** (6-R88: −16.1, −29.3 to −4.0, significant) | QUOTE (validation): **changed from 6-R88**. Without the glitch, random is no longer measurably worse in fruit to fruit; the glitch had hit random hardest (44 → 0 failures) | R128, R133 |
| **fruit to fruit − basket (the thesis comparison)** | best vs best (tsp 199.8 vs lam0.5 169.7): **+30.2 (+20.6 to +39.4), +17.8%**; nearest vs nearest +29.6 (+19.0 to +39.4), +17.7% | (same) | QUOTE (validation) | R129 |
| **learned sequencer, HEADLINE** (R111 winners, mean of 2 seeds; 6-R88-trained) | **170.7: − nearest +3.3 (−1.7 to +8.2), − lam1.0 +1.6 (−3.9 to +6.8): no gain** | **196.0: − nearest −1.1 (−9.2 to +7.3), − tsp −3.9 (−13.1 to +5.4): no gain** | QUOTE (validation, 2 seeds), labelled "6-R88-trained"; to be REPLACED by the 6-R124 retrain (R132) | R127, R129 |
| learned sequencer, end models (mean of 2 seeds; 6-R88-trained) | 161.8: − nearest **−5.6 (−10.2 to −0.8)**, worse | 188.1: − nearest **−8.9 (−16.5 to −0.7)**, worse | QUOTE (validation, 2 seeds), labelled "6-R88-trained" | R127, R129 |
| learned sequencer, save-best (mean of 2 seeds; 6-R88-trained) | 167.1: − nearest −0.3 (−4.8 to +4.3) | 191.0: − nearest −6.1 (−14.3 to +3.2) | QUOTE (validation, 2 seeds), labelled "6-R88-trained" | R127, R129 |
| basket seed-0 end model, confirmed by a second run | lead over nearest −8.8 (−12.9 to −4.7) (two 6-R124 runs) vs −1.1 in 6-R88: shift −7.7 (−14.0 to −1.3) | — | QUOTE as a disclosed limitation of the 6-R88-trained models; reason for the retrain (R132) | R126, R131 |
| run-to-run noise in 6-R124 (same weights, same trees, basket) | nearest +0.2 (−5.7 to +6.0), end +1.7 (−6.2 to +9.9), save-best +4.0 (−0.2 to +8.2) | — | QUOTE (method): agrees with the 6-R88 noise floor (R114) | R131 |
| [diagnostic] what starts the oscillation | ≈ 1 onset per tree, a median 0.02 s after Gazebo spawns or deletes models (tree reset 41%, picked-fruit removal 25%); half with the arm at home | (same) | QUOTE (Methods: simulator validity) | R130 |
| order headroom through travel (offline; best possible order − nearest-first) | 0 by construction (from the basket) | **+3.4 (+0.9 to +6.5)** fruit/h; under the camera +0.1 | QUOTE (method): below the detectable difference (≈ 8 at 30 trees); travel only | R141 |

**Not re-measured in 6-R124 (still 6-R88 only, §6d):** the pose-level studies (N1, N2p, the N9 oracle), V1h, S1, the ρ check and fine-tune, the carry-down cost, the noise floor (R114), the headroom checks (R108, R115), model selection (R116, R117) and the release-height share. The retrain (R132) redoes model selection in 6-R124.

## 6g. [camera] env-v6, revision 6-R124: NEW (fixed) environment

Camera block `chain_cam1_r124`, running since 2026-12-01 12:16: V4 (basket rules) → V3 (fruit-to-fruit rules) → nearest-first replicates → shortest / random pose rules → N9p [oracle], on **60 validation trees (9000–9059)**, with N11 hidden wood, N12 backed fruit (estimated thresholds, PROVISIONAL until a real-fruit test), the unified contact rule and the reverse-out after a firm contact. Pose selectors trained in 6-R88 under full knowledge. Rows land here as each run is logged; they replace §6e. Contact thresholds PROVISIONAL (no real-fruit test yet).

| result | [basket] | [direct] | status | ledger |
|---|---|---|---|---|
| rules (V4 / V3), fruit/h, 60 trees | **nearest-first 139.8**; best lam1.0 144.2, +4.4 (−1.7 to +10.3); random +0.1 (−6.9 to +6.6); quickest −4.6 (−10.7 to +1.2): **no rule differs from nearest** | **nearest-first 158.5**; best lam0.5 163.3, +4.7 (−6.2 to +15.0); tsp +3.4; deterministic rules −7.9 to +4.7, all n.s.; random −11.5 (−21.8 to −0.7) but −10.5 (−20.9 to +0.2) without tree 9006 (stuck arm): **not claimed** | QUOTE (validation), "(6-R124)" | R134, R135 |
| **fruit to fruit − basket under the camera (the thesis comparison, [camera])** | best vs best (lam0.5 163.3 vs lam1.0 144.2): **+19.1 (+9.2 to +28.9), +13%**; nearest vs nearest +18.7 (+8.8 to +28.7); every deterministic rule +7% to +18%, all significant | (same) | QUOTE (validation), "(6-R124)" | R135 |
| selection check on the camera cycle comparison | best rules re-picked per resample +11.5 to +28.2; split-half +18.1 (winner's-curse bias ≈ 1 fruit/h); winners unstable. **Proposed primary: nearest vs nearest +18.7 (+8.8 to +28.7)** (to confirm with the user) | (same) | QUOTE (method) | R135 addendum |
| change of the cycle lead, [camera] − [full knowledge] (6-R124, trees 9000–9029) | best vs best −13.4 (−31.4 to +3.2); nearest vs nearest −6.2 (−19.6 to +7.2): the camera probably narrows the lead, n.s. | (same) | QUOTE (validation), as a paired contrast | R135 |
| the camera's cost in 6-R124 ([camera] − [full knowledge], same rule, trees 9000–9029) | nearest −25.4 (−39.1 to −12.1), −15%; every rule −12% to −19%; ≈ 1 pick fewer per tree | nearest −31.7 (−47.2 to −16.5), −16%; every rule −16% to −25% | QUOTE (validation), as a paired contrast | R134 |
| sensitivity: without tree 9054 (a fruit overlaps the arm at park, every rule 0 picks; a layout gap) | every rule +0.8; leads move ≤ 0.1 (lam1.0 +4.5, −1.5 to +10.5) | — | QUOTE (method), as a limitation | R134 addendum |
| noise floor: nearest-first re-run unchanged (same 60 trees) | −2.5 (−8.2 to +3.0); per-tree SD 16.3 per run | −1.9 (−10.8 to +7.3); per-tree SD 22.1 per run | QUOTE (method) | R136, R138 |
| **pose level, PREVIEW (re-run in 6-R137, §6h): learned selector (full-knowledge-trained) − shortest** | −4.7 (−11.1 to +1.9), n.s. | +0.8 (−10.4 to +11.7), n.s. | PREVIEW only; quote the 6-R137 row | R139 |
| pose level, PREVIEW: selector − random; [oracle] − shortest (ceiling) | +0.6 (−5.9 to +7.2); ceiling +1.5 (−5.7 to +8.7), not measurable | +5.4 (−3.4 to +14.2); ceiling +10.6 (−0.0 to +20.8), not measurable; oracle − selector +9.8 (+0.2 to +19.6) | PREVIEW only | R139 |
| contacts (nearest, 60 trees) | 16 attempts ended by a contact (corrected 2026-12-06; was mislabelled firm fruit contacts), 79 wood contacts, 0.65 brushes per pick; 70 reverse-out stops (47 hidden wood), all reversed, 3.4 s each | 17 attempts ended by a contact, 62 wood, 0.50 brushes per pick; 79 stops, all reversed, 3.7 s each | QUOTE (descriptive), PROVISIONAL thresholds | R134, R135 |

## 6h. [camera] env-v6, revision 6-R137: the step away (from 2026-12-04)

6-R137 = 6-R124 + the step away from a mapped fruit, camera only (R137). Full-knowledge rows stay 6-R124 (§6f; identical definition). **Never pooled with §6g.** The camera pose level (learned selector vs shortest / random) and the [oracle] ceiling are measured here: the comparison base for the camera-trained pose selector (N5). Rules runs V3 / V4 stay in §6g. Rows land here as the runs are logged.

| result | [basket] | [direct] | status | ledger |
|---|---|---|---|---|
| pose level: fruit/h, selector / shortest / random / [oracle] (60 trees, nearest-first) | 138.5 / 141.1 / 137.4 / 144.6 | 154.0 / **165.2** / 148.7 / 170.1 | QUOTE (validation), "(6-R137)" | R140 |
| **learned selector (full-knowledge-trained) − shortest, under the camera** | −2.6 (−8.9 to +3.6), no difference shown | **−11.1 (−22.0 to −0.7): the shortest rule is better** (borderline; the 6-R124 preview gave +0.8, n.s.) | QUOTE (validation), "(6-R137)" | R140 |
| selector − random; shortest − random | +1.1 (−6.6 to +8.7); +3.7 (−3.0 to +10.4) | +5.4 (−6.0 to +16.3); **+16.5 (+5.5 to +27.6)** | QUOTE (validation) | R140 |
| [oracle] ceiling: oracle − shortest | +3.6 (−3.7 to +10.4), not measurable | +5.0 (−4.7 to +14.8), not measurable | QUOTE (validation), [oracle] = a bound | R140 |
| **camera-TRAINED pose selector (N5 / L1p, seed 0, END model) − best other arm (shortest)** | +4.1 (−2.1 to +10.2): no win (C 145.1, best non-oracle arm; beats random +7.8) | −9.3 (−20.3 to +0.9): no win | QUOTE (validation), "(6-R137)"; pre-set rule → the low level becomes SHORTEST in both cycles | R142 |
| **[C1] order rules under the contact-aware objective (shortest poses):** fruit/h / marketable fruit/h, nearest-first; best rule | nearest 142.7 / 118.9; no rule differs from nearest in either; best marketable lam1.0 124.8 (+5.9, −0.9 to +13.1) | nearest 163.2 / 150.6; no rule beats nearest; quickest −11.6 and easiest −15.0 marketable (worse); TSP −7.1 (−18.7 to +3.4); best marketable lam1.0 156.6 (+6.0, −6.1 to +17.8) | QUOTE (validation), "(6-R137, C1)" | R146, R147 |
| **[C1] pose arms under the contact-aware objective (nearest-first): marketable fruit/h, shortest / random / selector (full-knowledge-trained) / [oracle]; arm − shortest** | 118.9 / 119.2 / 121.4 / 127.6; no arm differs from shortest; oracle +8.6 (−1.2 to +17.5), not measurable | **150.6** / 139.2 / 138.8 / 159.8; random **−11.4 (−20.9 to −1.9)** and selector **−11.8 (−22.2 to −1.1)**: shortest better; oracle +9.2 (−1.8 to +20.3), not measurable | QUOTE (validation), "(6-R137, C1)" | R148 |
| **[C1] contact-aware pose selector (seed 0, END model) − best heuristic, frozen win rule fc73335f** | − random: marketable +3.5 (−4.9 to +11.8), **does not win**; vs shortest +3.9, n.s.; fewer wood / brush events, −4.1 harvest pts | − shortest: +0.2 (−11.0 to +10.9), **does not win**; but **+11.7 vs random, +12.0 vs the FK-trained selector** (both CIs > 0) | QUOTE (validation), "(6-R137, C1)"; pre-set rule → pose level SHORTEST in both cycles | R149 |
| **[C1] order-learner groundwork, the C1 selector executing (fruit to fruit):** F-CF first decision, live forecast ranking / regret; Q10; calibration lam1.0 − nearest on 120 trees | at the very end | forecast ranks fruit at one moment better than geometry (+8.1 pts vs number of poses, +1.1 to +14.9); top pick loses 0.19 fruit less than nearest's (+0.10 to +0.28); Q10: live chosen (faithful replay; 64.3% consecutive pairs); **lam1.0 − nearest: +8.2 on 9000–9059 but −13.9 (−24.0 to −3.8) on new trees 9400–9459, −2.6 overall: the "best rule" does not replicate** | QUOTE (validation, descriptive), "(6-R137, C1)" | R151 |
| **[C1] RULE A: the camera ORDER LEARNER (seed 0, s0@4000, the C1 selector executing, live forecast K = 3) vs lam1.0 and nearest-first, fruit to fruit, 120 trees** | at the very end | **does NOT win** (frozen verdict); learner − lam1.0 marketable **−6.6 (−14.6 to +1.5)**; learner − nearest **−9.2 (−16.7 to −1.7)**, the signs consistent in both tree sets; wording (D): adds at most +1.5 vs lam1.0 / −1.7 vs nearest (upper 95% bounds); LEAVEs 0.20 per tree, harvest −3.5 pts, no break-even c* | QUOTE (validation), "(6-R137, C1, one training seed)" | R152 |
| **DECISION R150: the camera order learner's pose level = the learned contact-aware selector** (consistency: the forecast is the actor's own value; IK stochasticity makes shortest's pose unpredictable at decision time); shortest kept as an ablation | at the very end (basket postponed) | fruit to fruit first | DECISION; R149 "no win" stands; NOT a claim the selector is better | R150 |
| contact rescoring (offline, weights PROVISIONAL): U_mid = shortest's contact cost + time headroom | 24.5 → GO (corrected v2; v1 26.6) | 20.1 → GO (v2; v1 21.2); low weights 9.7, NO-GO | QUOTE (method), "(6-R137)": room for a contact-aware learner is a bound, not a forecast; v2 removes a carry double count | R144 |
| agreement with the oracle's pose (≥ 2 eligible): selector / shortest / chance | 25% / 59% / 38% | 26% / 69% / 36% | QUOTE (descriptive, post-hoc) | R139, R140 |

## 7. In progress / not yet measured

| item | state | where |
|---|---|---|
| **Retrain of the full-knowledge sequencers in 6-R124** (`hier_v10if` / `hier_v10ifd`, both cycles, 2 seeds, 6-R88 recipe, 6-R88 pose selectors frozen) | decided 2026-12-01 (R132); after the whole camera programme (gate 1, then the camera training and its evaluations); ≈ 5.5 days | ROBUSTNESS_PLAN "RETRAIN PLAN (R132)" |
| **Camera block in 6-R124** | running | §6g |

Older items:

| item | state | where |
|---|---|---|
| Fruit-to-fruit ("direct") condition, rules incl. a TSP baseline, then learned | code implemented 2026-10-31, not yet run | `docs/FRUIT_TO_FRUIT_PLAN.md` |
| Seeds 1–2 for v8i / v8ip | not run | — |
| Test trees 9100–9189 (final claims) | not run | — |
| RQ1 re-measurement in env-v5 | not run | §3 |
| RQ4 real robot (approach-only first) | rig documented, calibration pending | `docs/RIG_SETUP.md` |
| Wrist camera | final thesis | — |

## 8. Excluded results (do not quote; listed so they are not picked up by mistake)

| result | reason | ledger |
|---|---|---|
| R14 (rules), R17 (v5), R19 (v6r) | measured with the lateral bug; superseded by R22 | R20 |
| R13 | observation only; cause found (R20) | R13 |
| R27 | first env-v5 with an unchecked retreat (invalid environment); keep only as the safety lesson | R27 |
| R33 | perception rules with a truth leak; superseded by R34 | R33 |
| R15, R16 | camera studies at the old mount / uncalibrated foliage; superseded by R18, R31, R32 | — |
| Low-level baseline 65.5% (September), hierarchical "null result" ~67% (September), low-level v2 seed 0, every full-tree learning result before 2026-10-11 | stale fruit in MoveIt, workspace box, deposit IK bug, random IK branches | ledger "INVALID" |
| Smoke runs (high level, perception) | plumbing only | ledger |

## 9. Figures available

| figure | shows | script |
|---|---|---|
| `docs/presentations/snapshot_curve.png` | v7i / v7 snapshots vs nearest-first (R26) | `orange_rl/analyze_eval_v4.py` |
| `docs/presentations/planner_comparison.png` | OMPL planners (R11, PROVISIONAL) | `docs/presentations/make_planner_figure.py` |
| `docs/presentations/pose_figure.png`, `spaces_figure.png`, `deepsets_figure.png`, `pipeline_diagram.png` | method figures | `docs/presentations/make_*.py` |
| `docs/contribution_block_diagram.png` | contribution diagram | `docs/make_contribution_diagram.py` |
| `docs/fig_rule_comparison.png` | rule comparison (check which run it was drawn from before using it) | — |

Results figures still to make for the thesis: rules vs learned within the budget, full knowledge vs perception (R28/R30/R34/R37); clearance-over-time curves; the agreement/anchor plot (R38 + R39 curve: v8i vs v8if over training); basket vs direct once measured.
