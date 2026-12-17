# Results ledger

Every significant result and comparison, with its statistics, for the thesis write-up. Started 2026-10-12.

**Rules for this file**
- One entry per result. Give n, the statistic, its uncertainty, how it was computed, the source files and the code version.
- Each entry has a status:
  - **VALID**: can be quoted.
  - **PROVISIONAL**: rerun or check before quoting; the entry says why.
  - **INVALID**: do not quote.
- Never delete an entry. If a result is superseded, change its status and point to the new entry.
- Paired comparisons use the 30 fixed held-out trees (reset seeds 9000–9029) unless stated.
- **From 2026-10-14 (user decision after R17):** trees 9000–9029 are VALIDATION trees, used to choose between methods. Final thesis claims use 90 fresh TEST trees (reset seeds 9100–9189), which are run only once the methods are frozen.
- Intervals are 95% percentile bootstrap intervals over trees (20,000 resamples) unless stated.
- **Knowledge level (user, 2026-11-13: "make it clear which environment is full-knowledge and which one is camera-knowledge only, makes a drastic difference").** Every heading of a harvesting result now carries its knowledge level next to its cycle:
  - **[full knowledge]:** the robot knows every fruit's true position and every branch (ground truth, a perfect sensor). This is the default of every runner.
  - **[camera]:** partial knowledge. The robot only knows the fruit the fixed global camera has detected, at their reported (noisy) positions; hidden fruit are discovered by contact; the wood (trunk, scaffolds, laterals) is known to the planner (stage-1 assumption, `cluster_full_tree_perception_env.py`; corrected 2026-11-19, this line said branches were hidden too). These are runs with `--perception`, in folders and files named `*_perception*` (pose selectors trained under the camera: `*pt*`).
  - **[camera set-up, geometry]:** where the camera sees what. No arm harvests in these.
  - **No tag:** method decisions, offline geometry, code changes. These have no knowledge level.
- **Oracle runs (user, 2026-11-19: "in results please mark clearly that this is an oracle run so i can make that distinction"):** a run whose decision rule may use information the robot cannot have (N9 under full knowledge: every legal pose planned off the clock; N9p under the camera: hidden fruit positions too) carries the tag **[oracle]** in its heading, index row, summary row, register row and THESIS_RESULTS row. It is a CEILING (what any method could at most gain), never a method, never ranked with the methods or quoted as an achievable result.
- **Every result quoted must say both its cycle and its knowledge level**, e.g. "[direct] [full knowledge] 223.9 fruit/h". The numbers are NOT comparable across knowledge levels, so the two are never pooled or ranked together.
- **Camera results so far:** R33–R37 (env-v5, basket only), plus the mixed offline entries R38 and R47. **Everything in env-v6 so far (R61–R70) is full knowledge.** The first env-v6 camera runs are V3/V4 and L1p (ROBUSTNESS_PLAN).
- **Two task conditions (user, 2026-11-01: never conflate them; both are in the thesis).** **R1–R39 are all the BASKET condition** (carry to the deposit pose after every pick). From R40, every entry states its condition in its heading and status: **[basket]** or **[direct]** (fruit to fruit, `--direct`, docs/FRUIT_TO_FRUIT_PLAN.md). Direct results live in `eval_v5_direct*/` and `hier_v*d*` models; a basket–direct comparison is its own entry, paired by tree.
- **Layout (user, 2026-11-13: "a clear line between results in the old environment and results in our newly improved and corrected environment").** PART A = results measured in the current environment (env-v6, revision 6-R61), newest first; PART B = the method decisions and environment definition in force; PART C, below a triple rule = every result of an older environment (record only). The index and summary tables are split the same way. A new entry in the current environment goes at the top of Part A; a new ENV_REVISION opens a new part above Part A, and the old Part A moves to the record. **From 2026-11-15 (R79):** Part A = revision 6-R79 (the catch net); the 6-R61 results form Part A2, the previous revision, still the best evidence but re-measured in 6-R79 for the final numbers. **From 2026-11-16 (R88):** Part A = 6-R88 (current); Part A1 = the intermediate revisions 6-R79 / 6-R85 (offline geometry and smokes only); Part A2 = 6-R61. **From 2026-11-29 (R124), relabelled 2026-12-01 (user: "make sure you clearly separate results in the old environment from those in the new environment that we fixed so i know what to log in the thesis"):** Part A0 = **6-R124, the NEW (fixed) environment**, R124 onward; Part A = **6-R88, the OLD environment** (with the start-state glitch), R86–R123. 6-R119 (R119, camera only) produced no valid result before it was superseded (R120), so it has no part. Which 6-R88 results are replaced and which are 6-R88 only: THESIS_RESULTS §0 box and the §6d / §6e markers.
- **2026-10-18: every MoveIt-based result before evaluation v3 used a planning scene with wrong lateral lengths (R20).** Re-measure with v3 before quoting absolute numbers.

## Glossary and run register (READ FIRST; added 2026-11-18 at the user's request)

> User, 2026-11-18: "clearly stating what these abbreviations stand for in the results ledger (what is v1, v2, n8, n9, etc), what environment they are in (full-knowledge, partial), what harvesting strategy is adopted (fruit-to-fruit, basket), and other variables such as route planning and carry-down constraints, and of course what each run evaluates ... so that when i get to writing the results in my thesis, i can make a clean comparison with all variables in mind."

**Headline learned model, REVISED later 2026-11-23 (user, in agri-ws-e1's session, "yes"; R111):** "the learned sequencer" = the snapshot with the highest fruit/h (τ 30 s, greedy) on the 30 SELECTION trees 9200–9229, among the snapshots every 1,000 decisions; reported on the validation trees beside the end model and save-best. Fixed before seed 1 is read. Until the selection-tree scoring has run, entries quote the end model and say so.

*Superseded (kept as the record):* **Headline learned model (user decision 2026-11-23, "yes agreed", after R107):** "the learned sequencer" in every result = the **END-of-training model** of each seed (mean over seeds when there are several); the save-best model (chosen by rolling training reward) and the mid snapshot are always reported beside it as secondary rows. Applies from seed 1 on and to every later learner. Seed 0's entries (R106 / R107) keep their save-best headline as designated beforehand, with the end model shown; the rule was fixed after R107 because the training-reward proxy proved unreliable (save-best best of three in the basket, worst in fruit to fruit), and it does not favour the learner (the end model was the worst of three in the basket).

**Rule from 2026-11-18:** every new entry opens with a **Setting** line that names its run code in words and states every variable below. Every run goes into the run register (G4) the same turn. Two results are compared directly only when every variable matches except the one under test; the entry says which one differs.

### G1. The variables every result depends on

| variable | values | what it means |
|---|---|---|
| **environment / revision** | env-v6 at **6-R61** (2026-11-07 → 16), **6-R88** (OLD, 2026-11-16 → 29), **6-R124** (NEW, fixed, current from 2026-11-29); 6-R79 / 6-R85 were intermediate (smokes and geometry only); 6-R119 (camera only) was superseded before any valid result | env-v6 = 65 mm fruit, real arm speed, fruit clusters with the gripper envelope. **6-R88 = 6-R61 + the catch net (R79) + the release rule: drops ≤ 30 cm onto a padded surface, the stepped net and its low apron (R85) + the state-validity check that sees the attached gripper (R88).** Results of different revisions are never pooled; a cross-revision difference is its own paired contrast. **6-R124 = 6-R88 + the settle safety net in both conditions (removes the start-state glitch, R121–R123) + the camera reverse-out after a firm contact + the onset recorder (R124)** |
| **knowledge level** | **[full knowledge]** / **[camera]** (= partial knowledge) | full: the robot knows every fruit and branch exactly. camera: only fruit the fixed global camera (a modelled D435i) has detected, at noisy positions; hidden fruit found by contact (severity contact rule); the wood is known to the planner (stage-1 assumption). Never pooled or ranked together |
| **harvesting cycle** | **[basket]** / **[direct]** (= fruit to fruit) | basket: after every pick the arm carries the fruit to the basket and starts the next approach from the deposit pose. fruit to fruit: the fruit is released at the tree (onto the net / apron) and the arm goes straight to the next fruit; the arm leaves the canopy (escape to park) only when needed and at the end of the tree (stow) |
| **order rule** (route planning, the HIGH level: which fruit next) | nearest, quickest, easiest, lam0.5, lam1.0, keystone, random, tsp; learned (V6/V7, not yet) | see G2 |
| **pose choice** (the LOW level: which of 12 approach poses for that fruit) | learned pose selector (`lowlevel_v4` basket, `lowlevel_v4d` fruit to fruit, `lowlevel_v4d_ft` = the fine-tuned one, R98); heuristics: **shortest** (smallest joint move), **fixed** (preference order), **random** legal pose; **oracle** (N9, plans every legal pose, a bound, not deployable) | every pose choice sees the same legality mask (IK + corridor + gripper checks); the comparison isolates the choice among legal poses |
| **carry-down** (fruit to fruit only) | **on** (default from 6-R85) / **off** (only the S1 sensitivity runs, NOT FOR TRAINING) | on: if releasing in place would drop the fruit more than 30 cm, the arm first lowers it (both descents blocked → released anyway, counted as a high drop). 6-R61 had no carry-down and no drop rule |
| **leaving rule** (when to leave the tree) | **until done** (the headline unless stated), cap_nominal, best_cap, no_fresh, slower, oracle | see G2 |
| **trees** | validation 9000–9029 (30 trees, method choice) / test 9100–9189 (90 trees, final claims, not yet run) | the same trees in every run of a revision; paired comparisons are by tree |
| **travel time τ** | 30 s headline; sweeps 0–180 s | time to drive to the next tree, added once per tree |
| **metric** | **fruit/h** = Σ picks × 3600 / Σ (tree time + τ) (ratio of sums) | 95% percentile bootstrap over trees, 20,000 resamples, paired by tree |
| **planner** | MoveIt 2, OMPL RRTConnect, fingers horizontal, settings fixed for all of env-v6 | same everywhere; plans are random, which is part of the run-to-run noise (≈ ±10 fruit/h on 30 trees) |
| **low-level training** (pose selectors) | 5,000 primitives, one seed (seed 0), average-reward objective 10·(pick − ρ·dt), ρ learned from its own fruit/h (fine-tune: ρ fixed) | best save vs end of training chosen on the validation trees (R58) |

### G2. Order rules and leaving rules

| order rule | picks next | note |
|---|---|---|
| nearest (nearest-first) | the selectable fruit nearest the gripper | the reference rule; the imitation demonstrator |
| quickest | basket: nearest the deposit pose (where every attempt starts); fruit to fruit: nearest the gripper, ties → more free approaches | in fruit to fruit almost the same as nearest |
| easiest | the most free approaches right now (least occluded), ties → nearest | |
| lam0.5, lam1.0 | minimise distance − λ × distance from wood (λ = 0.5 / 1.0): prefers fruit away from branches | lam0 = nearest |
| keystone | the fruit that frees the most fruit-blocked fruit, ties → nearest | |
| random | a random selectable fruit | the floor |
| tsp | first fruit of the shortest open tour from the gripper through all selectable fruit, re-planned after each attempt | fruit to fruit only (the routing literature's method) |

| leaving rule | leaves the tree |
|---|---|
| until done | when nothing is selectable (headline) |
| cap_nominal | at the first decision after a dwell time T*, T* chosen once at τ = 30 s (matched to the learner) |
| best_cap | as cap, T* re-chosen at every τ (reference only) |
| no_fresh | when every selectable fruit has already failed once |
| slower | when no pick for 3600/ρ s (ρ = the rule's own rate): "leave when slower than the orchard rate" |
| oracle | right after the last pick (a bound) |

### G3. Codes

**What the letters mean (added 2026-11-19, user: "what do n, e, and v stand for in your run names?"):**
- **V** = the env-**v**6 re-baseline steps V1–V7 (ROBUSTNESS_PLAN "env-v6 re-baseline", 2026-11-04): the core comparisons, redone when the fruit became 65 mm.
- **E** = an **e**xperiment of the robustness plan that closes an examiner's question (opening), O1–O13.
- **N** = runs added after the catch-**n**et revision (6-R79, 2026-11-15; N0 was its smoke test). The series continues through the current 6-R88: re-runs of older steps in the new revision (N1, N2, N4) and new questions (N7–N12).
- **L** = low level (pose selector).
- **S** = sensitivity run.
- **Q** = a row of the run-queue table.
- **P** = pinned for later.
- **D** = a design decision.
- **R** = a ledger entry.

A suffix **h** = with the heuristic pose rule; **p** = under partial knowledge (the camera), as in L1p and N9p, except **N2p**, where p = pose-level baselines (full knowledge); **d** = fruit to fruit (direct). In folder and model names, **pt** = camera with the touch contact rule.

| code | stands for |
|---|---|
| R⟨n⟩ | an entry of this ledger |
| **V1** | basket order rules under full knowledge (`rules_v6`) |
| **V2** | fruit-to-fruit order rules under full knowledge (`rules_v6d`) |
| **V1h / V2h** | V1 / V2 with the shortest-joint-move pose rule instead of the learned pose selector (`rules_v6[d]_poseshortest`): does the low level matter at the system level? |
| V2b | camera-mount / park-pose re-check (offline geometry) |
| V2c | fruit-to-fruit leaving rules run online (`rules_v6d_leave`) |
| **V3** | fruit-to-fruit order rules under the camera (`rules_v6dpt`) |
| **V4** | basket order rules under the camera (`rules_v6pt`) |
| V5 / V6 / V7 | nearest-first demonstrations / training the learned sequencer (high level) / learned sequencer vs the rules (not yet run) |
| L0 | smoke test of the pose-selector trainer |
| **L1** | training the pose selectors (`train_ll4_s0` basket, `train_ll4d_s0` fruit to fruit) |
| L1-RQ1 / L1-RQ1h / L1-RQ1o | pose selector vs a random legal pose / vs pose heuristics (shortest, fixed) / the same under the lam1.0 fruit order |
| L1p / L1-RQ1p | pose selectors trained / evaluated under the camera (not yet run) |
| N0, N0r, N0s | smoke tests of the new revisions (6-R79, 6-R85, 6-R88) |
| **N1** | L1 again in 6-R88 (pose selectors retrained) |
| **N2** | V1 + V2 again in 6-R88 |
| **N2p** | the pose-level baselines (L1-RQ1 / L1-RQ1h: random, shortest) again in 6-R88 |
| N3 | V2b in 6-R88 |
| **N4** | V3 + V4 in 6-R88 |
| N5 / N6 | L1p in 6-R88 / V5–V7 in 6-R88 |
| **N7** | the switching test (adaptive policy by first-look difficulty) on V3's records, fruit to fruit |
| **N8** | the occlusion grade: share of the camera's view of the crown covered by leaves ("green share"), graded light / medium / dense, as a switching feature |
| **N9** | the pose oracle: headroom between the best possible pose choice and the shortest-move rule |
| N10 | lighting grade (rig only; log always, grade only if N8 pays) |
| **S1** | fruit to fruit WITHOUT the carry-down (drop-rule sensitivity; not for training) |
| D1 | release decisions (net kept, 30 cm carry-down default) |
| RW | "release on the way" (proposed, parked) |
| Q21b | rig drop test (real fruit dropped from 20–80 cm) |
| P1 | pinned: grasp success by approach angle (after the wrist camera) |
| ◆ | a decision gate of the plan (e.g. "◆ 6-R88": the ρ check and trainer settings) |
| ρ check | gap between the best rule's fruit/h and the pose selector's learned ρ; > 25% → fine-tune (R95, R98) |
| O1–O13, E1–E11 | the examiner's openings and the experiments that close them (ROBUSTNESS_PLAN top table) |

Folder / name tags: `eval_v6` = basket full knowledge; `_direct` = fruit to fruit; `_perception_touch` = camera (touch-discovery contact rule); `_pose<rule>` = pose heuristic in every option; `_ll<model>` = a non-default pose selector (`_llv4d_ft` = fine-tuned); `_nocarrydown` = S1; `_arms<a-b>` = only those rules; `_test` = test trees. Pose-level rows: `random_legal_pose[_direct]_v4env`, `shortest_pose…`, `fixed_pose…`, `oracle_pose…`.

### G4. Run register (every simulator run whose result is quoted; one row per run)

Pose-level runs (`run_fulltree_diagnostic.py`) always use the **nearest-first** order and stay **until done**; rules runs (`run_hier_eval_only.py`) report every rule × every leaving rule, headline until done at τ 30 s. Trees = the 30 validation trees unless stated.

**6-R88 (OLD environment, 2026-11-16 → 11-29).**

| run (supervise name) | code | ledger | knowledge | cycle | order | pose choice | carry-down | evaluates |
|---|---|---|---|---|---|---|---|---|
| `smoke_ll4_r88`, `smoke_ll4d_r88` | N0s | R89 | full | basket / direct | nearest | selector in training (300 primitives) | direct: on | does the revision run end to end (pre-set N0 rule) |
| `net_envnet` | R86 check | R86 | full | both (shared census) | — (census + plan-only) | — | — | reachable fruit with the stepped net vs a bare desk |
| `train_ll4_s0` | N1 | R90 | full | basket | nearest | trains `lowlevel_v4` | — | the basket pose selector |
| `train_ll4d_s0` | N1 | R90 | full | direct | nearest | trains `lowlevel_v4d` | on | the fruit-to-fruit pose selector |
| `rules_v6d` | V2 (N2) | R91, R94 | full | direct | 8 rules | `lowlevel_v4d` | on | the fruit-to-fruit rules; trainer settings |
| `rules_v6` | V1 (N2) | R92 | full | basket | 7 rules | `lowlevel_v4` | — | the basket rules; trainer settings; cycle comparison with V2 |
| `ll_random`, `ll_random_d` | N2p | R93 | full | basket / direct | nearest | random legal pose | direct: on | pose selector vs random |
| `ll_shortest`, `ll_shortest_d` | N2p | R93 | full | basket / direct | nearest | shortest joint move | direct: on | pose selector vs the shortest-move rule |
| `rules_v6d_nocarrydown` | S1 | R96 | full | direct | nearest, quickest | `lowlevel_v4d` | **off** | the cost of the drop rule |
| `rules_v6pt` | V4 (N4) | R97 | **camera** | basket | 7 rules | `lowlevel_v4` (trained under full knowledge) | — | the basket rules under the camera; switching analysis |
| `train_ll4d_ft_s0` | ◆ 6-R88 fine-tune | R98 | full | direct | nearest | fine-tunes `lowlevel_v4d` → `lowlevel_v4d_ft` (1,000 primitives, ρ fixed 207.3) | on | the ρ-check fine-tune |
| `rules_v6d_llft` | V2 re-run | R98 | full | direct | 8 rules | `lowlevel_v4d_ft` | on | the fruit-to-fruit rules with the fine-tuned selector; ρ re-check; cycle comparison re-paired |
| `rules_v6d_nocarrydown_llft` | S1 re-run | R96 | full | direct | nearest, quickest | `lowlevel_v4d_ft` | **off** | S1 with the fine-tuned selector |
| `rules_v6dpt` | V3 (N4) | R99, R100 | **camera** | direct | 8 rules | `lowlevel_v4d_ft` (trained under full knowledge) | on | the fruit-to-fruit rules under the camera; cycle comparison with V4; the camera's cost vs the V2 re-run; N7 |
| `rules_v6_poseshortest` | V1h | R101 | full | basket | 7 rules | shortest joint move | — | does the low level matter at the system level (basket) |
| `rules_v6d_nocarrydown_llft6` | S1 escalation | R102 | full | direct | easiest, keystone, lam0.5, lam1.0, random, tsp | `lowlevel_v4d_ft` | **off** | S1 for the other six rules (with `rules_v6d_nocarrydown_llft`: all eight) |
| `ll_oracle`, `ll_oracle_d` | N9 **[oracle]** | R103 | full | basket / direct | nearest | pose oracle | direct: on | headroom of pose choice over the shortest-move rule |
| `demos_v9`, `demos_v9d` | V5 | R105 | full | basket / direct | nearest (demonstrator), leave never | `lowlevel_v4` / `lowlevel_v4d_ft` | direct: on | 150 training trees of nearest-first demonstrations for imitation |
| `smoke_hl_r88`, `smoke_hld_r88` | V6 smoke | R105 | full | basket / direct | learned sequencer (60 decisions) | as V5 | direct: on | the sequencer trainer runs end to end in 6-R88 |
| `train_v9if_s0` (no `_ext`: extend rule STOP), `train_v9ifd_s0` + `train_v9ifd_s0_ext` (extend rule EXTEND: P(rising) 0.81 ≥ 0.8, last 1,000 decisions 182.5 vs previous 178.2 fruit/h) | V6 | R106 (basket); R107 (fruit to fruit) | full | basket / direct | **learned sequencer** (imitation + free fine-tune, 5,000 decisions; 10,000 if the R55 extend rule says so) | as V5 | direct: on | trains the learned order (average reward, LEAVE action, forecast input) |
| `eval_v9if_s0`, `eval_v9ifd_s0` | V7 | R106 (basket), R107 (fruit to fruit) | full | basket / direct | learned (best, mid snapshot, end) vs every rule | as V5 | direct: on | **main comparison: learned order vs the rules** |
| `train_v9if_s1` (+ `_ext` if the extend rule says so), `train_v9ifd_s1` (+ `_ext`), `eval_v9if_s1`, `eval_v9ifd_s1` | V6 + V7, seed 1 (Q2 / E6) | R112 (basket: extend STOP, P 0.42), R113 (fruit to fruit: extend STOP, P 0.08) | full | basket / direct | **learned sequencer** seed 1 (as seed 0) vs every rule | as V5 | direct: on | does the seed-0 result (R106 / R107) repeat |
| `rep_nearest_v6`, `rep_nearest_v6d` | nearest-first replicates (noise floor; DECISIONS 2026-11-23 item 3) | R114, R115 | full | basket / direct | nearest, unchanged, same trees | as V1 / V2 re-run | direct: on | a true run-to-run noise floor for R108 and every tie |
| `sel_v9if`, `sel_v9ifd` | selection-tree scoring (R111) | R116 (basket), R117 (fruit to fruit) | full | basket / direct | learned snapshots every 1,000 decisions, seeds 0 + 1, + nearest, on trees 9200–9229 | as V5 | direct: on | chooses the HEADLINE learned model |
| `v7w_b_s0`, `v7w_b_s1`, `v7w_d_s0`, `v7w_d_s1` (`v7w_r88.sh`, approved 2026-11-27) | V7w: the R111 winners on the validation trees | R118 | full | basket / direct | learned: s0@3000 + s1@4000 (basket), s0@1000 + s1@3000 (fruit to fruit); rules' records reused | as V5 | direct: on | the HEADLINE learned number beside the end model and save-best |

**6-R124 (NEW, fixed environment, from 2026-11-29).**

| run (supervise name) | code | ledger | knowledge | cycle | order | pose choice | carry-down | evaluates |
|---|---|---|---|---|---|---|---|---|
| `fk_b_s0`, `fk_b_s1`, `fk_d_s0`, `fk_d_s1` (`env6-R124/supervise/chain_fk_r124.sh`) | the 6-R124 full-knowledge re-run (R121's rule) | R125, R127, R128, R129 | full | basket / direct | all rules + the V7 / V7w learned models (6-R88 policies EVALUATED via --policies-from 6-R88) | `lowlevel_v4` / `lowlevel_v4d_ft` (6-R88) | direct: on | re-measures every full-knowledge headline in 6-R124 |
| `confirm_end_b_s0` (`chain_confirm_r124.sh`) | confirmation run (user 2026-11-30) | R131 | full | basket | nearest, save-best, END (hier_v9if seed 0) | `lowlevel_v4` (6-R88) | — | the retrain question for the end model |
| `cam_rules_b` (`chain_cam1_r124.sh`) | V4: basket rules under the camera, 60 trees 9000–9059 | R134 | camera | basket | the seven rules | `lowlevel_v4` (6-R88, via --policies-from) | — | the camera rules (and the camera's cost vs full knowledge) |
| `cam_rules_d` (`chain_cam1_r124.sh`) | V3: fruit-to-fruit rules under the camera, 60 trees 9000–9059 | R135 | camera | direct | the eight rules (+ tsp) | `lowlevel_v4d_ft` (6-R88, via --policies-from) | on | the camera rules; fruit to fruit − basket under the camera |
| `cam_rep_b` (`chain_cam1_r124.sh`) | camera nearest-first replicate (noise floor) | R136 | camera | basket | nearest | `lowlevel_v4` (6-R88, via --policies-from) | — | the camera noise floor |
| `cam_rep_d` (`chain_cam1_r124.sh`) | camera nearest-first replicate (noise floor) | R138 | camera | direct | nearest | `lowlevel_v4d_ft` (6-R88) | on | the camera noise floor |
| `cam_short_b/d`, `cam_rand_b/d`, `cam_oracle_b/d` (`chain_cam1_r124.sh`) | camera pose level: shortest / random / [oracle] (N9p) | R139 | camera | basket / direct | nearest | shortest / random / oracle | direct: on | learned selector vs heuristics + the ceiling (6-R124 preview) |

**6-R137 (camera revision, from 2026-12-04; full knowledge = 6-R124).**

| run (supervise name) | code | ledger | knowledge | cycle | order | pose choice | carry-down | evaluates |
|---|---|---|---|---|---|---|---|---|
| `g1_smoke_b/d`, `g1_sel_b/d`, `g1_short_b/d`, `g1_rand_b/d`, `g1_oracle_b/d` (`chain_gate1_r137.sh`) | the camera pose level re-run in 6-R137 | R137, R140 | camera | basket / direct | nearest | selector (6-R88) / shortest / random / oracle | direct: on | the N5 comparison base + the ceiling |

**6-R61 (previous revision; still the evidence where not re-measured).** No carry-down, no drop rule, no catch net.

| run | code | ledger | knowledge | cycle | order | pose choice | evaluates |
|---|---|---|---|---|---|---|---|
| `train_ll4_s0` | L1 | R63 | full | basket | nearest | trains `lowlevel_v4` | basket pose selector |
| `ll_random` | L1-RQ1 | R64 | full | basket | nearest | random | selector vs random |
| `train_ll4d_s0` | L1 | R65 | full | direct | nearest | trains `lowlevel_v4d` | fruit-to-fruit pose selector |
| `ll_random_d` | L1-RQ1 | R66 | full | direct | nearest | random | selector vs random |
| `ll_shortest`, `ll_fixed`, `_d` | L1-RQ1h | R67 | full | both | nearest | shortest / fixed | selector vs pose heuristics |
| `ll_sel_lam`, `ll_random_lam`, `ll_shortest_lam` | L1-RQ1o | R68 | full | basket | lam1.0 | selector / random / shortest | the pose result under another order |
| `rules_v6` | V1 | R69 | full | basket | 7 rules | `lowlevel_v4` | basket rules |
| `rules_v6d` | V2 | R70 | full | direct | 8 rules | `lowlevel_v4d` | fruit-to-fruit rules; cycle comparison |
| `rules_v6d_leave` | V2c | R71 | full | direct | nearest (+ leave arms) | `lowlevel_v4d` | online leaving rules |
| `rules_v6_poseshortest` | V1h | R77 | full | basket | 7 rules | shortest | low level at the system level |
| `rules_v6d_poseshortest` | V2h | R78 | full | direct | 8 rules | shortest | low level at the system level |


Result files are in `~/agri_ws/experiment_results/`.

## Results index: when measured, in which environment, and whether to use it

Added 2026-10-19 at the user's request, to keep obsolete results apart from current ones for the write-up.

**Environment versions:**
- **env-v1:** everything before 2026-10-18. MoveIt's laterals were all 0.26 m long while Gazebo's were 0.15–0.30 m (R20).
- **env-v3:** from 2026-10-18 evening. Laterals at true length, start-rejection retry, health monitor.
- **env-v4 (from 2026-10-19; "final" at the time, superseded by env-v5 and env-v6):** env-v3 plus a 1 cm clearance around the wood in MoveIt (`WOOD_MARGIN`, user decision after R23). Evaluation v4 (`experiment_results/eval_v4/`) and training v7 (`hier_v7*`) use it. Thesis claims are now measured in env-v6 at revision 6-R61 (Part A).
- **Geometry-only** results do not use MoveIt and are unaffected by the environment version.
- **env-v5:** from 2026-10-23. Validated 6 cm post-grasp retreat, carry recovery; perception (global camera) from 2026-10-26. 80 mm fruit.
- **env-v6:** from 2026-11-04. 65 mm fruit, real arm speed, fruit clusters + gripper envelope (R56), and further corrections. Redefined several times before any valid result (revisions R50, R56, R58, R59); its first valid revision is 6-R61 (from 2026-11-07); 6-R88 (2026-11-16 → 29) = 6-R61 + the catch net (R79) + release rule and stepped net (R85) + the gripper-validity fix (R88), now the OLD environment; **the CURRENT revision is 6-R124 (from 2026-11-29) = 6-R88 + the settle safety net + the camera reverse-out (R124), the NEW (fixed) environment**; 6-R79 / 6-R85 were intermediate (geometry and smokes only). Earlier env-v6 revisions belong to the old record.

### A00. CAMERA REVISION 6-R137 (from 2026-12-04): the camera environment with the step away. Full knowledge = 6-R124 (identical).

6-R137 = 6-R124 + the step away from a mapped fruit (camera only, R137). Folder `experiment_results/env6-R137/`. The 6-R124 camera results (R134–R136, R138, R139) stay labelled 6-R124 and are never pooled with 6-R137 rows. Full-knowledge results are 6-R124 (`FULL_KNOWLEDGE_SAME_AS = ("6-R124",)`).

| ID | measured | environment | use for the thesis | notes |
|---|---|---|---|---|
| R146 | 2026-12-07 | env-v6 **6-R137, objective C1**, **[basket] [camera] the order rules under the contact-aware objective** (c1_rules_b) | VALID (validation) | no rule differs from nearest (fruit/h or marketable); marketable ≈ 82–86% of throughput; order learner ρ = lam1.0 124.8; `env6-R137/analysis/c1_rules_summary_b.txt` |
| R145 | 2026-12-06 | env-v6 **6-R137**, **[camera] fruit knocked off by contacts (offline estimate)** | VALID as an estimate (assumption-bound, descriptive) | central 0–1.34 per 100 picks across arms (min 0, max up to 21); only firm unbacked contacts; set by stem stiffness and stopping overshoot (unmeasured: rig list); `env6-R137/analysis/knockoff_estimate.txt` |
| R144 | 2026-12-06 | env-v6 **6-R137**, **[camera] contact rescoring (offline, pre-set GO / NO-GO)** | VALID (method; weights PROVISIONAL) | **GO in both cycles** (U_mid 24.5 basket / 20.1 fruit to fruit vs X 10, corrected v2; v1 26.6 / 21.2); pose changes approach-wood contacts, order changes firm contacts; `env6-R137/analysis/contact_rescore.txt` |
| R143 | 2026-12-06 | env-v6 **6-R137 / W1**, **[wrist camera] definition + smokes** | DEFINITION | merged 6bdb84f (new files only); smokes PASS; flag: census n_reach differs from [camera] in both directions, to check before the full runs |
| R142 | 2026-12-06 | env-v6 **6-R137**, **[basket] + [direct] [camera] N5 / L1p: the CAMERA-TRAINED pose selector (seed 0, END model) vs the best other arm, 60 trees** (n5_c_b, n5_c_d) | VALID (validation; PROVISIONAL thresholds) | **no win in either cycle (pre-set rule) → the low level becomes SHORTEST in both**; basket C − shortest +4.1 (−2.1 to +10.2), fruit to fruit −9.3 (−20.3 to +0.9); `env6-R137/analysis/l1p_read.txt` |
| R140 | 2026-12-04 | env-v6 **6-R137**, **[basket] + [direct] [camera] the POSE level: learned selector vs shortest / random + the [oracle] ceiling, 60 trees** (g1_sel, g1_short, g1_rand, g1_oracle) | VALID (validation; thresholds PROVISIONAL); the N5 comparison base | selector − shortest: basket −2.6 (−8.9 to +3.6); **fruit to fruit −11.1 (−22.0 to −0.7): shortest beats the learned selector**; no measurable ceiling; `env6-R137/analysis/pose_compare_6-R137.txt` |
| R137 | 2026-12-04 | env-v6 **6-R137** (definition) | DEFINITION | the step away; camera only; applied 02:31 (commit 39a424d) by chain_gate1_r137; a check failure wrongly excused at the apply (check_validity_gripper; substance OK, to fix) |

### A0. NEW (FIXED) ENVIRONMENT: env-v6, revision 6-R124 (from 2026-11-29). Quote these.

6-R124 = 6-R88 + the settle safety net (the start-state glitch removed) + the camera reverse-out + the onset recorder (R124). Folder `experiment_results/env6-R124/`. Full-knowledge models in 6-R124 are 6-R88-trained (`--policies-from 6-R88`) until the R132 retrain. R125–R131 compare 6-R124 with the 6-R88 records as paired contrasts.

| ID | measured | environment | use for the thesis | notes |
|---|---|---|---|---|
| R141 | 2026-12-04 | env-v6 (6-R124), **[full knowledge] + [camera] × [basket] + [direct] ORDER HEADROOM in travel (offline proxy, before R132)** | VALID (method; a bound on one channel only) | best possible order vs nearest-first, travel only: direct full knowledge +3.4 (+0.9 to +6.5); basket 0 by construction; direct camera +0.1; all below the detectable difference; `env6-R124/analysis/order_headroom.txt` |
| R139 | 2026-12-04 | env-v6 (6-R124), **[basket] + [direct] [camera] the POSE level: learned selector vs shortest / random, and the [oracle] ceiling, 60 trees** (cam_rep, cam_short, cam_rand, cam_oracle) | VALID (validation; thresholds PROVISIONAL); a 6-R124 PREVIEW, re-run in 6-R137 | selector − shortest: basket −4.7 (−11.1 to +1.9), fruit to fruit +0.8 (−10.4 to +11.7); no ceiling measurable (oracle − shortest +1.5 / +10.6, both n.s.); `env6-R124/analysis/pose_compare_6-R124.txt` |
| R138 | 2026-12-03 | env-v6 (6-R124), **[direct] [camera] nearest-first replicate, 60 trees** (`cam_rep_d`): the camera noise floor | VALID (method) | −1.9 (−10.8 to +7.3); per-tree SD 22.1 per run |
| R136 | 2026-12-03 | env-v6 (6-R124), **[basket] [camera] nearest-first replicate, 60 trees** (`cam_rep_b`): the camera noise floor | VALID (method) | replicate − original nearest −2.5 (−8.2 to +3.0); per-tree noise SD 16.3 per run; `env6-R124/analysis/auto_cam_rep_b.txt` |
| R135 | 2026-12-02 | env-v6 (6-R124), **[direct] [camera] V3: the order rules under the camera, 60 trees** (`cam_rules_d`), and **fruit to fruit − basket under the camera** | VALID (validation; contact thresholds PROVISIONAL) | nearest 158.5; no deterministic rule differs from nearest; random −11.5 (−21.8 to −0.7) but n.s. without tree 9006, where its arm got stuck; **fruit to fruit − basket [camera] best vs best +19.1 (+9.2 to +28.9), +13%**; camera cost nearest −31.7 (−16%); `env6-R124/analysis/cam_r124_direct.txt`, `cam_cycle_r124.txt` |
| R134 | 2026-12-01 | env-v6 (6-R124), **[basket] [camera] V4: the order rules under the camera, 60 trees** (`cam_rules_b`, chain_cam1_r124) | VALID (validation; contact thresholds PROVISIONAL) | nearest 139.8; no rule differs from nearest (lam1.0 +4.4, −1.7 to +10.3; random +0.1); the camera costs nearest −25.4 (−39.1 to −12.1), −15%, vs [full knowledge] 6-R124 on trees 9000–9029; `env6-R124/analysis/cam_r124_basket.txt` |
| R133 | 2026-12-01 | env-v6 (6-R124), **[basket] + [direct] [full knowledge] each rule − nearest-first in 6-R124, with intervals** (offline, the chain_fk_r124 rule records) | VALID (validation); **a 6-R88 conclusion changes**: random − nearest in fruit to fruit no longer significant | basket: every rule within −3.8 to +2.2, all n.s.; fruit to fruit: tsp +2.8 (−6.6 to +12.5) … random −5.4 (−13.3 to +3.7), all n.s. (6-R88 random −16.1, −29.3 to −4.0); `env6-R124/analysis/rules_r124_summary.txt` |
| R132 | 2026-12-01 | **Decision: retrain the full-knowledge sequencer in 6-R124 after the camera programme** (user; confirmed, names hier_v10if / hier_v10ifd, 6-R88 selectors frozen; re-ordered after the camera programme; focus learned vs heuristics) | DECISION (patch in review; runs after the camera programme) | the 6-R88 recipe and selectors, new names; selection R111, validation V7w; ≈ 5.5 days |
| R131 | 2026-12-01 | env-v6 (6-R124), **[basket] [full knowledge] confirmation run of the seed-0 end model** (fresh, nearest + save-best + end) | VALID; **pre-set reading: REOPENS the retrain question → user decision** | end model lead −1.1 (6-R88) → −8.8 (two 6-R124 runs, −12.9 to −4.7); shift −7.7 (−14.0 to −1.3); runs agree (+1.7); save-best shift −4.6 (includes 0) |
| R130 | 2026-12-01 | env-v6 (6-R124), **[full knowledge] DIAGNOSTIC: what precedes the arm's oscillation** (798 onsets, the onset journal) | VALID (diagnostic) | onsets ≈ 1 per tree, 0.02 s (median) after a Gazebo spawn / delete: tree reset 41%, picked-fruit delete 25%; half at HOME; trigger = spawns / deletes in a full scene (R123: not in an empty one); contained by the safety net |
| R129 | 2026-12-01 | env-v6 (6-R124), **[direct] [full knowledge] re-run seed 1 + the fruit-to-fruit headline + fruit to fruit − basket in 6-R124** | VALID (2 seeds); retrain rule not triggered | headline (winners) 196.0, − nearest −1.1 (−9.2 to +7.3): NO GAIN; end −8.9 (worse); fruit to fruit − basket best vs best +30.2 (+20.6 to +39.4), +17.8% |
| R128 | 2026-11-30 | env-v6 (6-R124), **[direct] [full knowledge] re-run seed 0: rules + learned (6-R88 policies evaluated)** | VALID (seed 0 of 2); retrain rule not triggered | rules within noise of 6-R88; random −15.8 → −5.4 and save-best −18.4 → −9.8 vs nearest (the glitch removed); end −12.0 absolute; winner ties nearest |
| R127 | 2026-11-30 | env-v6 (6-R124), **[basket] [full knowledge] re-run seed 1 + the two-seed basket headline in 6-R124** | VALID (2 seeds); retrain rule not triggered for seed 1 | headline (R111 winners) 170.7, − nearest +3.3 (−1.7 to +8.2), − lam1.0 +1.6: NO GAIN (ties); end models −5.6 vs nearest (worse); start-state failures ≈ 0 |
| R126 | 2026-11-30 | env-v6 (6-R88 vs 6-R124), **[basket] [full knowledge] DIAGNOSTIC: is R125's retrain trigger evidence of an effect of the fix?** (four-run paired bootstrap, agri-ws-e1, reproduced) | VALID (diagnostic) | threshold mis-specified (two-run bound on a four-run quantity, half-width ≈ 7–8); opposite signs; nearest stable (+0.9); expected effect ≈ +0.2; end model −9.5 vs nearest in 6-R124 |
| R125 | 2026-11-29/30 | env-v6 (6-R124), **[basket] [full knowledge] re-run seed 0: rules + learned (6-R88 policies evaluated)** | VALID (seed 0 of 2); **retrain rule TRIGGERED (save-best, end) → user decision** | start-state failures 0–2 per arm (6-R88: up to 58); rules within noise of 6-R88; learned arms move −8.4 … +5.0 vs nearest (both directions) |
| R124 | 2026-11-29 | **6-R124 definition (both conditions): camera reverse-out after a firm contact (stop where it becomes firm, then map) + the settle safety net + the onset diagnostic; 6-R88 policies re-evaluated via --policies-from** (user decisions 2026-11-29; reviewed by agri-ws-e1) | DEFINITION (in force from 4b18f61) | every result from now on is 6-R124 (folder env6-R124/); full-knowledge headline re-run (chain_fk_r124) then the camera block |

### A. OLD ENVIRONMENT: env-v6, revision 6-R88 (2026-11-16 → 11-29). Quote a row only if it was not re-measured in 6-R124 (see THESIS_RESULTS §6d markers), labelled "(6-R88)". It has the start-state glitch (R121–R123); R119–R123 are the diagnostics that led to the fix.

| ID | measured | environment | use for the thesis | notes |
|---|---|---|---|---|
| R123 | 2026-11-29 | simulator harness (installed ef5c590), **[full knowledge] DIAGNOSTIC: does Gazebo spawn / delete make the held arm oscillate?** (arm at HOME; 100 single + 10 × 40 spawn/delete vs controls) | VALID (diagnostic); **hypothesis NOT confirmed** | 0 holding-error windows in every phase (max error 0.0001 rad); the trigger stays unknown; the safety net is the fix |
| R122 | 2026-11-29 | env-v6 (full-knowledge code of 6-R88, installed ef5c590), **[direct] [full knowledge] DIAGNOSTIC simulator run: why the start-state failures happen** (trees 9000–9008, nearest + save-best, rosbag + contacts) | VALID (diagnostic) | the simulated arm OSCILLATES while holding (up to 17.9 rad/s, 6.2 rad peak-to-peak; 6.6% of holding windows); no contact, no CPU starvation; trigger hypothesis: Gazebo spawn/delete disturbing the position interface |
| R121 | 2026-11-29 | env-v6 (6-R88), **[basket] + [direct] [full knowledge] start-state failures: their cost** (offline, all 6-R88 full-knowledge evaluations) | VALID (diagnostic); rule (1) FAIL, (2) PASS → **fix in both conditions + re-run the full-knowledge headline arms**; cause not identified | −2.8 / −4.5 fruit/h per failure; worst arm 3.6% / 3.7% of time; spread 5.4 / 7.2 within noise; simulator randomness, bursty; R109's tree 9008 is this glitch |
| R120 | 2026-11-29 | env-v6 (6-R119 + 6-R88), **[basket] + [direct] [camera] diagnostic: start state in collision after touch discovery** (MoveIt log + health counters) | VALID (diagnostic); **the first 6-R119 camera run was stopped**; a design decision for the user | 6-R88 camera rule-trees with instant plan failures 20% / 18% (full knowledge 5% / 3%); 6-R119 2 of the first 3 trees; R99 / R100 carry the effect |
| R119 | 2026-11-29 | **6-R119 definition (camera environment only): N11 hidden wood + N12 backed fruit + the unified contact rule; N8 green share, N9p camera pose oracle** (user decisions 2026-11-18 … 11-29; reviewed by agri-ws-e1) | DEFINITION (in force from ef5c590) | camera results from here on are 6-R119 (folder env6-R119/), never pooled with 6-R88 camera rows; full-knowledge path unchanged (offline check) |
| R118 | 2026-11-27 | env-v6 (6-R88), **[basket] + [direct] [full knowledge] V7w: the R111 winners on the validation trees (the headline learned sequencer)** (simulator, 4 models × 30 trees, rules reused) | VALID (validation, 2 seeds); **NO GAIN** in both cycles | headline (mean of the winners): basket 166.2, − nearest −0.3 (−6.2 to +5.0); fruit to fruit 198.6, − nearest −3.6 (−8.4 to +1.7), − tsp −4.7 (−12.6 to +3.7); same as the end models |
| R117 | 2026-11-26 | env-v6 (6-R88), **[direct] [full knowledge] selection-tree scoring (R111) of the learned sequencer, fruit to fruit** (simulator, 15 grid snapshots + save-best + end, seeds 0 + 1, + nearest, trees 9200–9229) | VALID (model selection); winners' validation numbers PENDING (V7w proposed) | winners s0@1000 (199.7, − nearest +1.2) and s1@3000 (193.8, −4.7); snapshot spread (SD 4.6 / 3.0) ≤ evaluation noise (≈ 5.9 / 6.5): the trees cannot separate them; 14 of 15 snapshots below nearest-first |
| R116 | 2026-11-26 | env-v6 (6-R88), **[basket] [full knowledge] selection-tree scoring (R111) of the learned sequencer, basket** (simulator, 10 grid snapshots + save-best + end, seeds 0 + 1, + nearest, trees 9200–9229) | VALID (model selection); winners' validation numbers PENDING (V7w proposed) | winners s0@3000 (165.5, − nearest +1.2) and s1@4000 (168.6, +4.3); snapshot spread (SD 3.0 / 2.4) < evaluation noise (≈ 4.1 / 6.3): the trees cannot separate them; every snapshot ties nearest-first |
| R115 | 2026-11-25 | env-v6 (6-R88), **[basket] + [direct] [full knowledge] R108 headroom check re-run with the TRUE noise** (offline, R114 replicates as the noise source) | VALID (diagnostic); supersedes R108's PROVISIONAL null | per-tree best rule − nearest: basket +12.1 vs null median +16.8 (95% +12.0 to +22.2), fruit to fruit +17.3 vs null median +21.5 (+15.8 to +27.9); observed below the null median in both; 97% / 92% of null draws ≥ observed: **no evidence of order headroom over nearest-first under full knowledge** |
| R114 | 2026-11-25 | env-v6 (6-R88), **[basket] + [direct] [full knowledge] nearest-first replicates: the true run-to-run noise floor** (simulator, nearest-first re-run unchanged on the same 30 validation trees, each cycle) | VALID (method) | replicate − original: basket +0.4 (−5.6 to +6.7), fruit to fruit −1.3 (−10.8 to +7.5); per-tree noise SD per run 13.3 / 16.0 fruit/h (R108 assumed ≈ 18.1 / 19.1); whole-run SD of fruit/h ≈ 2.2 / 3.3 |
| R113 | 2026-11-25 | env-v6 (6-R88), **[direct] [full knowledge] V6 + V7 fruit to fruit, seed 1, and the mean over seeds 0 + 1** (simulator, 3 saved models × 30 validation trees; rules' records reused) | VALID (validation, 2 seeds); **NO GAIN; the seed-1 end model is WORSE than nearest-first and tsp**; headline pending the selection-tree scoring (R111), END model quoted meanwhile | seed-1 end 192.9: − nearest **−9.3 (−17.4 to −1.3)**, − tsp **−10.3 (−16.8 to −3.7)**; save-best 197.2 and mid 197.6 n.s. vs nearest; extend rule STOP (P 0.08); **two-seed mean of the end models 196.8: − nearest −5.3 (−12.2 to +1.1), − tsp −6.4 (−11.8 to −0.7)** |
| R112 | 2026-11-24 | env-v6 (6-R88), **[basket] [full knowledge] V6 + V7 basket, seed 1, and the mean over seeds 0 + 1** (simulator, 3 saved models × 30 validation trees; rules' records reused) | VALID (validation, 2 seeds); **NO GAIN, seed 0's result repeats** (E6 rule met); headline pending the selection-tree scoring (R111), END model quoted meanwhile | seed-1 end model 169.5: − nearest +3.0 (−2.5 to +8.1), − lam1.0 −0.5 (−6.9 to +5.8); extend rule STOP (P 0.42); **mean of the end models over seeds 0 + 1: 167.5, − nearest +1.0 (−4.1 to +5.6), − lam1.0 −2.5 (−8.4 to +3.0)**; save-best mean − nearest +2.6 (−2.9 to +7.9) |
| R111 | 2026-11-23 | env-v6 (6-R88), **[basket] + [direct] [full knowledge] + [camera] decisions: headline model = selection-tree winner; camera sequencer gate pass mark; N12 thresholds from estimates** (no measurement) | DECISION (in force) | selection trees 9200–9229, snapshots every 1,000, best fruit/h wins (replaces the end-model rule); gate: train if ceiling > null 95th percentile, skip/shorten if < null median; N12 backed (wood behind, or a neighbour pushed into wood; one level) = always firm, PROVISIONAL (Q21d needs real fruit) |
| R110 | 2026-11-23 | env-v6 (6-R88), **[basket] + [direct] [full knowledge] sequencer choices keep changing through training** (offline, every seed-0 snapshot on the fixed V5 demonstration states; found by agri-ws-e1) | VALID (diagnostic) | agreement with nearest-first 0.99 → ≈ 0.6 by decision 2,000, then flat (basket 0.49–0.58, fruit to fruit 0.54–0.64 to 10,000); 16–28% of choices change between consecutive snapshots (every 250 decisions) and the rate never falls; save-best differs from the end model on 25% / 31% of states; fruit/h meanwhile flat: the learner leaves nearest-first but never settles, flipping between options of about equal worth (inference) |
| R109 | 2026-11-23 | env-v6 (6-R88), **[basket] + [direct] [full knowledge] method: the save-best checkpoint selects training noise** (offline, from the V6 training logs and R106 / R107; found by agri-ws-e1) | VALID (method finding); supports the 2026-11-23 headline rule (end model) | `hier_v9ifd` save-best = the model at ≈ decision 5,250 (best rolling mean of the last 100 training-episode rewards, 13.89; that mean ranges ≈ 9.6–13.2 across checks); it scores 183.7 vs 198.1 at 2,500 and 200.8 at 10,000; its gap to the end model, −17.0 (−39.2 to −0.4), sits on three trees (9008 −161, 9023 −74, 9025 −53 fruit/h), −2.1 without them (CORRECTED 2026-11-23: an earlier "checkpoints 250 decisions apart differ by ≈ 17" was wrong; the evaluated models are 2,500 / ≈ 5,250 / 10,000 decisions apart); no bug found (buffer saved with the model, sidecar survives resume, exploration 0.05 after --extend, resumes clean) |
| R108 | 2026-11-23 | env-v6 (6-R88), **[basket] + [direct] [full knowledge] high-level headroom check: the per-tree best rule's lead over nearest-first is no larger than noise alone gives** (offline; found by agri-ws-e1) | DIAGNOSTIC / PROVISIONAL | per-tree best of the non-random rules − nearest: basket +11.8 (+7.2 to +16.9), fruit to fruit +18.4 (+12.3 to +25.0); null of identical rules with per-run noise (SD ≈ 18–19 fruit/h per tree): +23.0 (+16.4 to +30.3) and +25.8 (+18.8 to +33.3); observed below the null in both cycles; the null is biased high, so: no evidence of order headroom, not proof of none |
| R107 | 2026-11-23 | env-v6 (6-R88), **[direct] [full knowledge] V6 + V7 fruit to fruit: the learned sequencer `hier_v9ifd` (seed 0, 10,000 decisions after the extend rule) vs every rule incl. tsp** (simulator, 3 saved models × 30 validation trees; rules' records reused from R98) | VALID (validation, one seed); **NO GAIN**; the save-best model is WORSE than the rules | save-best model 183.7: − nearest −18.4 (−42.0 to −0.3), − tsp −19.5 (−38.9 to −4.2), driven by a few trees (9008: 3 picks in 169 s); end model 200.8: − nearest −1.4 (−10.0 to +6.6), − tsp −2.5 (−10.7 to +5.1); mid 198.1 n.s.; all beat random only; learned − learned cycle lead +35.3 (end models); `eval_v6_direct_llv4d_ft/` |
| R106 | 2026-11-21 | env-v6 (6-R88), **[basket] [full knowledge] V6 + V7 basket: the learned sequencer `hier_v9if` (seed 0) vs every rule** (simulator, 3 saved models × 30 validation trees; the rules' records reused from R91) | VALID (validation, one seed); **NO GAIN by the plan's gain criterion** | selected model 168.7 fruit/h: − nearest-first +2.2 (−3.6 to +7.7), − lam1.0 (best rule) −1.3 (−7.0 to +4.2); mid snapshot 167.3, end 165.5, all n.s.; extend rule STOP (P(rising) 0.46); the learner leaves 3/30 trees early: 152 vs 157 picks in 78 vs 83 s per tree; `eval_v6/` |
| R105 | 2026-11-19 | env-v6 (6-R88), **[basket] + [direct] [full knowledge] V5 demonstrations + sequencer smokes** (simulator, 2 × 150 training trees; 2 × 60-decision smokes) | VALID (method: inputs to V6) | demos: 852 basket / 841 fruit-to-fruit nearest-first decisions; imitation pretraining agreement with nearest-first 0.57 → 0.99 (basket), 0.38 → 0.99 (fruit to fruit); all attempt 1, 0 tracebacks |
| R103 | 2026-11-19 | env-v6 (6-R88), **[oracle] [basket] + [direct] [full knowledge] N9 pose oracle** (simulator, pose level, 2 × 30 validation trees; eval-only bound) | VALID (validation); pre-set rule INCONCLUSIVE in both cycles; **user: closed under full knowledge, open under the camera (N9p)** | H = oracle − shortest: basket +3.4 (−6.6 to +13.4), fruit to fruit −0.1 (−4.9 to +5.1); per decision shortest = oracle's pose in 68% / 77% of contested decisions, extra stand-off time mean 0.23 / 0.20 s (median 0); fallback 20% / 15%; headroom ≈ 1–1.5 fruit/h (inference); code a1bfa23; `results_lowlevel_baselines.*` rows `oracle_pose[_direct]_v4env`, `analysis/n9_pose_oracle.txt` |
| R102 | 2026-11-19 | env-v6 (6-R88), **[direct] [full knowledge] S1 complete: all eight rules without the carry-down** (simulator, 6 more rules × 30 trees; not for training) | VALID (sensitivity); completes R96, qualifies its stuck-arm reading | every rule within −5.3 to +5.4 (n.s.); best vs best +2.3 (−8.1 to +12.5); ranking moves within noise; cycle lead +35.6 without vs +33.2 with; stuck-arm runs 6/240 vs 2/240 (p 0.14, n.s.); 77% vs 25% of in-place releases above 30 cm; **S1 closed, keep the carry-down**; `eval_v6_direct_llv4d_ft_nocarrydown_armseasiest-keystone-lam0.5-lam1.0-random-tsp/` |
| R101 | 2026-11-19 | env-v6 (6-R88), **[basket] [full knowledge] V1h: basket rules with the shortest-joint-move pose rule** (simulator, 7 rules × 30 trees) | VALID (validation) | best vs best +3.2 (−0.9 to +7.3) (R77: +1.7); six-rule mean +5.8 (+1.6 to +9.2, descriptive), −0.76 s per pick; lam0.5 +7.4, easiest +11.8 significant; start rejections 527 vs 136, stuck-arm runs 6 vs 2 of 210; cycle lead +30.0 vs the shortest basket; `eval_v6_poseshortest/` |
| R100 | 2026-11-19 | env-v6 (6-R88), **[direct] [camera] N7 switching analysis on V3** (offline) | VALID (pre-set rule) | NOT WORTH BUILDING: detected −2.5 (−8.6 to +2.4), leaves −2.9, leaves per detected −2.6, hidden-share bound −3.1; `analysis/switching_v3.txt` |
| R99 | 2026-11-19 | env-v6 (6-R88), **[direct] [camera] V3: the eight fruit-to-fruit rules under the camera; cycle comparison under the camera (vs V4)** (simulator, 8 rules × 30 trees) | VALID (validation) | best quickest 160.2; no rule beats nearest (151.3) measurably; **fruit to fruit − basket [camera] +18.9 (+3.5 to +33.9), +13%** (full knowledge +33.2; change −14.3, −31.8 to +3.1); camera cost −43.0 (−21%) fruit to fruit, −28.7 (−17%) basket; final look + escapes +1.6 s per pick; `eval_v6_perception_touch_direct_llv4d_ft/` |
| R98 | 2026-11-18 | env-v6 (6-R88), **[direct] [full knowledge] ρ-check fine-tune of `lowlevel_v4d` + V2 re-run with it + cycle comparison re-paired** (simulator: 1,000-primitive fine-tune, 8 rules × 30 validation trees) | VALID (validation) | fine-tuned selector 178.3 vs 180.8 at pose level (−2.6, n.s.); every rule within ±7.3 of V2 (n.s.); best rule tsp 203.2; random −15.8 vs nearest (order effect replicates); **ρ gap −2.0%: PASS**; settings printed (budget 73 s, ρ 203.2, cap 232 s, never), not written; **fruit to fruit − basket best vs best +33.2 (+24.0 to +41.6), +19.5%**; `eval_v6_direct_llv4d_ft/`, `supervise/train_ll4d_ft_s0/`, `rules_v6d_llft/` |
| R97 | 2026-11-18 | env-v6 (6-R88), **[basket] [camera] V4: the seven basket rules under the camera** (simulator, 7 rules × 30 validation trees; first env-v6 camera run) | VALID (validation) | lam0.5 141.3, nearest 140.8, random 139.5; quickest −11.2 (−23.3 to −0.9), lam1.0 −7.3 (−17.1 to −0.3), keystone −6.4 (−13.0 to −0.0) vs nearest; 59% of reachable picked (nearest); switching analysis NOT WORTH BUILDING; camera settings ρ 141.3, cap 265 s, never; `eval_v6_perception_touch/`, `supervise/rules_v6pt/` |
| R96 | 2026-11-18 | env-v6 (6-R88), **[direct] [full knowledge] S1 measured: nearest + quickest without the carry-down**, with the R90 and the fine-tuned selector (simulator, 2 × 2 rules × 30 trees; not for training) | VALID (sensitivity); supersedes R94; **stuck-arm reading qualified by R102** (6 vs 2 of 240, p 0.14) | gains −13.6 (−36.7 to +5.1), −0.9, −3.8, −5.0; on non-stuck trees all within ±3.1; stuck-arm trees 5/120 vs 4/480 (p 0.019); saved release time given back in the next approach; **escalation rule TRIGGERED** (other six rules, ≈ 4 h, user's go); the cycle conclusion does not depend on the drop rule; `eval_v6_direct[_llv4d_ft]_nocarrydown_armsnearest-quickest/` |
| R93 | 2026-11-18 | env-v6 (6-R88), **[basket] + [direct] [full knowledge] N2p: pose selectors vs random legal pose and shortest joint move** (simulator, 4 × 30 validation trees) | VALID (validation) | basket selector − random +1.9 (−4.1 to +7.4) (**6-R61 above 0 → class changed → V1h due, user's go**), − shortest +0.2; direct − random +5.0 (−2.7 to +12.2), − shortest −1.3 (classes unchanged → cite R78); fine-tuned − random +2.4, − shortest −3.9; `results_lowlevel_baselines.*` |
| R95 | 2026-11-17 | env-v6 (6-R88), **[basket] + [direct] [full knowledge] ρ check and trainer settings from V1 / V2** (offline: selector meta files, rules runs' printed settings) | VALID (pre-set rule) | basket: best rule 170.2 vs selector ρ 157.4 → gap 8.1% < 25%, PASS → settings into the trainer (budget 106 s, ρ 170.2, cap 399 s, leave never; applied by `chain_n4_r88.sh` after S1); **direct: 207.3 vs 165.0 → gap 25.6% > 25%, FAILS by 0.6 points** → pre-set rule asks for a 1,000-primitive selector fine-tune with ρ fixed at 207.3, then a re-run of V2; **user chose the fine-tune** ("agree with option 1, lets fine-tune"); V3 held |
| R92 | 2026-11-17 | env-v6 (6-R88), **[basket] [full knowledge] V1: the seven basket rules, and the cycle comparison [basket] vs [direct]** (simulator, 7 rules × 30 validation trees; paired with V2, R91) | VALID (validation) | nearest-first 166.6 fruit/h (6-R61 177.8: −11.3, −21.6 to −1.0); best rule lam1.0 170.0 (+3.5 vs nearest, n.s.); no order effect in the basket cycle (random −0.3); **fruit to fruit beats basket by +36.6 fruit/h (+27.8 to +44.8), +21.5%, best vs best** (6-R61 +41.3; change −4.7, −20.0 to +9.7, n.s.); nearest vs nearest +37.4 (+24.3 to +51.9); carry to the basket +0.37 s per pick; start rejections 136 (540), deposit failures 4 (11), one attempt; `env6-R88/eval_v6/`, `supervise/rules_v6/` |
| R94 | 2026-11-17 | env-v6 (6-R88), **[direct] [full knowledge] S1 offline estimate: the fruit-to-fruit rules without the carry-down** (offline, from V2's option logs; the S1 simulator run is queued) | **SUPERSEDED by R96** (measured: no gain) | every rule gains +5.7 to +7.2 fruit/h (0.55–0.59 s per pick removed, the same in every rule); ranking unchanged (quickest, nearest, tsp, …); direct time only, no knock-on effects; `env6-R88/analysis/s1_offline_estimate.py` |
| R91 | 2026-11-17 | env-v6 (6-R88), **[direct] [full knowledge] V2: the eight fruit-to-fruit rules** (simulator, 8 rules × 30 validation trees) | VALID (validation) | nearest-first 203.9 fruit/h (6-R61 211.6: −7.7, n.s.); best rule quickest 206.6 (6-R61 best lam1.0 222.7: −16.1, −30.0 to −2.8); **lam1.0's lead gone** (−2.1 vs nearest; 6-R61 +11.1); random −16.1 (−29.3 to −4.0), order effect replicates; picks 161 vs 191 (reachable 190 vs 221); **carry-down measured +0.57 s per pick** (estimate 1.4 s), ≈ −3% fruit/h; 24% of releases above 30 cm; failed escapes 14 (59), start rejections 187 (524), end stows failed 4 / 240; `env6-R88/eval_v6_direct/`, `supervise/rules_v6d/` |
| R90 | 2026-11-16 → 11-17 | env-v6 (6-R88), **[basket] + [direct] [full knowledge] N1: pose selectors v4 / v4d retrained** (simulator, 5,000 steps each, 30 validation trees) | VALID (validation) | basket 162.1 fruit/h (6-R61 170.2: −8.1, −12.5 to −4.0); direct 180.9 (189.6: −8.7, −16.5 to −0.8); through fewer reachable fruit (6.33 vs 7.37 per tree, −14%), not slower picks; plan success 96 → 99%; direct escapes failed 6.1% (was 10.4%); 23% of direct releases still above 30 cm; selected: basket early save, direct final; `env6-R88/results_lowlevel_v4[d].json`, `supervise/train_ll4[d]_s0/` |
| R89 | 2026-11-16 | env-v6 (6-R88), **[basket] + [direct] [full knowledge] N0s smokes with the gripper-aware checks** (simulator) | VALID (smoke); **pre-set N0 rule PASSED** | both clean; direct escapes 0 / 71 failed, stows 0 / 25 (6-R85: 38.8%, 17.4%); arm-vs-gripper contacts 0 (was ~340); carry-down on 91 of 108 releases (85 ok, 6 blocked), **34 releases (31%) still above 30 cm**; census-deadlocked fruit 17 / 19 per smoke (6-R79: 6 / 8); N1 started 14:40; `env6-R88/supervise/smoke_ll4[d]_r88/` |
| R86 | 2026-11-16 | env-v6 (6-R88), **[basket] + [direct] [full knowledge]: the stepped net (main + apron) vs a bare desk, census + plan-only** | VALID; reading confirmed by the user (net kept) | −3.0% reachable fruit (elbow-down approaches over the main net), plan success −0.7 (n.s.), home valid everywhere, apron notch not triggered; R76 rule fails as written but no drop-compliant height meets it; `env6-R88/net_floor_study_envnet.json` |

### A1. INTERMEDIATE REVISIONS 6-R79 and 6-R85 (2026-11-15 → 11-16): offline geometry and smokes only. Each row names its revision; the smokes are superseded by 6-R88 (the gripper-validity fix, R88); the geometry rows stand as design evidence.

| ID | measured | environment | use for the thesis | notes |
|---|---|---|---|---|
| R87 | 2026-11-15 | env-v6 (**6-R85**), **[basket] + [direct] [full knowledge] N0r smokes with the release rule and the stepped net** (simulator) | VALID (smoke); **pre-set N0 rule FAILED** (direct escapes 38.8%, stows 17.4%) | basket PASS; direct: carry-down on 67 / 90 releases, high drops 21; MoveIt contacts arm vs its OWN GRIPPER ×344, net / apron 0; likely cause: `_goal_config_valid` checks states without the attached gripper (so the descent, the census goals and the retreat never see it); not yet verified live; N1 not started; net check (R86) failed on a script bug; `env6-R85/supervise/` |
| R84 | 2026-11-15 | env-v6 (6-R79 geometry, offline), **[basket] + [direct] [full knowledge]: closing the net's near gap (posture check)** | VALID (offline) | a strip toward the base at net height hits 74–91% of postures (shoulder, upper arm); a low apron (MoveIt top 0.10 m) 3%; stepped net feasible, needs a sim check with the release design |
| R83 | 2026-11-15 | env-v6 (6-R79), **[basket] + [direct] [full knowledge] N0 smokes with the catch net** (simulator) | VALID (smoke); **pre-set N0 rule FAILED** (direct escape failures 15.4% ≥ 10%) | both ran clean (attempt 1, 0 tracebacks, 24 trees each); direct: 12 / 78 escapes failed, ALL in one burst on one tree (0 on the other 23); basket: one carry failure left the arm 1.7 rad off its path → 15 instant plan failures incl. 8 'start state in collision' (code −10); **not the net**: MoveIt's logs name the colliding bodies and the net is never one of them (basket: forearm vs its own gripper; direct: upper arm vs a fruit, the known stuck-arm pattern, also in 6-R61); `env6-R79/supervise/smoke_ll4[d]_r79/` |
| R82 | 2026-11-15 | env-v6 (6-R79 geometry, offline), **[basket] + [direct] [full knowledge] fall path, drop height and stems** | VALID (geometry); fall rule TRIGGERED (by net misses), stem rule not | fruit to fruit: falls blocked by wood / fruit 0.0–0.2%, but **23–26% of releases miss the net** (all on the robot side, y < 0.25 m; net edge at y 0.10 → 2.6%); drop to the net median 36–37 cm (10–90%: 19–54 cm); basket drop ~22 cm to the empty floor (corrected; first written 29 cm); stems cut by 0.6–0.9% of poses (rule 5%) → stems stay a number; `env6-R79/drop_and_stem_check.json` |
| R80 | 2026-11-15 | env-v6 (6-R79 geometry: offline, with the catch net; computed on 6-R61 code), **[basket] + [direct] [camera set-up, geometry]: V2b camera mount / park pose re-check with the corrected arm** | PROVISIONAL (geometry); **mount ADOPTED in 6-R79 (R81)** | first grid → (−0.90, 0.00, 0.07) +6.9; widened search (user: "the most encompassing view") → **(−0.985, +0.174, 0.15), tilt 30°, pan −65°: arm at park 53.6 → 63.5% (+9.9, +6.8 to +12.9)**, at home +7.2, arm in the canopy +5.0; 98% of the canopy in frame; net (real top 0.20 m) included; old mount fails the 0.20 m arm clearance; `env6-R61/v2b_camera_park_{recheck,extend}.{log,json}` |

### A2. PREVIOUS REVISION: env-v6, 6-R61 (2026-11-07 → 11-15). VALID for 6-R61; it differs from the current 6-R88 by the catch net + apron (R79, R85), the release rule (R85) and the gripper-validity fix (R88); at 6-R79 it differed only by the catch net (R76: no measurable cost in reachability or planning). Quote with its revision; the final thesis numbers are re-measured in 6-R79.

| ID | measured | environment | use for the thesis | notes |
|---|---|---|---|---|
| R78 | 2026-11-13/14 | env-v6 (6-R61), **[direct] [full knowledge]: V2h, the eight fruit-to-fruit rules with the shortest-joint-move pose rule instead of the learned selector** (new run; V2 = R70 untouched) | VALID | best vs best −1.4 (−16.3 to +11.4); every rule n.s. vs its V2 self; random −23.8 vs nearest (order effect replicates); lam1.0's V2 lead does not; start rejections 2.4× V2; `env6-R61/eval_v6_direct_poseshortest/` |
| R77 | 2026-11-13 | env-v6 (6-R61), **[basket] [full knowledge]: V1h, the seven basket rules with the shortest-joint-move pose rule instead of the learned selector** (new run; V1 = R69 untouched) | VALID | best vs best +1.7 (−4.1 to +7.1); every rule within ± 4.3 n.s. of its V1 self except keystone +21.0 (its V1 stuck-arm trees); still no rule beats nearest; `env6-R61/eval_v6_poseshortest/` |
| R76 | 2026-11-13 | env-v6 (6-R61), **[basket] + [direct] [full knowledge]: catch-net study (net box 0–25 cm in MoveIt, census + plan-only)** | VALID (measurement; net not adopted) | no reachable fruit lost up to 25 cm; plan success unchanged (within noise); arm kept above the net (≥ 3.3 cm centre-line); rule → 20 cm; `env6-R61/net_floor_study.json` |
| R75 | 2026-11-13 | env-v6 (6-R61), **[basket] + [direct] [full knowledge]: leaving rule "slower" (marginal value theorem) re-scored on V1/V2/V2c** (offline) | VALID | m = 1 never significantly hurts; rescues stuck rules (basket keystone +7.8, CI +0.2 to +16.4); best rules +0.0 / −0.5; m = 0.5 too strict |
| R74 | 2026-11-13 | env-v6 (6-R61), **[basket] + [direct] [full knowledge]: simulator noise floor and per-tree rule switching** (offline) | VALID | same rule twice: 20/26 trees identical, RMS 1.2 picks per tree; detectable 13–18 fruit/h (30 trees), 7–10 (90); feature-based switching ≈ 0 |
| R73 | 2026-11-13 | env-v6 (6-R61), **[direct] [full knowledge]: lowest arm point (catch-net height)** (FK of logged postures) | VALID (postures); PROVISIONAL (net height) | elbow down to 0.036 m above the desk; 11% of postures below 0.20 m over the tree; gripper tip ≥ 0.26 m |
| R72 | 2026-11-13 | env-v6 (6-R61), **[basket] + [direct] [full knowledge]: per-tree standard deviations of R63–R70** | VALID (descriptive) | per-tree fruit/h SD 22–57; paired SD vs nearest 19–51; cycle effect ≈ 1 paired SD |
| R71 | 2026-11-13 | env-v6 (6-R61), **V2c [direct] [full knowledge]: online leaving rules vs the offline reading** | VALID (validation trees; pre-set check passed) | no_fresh online 211.7 vs offline 210.1 (+0.7%), cap 107 s 221.9 vs 212.4 (+4.5%), both within 5% → offline leave columns accepted; re-run noise ≈ ± 10 fruit/h; `env6-R61/eval_v6_direct/`, `supervise/rules_v6d_leave/` |
| R70 | 2026-11-13 | env-v6 (6-R61), **V2 [direct] [full knowledge]: 8 fruit-to-fruit rules** | VALID (validation trees; test trees later) | best lam1.0 223.9 fruit/h (+11.6 vs nearest, n.s.); random −18.7; direct vs basket best rule +41.3 (+28.0 to +55.2); `env6-R61/eval_v6_direct/` |
| R69 | 2026-11-12 | env-v6 (6-R61), **V1 [basket] [full knowledge]: 7 sequencing rules** | VALID (validation trees; test trees later) | no rule beats nearest-first (177.9 fruit/h); best quickest 181.5 (+3.6, CI −3.9 to +11.8); `env6-R61/eval_v6/` |
| R68 | 2026-11-11 | env-v6 (6-R61), **L1-RQ1o [basket] [full knowledge]: the pose result under the lam1.0 order** | VALID (validation trees) | selector − random +8.2 (+1.4 to +15.2); selector − shortest −0.1 |
| R67 | 2026-11-11 | env-v6 (6-R61), **L1-RQ1h [basket] + [direct] [full knowledge]: pose selectors vs shortest joint move and fixed preference** | VALID (validation trees) | selector − best heuristic: basket +2.2 (−2.2 to +6.6), direct +4.2 (−5.3 to +14.6): a simple heuristic captures the gain |
| R66 | 2026-11-11 | env-v6 (6-R61), **L1-RQ1 [direct] [full knowledge]: pose selector `lowlevel_v4d` vs random legal pose** | VALID (validation trees) | +5.7 fruit/h (CI −1.4 to +13.4), not above 0: the mask does the work; R65 gate closed |
| R65 | 2026-11-10 | env-v6 (6-R61), **L1 [direct] [full knowledge] pose selector `lowlevel_v4d`** trained (5,000 primitives) | VALID (model + validation numbers); PROVISIONAL reading (vs random / heuristics pending: L1-RQ1, L1-RQ1h) | selected = the EARLY model (step 500, ε 0.70): 189.6 fruit/h (CI 179.0–200.1) vs the final model 175.9 (paired +13.7, CI +2.6 to +28.5); ρ 185.9; escape failures 10.4% (train + eval) |
| R64 | 2026-11-10 | env-v6 (6-R61), **L1-RQ1 [basket] [full knowledge]: pose selector `lowlevel_v4` vs random legal pose**, same 30 validation trees | VALID (validation trees; final number on the test trees with `--test` once frozen) | +10.9 fruit/h (+6.9%, paired 95% CI +2.7 to +11.5%); same picks (185 vs 188), 11.2 s less per tree; `env6-R61/results_lowlevel_baselines.*` |
| R63 | 2026-11-09 | env-v6 (6-R61), **L1 [basket] [full knowledge] pose selector `lowlevel_v4`** trained (5,000 primitives) | VALID (model; its value against random poses: R64) | 170.2 fruit/h (95% CI 161.5–179.0, 30 validation trees, τ 30 s); best ≡ final (170.1 vs 170.2); all 185 successful plans became picks; ρ frozen 158.0 fruit/h; `env6-R61/lowlevel_v4_lambda0.0_seed0_selected` |
| R61 | 2026-11-07 | env-v6, [direct] [full knowledge], first fruit-to-fruit pose-selector smoke (env6-R59) + code change | VALID (diagnosis + decision) | 23/88 escapes and 3/24 end stows to park failed; back-out along the executed approach trail added; ENV_REVISION 6-R61 |

### B. Method decisions and the environment definition in force (not measurements; illustrations inside them come from older environments)

| ID | measured | environment | use for the thesis | notes |
|---|---|---|---|---|
| R104 | 2026-11-19 | **[camera] pose-selector design before N5 (user decision, after the review of why the pose learner ties the shortest rule)** | DECISION (in force for N5; no environment revision) | (1) N9p is a gate before N5's training; (2) camera-trained selectors get 12 joint-travel inputs (`LL_TRAVEL_INPUT`, obs 52 / 40); (3) reward, learner and full-knowledge selectors unchanged, brushes a secondary metric until Q21d; patch `env6-R88/supervise/ll_travel_input.patch`, check `check_travel_input.py` |
| R88 | 2026-11-16 | **env-v6 revision 6-R88 definition: the state-validity check sees the attached gripper** (user decision, after R87 and a live test) | DEFINITION (in force) | `req.robot_state.is_diff = True` in `_goal_config_valid` and `_home_state_valid`; live test: 9 / 9 logged rejected postures valid without, 2 invalid with (gripper vs upper arm); census goals, deposit check, back-outs, retraces, stand-off and the carry-down now see the gripper; ENV_REVISION 6-R85 → 6-R88 |
| R85 | 2026-11-15 | **env-v6 revision 6-R85 definition: releasing the fruit** (user decisions) — padded catching surface, drop ≤ 30 cm in both cycles, with the justification; fruit to fruit carries the fruit down before release when needed; the stepped net (main net + low apron, R84); releases outside the catch area counted as lost | DEFINITION (in force from 6-R85; implementation in progress) | basket already compliant (≈ 2 cm above the rim, ≈ 22 cm drop to the empty floor, R82); ENV_REVISION 6-R79 → 6-R85; the 6-R79 artefacts (N0 smokes only) stay as the record |
| R79 | 2026-11-15 | **env-v6 revision 6-R79 definition: the catch net** (user decision) | DEFINITION (in force) | MoveIt box desk top → 0.25 m (real top 0.20 m + 0.05 m), x −0.75..0.75, y 0.25..1.25, both cycles; ENV_REVISION 6-R79; results folder `env6-R79/` |
| R81 | 2026-11-15 | **6-R79 definition completed (perception only): camera mount moved (R80) + Q20 contacts with detected fruit** (user decisions) | DEFINITION (in force) | both before any 6-R79 perception artefact, so no revision bump; full-knowledge runs unaffected (no camera in their scene) |
| R62 | 2026-11-07 | **code layout** (user decision: move the old scripts "if they yielded obsolete results") | VALID (verified implementation; offline checks) | 35 modules → `orange_rl/legacy/` (git mv), guarded by `ORANGE_RL_ALLOW_LEGACY=1`; planner benchmark defaults to the revision folder |
| R60 | 2026-11-07 | **results layout** (user request: never combine environment versions; new scripts and results clean) | VALID (verified implementation) | commit 2ba1745, tag env6-R59; all current outputs in experiment_results/env6-R59/ |
| R59 | 2026-11-07 | **provenance + drop cost** (user request: no old environments loaded; does a drop cost differently) | VALID (verified implementation; offline checks) | commit cc62e40; ENV_REVISION 6-R59 stamped on every reused artefact; no escape to park after a drop |
| R58 | 2026-11-07 | **audit follow-ups** (user agreed items 1–5 of R57) | VALID (verified implementation; offline checks) | commit fb8eebe; HL cap 60, IK-aware census deadlock counter, test-tree switch, v4 kept by fruit/h, 'dropped' outcome |
| R57 | 2026-11-07 | **audit before any env-v6 run** (time discount, lower→upper feedback, update schedule, class hierarchy) | VALID (code review + offline checks) | commit b5e0676; 2 bugs fixed (stale post-escape observation in the v4 trainer; forecast ignored the free skip); 5 items open for the user |
| R56 | 2026-11-05 | **env-v6 definition** (fruit clusters + gripper envelope) + offline geometry on sampled trees; learning_starts 0 for imitation (pinned) | VALID (definition + verified implementation); geometry numbers PROVISIONAL (cluster share, finger slabs to be measured) | commit d33be3b; fruit fully blocked by other fruit 0.23 → 1.25 per tree; no deadlocks |
| R55 | 2026-11-05 | **method decision** (high-level training recipe) + tree-realism notes | VALID (decision + verified implementation) | commit 561bffd; replay ratio 4, target sync 100, 5,000 decisions, pre-set extend rule to 10,000 |
| R54 | 2026-11-05 | **method decision** (low level retrained, v4) + two evaluation bugs fixed; offline checks only | VALID (decision + verified implementation; v4 not trained yet) | commit dc1b682; one currency at both levels; one pose selector per cycle design; V1/V2 wait for v4 |
| R53 | 2026-11-05 | **method decision** (sequencer input) + indicative measurement from the invalid env-v6 basket run's option logs | VALID (decision + verified implementation); measurement INDICATIVE (R50 run) | commit f41e8a9; the pose selector's forecast per fruit feeds the sequencer; failed low-level attempts cost < 1% of tree time |
| R52 | 2026-11-05 | **method decisions** (stop-and-go assumption, τ sweep, matched tuning, leaving rules, end-of-tree stow) + offline re-analysis of env-v5 [basket]/[direct] records | VALID (decisions + verified implementation); env-v5 numbers ILLUSTRATIVE (10% speed, in-sample T*, no decision log) | commit d638b35; fair comparison of rules and learner over τ 0–180 s |
| R51 | 2026-11-05 | **method decision** (all conditions, env-v6 on); offline checks only | VALID (decision + verified implementation; no harvesting result yet) | primary metric = fruit per hour at the best leaving rule (clearance beside it); learner = average reward with a LEAVE action, replacing the γ discount; commit 6ce2256 |
| R46 | 2026-11-04 | **env-v6 defined** (65 mm fruit), offline geometry only | VALID (definition) | ORANGE_RADIUS 0.04 → 0.0325, versioned names; tree statistics at 65 vs 80 mm; every env-v6 result is re-measured (ROBUSTNESS_PLAN, env-v6 re-baseline) |

---
---

### C. OLD ENVIRONMENTS: env-v1 … env-v5 and env-v6 before revision 6-R61. Record only: do not quote as current results.

| ID | measured | environment | use for the thesis | notes |
|---|---|---|---|---|
| R50 | 2026-11-05 | env-v6 first basket rules run (rules_v6), INVALID; offline geometry | INVALID run + VALID diagnosis | fruit spacing 7.5 cm < corridor fruit term 8.25 cm deadlocked fruit pairs; fixed (FRUIT_MIN_SEP = WRIST_RADIUS + ORANGE_RADIUS); outputs moved to `*_INVALID_minsep` |
| R49 | 2026-11-04 | geometry, corrected arm model (camera model, env-v6 radius) | PROVISIONAL | the parked arm's upper-arm tube hides 11–16% of visible fruit (re-run after R50); earlier perception results and the camera-mount study assumed ~0% |
| R48 | 2026-11-04 | [basket] + [direct] env-v5 rules, offline re-analysis (10% speed time model) | VALID (illustrative for env-v6) | fruit per hour vs travel time between trees; throughput-optimal dwell ≈ 94% clearance; direct − basket +19 to +42 /h; lam1.0 tie |
| R47 | 2026-11-04 | [basket] + [direct] env-v5 rules, offline re-analysis | VALID | rule ranking unchanged for discount half-lives 30–300 s; time after the last pick 0% basket, 14–19% direct |
| R45 | 2026-11-04 | [direct] geometry (camera model + direct demo postures) | SUPERSEDED (numbers) by R49 | arm hides ~19% of visible fruit after a direct pick; a retrace leaves 14%; only moving toward park clears it |
| R44 | 2026-11-04 | env-v1 planner benchmark (2026-10-05), offline re-analysis | VALID (env-v1 geometry; the planner question does not depend on it) | per-problem planner choice and repeat consistency; `planner_benchmark_20261005_1643_direct.csv` |
| R43 | 2026-11-04 | [basket] + [direct] env-v5, full knowledge, offline re-analysis | VALID | budget sensitivity + area under the clearance curve; lam1.0's direct advantage is specific to the 161 s budget (threshold-free +1.6, tied) |
| R42 | 2026-11-04 | [basket] + [direct] env-v5, full knowledge, offline re-analysis | VALID | training objective (time-discounted picks) vs evaluation metric (clearance within budget) per arm, from logged pick times of R28/R39/R40/R41 |
| R41 | 2026-11-03 | **[direct]** env-v5, full knowledge | VALID (one seed) | v8ifd (imitation start + free fine-tuning, fruit to fruit) vs the R40 rules; `experiment_results/eval_v5_direct/`, `supervise/train_v8ifd_s0/`, `supervise/eval_v8ifd_s0/` |
| R40 | 2026-11-02 | **[direct]** env-v5, full knowledge | VALID (one run per rule) | fruit-to-fruit rules (8 incl. tsp) on the validation trees, budget 161 s, basket comparison; `experiment_results/eval_v5_direct/`, `supervise/rules_v5d/` |
| R39 | 2026-11-01 | env-v5, full knowledge (training) + offline | VALID (one seed) | v8if (imitation start, NO margin in fine-tuning): agreement curve + training metrics vs v8i; `supervise/train_v8if_s0/`, `tb_hier_v8if/` |
| R38 | 2026-10-31 | offline (saved models + demo states) | VALID (diagnostic) | learned sequencers' agreement with nearest-first; order headroom from R28/R34 |
| R37 | 2026-10-28 | env-v5 + perception (no truth leak) | VALID (one seed) | v8ip seed 0 on validation trees vs the R34 rules; `experiment_results/eval_v5_perception/`, `supervise/eval_v8ip_s0/` |
| R36 | 2026-10-28 | env-v5 + perception (no truth leak) | VALID (training diagnostics, one seed) | v8ip seed 0 training; `tb_hier_v8ip/`, `supervise/train_v8ip_s0/` |
| R35 | 2026-10-27 | env-v5 + perception (no truth leak) | VALID (demonstration data) | nearest-first demonstrations on 150 training trees; `experiment_results/demos_nearest_v8p.npz`, `supervise/demos_v8p/` |
| R34 | 2026-10-27 | env-v5 + perception (no truth leak) | VALID | 7 rules under perception; `experiment_results/eval_v5_perception/` |
| R33 | 2026-10-26 | env-v5 + perception (WITH truth leak) | SUPERSEDED (diagnostic) | 6 of 7 rules under perception; `experiment_results/eval_v5_perception_truthleak/` |
| R32 | 2026-10-25 | geometry | PROVISIONAL (sim foliage, nominal FOV) | camera mount refinement (tilt + pan) for the desk-top tree; `experiment_results/camera_mount_refine.log` |
| R31 | 2026-10-25 | geometry | PROVISIONAL (sim foliage, nominal FOV) | camera on the robot's y-axis, tilt only; `experiment_results/camera_axis_study.log` |
| R30 | 2026-10-25 | env-v5 | VALID (one seed) | v8i seed 0 on validation trees vs env-v5 rules; `experiment_results/eval_v5/` |
| R29 | 2026-10-25 | env-v5 | VALID (training diagnostics, one seed) | v8i seed 0 training; `tb_hier_v8i/`, `supervise/train_v8i_s0/` |
| R28 | 2026-10-23 | env-v5 (validated retreat) | VALID | rules on validation trees; `experiment_results/eval_v5/` |
| R27 | 2026-10-23 | env-v5 attempt 1 (unchecked retreat) | INVALID ENVIRONMENT (diagnostic) | nearest-first, 13 trees; `experiment_results/eval_v5_discarded_2026-10-23/` |
| R26 | 2026-10-22 | env-v4 | VALID (one seed each) | v7i/v7 vs nearest; `experiment_results/eval_v4/` |
| **R24** | **2026-10-19** | **env-v4 (final)** | **CURRENT: the rules baseline for all v7 comparisons** | `experiment_results/eval_v4/` |
| R23 | 2026-10-19 | env-v3 (census only) | CURRENT | wood margin cost; `experiment_results/wood_margin_study.json` |
| **R22** | **2026-10-18/19** | **env-v3** | **CURRENT** | rules, v5, v6r re-measured; files in `experiment_results/eval_v3/` |
| R21 | 2026-10-18 | env-v3 | CURRENT (diagnostic) | Gazebo contact |
| R20 | 2026-10-18 | env-v1 → v3 | CURRENT (diagnostic) | the lateral bug |
| R19 | 2026-10-17 | env-v1 | OBSOLETE | superseded by R22 |
| R18 | 2026-10-15 | geometry | PROVISIONAL | camera mount decision |
| R17 | 2026-10-14 | env-v1 | OBSOLETE | superseded by R22 |
| R16 | 2026-10-13 | geometry | PROVISIONAL | foliage not calibrated |
| R15 | 2026-10-13 | geometry | PROVISIONAL | old camera mount |
| R14 | 2026-10-12/13 | env-v1 | OBSOLETE | superseded by R22 |
| R13 | 2026-10-12 | env-v1 | OBSOLETE | cause found in R20 |
| R12 | 2026-10-12 | geometry | CURRENT | — |
| R11 | 2026-10-05 | env-v1, MoveIt | RE-MEASURE | planner settings |
| R10 | 2026-10-12 | geometry | CURRENT | — |
| R9 | 2026-10-11 | env-v1 | diagnostic only (fixed bug) | — |
| R8 | 2026-10-12 | env-v1, MoveIt IK | diagnostic only | — |
| R7 | 2026-10-12 | geometry (tree generator) | CURRENT | — |
| R6 | 2026-10-11/12 | env-v1, MoveIt | RE-MEASURE | — |
| R5 | 2026-10-11/12 | env-v1, MoveIt | RE-MEASURE | — |
| R4 | 2026-10-11/12 | env-v1, MoveIt | RE-MEASURE | — |
| R3 | 2026-10-12 | env-v1, training curve | RE-MEASURE | — |
| R2 | 2026-10-12 | env-v1, MoveIt | RE-MEASURE | — |
| R1 | 2026-10-11/12 | env-v1, MoveIt | RE-MEASURE before quoting | low-level pose selection |

**Rule from now on:** every entry states its measurement date, environment version, result folder and code commit. Each evaluation writes to its own folder (`experiment_results/eval_v<N>[_perception|_smoke]/`), never over an older one.

## Summary table

### A00. CAMERA REVISION 6-R137 (from 2026-12-04; full knowledge = 6-R124)

| ID | Result | Status |
|---|---|---|
| R146 | **[C1] Basket order rules under the contact-aware objective (6-R137 [camera], 60 trees, shortest poses): no rule differs from nearest-first in fruit/h (142.7) or marketable fruit/h (118.9); contact damage costs ≈ 18–24 fruit/h in every rule; the order learner's ρ = lam1.0's marketable 124.8.** | VALID (validation) |
| R145 | **Fruit knocked off by contacts (offline estimate, 6-R137 [camera]): about 0–1.3 per 100 picks at the central assumptions; only firm unbacked contacts can knock fruit off; the range (0 up to ≈ 13–21) is set by the stem's lateral stiffness and the arm's stopping overshoot, both unmeasured, so the rig should measure them.** Descriptive; arms not compared. | VALID as an estimate |
| R144 | **Contact rescoring in 6-R137 [camera] (offline; rule frozen first): GO in both cycles (U_mid = shortest's contact cost + time headroom = 24.5 basket, 20.1 fruit to fruit ≥ 10; corrected v2, carry double count removed). No existing arm avoids contacts at no time cost; marketable fruit/h does not separate the arms; the pose lever is approach wood, the order lever is firm fruit contacts (fruit to fruit). Weights are guesses.** | VALID (method) |
| R143 | **Definition: the [wrist camera] condition (6-R137 / W1) = the camera environment + a D435i on wrist 3, parallel to the gripper, looking along every move at 5 Hz; camera body attached in MoveIt; separate runner; never pooled.** Smokes PASS. | DEFINITION |
| R142 | **[camera] N5 / L1p in 6-R137 (60 trees, nearest-first): the pose selector TRAINED under the camera (hidden-corridor + joint-travel inputs, seed 0, END model named in advance) does not beat the best other arm in either cycle. Basket: C 145.1 vs shortest 141.1, +4.1 (−2.1 to +10.2); C beats random (+7.8, +1.3 to +13.8) and matches the [oracle] (+0.5). Fruit to fruit: C 155.8 vs shortest 165.2, −9.3 (−20.3 to +0.9). By the pre-set rule the low level becomes SHORTEST in both cycles; no follow-ups (seed 1, controls) run.** | VALID (validation; PROVISIONAL thresholds) |
| R140 | **[camera] pose level in 6-R137 (60 trees, nearest-first; the reference for N5): the full-knowledge-trained selector is no better than the shortest-move rule in either cycle, and WORSE in fruit to fruit: selector − shortest −11.1 (−22.0 to −0.7); basket −2.6 (−8.9 to +3.6), n.s. Shortest beats random in fruit to fruit (+16.5, +5.5 to +27.6). No measurable ceiling (oracle − shortest +3.6 / +5.0, n.s.). Borderline, and the 6-R124 preview (R139) showed +0.8, n.s.** | VALID (validation; PROVISIONAL thresholds) |
| R137 | **Definition: 6-R137 = 6-R124 + the step away from a mapped fruit (camera only).** After every change of the fruit map, if MoveIt finds the arm in collision with mapped fruit, tool0 steps 2 / 4 / 6 cm straight away (only those fruit exempt; the end fully valid; wood never exempt; joint guard 0.35 rad; time charged). Live proof: tried on tree 9054 in both cycles (it fails there, as predicted). The apply excused a real failure of check_validity_gripper (the new validity request sets is_diff, so the substance holds; the check is to be fixed). | DEFINITION |

### A0. NEW (FIXED) ENVIRONMENT (env-v6, revision 6-R124, from 2026-11-29)

| ID | Result | Status |
|---|---|---|
| R141 | **Order headroom through TRAVEL (offline, 6-R124): the best possible picking order saves at most ≈ +3.4 fruit/h (+0.9 to +6.5) over nearest-first in fruit to fruit under full knowledge, 0 in the basket (by construction), +0.1 under the camera; every value below the smallest difference the runs can detect (≈ 8 at 30 trees).** A retrain cannot produce a detectable win through travel alone; reachability, failures, LEAVE timing and (camera) what each pick reveals are NOT covered. | VALID (method) |
| R139 | **[camera] pose level in 6-R124 (60 trees, nearest-first; a PREVIEW, re-run in 6-R137): the learned selector (full-knowledge-trained, 6-R88) does not beat the simple rules. Selector − shortest: basket −4.7 (−11.1 to +1.9), fruit to fruit +0.8 (−10.4 to +11.7); selector − random +0.6 / +5.4, all n.s. No measurable ceiling: oracle − shortest +1.5 (−5.7 to +8.7) basket, +10.6 (−0.0 to +20.8) fruit to fruit. Where poses differ, shortest picks the oracle's pose 54% / 69% of the time, the selector 28% / 27%.** | VALID (validation; PROVISIONAL thresholds); preview |
| R138 | **[direct] [camera] noise floor in 6-R124: nearest-first re-run unchanged on the same 60 trees: −1.9 (−10.8 to +7.3); per-tree SD 22.1 per run.** A fruit-to-fruit camera lead within about ±9 fruit/h is within run-to-run noise. | VALID (method) |
| R136 | **[basket] [camera] noise floor in 6-R124: the same rule (nearest-first) re-run unchanged on the same 60 trees differs by −2.5 (−8.2 to +3.0) fruit/h; per-tree noise SD 16.3 per run; 27 of 60 trees pick a different number of fruit.** A camera lead within about ±5.6 fruit/h (basket, 60 trees) is within run-to-run noise. | VALID (method) |
| R135 | **[direct] [camera] V3 in 6-R124 (60 trees): nearest-first 158.5 fruit/h; no deterministic rule differs from nearest (best lam0.5 163.3, +4.7, −6.2 to +15.0). Random −11.5 (−21.8 to −0.7) is NOT robust: without tree 9006 (random's arm stuck after a contact) −10.5 (−20.9 to +0.2). The thesis comparison under the camera: fruit to fruit − basket best vs best +19.1 (+9.2 to +28.9), +13%; every deterministic rule positive. The camera narrows the cycle lead by −13.4 (−31.4 to +3.2) best vs best, n.s.** The camera costs fruit to fruit 16–25% against full knowledge. | VALID (validation; contact thresholds PROVISIONAL) |
| R134 | **[basket] [camera] V4 in 6-R124 (60 trees 9000–9059): nearest-first 139.8 fruit/h; no order rule differs measurably from nearest (best lam1.0 144.2, +4.4, −1.7 to +10.3; random +0.1). The camera costs 12–19% against [full knowledge] in 6-R124 (nearest −25.4, −39.1 to −12.1, trees 9000–9029), about one pick fewer per tree.** Most reverse-out stops are hidden wood (47 of 70 for nearest); every reverse succeeded. Start-state failures 2–11 per rule, clustered on a few trees, with 0 oscillation onsets: flagged. | VALID (validation; contact thresholds PROVISIONAL) |
| R133 | **[basket] + [direct] [full knowledge] In 6-R124 no order rule differs measurably from nearest-first in either cycle, random included: fruit to fruit random − nearest −5.4 (−13.3 to +3.7), where 6-R88 had −16.1 (−29.3 to −4.0).** The 6-R88 "order matters under fruit to fruit" result does not survive the fix; the glitch had hit random hardest (44 → 0 start-state failures). | VALID (validation) |
| R132 | **Decision: the full-knowledge sequencers are retrained in 6-R124 (after the whole camera programme) with the 6-R88 recipe and the 6-R88 selectors frozen, as `hier_v10if` / `hier_v10ifd`; the 6-R88-trained models stay as the earlier record. Write-up focus: learned vs heuristics.** ≈ 5.5 days. | DECISION (confirmed; waits for the camera programme) |
| R131 | **[basket] [full knowledge] The confirmation run reproduces the basket seed-0 end model's drop in 6-R124: lead over nearest −1.1 → −8.8 (two runs, −12.9 to −4.7), shift −7.7 (−14.0 to −1.3).** By the pre-set reading the retrain question reopens; the headline winners and the other end models are not affected beyond noise. | VALID |
| R130 | **[full knowledge] The simulated arm's oscillation starts about 0.02 s after Gazebo spawns or deletes models in a full scene: at the tree reset (41%) and when a picked fruit is removed (25%), half of the time with the arm at home.** Isolated spheres in an empty world do not trigger it (R123); the safety net contains it. | VALID (diagnostic) |
| R129 | **[direct] [full knowledge] In 6-R124 every full-knowledge conclusion stands: the fruit-to-fruit headline (R111 winners) 196.0 fruit/h, − nearest −1.1 (no gain), end models worse (−8.9); fruit to fruit beats basket by +30.2 fruit/h (+20.6 to +39.4), +17.8% (best vs best).** | VALID (2 seeds) |
| R128 | **[direct] [full knowledge] In 6-R124 the fruit-to-fruit rules sit within noise of 6-R88, and the arms the glitch hit hardest recover (random −15.8 → −5.4, save-best −18.4 → −9.8 vs nearest); the R111 winner still ties nearest.** Seed 0 of 2. | VALID |
| R127 | **[basket] [full knowledge] In 6-R124 the basket headline learned sequencer (R111 winners, 2 seeds) still ties the rules: 170.7 fruit/h, − nearest +3.3 (−1.7 to +8.2), − lam1.0 +1.6 (−3.9 to +6.8). Seed 1's learned arms sit within noise of 6-R88; the end models are below nearest (−5.6).** | VALID (2 seeds) |
| R126 | **[basket] [full knowledge] R125's retrain trigger is a mis-specified threshold (6.2 = a two-run noise bound applied to a four-run shift with ≈ 7–8 noise); the shifts have opposite signs, nearest-first did not move, and the fix should shift the leads by only ≈ +0.2.** Not evidence of an effect of the fix; the user decides. | VALID (diagnostic) |
| R125 | **[basket] [full knowledge] In 6-R124 the safety net removes the start-state failures (0–2 per arm vs up to 58) and the rules stay within noise of 6-R88; the learned arms shift by up to 8 fruit/h in both directions (save-best −6.5, end −8.4, the R111 winner +5.0 relative to nearest), tripping the pre-set retrain rule for two of three.** User decision pending. | VALID (seed 0 of 2) |
| R124 | **6-R124 (both conditions): after a firm contact the camera env stops the arm where the contact becomes firm, reverses out, then maps the object; in both conditions the simulated arm must be still before every move (wall time only); an onset diagnostic records any oscillation.** 6-R88 policies are re-evaluated, not retrained. | DEFINITION |

### A. OLD ENVIRONMENT (env-v6, revision 6-R88, 2026-11-16 → 11-29; before the fix)

| ID | Result | Status |
|---|---|---|
| R123 | **[full knowledge] Spawning and deleting fruit-like models in Gazebo does not disturb the held arm (0 holding-error windows in 925 test windows vs 0 in 240 control windows).** R122's trigger hypothesis is rejected; the cause stays unknown; the safety net (wait until still) is the fix. | VALID (diagnostic) |
| R122 | **[direct] [full knowledge] The start-state failures are a simulator artefact: the simulated arm oscillates while holding still (all 18 deviation events, 0.16–17.9 rad/s, 3–5 s after a finished move), with no contact and the real-time factor at 1.00.** Suspected trigger: Gazebo deleting / spawning models (the picked fruit, the tree reset). | VALID (diagnostic) |
| R121 | **[basket] + [direct] [full knowledge] Start-state failures (the arm "in collision" or off its trajectory start, then instant plan failures) cost about 3 / 4.5 fruit/h per failure, up to 3.6% / 3.7% of an arm's time; random, not policy; nearest-first is barely hit.** By the pre-set rule: fix in both conditions, re-run the full-knowledge headline arms. Cause not identified (contact in Gazebo vs settling). R109's save-best gap is this glitch. | VALID (diagnostic) |
| R120 | **[camera] After a contact the touched fruit or wood enters MoveIt's scene with the arm still against it, so the next plans fail ("start state in collision"); in the basket cycle nothing moves the arm away.** 20% / 18% of the 6-R88 camera rule-trees were hit (R99 carries it); 2 of the first 3 6-R119 trees. First 6-R119 camera run stopped. | VALID (diagnostic) |
| R119 | **6-R119, camera environment: the planner knows only the wood the camera has seen or the arm has touched (N11); a fruit with wood behind it is a firm contact (N12, estimates); the gripper is scored with its real box, the arm behind it with the 5 cm proxy, the held fruit on the carry, on every motion (unified rule).** N8 green share recorded; N9p oracle available. Full knowledge unchanged. | DEFINITION |
| R118 | **[basket] + [direct] [full knowledge] The headline learned sequencer (R111 winners, validation trees) does not beat the rules: basket 166.2 fruit/h, − nearest-first −0.3 (−6.2 to +5.0); fruit to fruit 198.6, − nearest-first −3.6 (−8.4 to +1.7), − tsp −4.7 (−12.6 to +3.7).** NO GAIN in both cycles; about the same as the end models. Closes the full-knowledge V5–V7 comparison (2 seeds). | VALID (validation, 2 seeds) |
| R117 | **[direct] [full knowledge] R111 selection picks s0@1000 and s1@3000 in fruit to fruit, but the snapshots' scores on the 30 selection trees spread no more than evaluation noise: the pick is a draw among equals.** On this fresh tree set 14 of 15 snapshots score below nearest-first (grid means −6.0 / −9.5), repeating R107 / R113. Winners' validation numbers pending (V7w). | VALID (model selection) |
| R116 | **[basket] [full knowledge] R111 selection picks s0@3000 and s1@4000 in the basket, but the snapshots' scores on the 30 selection trees spread less than evaluation noise: the pick is a draw among equals.** Every snapshot ties nearest-first (−5.6 to +4.3, all n.s.), repeating R106 / R112. Winners' validation numbers pending (V7w). | VALID (model selection) |
| R115 | **[basket] + [direct] [full knowledge] With the true run-to-run noise, the per-tree best rule still beats nearest-first by less than identical noisy rules would (basket +12.1 vs +16.8, fruit to fruit +17.3 vs +21.5, null medians).** No evidence of order headroom under full knowledge; R108's reading holds on the better noise estimate. | VALID (diagnostic) |
| R114 | **[basket] + [direct] [full knowledge] Re-running nearest-first unchanged on the same trees changes fruit/h by +0.4 (−5.6 to +6.7) in the basket and −1.3 (−10.8 to +7.5) in fruit to fruit: a tie between two arms can be up to about ±6 / ±10 fruit/h of pure run-to-run noise on 30 trees.** Per-tree noise 13.3 / 16.0 fruit/h per run, smaller than R108 assumed (re-checked in R115). | VALID (method) |
| R113 | **[direct] [full knowledge] Seed 1 in fruit to fruit: no learned model beats any rule except random, and the end model is worse than nearest-first, −9.3 (−17.4 to −1.3), and tsp, −10.3 (−16.8 to −3.7). End models averaged over two seeds: 196.8 fruit/h, − nearest −5.3 (−12.2 to +1.1), − tsp −6.4 (−11.8 to −0.7).** Seed 1's save-best and mid models tie the rules. Training curve noisy, no rise (extend rule STOP, P 0.08). Headline model pending the selection-tree scoring (R111). | VALID (validation, 2 seeds) |
| R112 | **[basket] [full knowledge] Seed 1 repeats seed 0 in the basket: no learned model beats nearest-first or lam1.0. End models averaged over the two seeds: 167.5 fruit/h, − nearest +1.0 (−4.1 to +5.6), − lam1.0 −2.5 (−8.4 to +3.0).** Seed 1's end model 169.5 (− nearest +3.0, −2.5 to +8.1); it beats only easiest and keystone, like seed 0. Training curve flat, extend rule STOP. Headline model pending the selection-tree scoring (R111). | VALID (validation, 2 seeds) |
| R111 | **Decisions: the headline learned model is the snapshot scoring best on 30 separate selection trees; the camera sequencer trains only if the camera rules show headroom beyond noise; the backed-fruit rule (N12) uses estimated thresholds until a real-fruit test.** | DECISION |
| R110 | **[basket] + [direct] [full knowledge] The learned sequencer drifts away from nearest-first (agreement ≈ 0.6 after 2,000 decisions) but never settles: about one choice in five changes between snapshots 250 decisions apart, up to 10,000 decisions, while fruit/h stays flat.** Fits R108: the options it flips between are worth about the same. Measured on nearest-first's states, so it describes the policy, not its fruit/h. | VALID (diagnostic) |
| R109 | **[basket] + [direct] [full knowledge] Method: the save-best checkpoint picks the luckiest stretch of training, not the best policy.** In fruit to fruit it is the model at ≈ decision 5,250 (183.7 fruit/h on validation) against 198.1 at 2,500 and 200.8 at 10,000; the gap sits on three trees with one failure (it keeps retrying fruit that will not plan), −2.1 without them. No code fault found. Basis for the end-model headline rule. | VALID (method) |
| R108 | **[basket] + [direct] [full knowledge] High-level headroom check (offline): even choosing the best rule tree by tree, after seeing the outcomes, beats nearest-first by no more than noise alone would (basket +11.8 vs null +23.0; fruit to fruit +18.4 vs null +25.8).** No evidence that the order holds headroom a learner could find under full knowledge; not proof of none (the null is biased high). | DIAGNOSTIC / PROVISIONAL |
| R107 | **[direct] [full knowledge] V7 fruit to fruit, the main comparison: no learned model beats any rule, and the model chosen by training reward (save-best) is significantly worse than nearest-first, −18.4 (−42.0 to −0.3), and than tsp, −19.5 (−38.9 to −4.2).** The end-of-training model (10,000 decisions) ties: − nearest −1.4 (−10.0 to +6.6), − tsp −2.5 (−10.7 to +5.1); only random is beaten (+14.4). The save-best model's deficit sits on a few trees where it keeps attempting fruit that fail to plan (9008: 3 picks and 9 failed plans in 169 s vs nearest 7 picks in 83 s); it leaves 9/30 trees early. The extend rule fired at 5,000 (P 0.81) but the extension's curve is flat (P(rising) 0.41 at 10,000). With learned sequencers in both cycles, fruit to fruit still beats basket by +35.3 (+25.9 to +45.6) (end models). | VALID (validation, seed 0) |
| R106 | **[basket] [full knowledge] V7 basket, the main comparison: the learned sequencer ties the rules. Selected model 168.7 fruit/h, − nearest-first +2.2 (−3.6 to +7.7), − the best rule lam1.0 −1.3 (−7.0 to +4.2); mid snapshot and end model also n.s.** Training curve flat (156.5–163.7 per 500 decisions), extend rule STOP. The learner picks fewer fruit but leaves trees sooner (it uses LEAVE on 3/30 trees), so its edge over nearest shrinks as travel time grows (+6.9 at τ 0, −0.9 at τ 180, all n.s.). One seed; seed 1 queued. | VALID (validation, seed 0) |
| R105 | **[basket] + [direct] [full knowledge] V5 demonstrations (852 / 841 nearest-first decisions on 150 training trees) and both sequencer smokes ran clean;** imitation pretraining reaches 0.99 agreement with nearest-first in both cycles. | VALID (method) |
| R103 | **[oracle] [basket] + [direct] [full knowledge] N9 pose oracle (plans every legal pose, executes the cheapest stand-off move; a bound): H = oracle − shortest joint move +3.4 (−6.6 to +13.4) basket and −0.1 (−4.9 to +5.1) fruit to fruit, INCONCLUSIVE by the pre-set rule (closed needs the CI below +5).** Per decision the shortest rule already picks the cheapest stand-off pose in 68% / 77% of contested decisions and loses a mean 0.2 s (median 0) when it does not; a random pose loses ≈ 0.9 s. Headroom ≈ 1–1.5 fruit/h (inference). **User 2026-11-19: closed under full knowledge; open under the camera (N9p)** | VALID |
| R102 | **[direct] [full knowledge] S1 complete: without the 30 cm carry-down no fruit-to-fruit rule changes measurably (−5.3 to +5.4, all n.s.; best vs best +2.3, −8.1 to +12.5), and the cycle lead holds (+35.6 without vs +33.2 with).** The ranking moves only within noise. Stuck-arm tree runs 6 vs 2 of 240 (p 0.14): R96's significant excess does not hold with all eight rules under one selector. Without it 77% of in-place releases drop from above 30 cm (25% with). S1 closed: keep the carry-down | VALID |
| R101 | **[basket] [full knowledge] V1h: with the shortest-joint-move pose rule the basket system is no worse than with the learned selector, best vs best +3.2 (−0.9 to +7.3), and probably slightly faster** (six-rule mean +5.8, +1.6 to +9.2, descriptive; −0.76 s per pick; lam0.5 +7.4 and easiest +11.8 significant), at the cost of more start rejections (527 vs 136) and possibly more stuck-arm trees (6 vs 2 of 210, n.s.). The learned basket pose selector does not beat the heuristic at the system level. Cycle lead with the shortest basket +30.0 (+19.3 to +40.0). Basket low level for the high-level training decided after N5 (camera pose tests; user 2026-11-19) | VALID |
| R100 | **[direct] [camera] N7: no first-look feature is worth a switching policy in fruit to fruit** (cross-validated gains −2.5 to −2.9 for the observable features, −3.1 for the perfect hidden-share bound; every CI contains 0); the same answer as the basket cycle (R97) | VALID |
| R99 | **[direct] [camera] V3: under the camera fruit to fruit still beats basket, +18.9 fruit/h (+3.5 to +33.9), +13%, best vs best (quickest 160.2 vs lam0.5 141.3), but the lead is probably smaller than under full knowledge (+33.2; change −14.3, −31.8 to +3.1; significant for nearest, lam0.5, keystone).** No fruit-to-fruit rule beats nearest (151.3) measurably; random −8.5 (n.s.). The camera costs fruit to fruit 21% (−43.0) and basket 17% (−28.7), mostly through fewer picks (60% vs 85% of reachable); fruit to fruit also pays a final look from park and more escapes (+1.6 s per pick) that the basket gets free on its deposit trips (inference). Not comparable with the full-knowledge numbers except as the stated paired contrasts | VALID |
| R98 | **[direct] [full knowledge] The ρ-check fine-tune changes nothing measurable; the ρ check now passes (gap −2.0%), and fruit to fruit still beats basket by +33.2 fruit/h (+24.0 to +41.6), +19.5%, best rule vs best rule (tsp 203.2 vs lam1.0 170.0).** Fine-tune: 1,000 primitives, ρ fixed at 207.3; final model kept (178.2 vs best save 174.8); pose level 178.3 vs the R90 selector's 180.8 (−2.6, −10.4 to +4.3). V2 re-run vs V2: every rule within ±7.3 (all n.s.); random still clearly worse than nearest (−15.8, −29.3 to −4.3); top rules tie. Settings printed (budget 73 s, ρ 203.2, cap 232 s, leave never), not yet written: which fruit-to-fruit selector goes forward is the user's call at the hold point | VALID |
| R97 | **[basket] [camera] V4, the first env-v6 camera run: under the camera the basket rules no longer tie; nearest-first (140.8 fruit/h) and lam0.5 (141.3) lead, and quickest (−11.2, −23.3 to −0.9), lam1.0 (−7.3, −17.1 to −0.3) and keystone (−6.4, −13.0 to −0.0) are worse.** They pick fewer of the reachable fruit (85–95 vs 108 of 182). Random ties with nearest (−1.3). Switching analysis (pre-set): no observable first-look feature gives a cross-validated gain above 0 → no adaptive policy. Not comparable with the full-knowledge runs | VALID |
| R96 | **[direct] [full knowledge] S1 measured: taking the 30 cm carry-down out gains nothing on normal trees (every gain within ±3.1 fruit/h) and makes stuck-arm trees more frequent (5 of 120 vs 4 of 480, p 0.019), so the R94 estimate (+6 to +7) does not hold.** Full-tree gains: nearest −13.6 (−36.7 to +5.1) and quickest −0.9 with the R90 selector; −3.8 and −5.0 with the fine-tuned one. The release saves ≈ 0.5 s per pick, but the next approach's planning and escapes take most of it back. The strict drop rule is free, and the cycle conclusion does not depend on it. Pre-set escalation rule triggered (nearest below −3): the other six rules without the carry-down (≈ 4 h) on the user's go; **done: R102** (no rule changes; the stuck-arm excess is n.s. with all eight rules, 6 vs 2 of 240) | VALID |
| R93 | **[basket] + [direct] [full knowledge] N2p in 6-R88: no pose choice beats another measurably in either cycle; the basket selector's 6-R61 lead over a random legal pose is gone (+1.9, −4.1 to +7.4; was +10.9).** Basket selector 162.1, shortest 161.9, random 160.2; fruit to fruit selector 180.8, shortest 182.1, random 175.8 (selector − random +5.0, − shortest −1.3, n.s.; fine-tuned selector the same). Pre-set rule: basket class changed → V1h (system level with the shortest-move rule, ≈ 6 h) on the user's go; fruit to fruit unchanged → cite R78 | VALID |
| R95 | **[basket] + [direct] [full knowledge] ρ check in 6-R88: the basket pose selector passes (gap 8.1%); the fruit-to-fruit one fails by 0.6 points (gap 25.6% > 25%).** Gap = (best rule's fruit/h − the selector's learned ρ) / ρ, as R69 / R70. Basket: 170.2 (lam1.0, V1) vs 157.4 → settings go into the trainer. Direct: 207.3 (quickest, V2) vs 165.0 → the pre-set rule asks for a 1,000-primitive fine-tune of `lowlevel_v4d` with ρ fixed at the rules' value (207.3), then a re-run of V2; ρ is ≈ 4% low under the pose-level accounting (R69), which would bring the gap to ≈ 21%, but the rule was set on the raw gap. User to decide; V3 (camera, fruit to fruit) held until then | VALID |
| R92 | **[basket] vs [direct] [full knowledge] in 6-R88: fruit to fruit still beats basket by about a fifth, +36.6 fruit/h (+27.8 to +44.8), +21.5%, best rule vs best rule (quickest 206.6 vs lam1.0 170.0); the lead did not change from 6-R61 (+41.3; change −4.7, −20.0 to +9.7).** Nearest vs nearest +37.4 (+24.3 to +51.9); every rule's lead is above 0 (random's smallest, +21.6). V1 itself: nearest-first 166.6 fruit/h (6-R61 177.8, −11.3, −21.6 to −1.0: fewer reachable fruit, 157 vs 185 picks); rules tie within noise in the basket cycle (lam1.0 +3.5, quickest +0.3, random −0.3, keystone −3.8, easiest −7.0, all n.s.). Basket carry +0.37 s per pick (plan + carry 5.12 vs 4.75 s). Health: one attempt, no tracebacks, start rejections 136 (540), deposit failures 4 (11). Fruit to fruit here keeps the 30 cm carry-down; S1 measures it without | VALID |
| R94 | **[direct] [full knowledge] S1 offline estimate: taking the carry-down out would raise every fruit-to-fruit rule by about the same amount (+5.7 to +7.2 fruit/h), so the order of the rules would not change.** The carry-down's extra release time is 0.55–0.59 s per pick in every rule. Direct time only: knock-on effects (the arm ending lower before the next approach) are what the S1 run (`rules_v6d_nocarrydown`, nearest + quickest) measures; a pre-set rule adds the other six rules if it disagrees (ROBUSTNESS_PLAN S1) | **SUPERSEDED by R96** |
| R91 | **[direct] [full knowledge] V2 in 6-R88: fruit-to-fruit throughput holds within noise for nearest-first (203.9 vs 211.6 fruit/h), but lam1.0's 6-R61 lead is gone, so no rule beats nearest-first; random stays clearly worse.** Rule − nearest (τ 30 s, until done): quickest +2.7, tsp −0.3, lam0.5 −1.8, lam1.0 −2.1, keystone −4.7, easiest −14.2 (all n.s.), random **−16.1 (−29.3 to −4.0)**, −13.3 without the two stuck-arm trees. Best vs best −16.1 (−30.0 to −2.8): the 6-R61 best (lam1.0, 222.7) does not reproduce, the second time after V2h (R78). 16% fewer picks (161 vs 191; reachable 190 vs 221), offset by shorter trees (64.7 vs 78.3 s, nearest). **Carry-down measured: retreat + descent 1.01 s vs retreat alone 0.50 s, +0.57 s per pick with the rare carries to the basket (estimate 1.4 s), ≈ −3% fruit/h.** 24% of in-place releases still above 30 cm. Cleaner runs: failed escapes 14 vs 59 (all under easiest / keystone, trees 9017 / 9025), start rejections 187 vs 524, end-stow failures 4 / 240 (R61 rule < 5%: PASS) | VALID |
| R90 | **[basket] + [direct] [full knowledge] N1: both pose selectors retrained in 6-R88 score about 5% fewer fruit per hour than in 6-R61, because fewer fruit are reachable, not because picks are slower.** Validation (30 trees, τ 30 s): basket 162.1 fruit/h vs 170.2 (−8.1, −12.5 to −4.0), fruit to fruit 180.9 vs 189.6 (−8.7, −16.5 to −0.8). Reachable fruit per tree 6.33 vs 7.37 (−14%; the net accounts for ≈ 3%, R86, the rest most likely the gripper-aware census, R88); share of reachable fruit picked unchanged (83 / 84% vs 83 / 87%); time per tree slightly lower. Plan success 96 → 99% (bad goals now refused before planning); fruit-to-fruit escapes failed 6.1% of training+evaluation (6-R61 10.4%), start rejections in basket 277 → 85. Releases fruit to fruit: carry-down on 68%, **23% still above 30 cm**. Selected: basket the early save (162.1 vs final 161.8, a tie), direct the final model (180.9 vs 178.5). The system comparison is V1 / V2 (running) | VALID |
| R89 | **[basket] + [direct] [full knowledge] With the gripper-aware checks (6-R88) the stuck-arm pattern is gone: the fruit-to-fruit smoke has 0 failed escapes of 71 and 0 failed stows.** Arm-vs-own-gripper contacts at rejected starts fall from ≈ 340 (6-R85) to 0. The carry-down ran on 91 of 108 releases (6 blocked), but 34 releases (31%) still came from above 30 cm: the full descent was often refused, leaving the half descent or none. Fruit the census finds deadlocked by neighbours rose to 17–19 per smoke (was 6–8): the census now sees the gripper hit neighbouring fruit. Basket passes too. N1 started | VALID |
| R86 | **[basket] + [direct] [full knowledge] The stepped net costs about 3% of reachable fruit and nothing in planning.** All 7 lost fruit are over the main net, reachable only with the elbow folded down to 9–13 cm; the apron is free and does not touch the shoulder (notch not needed). R76's zero was the gripper-blind census. Recommendation: keep the net, report the 3% | VALID |

### A1. INTERMEDIATE REVISIONS 6-R79 / 6-R85: offline geometry and smokes (each row names its revision)

| ID | Result | Status |
|---|---|---|
| R87 | **[basket] + [direct] [full knowledge] 6-R85 smokes: the fruit-to-fruit carry-down folds the arm onto its own gripper; the smoke fails badly (escapes 38.8%, stows 17.4%).** Basket passes. Direct: 67 of 90 releases carried down (21 still above 30 cm); then the arm vs its own gripper in MoveIt ×344 (upper arm 191, forearm 153), escapes to park failing on many trees. Every descent waypoint had passed `_goal_config_valid`, which sends MoveIt only joint angles: the gripper is an attached collision object, so it is most likely never checked, in the descent, the census goals or the retreat (a long-standing blind spot behind the arm-vs-gripper stuck pattern, R83). Not yet verified live; fixing it is an environment change (user) | VALID |
| R84 | **[basket] + [direct] [full knowledge] Only a low apron can close the net's near gap.** Extending the net toward the robot at its height would intersect 74–91% of arm postures (shoulder, upper arm); an apron at MoveIt top 0.10 m (real ≈ 0.05 m) 3%. A stepped net is feasible; designed with the lowered release and checked in the simulator before adoption | VALID |
| R83 | **[basket] + [direct] [full knowledge] N0 smokes with the catch net: the fruit-to-fruit smoke fails its pre-set rule through one stuck-arm tree.** Escape failures 12 / 78 = 15.4% (rule < 10%; 6-R61's smoke 7.4%), all 12 in one burst on a single tree, where every retrace was rejected (arm 0.6–0.7 rad from the path's end). Basket passes, but shows MoveIt 'start state in collision' (code −10) for the first time (8 times, one tree, after a failed carry left the arm 1.7 rad off its path). **Not the net:** MoveIt's logs name the colliding bodies of every rejected start, and the net is never one of them (basket: forearm against the arm's own gripper ×37; direct: upper arm against a fruit ×57, the stuck-arm pattern already in 6-R61's smoke and V2). One stuck tree decides a 24-tree smoke. N1 stays paused (release design) | VALID |
| R82 | **[basket] + [direct] [full knowledge] Releasing fruit: the fall path is clear, but a quarter of fruit-to-fruit releases miss the catch net, and both cycles drop from about 30–40 cm.** Fruit to fruit (released 6 cm back inside the canopy): wood or another fruit in the fall 0.0–0.2%; **23–26% of releases outside the net**, all between the robot and the net's near edge (y 0.25 m); extending the net to y 0.10 / 0.05 m → 2.6 / 0.8%. Drop to the net median 36–37 cm (19–54 cm). Basket: held fruit ~22 cm above the empty floor, ~2 cm above the rim (corrected; first written 29 / 9 cm). Stems would be cut by 0.6–0.9% of the poses used (neighbours' stems; never the target's own) → stems stay a number (rule 5%). Pre-set fall rule (≥ 10% blocked or missing) TRIGGERED; the user decides the fix (drop step, larger net, lower release) | VALID |
| R80 | **[basket] + [direct] [camera set-up, geometry] The parked arm costs the current camera 15–18 points of first-look detection; moving the camera to (−0.90, 0.00, 0.07), tilt 30°, pan −55° wins back +6.9 (+4.2 to +9.7).** 53.6 → 60.5% of usable fruit (arm radius 0.07; real 0.054: 57.1 → 62.5%). The gain comes only from leaving the upper arm's shadow (without the arm the current spot is 3 points better). The current mount is 0.18 m from the arm's centre-line (rule ≥ 0.20 m); the new one 0.29 m. Net costs 0 / 2.6 points. Looks with the arm in the canopy (direct) unchanged (51.4 vs 51.0%). Park turned 30° would add +6.6 at the current mount (report only). **Widened search (user: "the most encompassing view"): (−0.985, +0.174, 0.15), tilt 30°, pan −65° detects 63.5% (+9.9, +6.8 to +12.9) at park, +7.2 at home, +5.0 with the arm in the canopy, 98% in frame; ADOPTED in 6-R79 (R81)** | PROVISIONAL |
| — | No simulator results yet in 6-R79 (re-measure queue in ROBUSTNESS_PLAN.md) | — |

### A2. PREVIOUS REVISION (env-v6, 6-R61): valid for 6-R61, re-measure in 6-R88 for the final numbers

| ID | Result | Status |
|---|---|---|
| R78 | **[direct] [full knowledge] V2h: swapping the learned pose selector for the shortest-joint-move rule does not change fruit-to-fruit throughput.** Best vs best: tsp 222.6 vs lam1.0 223.9, −1.4 (−16.3 to +11.4); no rule differs from its V2 self (all CIs contain 0). Random is again clearly worse than nearest (−23.8, −41.7 to −4.0; −18.0 without the stuck trees), so the order effect replicates; lam1.0's V2 lead does not (−6.2 vs nearest here), so no single order rule is best. Shortest moves double the start rejections (1,265 vs 524; 75% on 3 trees) and end-stow failures reach 5.8% of trees | VALID |
| R77 | **[basket] [full knowledge] V1h: swapping the learned pose selector for the shortest-joint-move rule does not change basket throughput.** Best vs best: lam1.0 183.2 vs quickest 181.5, +1.7 (−4.1 to +7.1); six of seven rules within ± 4.3 (all n.s.) of their V1 selves; keystone +21.0 (+4.5 to +35.0) only because its V1 stuck-arm trees did not recur (+4.8, −0.5 to +9.4 without them). Still no rule beats nearest-first (lam1.0 +3.4, significant only at τ 0–20 s). Start rejections fell 540 → 212 | VALID |
| R76 | **[basket] + [direct] [full knowledge] A catch net up to 25 cm above the desk costs nothing measurable.** No reachable fruit lost (beyond census noise), plan success unchanged; with the net in its scene MoveIt keeps the arm above it. Proposed choice 20 cm (drops 0.18–0.80 m, median 0.43 m); model it in MoveIt ~5 cm above its real top; adopting it = revision bump | VALID |
| R75 | **[basket] + [direct] [full knowledge] "Leave when slower than the orchard rate" is a safety net, not a throughput gain.** Giving-up time 3600/ρ (16–20 s): never significantly hurts at m = 1, rescues the rules that get stuck (basket keystone +7.8, direct easiest +13.8), leaves the best rules unchanged (quickest −0.5, lam1.0 +0.0) at every τ; a strict m = 0.5 costs fruit (direct tsp −7.0) | VALID |
| R74 | **[basket] + [direct] [full knowledge] Noise floor and rule switching.** The same rule run twice repeats on 20 of 26 trees, ± 1.2 picks per tree (stuck-arm trees); a paired difference of 13–18 fruit/h is detectable on 30 trees, 7–10 on 90. Switching rules by a first-look tree feature gains ≈ 0 under full knowledge (hindsight bound +11 / +18 is mostly noise); camera untested | VALID |
| R73 | **[direct] [full knowledge] The elbow, not the gripper, sets the catch-net height.** It folds down to 4 cm above the desk top 0.4–0.65 m in front of the robot (11% of postures below 0.20 m over the tree); the planner's only floor is the desk. A net needs a raised MoveIt floor (revision bump) and a floor-height study | VALID / PROVISIONAL |
| R72 | **[basket] + [direct] [full knowledge] Spread of the env-v6 results.** Single trees vary by ± 22–57 fruit/h (SD); paired SDs 19–51 give 30-tree intervals of ± 7–18, so 5–10 fruit/h differences need the 90 test trees; the cycle effect (+34 to +41) is ≈ 1 paired SD per tree. Under fruit to fruit the fastest rule (lam1.0) has lower clearance than nearest-first (84% vs 87%): report both metrics | VALID |
| R71 | **[direct] [full knowledge] The leaving rules run online agree with the offline reading.** nearest + no_fresh 211.7 vs offline 210.1 (+0.7%), nearest + cap 107 s 221.9 vs 212.4 (+4.5%); both within the pre-set 5%, so the offline leave columns stand for every rule, and leaving early still does not pay. The cap arm's gain is re-run noise (2 trees left early): re-running nearest-first moved fruit/h by +9.5 (n.s.), as much as lam1.0's lead | VALID |
| R70 | **[direct] [full knowledge] Under fruit to fruit, order matters, and the cycle is the largest effect.** Random −18.7 vs nearest; lam1.0 best (223.9, +11.6, n.s. at τ 30 s). Fruit to fruit beats basket by +34 (nearest) to +41 fruit/h (best rule vs best rule, +23%), through time per tree, not picks | VALID |
| R69 | **[basket] [full knowledge] Under basket, fruit order does not change throughput.** Every rule, random included, within 4 fruit/h of nearest-first (177.9) at every τ; keystone lower through stuck-arm trees | VALID |
| R68 | **[basket] [full knowledge] The pose result holds under the lam1.0 order.** Selector − random +8.2 (+1.4 to +15.2); selector ties shortest (−0.1) | VALID |
| R67 | **[basket] + [direct] [full knowledge] A simple pose heuristic captures the selector's gain.** Basket: shortest joint move and fixed preference recover +8.8 of the selector's +10.9 over random; selector − heuristic +2.2 (n.s.). Direct: no pose rule separates from random; selector − shortest +4.2 (n.s.) | VALID |
| R66 | **[direct] [full knowledge] The fruit-to-fruit pose selector does not beat a random legal pose.** 189.6 vs 183.9 fruit/h, +5.7 (CI −1.4 to +13.4); pre-set rule not met; the R65 training-degrades question is closed | VALID |
| R65 | **[direct] [full knowledge] L1 pose selector v4d trained; more training made it worse.** The model saved at the first check (step 500, 70% random actions) scores 189.6 fruit/h on the 30 validation trees, the end-of-training model 175.9 (paired +13.7, CI +2.6 to +28.5; picks 194 vs 187, 93 vs 98 s per tree). Selected = the early model (R58 rule). Whether it beats random or a heuristic: L1-RQ1 / L1-RQ1h. Escapes to park failed 10.4% (train + eval), end stow 7 of 300 trees | VALID / reading PROVISIONAL |
| R64 | **[basket] [full knowledge] The pose selector adds throughput, through time, not picks.** Paired over the 30 validation trees: 170.2 vs 159.3 fruit/h (+6.9%, CI +2.7 to +11.5%); picks equal (185 vs 188, 22 of 30 trees tie); time per tree 100.4 vs 111.6 s (−11.2 s, CI −17.7 to −4.7). It picks poses with shorter joint moves (median goal distance 5.55 vs 5.84 rad): less planning and approach time, and fewer plan failures (96% vs 92% plan success). Pre-set rule (CI above 0) → "the pose selector adds throughput" | VALID |
| R63 | **[basket] [full knowledge] L1 pose selector v4 trained.** 5,000 primitives in env-v6 (6-R61), one attempt, 0 tracebacks. Validation (trees 9000–9029, greedy, ρ frozen 158.0 fruit/h): **170.2 fruit/h** (95% CI 161.5–179.0), 84% of reachable fruit picked, 100 s per tree, pose success 75%. The model saved early (~step 700) and the final model score the same (170.1 vs 170.2), and the training curves are flat: whether pose choice adds anything: R64 (yes, +6.9% fruit/h through time) | VALID |
| R61 | **[direct] [full knowledge] Escape back-out.** The first fruit-to-fruit pose-selector smoke (env6-R59, 2026-11-07, 300 steps + 3 trees) ran clean, but 23 of 88 moves to park after a failed attempt (26%) and 3 of 24 end-of-tree stows failed: the arm stayed folded in the canopy and the next fruit often had 0/12 feasible poses. A real arm backs out the way it came in, so the direct move to park now falls back to retracing the approach paths executed since the arm left park (newest first, park tried after each), then the validated straight back-out; all motion and planning charged; basket unchanged. ENV_REVISION 6-R59 → 6-R61 (folder env6-R61). Pre-set: accepted if the re-run smoke has escape failures < 10% and stow failures < 5% | VALID (decision); acceptance: escape PASS (7.4%); stow check moved to V2 (not exercised in LL training) |

### B. Method decisions and environment definition in force

| ID | Result | Status |
|---|---|---|
| R104 | **[camera] Before the camera pose selectors train (N5): N9p decides whether they train at all, they get the joint travel the shortest rule uses, and the reward and learner stay as they are.** Why the learned selector ties the shortest rule under full knowledge: there is almost nothing to learn (N9, R103: headroom ≈ 1–1.5 fruit/h), and its 28 inputs lack the joint travel per pose that the shortest rule computes from IK. So (1) N9p (camera oracle, with the straight-in check) runs first with the camera shortest / random arms; its pre-set rule gates N5's training; (2) every camera-trained arm gets 12 travel inputs (`pose_rules.goal_distance` / π, capped at 3; obs 52 for C, 40 for A and B), off for every existing selector; (3) reward, masked Double DQN and the full-knowledge selectors unchanged; brushes reported per policy, not penalised, until Q21d | DECISION |
| R88 | **The collision check before a move now includes the gripper (6-R88).** Until 6-R85 every `/check_state_validity` request carried only the joint angles, so MoveIt dropped the attached gripper: goal poses, back-outs, retraces and the R85 descent were never checked for the arm against its own gripper or the gripper against fruit, wood, net or basket (the planner always was). Live test 2026-11-16 confirms it (2 of 9 logged stuck postures invalid only with the fix). Fix: is_diff true. Earlier full-knowledge readings were measured with these permissive checks for every rule alike; expect fewer stuck-arm trees (less noise), not a different direction | DEFINITION |
| R85 | **Fruit are released onto a padded surface from at most 30 cm (6-R85).** No published citrus drop limit exists; damage depends on the surface and grows with height: visible damage above 30 cm on abrasive surfaces, none from 0.5–1 m onto cushioned canvas, internal quality (acidity, vitamin C) falling linearly with height from 40 cm onto a hard surface. Hence: padded catching surface (an assumption, not simulated) and ≤ 30 cm, the lowest height at which any source reports visible damage. Basket already complies; fruit to fruit carries the fruit straight down before release when the drop would exceed 30 cm, over a stepped net (R84); releases outside the catch area count as lost | DEFINITION |
| R79 | **The catch net is part of the environment (6-R79).** A MoveIt obstacle under the canopy (real top 20 cm + 5 cm margin), in both cycles, because the elbow otherwise folds down to the desk (R73) and the net costs nothing measurable (R76). Every 6-R61 result is re-measured in 6-R79 for the final numbers | DEFINITION |
| R81 | **6-R79's camera side completed before its first camera run.** The global camera moves to (−0.985, +0.174, 0.15), tilt 30°, pan −65° (R80), and contacts with DETECTED fruit count under the severity rule at their true surface, depth = the part the camera's position error causes (Q20). Both are camera-only: full-knowledge results and runs are unchanged | DEFINITION |
| R62 | **Code with obsolete results moved to `orange_rl/legacy/`.** 35 modules (first-environment and obstacle studies, NILES paper runners/envs, first full-tree and hierarchical drafts, env-v4/v5 analysis, old OMPL harness); nothing current imports them, and they refuse to run unless `ORANGE_RL_ALLOW_LEGACY=1`. Six standalone tools on the current environment stay; the planner benchmark now writes to the revision folder | VALID |
| R60 | **One results folder per environment definition.** Every output of the current pipeline goes to `experiment_results/env6-R59/` (MANIFEST.md with start + commit, RUNS.log per run); a revision bump starts a new folder by itself; all older results stay in the flat folder, untouched. Code: git tag `env6-R59`; docs/PIPELINE.md lists the 23 modules of the pipeline (import closure of its runners) and the 41 that are not | VALID |
| R59 | **No old environments, and the cost of a drop.** Every artefact a script reuses (census, partial evaluations, done-markers, checkpoints, models, demos, the pose selector's meta, option logs) carries the env-v6 DEFINITION (`ENV_REVISION` 6-R59), and loaders refuse another or a missing one (`--cross-version` on purpose). The low-level trainer gets the stale-install guard it lacked; unknown model generations are refused. A drop has no extra penalty: in the one currency its cost is its time (one decision, 0.5 s), already far below a failed try's; but fruit to fruit it no longer triggers the escape to park, since no attempt moved the arm | VALID |
| R58 | **Audit follow-ups (user agreed).** (1) High-level decision cap 30 → 60. (2) After the census, an IK-aware count of reachable fruit that can never be freed (health alert, measurement only). (3) `--test`: test trees 9100–9189, own folder, and the rules' dwell caps chosen on the validation records (`--select-from`, required). (4) The v4 trainer evaluates its best and end-of-training selector and keeps the higher fruit/h (`_selected`). (5) A fruit the v4 pose selector declines with a pose available is recorded as 'dropped' (own flag, slot 14; HL obs 329) instead of 'plan_fail' | VALID |
| R57 | **Audit (user request).** The time costs are charged once and where they occur at both levels; the update schedule matches the decision count; the class chain is intact. Fixed: (1) the v4 trainer's direct-topology wrapper returned the observation and next mask from BEFORE the escape to park; (2) the sequencer's forecast applied the old skip rule instead of v4's free drop. Open: high-level decision cap 30, census-level deadlocks (IK), test-tree switch, v4 best-model selection under a moving ρ, a separate 'dropped' outcome | VALID |
| R56 | **Fruit clusters (user: botanically correct, and where sequencing matters).** Fruit-fruit blocking now uses a gripper envelope (MoveIt's body box + two finger slabs closing sideways around the target) instead of a 5 cm tube to the target's centre, so touching fruit are allowed; clusters of 2–3 at about a third of the fruit, and a guard keeps every tree clearable in some order. On sampled trees: 14.2 fruit per tree (old 12.2), 39% in clusters, 4.4 touching pairs per tree, approaches blocked by other fruit 49% (old 30.5%), **fruit with every approach blocked by other fruit 1.25 per tree (old 0.23)**, deadlocked trees 0. Camera (with leaves): cluster fruit are not more hidden than single ones (39% vs 43% mostly hidden): from this camera the leaves dominate | VALID (definition); PROVISIONAL geometry |
| R55 | **High-level training recipe (user decisions).** 4 gradient steps after every decision (was 1), target network synced every 100 decisions (was 500 = ~5 syncs per run), 5,000 decisions per seed (was 2,500–3,000 ≈ 150 trees), replay memory 20,000 so the demonstrations are never evicted. Pre-set extend rule: resume to 10,000 if training fruit/h over the last 1,000 decisions beats the previous 1,000 with bootstrap probability ≥ 0.8 (`extend_check.py`). Found: the first 200 decisions of every run are fully random (learning_starts), also after imitation; changing that is undecided. E8 (denser trees) pinned | VALID (decision) |
| R54 | **Low level v4: one currency at both levels (user decision: "retrain to align everything").** The pose selector is retrained in env-v6 with the sequencer's reward 10·(pick − ρ·dt), its return per attempt (no bootstrap past the attempt), skip = "drop this fruit" always legal, and ρ learned from its own rolling fruit/h (start 160 /h). One selector per cycle design (lowlevel_v4 basket starts, lowlevel_v4d fruit-to-fruit starts; covers E7). V1/V2 wait for v4. Fixed: the LL evaluation read env-v5's census cache and counted picks as reward ≥ 9. Toy check: the selector drops a fruit worth −12 per attempt (Q skip −0.2) and attempts one worth +4.9 (learned 5.5) | VALID (decision); v4 not trained |
| R53 | **Lower → upper feedback in the main learner (user decision).** Before every choice the sequencer sees, per fruit, the frozen pose selector's own forecast: its best Q over the poses still available from the current arm posture (slot feature 13; HL obs 289 → 309). This was ROBUSTNESS_PLAN E11's feature; now standard, and E11 becomes the ablation without it. Within-option persistence is cheap: in the (invalid, R50) env-v6 basket run, failed low-level attempts inside options cost 0.4% of tree time and options without a pick another 0.3–0.4% (nearest, lam1.0, random); the costly persistence is across options, which the sequencer owns and now prices in seconds (R51) | VALID (decision); measurement indicative |
| R52 | **Fair comparison over τ (user decisions).** The thesis states a stop-and-go platform with one arm. Rules are swept over τ 0–180 s with the τ ranges where a ranking is significant or flips. Headline = MATCHED TUNING: the rules' dwell cap chosen once at τ 30 s, like the learner (re-tuned per τ = reference only). Leaving rules are real decision rules at decision points. Every [direct] tree ends with the arm at park; offline early leaves are charged the stow. env-v5 illustration: [direct] − [basket] (nearest, matched) +37.1 (+28.1 to +48.4) fruit/h at 30 s, significant for every τ 0–180 s, no crossover; [direct] lam1.0 − nearest +10.1 (+0.4 to +20.7) at 30 s, significant only for τ 0–49 s, and its replicate quickest +5.8 n.s. | VALID (decisions); env-v5 numbers illustrative |
| R51 | **Primary metric and objective changed (user decision).** The thesis asks which harvesting-cycle design gives the greatest throughput, so the primary metric is orchard throughput, fruit per hour = picks / (time on the tree + travel τ), at each policy's best leaving rule, over τ 0–180 s (headline 30 s), with clearance at that operating point beside it; clearance within a fixed budget becomes secondary. The learner's objective is now the matching one: average reward, 10·(picks − ρ·dt) per decision, no discount, plus a LEAVE action; the time budget is only a safety cap. The γ^(dt/T0) learner stays as an ablation. Toy check: the learner learns to leave (114.4 fruit/h vs oracle 115.2, never-leave 21.6) | VALID (decision + implementation) |
| R46 | **env-v6 = 65 mm fruit** (the 2FG7 grips ≤ 73 mm externally; user's oranges 50–60 mm). Fruit spacing, spheres, contact clearance follow the radius; names carry the version (eval_v6, hier_v9, demos v9, census key r0.0325). Offline, 200 layouts: 13.4 fruit per tree (80 mm: 12.3), 3.53 within 0.85 m (3.22). Also arm speed 60% planned at the real scaling (no rescaling) and the arm skeleton on the real tubes (54da3ef). Budgets reset; all comparisons re-measured within env-v6; R1–R45 stay as the 80 mm record | VALID (definition) |

---
---

### C. OLD ENVIRONMENTS (record only)

| ID | Result | Status |
|---|---|---|
| R50 | **First env-v6 rules run INVALID: fruit pairs blocked each other forever.** My env-v6 spacing (fruit + 1 cm = 7.5 cm) was below the corridor's fruit term (gripper 5 cm + radius 3.25 cm = 8.25 cm, measured to the target's centre), so two fruit 7.5–8.25 cm apart block every approach to each other: 27% of fruit on 89% of trees (200 layouts). Nearest-first then cleared only 75.6% of reachable fruit with no time limit (env-v5: 96%), trees ending with unpicked fruit and an empty mask. Fixed: FRUIT_MIN_SEP = WRIST_RADIUS + ORANGE_RADIUS = 8.25 cm (0% such pairs; env-v5's 9 cm = 5 + 4 cm obeyed the same rule implicitly). V1 re-runs | INVALID run; fix VALID |
| R49 | **Arm occlusion, corrected arm model.** At park (= deposit, where every basket look is taken) the upper-arm tube hides 10.9% (radius 5.4 cm) to 15.9% (7 cm) of visible fruit; the old skeleton said 0%. In-canopy after a direct pick 24%, full retrace 20% (re-run 2026-11-05 on R50's corrected fruit spacing). R33–R37 and the camera-mount study understated arm occlusion; re-check the mount (sim + real rig) before env-v6 perception runs. R45 numbers superseded | PROVISIONAL (geometry) |
| R48 | **Orchard throughput.** Fruit per hour = picks / (tree time + travel τ), with the throughput-optimal dwell: T* ≈ 420 s basket / 250 s direct, where ~94% of reachable fruit are picked (the 80%-point budgets leave trees too early for throughput). Direct − basket (nearest) +42 / +37 / +29 / +19 fruit/h at τ = 15 / 30 / 60 / 120 s (all intervals > 0); lam1.0 − nearest under direct +3 to +9 /h (n.s.). Leaving decision matters only under direct (oracle +7%) | VALID (env-v5 time model, illustrative) |
| R47 | **Time discount.** Rule ranking does not depend on the discount strength (half-life 30–300 s): lam1.0 ties nearest-first in both conditions, random/easiest worse. Time after the last pick (free under the discount): basket 0%, basket+perception 5–6%, direct 14–19% of episode time (max 349 s nearest, 858 s random) | VALID (offline) |
| R45 | **[direct] Arm in the camera's view after a pick.** In-canopy post-pick postures hide 18.9% of visible fruit (max 60%); retracing the approach, even fully, leaves 14.4% (97% of direct approaches start at the previous fruit); ¾ of the way to park 1.9%; park 0%. A final look needs the park pose, not a retrace | PROVISIONAL (geometry, approximate arm model) |
| R44 | **Choosing the planner per fruit gains nothing; on a fixed problem RRTConnect is nearly deterministic.** 142 approach problems × RRTConnect/EST × 2 repeats: best planner per problem (oracle) 70% vs RRTConnect alone 69%; no planner solved a problem RRTConnect never solved (43 unsolved by all, 98 solved every time by all). RRTConnect repeats agree on 141/142; motion time between repeat solutions differs by a median 1% (90th pct 4.4 s of 18.9 s). Episode-level noise therefore comes from the problem changing between runs (IK goal, start posture, execution), not from the planner on a given problem; amplified by the budget threshold (R42, R43) | VALID |
| R43 | **Budget sensitivity [direct] + [basket].** lam1.0 − nearest-first peaks at the chosen 161 s (+8.3) and fades with the budget (243 s +1.5, n.s.); vs nearest-first's replicate (quickest) +3.3 (−1.5 to +8.4) at 161 s. Area under the clearance curve (0–300 s): lam1.0 +1.6 (−0.9 to +4.0) vs pooled nearest, lam1.0 − learned +2.3 (−0.7 to +5.1): ties. Random worse in both conditions (−5.5 / −5.3); basket ties unchanged. "lam1.0 beats nearest-first under direct" is threshold-specific, not general | VALID (offline) |
| R42 | **Objective alignment and signal size.** The training objective ranks the arms like the evaluation metric (Spearman 0.87 direct, 0.95 basket), so the reward is not mis-specified. But in training-objective units the best rule's advantage is tiny: lam1.0 − nearest = +1.54 (−0.07 to +3.14) discounted reward per tree (≈ 4% of 38.7), the SAME as quickest − nearest (+1.47), and quickest is a replicate of nearest-first under direct. The learner's flat Q values (top-2 gap ≈ 1) therefore match a flat value landscape; the clearance gap (+8.3) is partly the budget threshold amplifying small time differences | VALID |
| R41 | **[direct]** Learned sequencer v8ifd (imitation start + free fine-tuning, seed 0, 3 models) on the validation trees at 161 s: mean of 3 = 81.5%; **vs nearest-first +1.0 (−4.2 to +6.3); vs pooled nearest+quickest −1.5 (−5.9 to +2.9); vs lam1.0 −7.2 (−11.9 to −2.4), p = 0.003** (each model −5.7 to −8.2). **H2 not supported:** (learned − nearest) direct minus basket = +2.1 (−4.5 to +8.9), p = 0.55. Agreement with nearest-first drifts 99.7% → 67% with flat Q values (gap ≈ 1), as v8if. Recipe deviation: 3,000 decisions (v8if 2,500); snapshot 2,500 evaluated: +2.6 vs nearest, −5.7 vs lam1.0 | VALID (one seed) |
| R40 | **[direct]** Fruit-to-fruit rules: budget 161 s (nearest-first's 80% point; basket 243 s); 29.3 s per pick vs 42.9 (−32%); no-limit clearance unchanged (96.0%). **lam1.0 beats nearest-first: 88.7% vs 80.4%, +8.3 (+2.7 to +14.0), Holm-significant among 7 rules; +5.8 (+1.5 to +10.3) vs the mean of nearest-first and its replicate (quickest).** Under basket no rule beat nearest (best +0.5). tsp ≈ nearest (0.0 vs the pooled pair). Random −9.2 vs the pair. Execution noise is about twice basket's (replicate per-tree SD 17.7 vs ≈ 8–10). LL rule: keep v3 (failed options 12.7% vs 8.8%, < +5) | VALID (one run per rule) |
| R39 | Anchor test (v8if = imitation start, fine-tuning WITHOUT the DQfD margin): agreement with nearest-first falls from 99.0% (after pretraining) to 91.3% at 1,250 decisions and 70.9% at the end (66.5% on states with > 1 choice), median top-2 Q gap 19.1 → 0.75 — close to the from-scratch v7 (67%, 0.41). With the margin (v8i) agreement never fell below 97.6%. Training reward and failed options are the same as v8i (last 500 decisions: 41.5 vs 40.9 reward per tree, 6.1% vs 4.8% failed). So the margin is what held the copy; once freed, the policy drifts to near-flat Q values without a better training score. Validation (30 trees, 243 s): best −1.2 (−6.7 to +3.6), snapshot 1,750 −0.5, end −1.4; mean of 3 −1.0 (−4.7 to +2.3); v8if − v8i −0.3 (−2.6 to +2.1): a TIE — a different policy, the same score (supports R38 finding 2). Direct condition will use free fine-tuning | VALID (one seed) |
| R38 | Why learned = nearest-first: (1) the imitation-started models ARE nearest-first: they pick nearest-first's target on 97–99% of demo states (v8i 98–99%, v8ip 97–98%, after 2,500 RL decisions; 99% right after pretraining), with large Q gaps (median 7–9) from the DQfD margin; the scratch model v7 agrees only 67% and still does not beat nearest (R26). (2) The order has little room: it only decides which picks land inside the budget. Perception: nearest 51.0% within 243 s vs 58.7% with no limit (best arm 61.2%) → ceiling about +8–10 points; random ties. Full knowledge: 80.5% vs 96.0%; random −6.7, every sensible rule within ±1 | VALID (diagnostic) |
| R37 | v8ip seed 0 (perception) vs nearest-first on validation trees at 243 s: best (= snapshot 2,500) 46.3%, −4.7 (−11.3 to +1.3); end of training 51.7%, +0.7 (−5.1 to +6.5); snapshot 1,250 49.5%, −1.4 (−5.5 to +2.5); all tied, like every rule incl. random (R34). Best and end-of-training weights differ by 0.4% (relative L2) yet score 5.4 points apart (per-tree SD 22): single-run differences of about 5 points are evaluation noise | VALID (one seed) |
| R36 | v8ip seed 0 training under perception (training trees, with exploration): pretraining agreement 0.35 → 0.99 on 706 demos; reward per tree 23.2 → 25.3 (decisions 1,000–1,500) → 23.8 at the end (nearest-first demos on the same trees: 27.0, no exploration); failed options 23% (v8i 6%); 18 failed carries, partial retrace rescued 10, 8 failed recoveries = 1.4% of ~570 episodes (v8i 4.2%), under the 2% rule; low-level skip 10.6% of options (v8i 0.7%) | VALID (training diagnostics) |
| R35 | Perception demonstrations (nearest-first, 150 training trees, same trees as the full-knowledge demos): 706 decisions (full knowledge 841), 4.7 per tree; reward per tree 27.0 vs 42.8, ratio 0.63 (perception lower on 129 of 150 trees, Wilcoxon p = 3e-20), the same ratio as R34 on the validation trees (51.0 / 80.5 = 0.63). 26% of options fail; 3 failed carries, all rescued by partial retrace, 0 failed recoveries (R29: 4.0% of episodes, different policy). 3.0 legal targets per decision vs 3.8 | VALID (demonstration data) |
| R34 | Rules under perception, no truth leak: nearest-first 51.0% within 243 s (full knowledge 80.5%: −29.5); all rules tied with nearest-first, random included (+1.3); keystone highest (+2.7, n.s.). Removing the leak changed nothing measurable (nearest +0.3; skips 8–9% in both), so the leak was NOT the cause of the extra failures; most likely contacts with hidden fruit plus failed-pose masking. 76% of reachable fruit ever detected; with no time limit 57–60% picked | VALID |
| R33 | Rules under perception, first version (sequencer accessibility from the TRUE position = truth leak): nearest-first 50.7% within 243 s vs 80.5% with full knowledge (−29.8); 23% of reachable fruit never detected; 24% of fruit attempts fail (7% contacts, 17% 'plan failures' with almost no MoveIt failures = the low level finds no pose at the detected position). Rules tied; easiest/lam0.5 point above nearest | SUPERSEDED by the no-leak re-run (diagnostic) |
| R32 | Camera mount refinement with tilt AND pan optimised: the adopted mount (−0.57, −0.19, 0.07), pan −30°, is the best position found, 75.8% at tilt 35° (normal tree) and 72.4% at tilt 30° (15% shorter tree); alternatives 0.6–0.75 m out at 20° behind −x reach the same. Final mount for the real rig: docs/RIG_SETUP.md | PROVISIONAL (geometry) |
| R31 | Camera on the robot's y-axis, tilt only (16:9): in front of the robot (y +0.25 / +0.35 / +0.45) only 42 / 36 / 21% of reachable fruit detected (canopy overhead); behind it (y −0.5 / −0.7 / −0.9) 69 / 71 / 70% at tilt 25–30°; the panned side mount 76%. A shorter tree makes the front camera worse (13% at 0.7 × height); the arm costs about 1–2 points from behind | PROVISIONAL (geometry) |
| R30 | v8i seed 0 (env-v5) vs nearest-first on validation trees at 243 s: best (= snapshot 1,250) 81.1%, +0.6 (−4.0 to +4.8); end of training 78.3%, −2.2 (−6.1 to +1.5). Both tied with nearest-first, as v7i in env-v4 (R26) | VALID (one seed) |
| R29 | v8i seed 0 training in env-v5 (training trees, with exploration): pretraining agreement 0.25 → 0.99 on 841 demos; reward 38.8 → 40.9 per tree; failed options 6.0% overall. 47 failed carries: partial retrace rescued 28 (60%), back-out 1; failed recoveries in 4.0% of episodes → the fruit-clearance decision rule (≤ 2%) is TRIGGERED | VALID (training diagnostics) |
| R28 | env-v5 rules: nearest-first still the reference (tied with lam0.5, keystone, quickest; random worse). Budget re-calibrated 214 → 243 s (nearest-first's 80% point). Retreat costs −0.1 to −7.2 points at 214 s per rule and almost no fruit. Stuck arms (4 tree runs) are self-collisions in folded postures. Pose selector: from below and from the robot side under every rule. Run-to-run SD per tree 10 points | VALID |
| R27 | First env-v5 attempt: an UNCHECKED 6 cm post-grasp retreat drags the wrist into wood and the basket; carries fail and the arm stays stuck (nearest-first 56 vs 72 picks on 12 trees, 3 trees collapse). Retreat now executed only if MoveIt validates the arm along it; carry recovery added | INVALID ENVIRONMENT (diagnostic; run stopped) |
| R26 | v7i/v7 (env-v4) vs nearest-first on validation trees: no learned model beats nearest-first; v7i tied at every snapshot (−2.1 to +1.8); v7 starts below and catches up by 2,000; v7i − v7 end of training +4.3 (+1.6 to +7.2), robust to fault trees | VALID (one seed each; 13 models, run eval_v7 22 Oct) |
| R25 | Remaining artefact in env-v4: start states in collision, mostly the gripper overlapping a fruit (72 of 90) or the scaffold margin (13), in about 5% of executions during demo top-up + v7i training | VALID (diagnostic, in progress) |
| R24 | Rules in the FINAL environment (env-v4, 1 cm wood margin): nearest-first 78.8%, still the best rule; only easiest and random clearly worse; contact artefact almost gone except under random | VALID, one run per rule |
| R23 | Cost of a wood clearance margin in MoveIt: 0.5 cm none measurable; 1 cm about 1 fruit of 194 and 3% of approach poses | VALID (census, one run) |
| R22 | v3 re-measurement (lateral fix, one session): nearest-first still the best rule (80.0%); v6r best = nearest (+0.5) and BEATS v5 best (+4.5, +1.4 to +7.6); learned models drift after decision 2,000 | VALID, one training seed each; robust to excluding the 5 flagged trees |
| R21 | After the lateral fix: the arm still makes physical contact with tree objects in Gazebo (mostly forearm vs laterals) on many trees; sustained contact makes it shake and causes start rejections on a few trees (9005, 9029) | VALID (diagnostic) |
| R20 | Simulator artefact: MoveIt rejects 0.8–20% of executions per session because the arm has not settled (start-state deviation); same v5 model 77.6% vs 75.9% across sessions. Explains R13 | VALID (diagnostic) |
| R19 | Residual nearest-first prior (v6r seed 0): no gain over nearest-first or over v5; training drifts away from its nearest-first start (2,000: 78.3%, 3,000: 73.1%) | SUPERSEDED by R22 (the "no gain over v5" part reversed) |
| R18 | Camera distance: at the robot base 18–48% detected; at 0.6 m with the 16:9 colour stream as good as the current 1 m mount (~75%) | PROVISIONAL (field of view nominal, foliage uncalibrated) |
| R17 | Learned sequencer (seed 0) against rules, full knowledge: worse than nearest-first by 2.8 points, level with the middle rules | SUPERSEDED by R22 |
| R16 | Botanical foliage model: share of reachable fruit seen and detected, by mount and leaf density | PROVISIONAL (leaf parameters and detection curve not yet calibrated) |
| R15 | Global-camera placement, no foliage: current mount sees 3% of reachable fruit | PROVISIONAL (no foliage, nominal field of view) |
| R14 | Fruit-order rules: order matters; nearest-first is the best rule; time budget 214 s | SUPERSEDED by R22 (pre-fix numbers) |
| R13 | Remaining plan failures are instant rejections, not timeouts | VALID (cause found: R20) |
| R12 | How often fruit block fruit (sequencing opportunity) | VALID (geometry only) |
| R11 | Planner, collision resolution and gripper roll | PROVISIONAL |
| R10 | Quickest-first and easiest-first are different rules | VALID (geometry only) |
| R9 | Stale collision objects: plan success 1.00 → 0.63 | VALID (diagnostic) |
| R8 | Reachability census varies by ±1 fruit on 2 of 30 trees | VALID |
| R7 | Tree generator and run-validity statistics | VALID |
| R6 | Cycle-time breakdown: carry and grasp dominate | PROVISIONAL |
| R5 | Nearest-posture IK goal: plan success 71% → 98% | PROVISIONAL |
| R4 | IK goal distance drives plan failures | PROVISIONAL |
| R3 | Low-level training curve flat | VALID, one seed |
| R2 | Final low-level model no better than best | VALID, one training seed |
| R1 | Pose selection: learned = random feasible pose (tie) | VALID, one training seed |
| — | Learned sequencer against rules (RQ2), 3 seeds | PENDING |
| — | Perception (RQ3), real robot (RQ4) | PENDING |

---


---
---

# PART A00. CAMERA REVISION 6-R137 (from 2026-12-04): the step away. Full knowledge = 6-R124.

**Every entry here is measured in 6-R137** = 6-R124 + the step away from a mapped fruit, camera environment only (R137). Folder `~/agri_ws/experiment_results/env6-R137/`. The full-knowledge definition is identical to 6-R124 (`FULL_KNOWLEDGE_SAME_AS = ("6-R124",)`, proved by check_step_away_bump), so full-knowledge results are quoted as 6-R124. **6-R137 camera rows are never pooled with 6-R124 camera rows.** Newest first.

## R152. [direct] [camera] [C1] RULE A: the camera order learner (seed 0, selected snapshot s0@4000) does NOT win against lam1.0, and is descriptively WORSE than nearest-first (−9.2 marketable fruit/h, −16.7 to −1.7). Wording case (D): a learned order adds no more than +1.5 vs lam1.0 and −1.7 vs nearest (upper 95% bounds) (2026-12-15, logged 2026-12-17)

**Setting.**
- Runs of `env6-R137/supervise/chain_o2.sh`:
  - demos `o1_demos_d` (150 trees, nearest-first) → training `o1_train_d`: `--imitation --free-finetune --seeds 0 --steps 5000`, live forecast, K = 3, ρ 149.4, cap 312 s. Two GazeboLinkLost auto-resumes, at decisions ≈ 500 and ≈ 3,250; supervise.sh resumed from the checkpoint.
  - selection `o1_sel_d` (trees 9200–9229, snapshots 1000–5000, frozen R111 rule: the highest marketable) → **s0@4000** (164.2 marketable vs nearest 163.4 on those trees);
  - validation `o1_val_d` (9000–9059, 2026-12-15 08:01 → 11:53) + `o1_val_d_x` (9400–9459, 11:55 → 15:46).
  - o1_val_d first crashed (2026-12-14 22:08): a learned-only run crashed the shared budget calibration. Fixed in 539d033 and smoke-tested. The learner's cap became 312 s; the imported 232 s never bound.
  - Health limits PASS on both validation runs: 0 settle failures, 0 fallbacks, 0 onsets, every contact stop reversed ok; no supervise restarts.
- **Revision 6-R137**, **objective C1**, **[camera]**, **[direct]** (fruit to fruit), **one training seed (0)**.
  - The pose level is the C1 selector `lowlevel_v4dpt_contact_lambda0.0_seed0_final` (718dcd28…, R150), executing the poses.
  - The forecast in slot 13 is **live, K = 3**.
  - Model `hier_v9ifdpt_cnt_fclive_k3_plsel_contact` (SetQNetworkCount, average reward + LEAVE).
- Comparators: o1_cal (R151), the same 120 trees and settings. lam1.0 is the frozen comparator; nearest-first is descriptive. nearest and lam1.0 ran under the imported 232 s cap, but their longest episodes were 156 s or less, so no cap bound on either side.
- Folders:
  - `env6-R137/eval_v6_perception_touch_direct_llv4dpt_contact_final_armslearned_order_fclive_k3_hier_v9ifdpt_cnt_fclive_k3_plsel_contact_contact/` (9000–9059);
  - `…_plsel_contact_x_contact/` (9400–9459).
- Readings, frozen v2 (`supervise/frozen_v2.sha256`, verified by the chain):
  - `c1_order_rule_a.py read d` (d52958ae…) → `analysis/c1_order_rule_a_reading_d.txt`;
  - `c1_order_rule_a_wording.py d` (66278384…, run by post_rule_a.sh 15:47) → `analysis/c1_order_rule_a_wording_d.txt`;
  - selection `analysis/c1_order_selection_d.json`.
  - Paired percentile bootstrap over trees, 20,000 resamples, seed 0.
- Logged two days late, because the session's hourly check did not fire after 15 Dec 10:25. See the note at the end.

**Status: VALID** (the frozen reading; one training seed).

**The verdict, quoted.**
- rule_a.py's own line: `VERDICT [direct] (seed 0): does NOT win (one training seed; MDE80 11.5)`. No "WIN ON SEED 0, PENDING" line was printed.
- The wording table's WIN_lam1.0 = **False**: it AGREES (post_rule_a.sh: "agree").
- **Wording case (D):** "adds no more than **+1.5** marketable fruit/h vs lam1.0 / **−1.7** vs nearest-first (upper 95% bounds; MDE80 10.8)".
- Only case (A) would have supported "learned beats heuristics".
- By the sequential-seed rule, **seed 1 is NOT opened** (no seed-0 headline win).

**1. The arms, 120 trees.**

| arm | fruit/h | marketable | harvest | G | selector drops /100 attempts | order LEAVEs /tree |
|---|---|---|---|---|---|---|
| learner s0@4000 | 154.7 | **142.9** | 62.8% | 20.6 | 9.0 | 0.20 |
| END model (descriptive) | 158.6 | 148.8 | 61.1% | 16.0 | 10.1 | 0.24 |
| lam1.0 (frozen comparator) | 160.2 | 149.4 | 66.2% | 17.7 | 13.6 | 0.00 |
| nearest-first | 163.5 | **152.0** | 69.2% | 18.4 | 10.1 | 0.00 |

**2. Learner minus the comparators, marketable fruit/h** (paired; the pooled 120 trees are the verdict).

| | pooled 120 | 9000–9059 | 9400–9459 |
|---|---|---|---|
| learner − lam1.0 | **−6.6 (−14.6 to +1.5)**, MDE80 11.5 | −11.3 (−24.2 to +1.3) | −1.6 (−11.1 to +7.7) |
| learner − nearest | **−9.2 (−16.7 to −1.7)**, MDE80 10.8 | −3.1 (−14.2 to +7.8) | −15.5 (−25.3 to −5.3) |

- **The signs agree across the tree sets** (negative in both blocks, against both comparators), so there is no "not consistent across tree sets" flag.
- Also learner − lam1.0: fruit/h −5.5 (−12.6 to +1.6); G +2.9 (−2.7 to +8.8).
- **Headline criteria:**
  - 1 (marketable CI lower bound > 0): **False**;
  - 2 (fruit/h ≥ −10): True;
  - 4 (G ≤ +5): True.
- **Secondary (old) reading, with criterion 3 (harvest ≥ −5 points):** True. The learner would still not win.

**3. Abandonment (the user's principle: the learner decides when to leave).**
- Harvest vs lam1.0: **−3.5 points (−7.3 to +0.3)**; vs nearest −6.5 points. The learner LEAVEs 0.20 times per tree; the rules never do.
- Abandonment-cost sensitivity, marketable_c difference vs lam1.0:

| c | difference | 95% CI |
|---|---|---|
| 0.10 | −7.6 | −16.1 to +0.9 |
| 0.25 | −9.1 | −18.6 to +0.1 |
| 0.50 | −11.6 | −23.3 to −0.6 |
| 1.00 | −16.7 | −33.6 to −1.1 |

- **Break-even c*: none at c ≥ 0.** The learner leaves more fruit behind (+10.1 left per hour) AND is already behind. Pricing what it leaves only widens the gap: its abandonment does not buy throughput.

**4. Distribution shift** (the selector's per-attempt rates, learned order vs nearest-first):

| rate | learned order | nearest-first |
|---|---|---|
| picked | 79.8% | 79.2% |
| plan_fail | 7.8% | 7.4% |
| contact | 3.4% | 3.3% |
| dropped | 9.0% | 10.1% |

The learner does not send the selector into states where it performs worse. The loss is in the ORDER, not in the execution.

**5. Selection optimism, again.**
- The R111-selected snapshot s0@4000 scored best on the 30 selection trees, but on the validation trees it is behind the END model: −6.0 marketable (−14.2 to +2.3), descriptive. The health files give the fruit/h per block for the three saved models:

| model | 9000–9059 | 9400–9459 |
|---|---|---|
| best | 163.4 | 154.9 |
| END | 161.9 | 155.0 |
| s0@4000 | 155.0 | 154.4 |

- Like lam1.0's lead in R151, a choice made on few trees did not carry over. The frozen rule picked s0@4000 before any validation data, so the headline stays s0@4000. No other model is promoted afterwards.
- On contacts, s0@4000 has more wood contacts and contact stops than the best and END models (wood 43 / 43 vs 37 / 31 and 31 / 32; stops 55 / 48 vs 41 / 39 and 41 / 37 on 9000–9059 / 9400–9459).

**Reading.**
- **Under the global camera, fruit to fruit, a learned order (one seed, the C1 selector executing, the live forecast as input) does not beat the heuristics; it is significantly behind nearest-first** (−9.2 marketable fruit/h pooled, the signs consistent across both tree sets). The bound is tight: whatever a learned order could add is at most +1.5 over lam1.0 and is negative against nearest-first, both upper 95% bounds.
- This matches the earlier findings:
  - no order rule beats nearest-first under the camera (R134, R135, R147);
  - the offline order headroom through travel is ≈ 3 fruit/h (R141);
  - the pre-set prior for a win was < 20%.
- The learner's distinctive behaviour (LEAVE, a lower harvest) costs throughput rather than saving time. Its value forecast (R151) does not translate into a better order here. Whether the forecast is used at all is Rule C's question (E11, the forecast OFF), together with the user's circle-back on the upward feedback link (ROBUSTNESS_PLAN, 5 hypotheses).
- **The attention arm stays OFF.** Its trigger (a) is now MET: the count-fixed learner fails criterion 1 (marketable). But gate (b) FAILED in R147 (TSP − nearest-first marketable −7.1, −18.7 to +3.4), so by the pre-set rule (ROBUSTNESS_PLAN "(2) ATTENTION ARM") there is no attention arm: "no route gain for a richer network to find".
- **Limits:** one training seed; 5,000 decisions; [direct] only (the basket comes at the very end); the global camera only (the wrist camera next). The R151 note applies: lam1.0 is slightly below nearest-first on these 120 trees, so the frozen comparator is the weaker heuristic, and the learner − nearest line is the stricter test.

**What ran afterwards (for the record; no result).**
- chain_o3 merged order-v3 (efecca8, suite PASS) and passed smoke_fg_d (fgreedy).
- It then **HELD at smoke_vs_d (2026-12-15 16:23)**, a code error in the shortest ablation with the live forecast: at reset, `order_c1_env._fc_rows_compute` calls shortest's pose rule before any target fruit is set (`orange_position` is None → TypeError in `_get_candidate_pose`). The same path would also break the 2×2 cell (nearest × shortest).
- The hold stopped the whole chain as designed, so fgreedy (R153), the shortest ablation (R154), F-CF on new trees (R155) and the 2×2 cell (R156) **did NOT run** before the user's leave.
- The session's hourly check did not fire for ≈ 45 h, so the hold was not seen on 15 Dec.

 the selector's forecast ranks fruit at one moment better than geometry (F-CF, first decision) and passes Q10 (live forecast chosen, the replay faithful); calibration on 120 trees shows lam1.0's lead over nearest-first does NOT replicate on new trees (2026-12-14)

**Setting.**
- Runs of `env6-R137/supervise/chain_o2.sh` (user go 2026-12-12, "Launch, continue overnight"):
  - `o1_fcf_d1_d` (2026-12-12 11:17 → 16:21);
  - `o1_cal_d` (16:23 → 19:04; held 19:04 → 2026-12-13 09:58 on a health-check setup slip, see OVERNIGHT_NOTES; no result affected);
  - `o1_cal_d_x` (2026-12-13 10:00 → 12:42).
  - Health limits PASS on both calibration runs: 0 settle failures, 0 fallbacks, 0 onsets, every contact stop reversed ok.
- **Revision 6-R137**, **objective C1** (frozen weights; motion log v2), **[camera]**, **[direct]** (fruit to fruit).
  - The pose level is the **C1 selector** (`lowlevel_v4dpt_contact_lambda0.0_seed0_final`, 718dcd28…, R150), executing the poses.
  - The forecast is **live, K = 3** (its max Q on 3 live replays; K by the pre-set reliability rule, `analysis/c1_ik_K_d.json`).
- Folders:
  - `env6-R137/eval_v6_perception_touch_direct_llv4dpt_contact_final_order_fclive_k3_contact/` (F-CF, `fcf_d1.json`);
  - `…_armsnearest-lam1.0_order_fclive_k3_contact/` (9000–9059) and `…_order_fclive_k3_x_contact/` (9400–9459).
- Readings (frozen v2, ROBUSTNESS_PLAN 00b41fc): `c1_order_constants.py` (ee4a64a5…) and `c1_q10_gate.py` (c2c3a648…). Descriptive: `run_fcf_eval.py --score`, `c1_fcf_d1_paired.py`, `c1_cal_summary.py`. Outputs in `env6-R137/analysis/`.
- **The training was started BEFORE this entry** under the user's one-time exception (2026-12-12): the Q10 gate is frozen and the chain holds on any failure. This entry was due 2026-12-13 and was written 2026-12-14, because the session's hourly check did not fire for ≈ 23 h.

**Status: VALID** (descriptive groundwork; Q10's decision is pre-set). [direct] only (user priority); the basket comes at the very end.

**1. F-CF at the first decision (same state, every candidate attempted from it; 58 trees with ≥ 2 same-state candidates; repeats on every 2nd tree).**

| forecast | ranking accuracy (pairs) | top-1 (chance 31.2%) | regret vs the best candidate (fruit) |
|---|---|---|---|
| live (the selector's value, K = 3) | 62.5% (57.1–68.3) | 43.1% | 0.137 (0.079–0.205) |
| census (R53's max Q) | 61.6% (56.3–67.6) | 46.6% | 0.152 |
| (b) number of legal poses | 54.4% (47.9–61.1) | 43.1% | 0.218 |
| (b) minus the shortest travel | 49.9% (43.5–56.7) | 27.6% | 0.281 |
| nearest-first's pick | — | 34.5% | 0.323 (0.228–0.424) |
| repeat ceiling (two tries of the same candidates) | 59.2% (51.4–68.8) | — | — |

PAIRED (bootstrap over trees, 20,000, seed 0):
- live − (number of legal poses), ranking: **+8.1 points (+1.1 to +14.9)**;
- live − census: +0.9 (−4.4 to +6.0);
- regret(nearest) − regret(live) = **+0.186 fruit per first decision (+0.099 to +0.279)**;
- on the same 28 repeated trees, live vs the repeat ceiling: −3.4 points (−14.1 to +8.8): indistinguishable from the ceiling.

**2. The determinism smoke (`smoke3_fcfdet_d`, tolerant state comparison).**
- A reset reproduces the state exactly: joints ≤ 0.0002 rad, the same fruit, on every tree.
- After 1–3 attempts the states diverge: 0.07–3.8 rad of joint difference, once a different known-fruit set. IK randomness makes the same attempt end in different postures.
- So, by the pre-set rule, F-CF ran at decision 1 only. The agreed decision-4 version with averaging over posture draws runs after Rule A.

**3. Calibration: nearest-first and lam1.0, 120 trees, the selector executing.**

| arm | trees | fruit/h | marketable | harvest | F / W / B per 100 picks | ended by contact /100 | m / rad / s per pick |
|---|---|---|---|---|---|---|---|
| nearest | 120 | 163.5 | **152.0** | 0.692 | 13.7 / 14.3 / 43.8 | 4.1 | 1.60 / 14.0 / 5.06 |
| nearest | 9000–9059 | 158.3 | 146.1 | 0.665 | 16.2 / 14.0 / 42.5 | 6.1 | 1.71 / 14.9 / 5.37 |
| nearest | 9400–9459 | 168.9 | 158.2 | 0.721 | 11.2 / 14.6 / 45.1 | 2.1 | 1.48 / 13.0 / 4.76 |
| lam1.0 | 120 | 160.2 | **149.4** | 0.662 | 12.9 / 14.1 / 43.5 | 3.4 | 1.62 / 14.0 / 5.07 |
| lam1.0 | 9000–9059 | 165.1 | 154.4 | 0.673 | 13.4 / 12.1 / 39.4 | 2.6 | 1.56 / 13.4 / 4.87 |
| lam1.0 | 9400–9459 | 155.1 | 144.4 | 0.650 | 12.4 / 16.2 / 48.1 | 4.3 | 1.68 / 14.6 / 5.29 |

lam1.0 − nearest, marketable fruit/h (paired):
- 9000–9059: +8.2 (−3.6 to +19.5) (R147 with shortest poses: +6.0, −6.1 to +17.8);
- **9400–9459: −13.9 (−24.0 to −3.8)**;
- **all 120: −2.6 (−10.8 to +5.3)**.

**4. Constants (frozen `c1_order_constants.py`):**
- ρ = **149.4** marketable fruit/h (lam1.0, 120 trees, under the selector's poses; a training parameter, not a claim);
- time cap = **312 s** (2 × nearest-first's longest episode on 9000–9029, 156.2 s).

**5. Q10 (frozen v2), o1_cal nearest, 582 attempts on 120 trees.**
- **Faithfulness:** replay-vs-execution pose match 75.8%, replay-vs-replay 75.4% (N = 582), difference **+0.3 points (−3.2 to +4.0): FAITHFUL**. The mismatch is IK noise only.
- **Consecutive-pair ranking on r_HL** (456 pairs):
  - **live 64.3% (59.4–69.1)**;
  - census 63.6% (59.1–68.1);
  - number of legal poses 53.5% (49.3–57.8);
  - minus the shortest travel 62.5% (58.0–67.0).
- **Calibration on r_sel** (descriptive): live pays accuracy 80.4% against a base rate of 74.6%. The forecast is about right at low values but OVER-estimates at the top: a mean forecast of +0.64 → realized +0.50.
- **DECISION: forecast_mode = live.** Passing = some signal, not usefulness (Rule C).

**Reading.**
- **The selector's value estimate carries same-moment information that geometry does not.** At one decision state it ranks fruit better than the number of legal poses (+8.1 points), and its top pick loses 0.19 fruit less than nearest-first's at the first decision. Its ranking is indistinguishable from the repeat-noise ceiling, so a single attempt is about as noisy as the forecast's error.
  - Learning pays here as an ESTIMATOR, passed upward, while the selector's ACTIONS only equal shortest (R149, R150).
  - Whether the order learner (or the agreed forecast-greedy rule) turns this into fruit/h is Rule A's / fgreedy's question. The first-decision hint is ≈ +5 marketable fruit/h, below the 120-tree MDE (≈ 11–12).
- **Across consecutive attempts, minus-shortest-travel ranks as well as the forecast** (62.5%), although at ONE state (F-CF) it is at chance. Across states the move length tracks time, which the gain prices; at a single state it does not separate the fruit. The forecast is the only signal that ranks well in both views.
- **lam1.0's lead over nearest-first does NOT replicate on new trees.** Chosen as the best rule on 9000–9059 (R147; +8.2 here), it is significantly WORSE on the 60 never-used trees 9400–9459 (−13.9) and level overall (−2.6). This is the selection optimism flagged in advance (Rule A note C4; agri-ws-54).
  - **Consequence for Rule A (frozen):** its comparator lam1.0 is now slightly below nearest-first on the 120 trees (149.4 vs 152.0 marketable), so the frozen bar is LOWER than nearest-first's. The Rule A entry must quote the learner − nearest difference (printed descriptively) beside the frozen verdict.
  - The thesis's best-vs-best design (the best rule chosen in advance, confirmed on new trees) is the right protection; this is a worked example of why.
- The 9400–9459 trees are easier for nearest-first (168.9 vs 158.3 fruit/h). Every comparison is paired by tree, so this does not bias a difference.
- **Explanation, written BEFORE any learner data (agri-ws-54, 2026-12-14): the two tree blocks disagree beyond noise.**
  - lam1.0 − nearest is +8.2 (SE ≈ 5.9) on 9000–9059 and −13.9 (SE ≈ 5.2) on 9400–9459: a difference of 22.1, SE ≈ 7.8, **z ≈ 2.8**.
  - The likely reason is selection: lam1.0 became the comparator BECAUSE it scored best on 9000–9059 (R147). That block carries its selection luck (winner's curse / regression to the mean), and 9400–9459 is the first clean read of lam1.0.
  - Pre-registered for every order-learner reading (ROBUSTNESS_PLAN): learner − lam1.0 and learner − nearest are reported per block and pooled. **The pooled 120-tree interval is the verdict**; if the per-block signs disagree, the reading adds "not consistent across tree sets"; no block is dropped or preferred afterwards.

## R150. [direct] (first; [basket] at the end) [camera] [C1] DECISION: for the camera order learner the pose level is the LEARNED contact-aware selector, not shortest. This is a design choice for consistency of the hierarchy, made after R149's tie; shortest is kept as an ablation (2026-12-11)

**Setting.** A method decision; no new measurement except the smoke finding below.
- Revision 6-R137, objective C1, [camera].
- It applies to every order-learner run from now on: fruit to fruit first, basket at the very end (user priority, 2026-12-11).
- Decided by the user in agri-ws-17's session ("yes go ahead but its crucial to the thesis that we log why we did this, we can keep shortest pose as an ablation study"), after a joint review by agri-ws-17 and agri-ws-54.

**Status: DECISION** (in force). R149's verdict is unchanged: the contact-aware selector does NOT win (frozen fc73335f). This decision does not claim it is better.

**What was decided.**
- The order learner's pose level = the contact-aware camera pose selector, END models:
  - `lowlevel_v4dpt_contact_lambda0.0_seed0_final` (fruit to fruit, sha256 718dcd28…);
  - `lowlevel_v4pt_contact_lambda0.0_seed0_final` (basket, 596847fa…).
- It executes the poses, and its own value supplies the order learner's forecast (R53's feedback loop).
- R149's pre-set consequence ("shortest unless the selector wins") is overridden for the order-learner programme.
- Shortest remains the pose level of every result logged so far (R142–R149), and it is kept as an ABLATION of the order learner (below).

**Why: the reasons, in order.**
1. **A finding (smokes, 2026-12-11): IK is stochastic, so shortest's executed pose is not a function of the decision state.**
   - The IK feasibility sweep and the IK goal configurations differ between calls at the same state.
   - Example: tree 9000, first decision, right after reset (an identical state). A replay found pose 9 where execution found no reachable pose (skip) in one run, and the reverse in the other.
   - So a forecast computed at decision time for "the pose shortest will execute", (a′), matched the executed pose in only 14/18 (census version) and 12/18 and 10/16 (execution replay) of smoke attempts.
   - With shortest executing, the forecast is the selector's value of a pose chosen by a rule the selector does not model, under IK randomness both share. It could only be patched by averaging replays of the rule.
2. **Consistency of the hierarchy.** With the selector executing, the forecast is the actor's own value: max_a Q(o, a) for the action it takes, a = argmax_a Q(o, a), from the same network on the same kind of observation (a live replay). The feedback loop from the lower to the upper level (R53, Rule C) is then the real one: the network that acts reports upward.
3. **At no measured cost.** R149, marketable fruit/h, selector − shortest:
   - fruit to fruit +0.2 (−11.0 to +10.9);
   - basket +3.9 (−5.6 to +13.3);
   - fewer wood events and brushes;
   - harvest −2.9 / −4.1 points.
   Under the user's harvest principle (Rule A reads harvest as reported, not as a guard), this costs nothing measurable.
4. **The rig.** The system tested on the real UR5e (`experiment_results/RIG_CANDIDATES.md`) is then the system studied in simulation, not a side variant.

**Note added 2026-12-12, after the IK-draw diagnostic** (`diag_ik_draws.py`, 3 trees per cycle, indicative only):
- R150 rests on the LOGIC (the forecast = the actor's own value), not on a measured consistency gain.
- The selector's own pose agreed with itself across two replays more often than shortest's in fruit to fruit (85.7% vs 44.4%) but less often in the basket (60% vs 77.8%). On 3 trees that is not established either way; the o1_cal logs (120 trees) measure it properly.
- The diagnostic is consistent with pure IK noise in every pass: replay-vs-execution match ≈ replay-vs-replay match, all CIs contain 0.
- The pre-set reliability rule gives K = 3 for both cycles. The selector's max-Q reliability with one replay is 0.857 (fruit to fruit) and 0.889 (basket), below 0.9; 0.947 / 0.960 with K = 3. Recorded in `env6-R137/analysis/c1_ik_K_<c>.json`.

**What it is NOT.**
- Not a claim that the learned selector beats shortest (R149: it does not).
- Not a choice made on a favourable result: the result was a tie.
- The thesis line for the pose level stays: "a learned pose selector matches, and does not beat, a one-line rule". The pose level is learned for consistency, not for performance.

**Conditions (part of the re-freeze, before any order-learner data).**
1. **ρ and the time cap are re-derived under the selector's poses** from the fresh calibration run, by a frozen script, not from shortest's runs (156.6 / 218 s):
   - ρ := o1_cal lam1.0 marketable fruit/h (120 trees);
   - cap := 2 × nearest-first's longest episode, trees 9000–9029.
2. **The forecast is the selector's max Q on a LIVE execution replay** (fresh IK sweep, live masks), not the census path.
   - The number of independent replays averaged, K, is set by a pre-set reliability rule from the IK-draw diagnostic: K = 1 if var_between / (var_between + var_within) ≥ 0.9, else K = 3.
   - The Q10 sanity check becomes distributional: the replay matches execution as often as two replays match each other (within ±5 points, or the CI of the difference contains 0); otherwise STOP.
3. **Every gate and runner that asserted shortest now asserts the selector:** pose_rule absent, low level = the cycle's C1 END model.
4. **Risk noted: distribution shift.** The selector was trained under nearest-first's states, and the learned order may lead it elsewhere (shortest is distribution-free). Checked descriptively: the selector's per-attempt outcomes under the learned order vs under nearest-first.
5. **Two levels can now drop fruit:** the selector's free skip and the order learner's LEAVE. Each level's rate is reported per arm, so a harvest change is attributed to the right level.

**The shortest ABLATION (agreed by the user: "we can keep shortest pose as an ablation study").**
- (i) Evaluation-only, planned: the trained order learner evaluated with shortest executing the poses (same trees, same forecast input). This is the pose level's effect under the learned order.
- (ii) Training variant, on the user's go: an order learner trained with shortest poses (the (a′) forecast as designed 2026-12-09).
- Both are read descriptively unless a rule is frozen for them first.

## R149. [basket] [direct] [camera] [C1] The contact-aware pose selector does NOT win in either cycle (frozen win rule fc73335f); the pose level stays SHORTEST in both. In fruit to fruit it closes the learned selector's gap to shortest (+0.2) and beats random and the full-knowledge-trained selector by ≈ 12 marketable fruit/h (2026-12-11)

**Setting.**
- **Training:** `train_pose_selector_contact.py` [--direct] --seeds 0 (5,000 primitives, return per attempt, ρ = its own marketable rate), runs `train_c1_ll_b` / `train_c1_ll_d` of `env6-R137/supervise/chain_c1_ll.sh` (user go 2026-12-07, "Go ahead").
  - **Two resumes from checkpoints, both infrastructure (see `env6-R137/supervise/OVERNIGHT_NOTES.md`):**
    - train_c1_ll_b resumed at **4003/5000** after the machine crash of 2026-12-08 ~16:25 (no shutdown record; agri-ws-54 relaunched the chain at 16:33, user's go);
    - train_c1_ll_d resumed at **1003/5000** after a GazeboLinkLost at 2026-12-09 02:01 (step 1437; supervise.sh restarted the simulator, attempt 1 of 6).
  - Each resume reloads the checkpoint zip and the replay buffer, so the steps after the checkpoint were re-run (≈ 250 and ≈ 430).
  - Learned ρ: basket 120.1, fruit to fruit 155.4 marketable fruit/h.
  - Meta gate PASS: hidden + travel inputs, 6-R137, C1, ρ = marketable.
  - Best vs final on 30 in-training validation trees: basket 122.6 / 123.4, fruit to fruit 152.7 / 152.4 marketable (descriptive; the pre-named model read below is the END model).
- **Evaluation:** `c1_ll_b` (2026-12-09 17:02 → 18:23) and `c1_ll_d` (18:25 → 19:40): `run_contact_eval.py --perception [--direct] --trees 60 --arms nearest --low-level <END model>`. END models `lowlevel_v4pt_contact_lambda0.0_seed0_final` / `lowlevel_v4dpt_contact_lambda0.0_seed0_final`. **Health limits PASS** on both (0 onsets, 0 settle failures, 0 fallbacks, every contact stop reversed ok, zero-pick trees 3 each).
- **Revision 6-R137**, **objective C1** (weights firm 0.30 / wood 0.125 / brush 0.025, frozen; motion log v2). Folders:
  - `env6-R137/eval_v6_perception_touch_llv4pt_contact_final_armsnearest_contact/`;
  - `env6-R137/eval_v6_perception_touch_direct_llv4dpt_contact_final_armsnearest_contact/`.
- **[camera]**, both cycles; **order nearest-first**; trees 9000–9059. Comparators: the R148 arms (shortest = c1_rules nearest, random, the full-knowledge-trained selector, [oracle]).
- **Reading:** the FROZEN `env6-R137/analysis/c1_win_rule.py` (sha256 fc73335f122d1f11, verified before the run) → `c1_win_rule_reading.txt`. All gates passed (6-R137, C1 frozen weights, motion log v2, seeds 9000–9059, per-tree reach counts identical across arms, percept contact cost = recomputed cost).
- The reading ran on 2026-12-11 13:58, not on 2026-12-09 ~19:45: the session's hourly check did not fire in between. Nothing else ran in that gap.

**Status: VALID** (validation; thresholds and wood weight PROVISIONAL). One training seed per cycle.

| cycle | arm | fruit/h | marketable | harvest | guard G /100 picks | F / W / B per 100 picks | tool m per pick |
|---|---|---|---|---|---|---|---|
| [basket] | **C1 selector** | 143.0 | 122.8 | 65.3% | 41.5 | 36.6 / 12.9 / 61.6 | 2.06 |
| [basket] | shortest | 142.7 | 118.9 | 69.4% | 47.1 | 40.8 / 20.6 / 74.4 | 2.27 |
| [basket] | random | 137.6 | 119.2 | 67.9% | 38.6 | 30.9 / 20.2 / 63.1 | 2.40 |
| [basket] | FK-trained selector | 140.3 | 121.4 | 66.5% | 39.0 | 32.5 / 18.0 / 61.0 | 2.23 |
| [basket] | [oracle] | 147.2 | 127.6 | 67.6% | 36.2 | 31.5 / 15.9 / 75.9 | 2.10 |
| [direct] | **C1 selector** | 163.4 | 150.8 | 65.9% | 20.8 | 16.4 / 13.3 / 45.6 | 1.56 |
| [direct] | shortest | 163.2 | 150.6 | 68.8% | 20.8 | 14.8 / 18.2 / 38.6 | 1.66 |
| [direct] | random | 154.3 | 139.2 | 70.6% | 26.9 | 19.4 / 21.5 / 51.7 | 1.85 |
| [direct] | FK-trained selector | 155.6 | 138.8 | 68.2% | 28.2 | 22.6 / 19.7 / 60.3 | 1.87 |
| [direct] | [oracle] | 171.2 | 159.8 | 69.1% | 16.0 | 13.1 / 12.7 / 46.4 | 1.47 |

| cycle | C1 selector − best heuristic (DECIDES) | marketable (95%) | fruit/h | harvest pts | G | criteria 1 / 2 / 3 / 4 | verdict |
|---|---|---|---|---|---|---|---|
| [basket] | − random (best by marketable) | +3.5 (−4.9 to +11.8) | +5.4 | −2.6 | +2.9 | **F** / T / T / T | **does NOT win** |
| [direct] | − shortest | +0.2 (−11.0 to +10.9) | +0.3 | −2.9 | +0.0 | **F** / T / T / T | **does NOT win** |

Descriptive (95% paired CIs):
- [basket]:
  - vs shortest: marketable +3.9 (−5.6 to +13.3), G −5.5 (−16.2 to +5.0), harvest −4.1 pts;
  - vs FK-trained selector: +1.4 (−8.0 to +10.4).
- [direct]:
  - **vs random +11.7 (+0.3 to +22.1)**, harvest −4.7 (−8.9 to −0.6) pts;
  - **vs FK-trained selector +12.0 (+1.3 to +22.5)**, G −7.4 (−15.5 to +0.3);
  - vs [oracle] −9.0 (−22.8 to +3.7).

**Reading.**
- **Pre-set consequence: the pose level is SHORTEST in both cycles** for the camera order-learner work (POST-CHAIN QUEUE). By Q10, the order learner's forecast is decided by the calibration run in both cycles: (a′) = the C1 selector's Q at shortest's pose; fallback (a), then (b).
- **Both fail on criterion 1 only** (marketable gain not shown); the guard rails (throughput, harvest, contacts) all hold on the point estimates.
- **[direct]: training with the contact cost closed the learned selector's gap.** The FK-trained selector was ≈ 12 marketable fruit/h below shortest (R148); the C1 selector equals shortest (+0.2). It is ≈ 12 above both random and the FK-trained selector, with intervals excluding 0. It does not beat shortest: a learned pose selector matches, not exceeds, a one-line rule.
- **[basket]:** the C1 selector is level with every heuristic. It makes fewer wood events (12.9 vs 20.6 per 100 picks for shortest) and brushes (61.6 vs 74.4), and moves less (2.06 vs 2.27 m per pick). But it harvests ≈ 4 points less than shortest, and no marketable difference is shown.
- **Harvest is lower than every heuristic in both cycles (−2.6 to −4.7 pts):** the selector skips more attempts. It stays within the −5-point guard rail.
- **[oracle] headroom** stays unmeasurable (−4.8 basket, −9.0 fruit to fruit, intervals include 0).
- Caveats: one seed; 60 trees (MDE ≈ 10 basket, ≈ 15–17 fruit to fruit, marketable); the basket's best heuristic was random by point estimate (118.9 vs 119.2 for shortest).

## R148. [basket] [direct] [camera] [C1] The pose arms under the contact-aware objective: shortest is the best non-oracle pose rule in fruit to fruit (random and the full-knowledge-trained selector lose ≈ 11 marketable fruit/h); in the basket no arm differs from shortest; the [oracle] ceiling is not measurable in either cycle (2026-12-08)

**Setting.**
- Runs `c1_rand_b`, `c1_rand_d`, `c1_sel_b`, `c1_sel_d`, `c1_oracle_b`, `c1_oracle_d` of `env6-R137/supervise/chain_c1_evals.sh` (user go 2026-12-06), 2026-12-07 16:02 → 2026-12-08 01:50 (overnight; fixed-setting evaluations auto-continue, logged the next morning). **Health limits PASS on all six** (`env6-R137/analysis/auto_c1_<run>.txt`: 0 onsets, 0 settle failures, 0 fallbacks, every contact stop reversed ok; zero-pick trees 1–2 per run).
- **Revision 6-R137**, **objective C1** (contact-aware class `ClusterFullTreeContactEnv` via `run_contact_eval.py`; weights firm 0.30 / wood 0.125 / brush 0.025 fruit per event, frozen; motion log v2). Folders `env6-R137/eval_v6_perception_touch[_direct]_pose{random,oracle}[_llv4d_ft]_armsnearest_contact/` and `env6-R137/eval_v6_perception_touch[_direct][_llv4d_ft]_armsnearest_contact/` (the selector).
- **[camera]**, both cycles: **[basket]** and **[direct]** (fruit to fruit; carry-down low level `lowlevel_v4d_ft_lambda0.0_seed0_selected`), policies from 6-R88. **Order: nearest-first**, until done. Trees 9000–9059.
- **Pose arms:** random = a random eligible pose; selector = the pose selector trained under full knowledge (as R140; not the C1-trained selector, which is c1_ll); [oracle] = the per-attempt oracle pose (a bound, as R139/R140). **Reference: SHORTEST** = the nearest-first rows of `c1_rules_b` / `c1_rules_d` (R146 / R147; same trees, same order, same low level).
- Marketable fruit/h = (picks − C1 contact cost) · 3600 / Σ(T + 30); events by the C1 definition (= R144 v2). Paired percentile bootstrap over trees, 20,000, seed 0.
- Script `env6-R137/analysis/c1_pose_arms_summary.py b|d` → `c1_pose_arms_summary_b.txt` / `_d.txt` (descriptive, written after the runs; asserts 6-R137, C1, `_contact` folder, cycle, trees 9000–9059). **Not the C1 win rule** (that reads the C1-trained selector, c1_ll_b/d).

**Status: VALID** (validation; thresholds and wood weight PROVISIONAL). Never pooled with the throughput-only pose arms of R139 / R140 (same behaviour, no C1 logging) or across cycles.

| cycle | arm | fruit/h | marketable | harvest frac. | F / W / B per 100 picks | ended by contact /100 | tool m / joint rad / motion s per pick | arm − shortest: fruit/h | marketable |
|---|---|---|---|---|---|---|---|---|---|
| [basket] | shortest | 142.7 | 118.9 | 0.694 | 40.8 / 20.6 / 74.4 | 7.6 | 2.27 / 19.0 / 6.42 | — | — |
| [basket] | random | 137.6 | 119.2 | 0.679 | 30.9 / 20.2 / 63.1 | 6.9 | 2.40 / 20.9 / 6.72 | −5.1 (−11.4 to +1.6) | +0.3 (−7.6 to +8.5) |
| [basket] | selector (full-knowledge-trained) | 140.3 | 121.4 | 0.665 | 32.5 / 18.0 / 61.0 | 7.0 | 2.23 / 19.5 / 6.46 | −2.4 (−10.0 to +5.3) | +2.4 (−6.8 to +11.6) |
| [basket] | [oracle] | 147.2 | 127.6 | 0.676 | 31.5 / 15.9 / 75.9 | 6.9 | 2.10 / 18.0 / 5.94 | +4.5 (−3.0 to +11.7) | +8.6 (−1.2 to +17.5) |
| [direct] | shortest | 163.2 | 150.6 | 0.688 | 14.8 / 18.2 / 38.6 | 7.2 | 1.66 / 14.5 / 5.26 | — | — |
| [direct] | random | 154.3 | 139.2 | 0.706 | 19.4 / 21.5 / 51.7 | 8.3 | 1.85 / 17.1 / 5.91 | **−8.9 (−17.2 to −0.5)** | **−11.4 (−20.9 to −1.9)** |
| [direct] | selector (full-knowledge-trained) | 155.6 | 138.8 | 0.682 | 22.6 / 19.7 / 60.3 | 10.7 | 1.87 / 16.5 / 5.74 | −7.6 (−16.6 to +1.7) | **−11.8 (−22.2 to −1.1)** |
| [direct] | [oracle] | 171.2 | 159.8 | 0.691 | 13.1 / 12.7 / 46.4 | 7.2 | 1.47 / 13.0 / 4.69 | +8.1 (−1.6 to +17.6) | +9.2 (−1.8 to +20.3) |

**Reading.**
- **[direct]: shortest is the best non-oracle pose rule under C1.** Random and the full-knowledge-trained selector both lose ≈ 11 marketable fruit/h against it (intervals exclude 0). They make more contacts per pick (firm 19–23 vs 14.8, brushes 52–60 vs 38.6) and move more (1.85 m vs 1.66 m of tool path per pick). This repeats R140's throughput picture (selector − shortest −11.1 there) in the marketable currency.
- **[basket]: no arm differs from shortest** in throughput or marketable fruit/h. Shortest makes the most firm events per pick (40.8 vs 31–33 for the others), so its throughput lead (+2 to +5 fruit/h, n.s.) becomes a marketable tie (the others +0.3 / +2.4, n.s.).
- **[oracle] ceiling: not measurable in either cycle.** Oracle − shortest marketable is +8.6 (−1.2 to +17.5) in the basket and +9.2 (−1.8 to +20.3) in fruit to fruit; both intervals touch 0. The oracle also makes the fewest wood events per pick in both cycles (15.9 / 12.7). Read as: a pose selector that matches the oracle could gain up to ≈ 9 marketable fruit/h, but this run cannot show that the room exists.
- **For the C1 win rule (c1_ll_b/d, frozen fc73335f):** the comparison arms are these runs. Shortest = c1_rules_b/d nearest, random = c1_rand_b/d. In fruit to fruit, shortest is clearly the stronger heuristic; in the basket the two are level in marketable fruit/h.
- Caveat: 3 comparisons per cycle against one reference, no multiplicity correction; the two [direct] losses are borderline (upper bounds −1.1 / −1.9).
- Deployment metrics: motion per pick 2.1–2.4 m / 18–21 rad / 5.9–6.7 s (basket) and 1.5–1.9 m / 13–17 rad / 4.7–5.9 s (fruit to fruit); harvest fraction 0.67–0.71; contact-ended attempts 7–11 per 100 picks.
- Next in the chain: the C1 pose-selector training (chain_c1_ll: train_c1_ll_b from 2026-12-08 01:52, then train_c1_ll_d, then c1_ll_b/d), read by the frozen C1 win rule.

## R147. [direct] [camera] [C1] The fruit-to-fruit order rules under the contact-aware objective: no rule beats nearest-first; quickest and easiest are worse in marketable fruit/h; TSP is no better (attention gate (b) FAILS); the order learner's ρ = lam1.0's 156.6 (2026-12-07)

**Setting.**
- Run `c1_rules_d` of `env6-R137/supervise/chain_c1_evals.sh` (user go 2026-12-06), 2026-12-07 05:27 → 16:00. Health limits PASS (`env6-R137/analysis/auto_c1_rules_d.txt`: 0 onsets, 0 settle failures, every contact stop reversed ok).
- **Revision 6-R137**, **objective C1** (contact-aware class `ClusterFullTreeContactEnv` via `run_contact_eval.py`; weights firm 0.30 / wood 0.125 / brush 0.025 fruit per event, frozen; motion log v2). Folder `env6-R137/eval_v6_perception_touch_direct_poseshortest_llv4d_ft_contact/`.
- **[camera]**, **[direct]** (fruit to fruit; low level for the carry-down `lowlevel_v4d_ft_lambda0.0_seed0_selected`, policies from 6-R88). Order: the seven rules + TSP, until done. **Pose rule: SHORTEST** (R142). Trees 9000–9059.
- Marketable fruit/h = (picks − C1 contact cost) · 3600 / Σ(T + 30); events by the C1 definition (= R144 v2). Paired percentile bootstrap over trees, 20,000, seed 0.
- Scripts: `c1_rules_summary.py d` → `c1_rules_summary_d.txt` (descriptive). Attention gate (b): FROZEN `attention_gate_b.py` (sha256 bbe8b2278ab52094, frozen before this run's TSP arm finished; ROBUSTNESS_PLAN "SEQUENCER NETWORK, DECIDED 2026-12-07") → `attention_gate_b_reading.txt`, with `attention_gate_b_sanity.py` (1db6dd275fef980b) → `attention_gate_b_sanity.txt`: **SANITY PASS** (env 6-R137, C1 frozen weights, motion log v2, percept contact_cost = recomputed cost on every nearest / TSP tree, max diff 0).

**Status: VALID** (validation; thresholds and wood weight PROVISIONAL). Never pooled with 6-R137 runs of the old objective (R135-type throughput-only runs) or with the basket (R146).

| rule | fruit/h | marketable | harvest frac. | F / W / B per 100 picks | ended by contact /100 | tool m / joint rad / motion s per pick | rule − nearest: fruit/h | marketable |
|---|---|---|---|---|---|---|---|---|
| nearest | 163.2 | 150.6 | 0.688 | 14.8 / 18.2 / 38.6 | 7.2 | 1.66 / 14.5 / 5.26 | — | — |
| quickest | 157.0 | 139.0 | 0.676 | 22.8 / 25.4 / 55.6 | 9.9 | 1.80 / 15.1 / 5.47 | −6.2 (−14.9 to +2.7) | **−11.6 (−21.6 to −1.5)** |
| easiest | 152.6 | 135.6 | 0.685 | 21.3 / 26.8 / 56.2 | 8.1 | 1.97 / 16.6 / 5.90 | **−10.6 (−20.3 to −1.2)** | **−15.0 (−26.6 to −4.2)** |
| lam0.5 | 166.6 | 151.2 | 0.714 | 20.0 / 17.1 / 44.9 | 6.1 | 1.64 / 13.8 / 5.03 | +3.5 (−6.0 to +13.1) | +0.6 (−9.4 to +10.9) |
| **lam1.0** | **168.7** | **156.6** | 0.691 | 13.9 / 15.2 / 43.9 | 7.2 | 1.54 / 13.3 / 4.89 | +5.5 (−4.9 to +15.8) | +6.0 (−6.1 to +17.8) |
| keystone | 163.7 | 149.6 | 0.691 | 17.3 / 18.6 / 43.9 | 7.6 | 1.74 / 14.4 / 5.18 | +0.6 (−8.8 to +10.1) | −1.0 (−11.7 to +9.9) |
| random | 166.0 | 152.4 | 0.720 | 15.8 / 17.8 / 49.8 | 5.3 | 1.66 / 13.7 / 5.12 | +2.8 (−6.2 to +12.5) | +1.7 (−8.7 to +12.8) |
| tsp | 157.2 | 143.5 | 0.636 | 15.1 / 22.9 / 52.8 | 10.1 | 1.69 / 14.5 / 5.31 | −6.0 (−15.6 to +2.9) | −7.1 (−18.7 to +3.4) |

**Reading.**
- **No order rule beats nearest-first in fruit to fruit under C1**, in throughput or in marketable fruit/h (consistent with R135 / R141).
- **Two rules are worse in marketable fruit/h: quickest −11.6 and easiest −15.0** (intervals exclude 0; easiest also in throughput, −10.6). Both make more contacts per pick than nearest-first (firm 21–23 vs 14.8, wood 25–27 vs 18.2, brush ≈ 56 vs 38.6). Caveat: 7 comparisons against one reference with no multiplicity correction; read as "contact-heavy rules lose marketable fruit", not as a ranking.
- **Attention gate (b): FAIL.** TSP − nearest-first marketable fruit/h **−7.1 (−18.7 to +3.4)** (throughput −6.0, −15.6 to +2.9; reported only); the gate needed ≥ +10 with the lower bound > 0. Per the pre-set rule: **no route gain for a richer network to find, so no attention arm in fruit to fruit**, whatever the order learner does (gate (a) is not needed). TSP also harvests the least (0.636).
- **The order learner's ρ (user 2026-12-06: the best deterministic rule's marketable rate): lam1.0, 156.6 marketable fruit/h** (fruit to fruit). Chosen on these trees: a training parameter, not a claim.
- Deployment metrics per rule: motion per pick ≈ 1.5–2.0 m of tool path, 13–17 rad of joint travel, 4.9–5.9 s of arm motion; harvest fraction 0.64–0.72; firm events 14–23 per 100 picks, brushes 39–56. Marketable is ≈ 88–93% of throughput here against ≈ 82–86% in the basket (R146): fewer firm events per pick in fruit to fruit (14.8 vs 40.8 for nearest-first). A cycle comparison is not made here (separate entry, same trees, both C1).
- Next in the chain: the pose arms (c1_rand / c1_sel / c1_oracle, both cycles), then the C1 pose-selector training (chain_c1_ll).

## R146. [basket] [camera] [C1] The order rules under the contact-aware objective: no rule differs from nearest-first in throughput or marketable fruit/h; the order learner's ρ = lam1.0's 124.8 (2026-12-07)

**Setting.**
- Run `c1_rules_b` of `env6-R137/supervise/chain_c1_evals.sh` (user go 2026-12-06), 2026-12-06 19:29 → 2026-12-07 05:25, after the motion-log v2 merge (1d81f8b; the first attempt was stopped for the motion-log gap). Health limits PASS.
- **Revision 6-R137**, **objective C1** (contact-aware class `ClusterFullTreeContactEnv` via `run_contact_eval.py`; weights firm 0.30 / wood 0.125 / brush 0.025 fruit per event, frozen; motion log v2). Folder `env6-R137/eval_v6_perception_touch_poseshortest_contact/`.
- **[camera]**, **[basket]**. Order: the seven rules, until done. **Pose rule: SHORTEST** (the camera low level after R142). Trees 9000–9059.
- Marketable fruit/h = (picks − C1 contact cost) · 3600 / Σ(T + 30); events by the C1 definition (= R144 v2).
- Script `env6-R137/analysis/c1_rules_summary.py b` → `c1_rules_summary_b.txt` (descriptive; written after the run).

**Status: VALID** (validation; thresholds and wood weight PROVISIONAL). Never pooled with 6-R137 runs of the old objective (R134–R142 are throughput-only runs; behaviour is identical, but these runs carry C1 logging).

| rule | fruit/h | marketable | harvest frac. | F / W / B per 100 picks | ended by contact /100 | tool m / joint rad / motion s per pick | rule − nearest: fruit/h | marketable |
|---|---|---|---|---|---|---|---|---|
| nearest | 142.7 | 118.9 | 0.694 | 40.8 / 20.6 / 74.4 | 7.6 | 2.27 / 19.0 / 6.42 | — | — |
| quickest | 139.2 | 115.6 | 0.694 | 39.5 / 24.8 / 78.6 | 9.7 | 2.40 / 20.6 / 6.75 | −3.5 (−12.0 to +5.0) | −3.3 (−12.7 to +6.1) |
| easiest | 143.2 | 123.4 | 0.714 | 33.9 / 17.1 / 61.6 | 4.5 | 2.35 / 19.7 / 6.55 | +0.5 (−6.6 to +8.0) | +4.5 (−4.0 to +13.6) |
| lam0.5 | 139.3 | 116.2 | 0.682 | 40.2 / 20.5 / 78.2 | 9.4 | 2.21 / 19.7 / 6.60 | −3.4 (−10.0 to +3.7) | −2.7 (−10.7 to +5.6) |
| **lam1.0** | **146.7** | **124.8** | 0.685 | 35.7 / 17.4 / 81.7 | 6.0 | 2.08 / 18.1 / 6.09 | +4.1 (−2.1 to +10.6) | +5.9 (−0.9 to +13.1) |
| keystone | 143.1 | 121.4 | 0.679 | 36.5 / 18.5 / 76.0 | 6.4 | 2.18 / 18.8 / 6.30 | +0.4 (−5.4 to +6.3) | +2.5 (−3.5 to +8.5) |
| random | 144.2 | 124.7 | 0.697 | 31.4 / 18.8 / 69.9 | 8.8 | 2.28 / 19.1 / 6.30 | +1.5 (−5.2 to +8.1) | +5.8 (−1.7 to +13.4) |

**Reading.**
- **Under C1, no order rule differs measurably from nearest-first in the basket**, in throughput or in marketable fruit/h; every interval contains 0. This is consistent with 6-R124 (R134) and R141 (no order headroom through travel in the basket).
- **Contact damage costs ≈ 18–24 fruit/h** of throughput in every rule: marketable is ≈ 82–86% of throughput. That is the room a contact-aware learner could win back (R144).
- **The order learner's ρ (user 2026-12-06: the best rule's marketable rate): lam1.0, 124.8 marketable fruit/h** (basket). It is chosen on these trees: a training parameter, not a claim.
- Deployment metrics now available per rule:
  - motion per pick ≈ 2.1–2.4 m of tool path, 18–21 rad of joint travel, 6.1–6.8 s of arm motion (real-robot totals, motion log v2);
  - harvest fraction 0.68–0.71;
  - firm fruit events 31–41 per 100 picks (lowest: random), brushes 62–82.
- The fruit-to-fruit rules (`c1_rules_d`) follow, then the pose arms.

## R145. [basket] + [direct] [camera] Fruit knocked off by contacts (offline estimate, assumption-bound): about 0–1.3 per 100 picks at the central assumptions; the band is set by two unmeasured quantities (2026-12-06)

**Setting.**
- OFFLINE, DESCRIPTIVE estimate (no decision rule, not in the reward). The user asked "can we estimate this depending on contact severity?" (2026-12-06).
- Method FROZEN before computing: `env6-R137/analysis/knockoff_estimate.py` (agri-ws-e1, sha256 35bdcb0b58b655c3…, 2026-12-06 16:55) → `knockoff_estimate.txt`; output checked by agri-ws-17.
- **Revision 6-R137**, **[camera]**, trees 9000–9059, nearest-first; pose arms C (camera-trained), the full-knowledge selector, shortest, random, [oracle].
- **Model, per contact-log event:**
  - The fruit swings freely up to its stem give s; the pendulum load is at most ≈ 1.5 N (m 0.15 kg), so brushes cannot detach a fruit.
  - Beyond s the stem is loaded sideways: F = k·(d_eff − s), with d_eff = d + δ for FIRM events. δ = the real arm's stopping overshoot (the simulator stops exactly where the contact turns firm).
  - A backed fruit is pinned at its backing distance, so the stem load is limited to min(d_eff, b) − s.
  - P(knock-off) = P(F_det < F), with the detachment force lognormal (median F50, log-SD 0.25, assumed).
- **Grid (27 combinations):**
  - F50 ∈ {30, 60, 100} N: the literature, 60–100 N pull for Valencia; 30 N = the bend / twist low end (docs/LITERATURE_CONTACT_WEIGHTS.md);
  - k ∈ {0.5, 1.5, 5} N/mm: ASSUMED, not found in the literature;
  - δ ∈ {0, 10, 20} mm: ASSUMED.
  - **Central (60 N, 1.5 N/mm, 10 mm).**
- Input check before freezing (inputs only): firm unbacked events have d − s median ≈ 2 mm (90th percentile 8–13 mm).

**Status: VALID as an estimate** (descriptive; bound to the assumptions; arms not compared).

| knocked-off fruit per 100 picks, central (min–max over 27) | [basket] | [direct] fruit to fruit |
|---|---|---|
| shortest | 0.45 (0–13.4) | 0.29 (0–11.7) |
| C (camera-trained) | 1.34 (0–17.3) | 0.00 (0–8.8) |
| full-knowledge selector | 0.58 (0–16.2) | 0.00 (0–10.2) |
| random | 1.28 (0–21.0) | 0.25 (0–7.8) |
| [oracle] | 0.99 (0–19.7) | 0.08 (0–8.8) |

**Reading.**
1. **Only FIRM UNBACKED contacts can knock a fruit off** in this model (a fruit pushed past its stem give with nothing behind it). Brushes and backed contacts contribute 0: a backed fruit is pinned before its stem is taut, and its damage is bruising, already in the C1 weight. The ceiling is the firm-unbacked rate (basket shortest 31 / 232 = 13.4 per 100 picks).
2. **The band is set by two UNMEASURED quantities:**
   - soft stems (0.5 N/mm) give ≈ 0 whatever the overshoot;
   - stiff stems (5 N/mm) give 1–13 per 100 picks, even with δ = 0 at the low detachment force;
   - the simulator's own stop (δ = 0) at the central stiffness gives 0.1–1.0.
3. **Arms are NOT compared** (a handful of events, no interval).
4. A contact-aware learner that cuts firm unbacked contacts cuts this in proportion. Knock-off is NOT added to the C1 reward (C1 frozen).

**Rig measurement list (to collapse the band):**
- (1) the LATERAL STEM STIFFNESS of the artificial (later real) fruit: force per mm once the stem's give is used up;
- (2) the arm's STOPPING OVERSHOOT after contact (or its contact-detection force);
- (3) if possible, the bend / twist detachment force of the fruit used.

## R144. [basket] + [direct] [camera] Contact rescoring (offline, pre-set rule): GO in both cycles. Room for a contact-aware learner exists in principle, and both levels move contacts (2026-12-06)

**Setting.**
- OFFLINE rescoring of existing runs (no simulator time), step 1 of contact-awareness. User decisions, in agri-ws-e1's session, recorded in ROBUSTNESS_PLAN "CONTACT-AWARENESS":
  - "contact-awareness should have been included in the first place, my aim is to justify real-life deployment";
  - "both throughput and contact frequency are metrics of success";
  - the weight range: "agree, rather guesstimating but a good place to start".
- **Rule and script FROZEN before any rescored number was seen:** `env6-R137/analysis/contact_rescore.py` (agri-ws-e1, sha256 80656a3a710b8737…, 2026-12-06 16:03) → `contact_rescore.txt`; output checked by agri-ws-17.
- **Revision 6-R137**, **[camera]**, trees 9000–9059, nearest-first, **[basket]** and **[direct]** (carry-down on). Pose arms: C (camera-trained, R142), the full-knowledge selector, shortest, random, [oracle] (R140). Thresholds and weights PROVISIONAL (guesses).
- **Events per tree** (non-overlapping, from the event logs):
  - F = firm fruit contacts (contact-log firm entries + carry contacts, i.e. the held fruit hitting a fruit or unseen wood);
  - W = approach / envelope wood contacts;
  - B = brushes (non-firm contact-log entries).
- **Marketable fruit/h:** M_w = fruit/h − K_w, with K_w = Σ(cF·F + cW·W + cB·B)·3600 / Σ(T + 30). Weights in fruit lost per event, [cF, cW, cB]: low (0.10, 0.05, 0), **MID (0.30, 0.125, 0.025)**, high (0.50, 0.20, 0.05). Paired 95% CIs over trees.
- **Pre-set rule, per cycle, the MID weights decide:** U = K_mid(shortest) + max(0, fruit/h(oracle) − fruit/h(shortest)). GO (a contact-aware retrain is worth running, on the user's go) if U ≥ X = 10 fruit/h; else NO-GO.

**Status: VALID** (method; pre-set rule). The weights are guesses until the bruising literature or the rig test (Q21d) fixes them.

| | [basket] | [direct] fruit to fruit |
|---|---|---|
| **U_mid = K_mid(shortest) + time headroom** | **23.0 + 3.6 = 26.6 → GO** | **16.2 + 5.0 = 21.2 → GO** |
| sensitivity: U_low / U_high | 10.7 (borderline GO) / 42.4 | 10.0 (borderline GO) / 32.3 |
| post-hoc: U on approach-side contacts only (carry contacts excluded; `contact_rescore_carry_split.py`, sha256 5e155d41ca5a3e71…) | 17.3 (carry = 9.3 of the 23.0) | 18.1 (carry = 3.1 of the 16.2) |
| F / W / B per 100 picks: shortest; C; random | 38.8 / 23.7 / 68.1; 45.6 / 15.4 / 61.0; 46.0 / 16.9 / 59.7 | 20.8 / 19.6 / 44.6; 16.3 / 19.1 / 51.6; — |
| approach wood (W) vs shortest | **C −8.4 (−15.0 to −1.7); random −6.8 (−12.9 to −0.8)** | n.s. |
| marketable fruit/h (mid) vs shortest | C +2.2 (−4.9 to +9.1); oracle +1.0; none differs | C −6.5 (−18.8 to +5.0); oracle +5.1; **random −14.6 (−27.2 to −2.0)** |
| harvest fraction (picks / reachable, the shared census) | shortest 0.676, C 0.665, **random 0.723 (+4.7 points, +0.3 to +9.1)** | shortest 0.700, **C 0.627 (−7.3 points, −13.0 to −2.1)** |
| legal poses per pose decision (option logs) | mean 3.3–3.7, median 3; exactly 1 legal in 17–21%; ≥ 4 in 40–47% (both cycles) | (same) |

**Secondary, 6-R124 order rules** (cam_rules_b / _d, own revision, never pooled):
- fruit to fruit, firm fruit contacts per 100 picks vs nearest: easiest −9.0 (−15.2 to −2.6), lam0.5 −7.7 (−14.5 to −1.2), keystone −7.3 (−14.2 to −0.3), tsp −7.8 (−15.4 to −0.8). The ORDER changes contacts too.
- No rule differs from nearest in marketable fruit/h (best lam0.5 +8.8, −3.4 to +20.6).
- Basket: no contact differences.

**Reading (pre-set): GO in both cycles.**
- A contact-aware retrain is worth considering: shortest's contact cost plus the time headroom exceed the 10 fruit/h margin at the mid weights.
- It is a BOUND, not a forecast: no existing arm shows a contact-avoiding policy at no time cost.
- **Both levels have a contact lever:** the pose changes approach-wood contacts (basket), and the order changes firm fruit contacts (fruit to fruit, 6-R124).
- Masking leaves a real pose choice in ≈ 80% of decisions.
- Fruit to fruit: the camera-trained selector leaves more reachable fruit (harvest fraction −7.3 points).
- **Next steps are the user's decisions:** the weight source (literature / rig), the new objective-revision label, and the retrain of the pose selector + camera sequencer.

**CORRECTION (2026-12-06, agri-ws-e1, from reading the env code): v1 double-counted the held fruit's firm fruit contacts on the carry.**
- `_after_pick` already puts them in contact_log (with depth, stem and backing; Q20 detected fruit too), and v1 added `carry_contacts` on top, which counts those events AND carry-wood events. Correct F = contact_log firm + carry_wood_contacts.
- Fixed in `env6-R137/analysis/contact_rescore_v2.py` (sha256 f11b184a404b6e28…; it runs v1 with that one line replaced) → `contact_rescore_v2.txt`; checked by agri-ws-17. v1 stays as the frozen record.
- **The pre-set reading is UNCHANGED: GO in both cycles.** U_mid basket 26.6 → **24.5** (K_short 23.0 → 21.0); fruit to fruit 21.2 → **20.1** (16.2 → 15.2).
- Sensitivity: low weights basket 10.0 (GO, at the line); **fruit to fruit 9.7, now NO-GO** (was 10.0). High weights 39.1 / 30.6.
- F per 100 picks, shortest: basket 38.8 → 34.1; fruit to fruit 20.8 → 18.8.
- Marketable fruit/h, C − shortest: basket +3.3 (−3.5 to +10.0); fruit to fruit −7.3 (−19.4 to +4.1). Still no arm beats shortest.
- W, B, harvest fraction and legal poses are unchanged.
- **The approach-only split (carry_split, 5e155d41) is SUPERSEDED:** carry-fruit entries in contact_log are not tagged, so it cannot be recomputed exactly until the logging patch tags them (src = "carry").

## R143. [wrist camera] Definition: the wrist-camera condition, 6-R137 / W1, and its smokes (2026-12-06)

**Setting.**
- Definition (with smokes; no result). Condition **[wrist camera]** = the camera environment of 6-R137 + a WRIST camera. Sub-revision **W1** (`WRIST_REVISION`, user 2026-12-05: "Yes, add W1 tag").
- User decisions: "lets start work on creating this environment" (2026-12-04); the mount "exactly parallel to the gripper, on top of wrist 3"; a separate runner, no changes to older environments ("make no changes to the older environments… inherit then change in our own class"); "Merge + test runs, then ask"; "Keep 6-R137, own label".
- Code: branch wrist-camera (agri-ws-e1, steps 1–7, head ed915f5; reviewed by agri-ws-17), merged into master as commit 6bdb84f. 10 files, all NEW, so no existing env, config or xacro changed. The merge also bumps the module count pinned in check_legacy.py (36 → 39, a test-only pin). Full offline suite PASS after the merge.
- Two earlier merge attempts were aborted cleanly by the suite:
  - (1) a stale module count, plus an own-files check that compared against the working tree, tripped by an uncommitted ledger edit of agri-ws-17's during the merge;
  - (2) agri-ws-17's script ran the suite before committing the merge, while the fixed check reads commits.
- Results folder: `env6-R137/eval_v6…_wrist/` (+ census `census_cache_eval_v6_perception[_smoke]_wrist.json`, option logs `…_perception_touch_wrist/`).

**Status: DEFINITION** (W1, in force from commit 6bdb84f).

1. **What it adds to [camera] 6-R137 (agri-ws-e1's text):**
   - an Intel D435i view cone (69.4 × 42.5°, depth 0.2–3.0 m), mounted on top of wrist 3, beside the OnRobot 2FG7 and exactly parallel to it (optical frame in tool0: xyz (0, −0.053, 0.025) m, a PLACEHOLDER until the bracket exists; rpy 0);
   - the global camera is kept and builds the first map;
   - the wrist camera looks after every global look and along every executed move, at 5 looks per robot-second;
   - the same detector and fruit / wood maps; map changes update the planning scene, and the 6-R137 step away runs if needed (time charged to the decision);
   - the 2FG7 occludes the view as 7 boxes from OnRobot's CAD meshes, fingers open;
   - the camera body (D435i box) is attached to tool0 in MoveIt.
   - Class `ClusterFullTreeWristEnv`; runner `run_wrist_eval.py` (separate; shared files untouched). META.wrist_camera includes wrist_revision W1.
   - **Never pooled with [camera] or [full knowledge].**
2. **Not modelled:** the camera body in the hidden-object contact scoring; depth noise growing with distance; motion blur; the body in the global camera's view.
3. **Offline estimates:** a look takes ≈ 17 ms of compute (check_wrist_env, 200 looks); the camera body blocks ≈ 3.7% of grasp poses and 1.8% of fruit (30 offline trees, final pose only).
4. **Rule:** a wrist-only change bumps W (W2, …); a change to shared code bumps ENV_REVISION.

**Smokes (2026-12-06, `merge_wrist_w1.sh`; nearest-first, pose rule SHORTEST as the camera low level after R142, 3 trees each, `--smoke`):** `smoke_wrist_b` and `smoke_wrist_d` exit 0, no Traceback; META wrist_revision W1, env_revision 6-R137.
- Per tree: wrist looks 77–153 (70–142 of them during moves), map changes 11–26, wrist look compute 0.9–3.8 s, picks 4–5. No step away was needed.
- **Flag, to check before the full runs:** the smokes' reachability census (`n_reach`) differs from the [camera] runs on the same trees IN BOTH DIRECTIONS (tree 9001: 2 vs 4; 9000: 5 vs 4), with the same layouts (n_spawn equal). An attached camera body can only REDUCE reachability, so an INCREASE needs an explanation: possibly the smoke census file. Picks above n_reach also occur in the [camera] runs (fruit unlocked by earlier picks), so that part is normal.
  - **EXPLAINED (agri-ws-e1, 2026-12-06, from the census caches): IK random-restart noise, not the wrist code.**
    - All three caches in env6-R137 have the same signature (rev6-R137, fruit radius, wood / fruit margins) and identical fruit positions.
    - The PLAIN [camera] smoke cache (no wrist code) differs from the [camera] eval cache on the same trees by the same amount: ±1–3 poses per tree, e.g. on 9000 the same fruit-9 flip that raises n_reach. The code documents this (cluster_full_tree_env.py ≈ line 2620: "random restarts can flip a borderline fruit between runs"), and it is why eval caches exist. Each new tag (smoke, _wrist) draws its own census.
    - The camera body IS in the census from the first tree: reset updates the planning scene (the wrist env attaches the body) before the reachability census, and the census goal check sees attached objects.
    - **Consequence:** the full wrist runs' n_reach differs from [camera] by the camera body AND IK noise together.
      - Fruit/h is unaffected: n_reach is not in it, and decisions use the decision-time census in both conditions.
      - For any per-reachable metric compared wrist vs camera (harvest fraction, clearance), use the [camera] run's n_reach on the same tree as the common denominator (an analysis-time choice).
      - The camera body's own reach cost is the deterministic offline estimate (3.7% of poses, 1.8% of fruit).
- **The full wrist runs wait for the user's go.**

## R142. [basket] + [direct] [camera] N5 / L1p: the camera-trained pose selector does not beat the best simple rule in either cycle; the low level becomes shortest-move in both (2026-12-06)

**Setting.**
- Runs of `env6-R137/supervise/chain_n5_r137.sh` (sha256 89bd612b64109557…; agri-ws-17, reviewed by agri-ws-e1; the user's go 2026-12-04, confirmed in agri-ws-17's session):
  - smokes PASS 2026-12-04 18:16, after one hold and the trainer fix 408dd8a (below);
  - `train_ll4pt_s0` (basket, 18:18 → 12:54) and `train_ll4dpt_s0` (fruit to fruit, 12:56 → 07:20), 5,000 primitives each, no restart;
  - `n5_c_b` (→ 08:44) and `n5_c_d` (→ 10:02): both passed the health limits.
- **Revision 6-R137** (R137), folder `env6-R137/`. **[camera]**, with the step away; thresholds PROVISIONAL. **[basket]** and **[direct]** (carry-down on). Order: nearest-first, until done. Trees: training seeds 60,000+; comparison on 9000–9059.
- **C** = the pose selector TRAINED UNDER THE CAMERA (`train_pose_selector_camera.py`, L1p):
  - the masked Double DQN of L1, average reward with ρ learned;
  - 12 hidden-corridor inputs (the share of each pose's corridor the camera cannot see) + 12 joint-travel inputs (obs 52).
  - **C = the END model of seed 0, NAMED IN ADVANCE** (`lowlevel_v4pt` / `lowlevel_v4dpt` `…_seed0_final`). The trainer's own best-vs-final selection uses trees 9000–9029, half of the comparison trees, so it was not used.
  - For the record, the trainer's selection, descriptive only: basket best 145.4 vs final 145.3 (kept best); fruit to fruit best 154.2 vs final 165.9 (kept final, = C). Learned ρ: 143.4 / 168.3 fruit/h.
- **Other arms** = the 6-R137 runs on the same 60 trees (R140): the full-knowledge selector (trained in 6-R88), shortest, random; plus the [oracle] as a bound.
  - Minor asymmetry: that selector's `_selected` was chosen on 9000–9029 under full knowledge in another environment, which if anything flatters the arm C must beat (agri-ws-e1).
- **Reading FROZEN before any C result:** `env6-R137/analysis/l1p_read.py` (agri-ws-17, sha256 78ef3efe7393bd08…, reviewed by agri-ws-e1) → `l1p_read.txt`. Rule (user 2026-11-10, kept 2026-12-04 with the clause): C − BEST of {selector, shortest, random}, paired 95% CI above 0 → win; otherwise → SHORTEST.
- **Root cause of the first smoke hold** (agri-ws-e1's wording): the trainer read a FROZEN selector's meta for env configuration, a dependency that only showed once the revision moved past the selector's. Neither review caught it; the smoke did, as intended. Fixed in the trainer only (408dd8a, no environment change).

**Status: VALID** (validation). **DECISION by the pre-set rule: the camera low level becomes SHORTEST-MOVE in both cycles.**

| [camera] 6-R137, 60 trees | [basket] | [direct] fruit to fruit |
|---|---|---|
| C (camera-trained) / FK selector / shortest / random / [oracle] | **145.1** / 138.5 / 141.1 / 137.4 / 144.6 | 155.8 / 154.0 / **165.2** / 148.7 / 170.1 |
| **C − BEST other arm (shortest), the L1p reading** | **+4.1 (−2.1 to +10.2): no win** | **−9.3 (−20.3 to +0.9): no win** |
| C − FK selector | +6.7 (+0.0 to +13.2) | +1.8 (−9.4 to +11.9) |
| C − random | **+7.8 (+1.3 to +13.8)** | +7.2 (−3.4 to +17.2) |
| C − [oracle] (bound) | +0.5 (−7.9 to +9.3) | −14.3 (−25.9 to −3.2) |
| without tree 9054: C − shortest | +4.2 (−2.0 to +10.4) | −9.3 (−20.4 to +1.3) |
| attempts ended by a contact / wood contacts / brushes per pick: C vs shortest | 15 / 80 / 0.61 vs 22 / 95 / 0.68 | 20 / 53 / 0.52 vs 20 / 57 / 0.45 |

**Health:** both evaluations passed (instant plan failures 6 / 4, 0 settle failures, 0 onsets, zero-pick trees 1 / 3; all reverse-out stops reversed).

**Reading.**
- **Pre-set: no win in either cycle, so the camera low level becomes SHORTEST-MOVE in both** (the L1p clause, 2026-12-04). The follow-ups (seed 1, control B without the hidden input, control A without the camera) were conditional on a win, so they are NOT run.
- **Descriptive (not the reading):**
  - In the BASKET, the camera-trained selector is the best non-oracle arm: it matches the [oracle] (+0.5), beats random (+7.8, CI above 0), and has fewer attempts ended by a contact than shortest (15 vs 22) (corrected 2026-12-06: this counter, outcomes.contact, counts ATTEMPTS ENDED BY A CONTACT with fruit OR wood; it was mislabelled "firm fruit contacts"; event-level counts: contact_rescore, R144). Its lead over shortest (+4.1) is inside the basket noise floor (±5.6, R136), and the interval contains 0.
  - In FRUIT TO FRUIT, C ties the full-knowledge selector and stays below shortest (−9.3, borderline), as the full-knowledge selector did (R140).
  - **Wording for the thesis:** "a learned pose selector beats random but not the best heuristic". Never "the selector works". Cross-checked by agri-ws-e1: byte-identical l1p_read output; both C runs loaded the pre-named END models.
- **Learned vs heuristic at the pose level, the user's main question:**
  - under full knowledge (6-R88) the learned selector ties shortest;
  - under the camera, even a selector trained with what the camera cannot see does not beat shortest in either cycle;
  - the [oracle] ceiling above shortest is not measurable (R140).
  - Shortest-move is a strong, simple pose rule throughout.
- **Consequences (for the user):**
  - (1) R132's pose rule was to be decided after this result. The same logic now points to SHORTEST below the full-knowledge retrain.
  - (2) The camera sequencer (#19) would be trained with SHORTEST below it. The sequencer trainer may need a pose-rule option (to check).
  - (3) Since a ±10 margin was set for the test trees, this validation tie is reported with its CI. The final claim comes from the test trees.

**Addendum (2026-12-06), POST-HOC and EXPLORATORY, not a pre-set rule: no detectable contact benefit of the camera-trained selector.** The user asked whether C's gains could be reported as fewer contacts. agri-ws-e1, `env6-R137/analysis/n5_contacts_posthoc.py` (sha256 008c6142a37691e3…) → `n5_contacts_posthoc.txt`; output checked by agri-ws-17.
- Setting: [basket] + [direct] [camera] 6-R137, trees 9000–9059, nearest-first; C = n5_c_* (END model, seed 0) vs g1_short / g1_rand / g1_sel / g1_oracle. Metric: contacts per 100 picks (ratio of sums); 95% paired percentile bootstrap over trees, 20,000 resamples, seed 0. Thresholds PROVISIONAL (R134, Q21d).
- **[basket], C vs shortest:**
  - attempts ended by a contact (mislabelled "firm fruit" in the script's output; corrected 2026-12-06) 6.6 vs 9.5 per 100 picks, −2.9 (−8.2 to +1.8);
  - wood 35.1 vs 40.9, −5.9 (−13.8 to +2.0);
  - brushes 61.0 vs 68.1, −7.1 (−21.9 to +7.2).
  All three point the right way, but no interval excludes 0. C ≈ RANDOM on every contact metric (attempts ended by a contact 6.6 vs 6.0, wood 35.1 vs 32.3, brushes 61.0 vs 59.7). So the lower rate looks like "not shortest's systematic pose", not learned avoidance. The only interval that excludes 0 is brushes, C − the full-knowledge selector, −20.3 (−36.7 to −4.1): 1 of 18 comparisons, about what chance gives.
- **[direct], C vs shortest:** attempts ended by a contact +1.0 (−4.3 to +5.9), wood +0.9 (−7.6 to +8.9), brushes +7.0 (−10.4 to +24.1). C is slightly worse on all three, none significant.
- **Reading:** no detectable contact benefit of the camera-trained selector over shortest in either cycle. The reward did not penalise contacts (R104). Do not report C's basket contact numbers as a benefit.

## R140. [basket] + [direct] [camera] The pose level in 6-R137: the learned pose selector is no better than shortest-move in either cycle, and worse in fruit to fruit; no measurable ceiling (2026-12-04)

**Setting.**
- Runs of `chain_gate1_r137.sh`, 2026-12-04 02:46 → 14:51, each handed off on its pre-set health limits (all PASS), logged afterwards (the auto-continue rule):
  - `g1_sel_b/d`: the selector;
  - `g1_short_b/d`: `--pose-rule shortest`;
  - `g1_rand_b/d`: `--pose-rule random`;
  - `g1_oracle_b/d`: `--pose-rule oracle`, **[oracle]**, N9p.
- **Revision 6-R137** (R137), folders `env6-R137/eval_v6_perception_touch[_direct]_[pose<rule>_][llv4d_ft_]armsnearest/`. **[camera]** as R134, with the step away; thresholds PROVISIONAL.
- **[basket]** and **[direct]** (carry-down on). Order: nearest-first only, until done.
- Pose choice:
  - the full-knowledge selector `lowlevel_v4` / `lowlevel_v4d_ft` (trained in 6-R88, `--policies-from 6-R88`);
  - vs the shortest joint move;
  - vs a random legal pose;
  - vs the [oracle] (a bound, not a policy).
- Trees 9000–9059. Fruit/h at τ 30 s; 95% paired percentile bootstrap, 20,000.
- **Analysis frozen before any pose result existed:** `env6-R124/analysis/pose_compare.py` (agri-ws-e1, sha256 9b479b6898cb2595…) → `env6-R137/analysis/pose_compare_6-R137.txt`. Chance agreement: `oracle_chance_agreement.py` (sha256 21d62bcea57b6b86…, post-hoc since R139).

**Status: VALID** (validation). **The reference for the camera pose training (N5)** and the L1p rule. Never pooled with the 6-R124 preview (R139).

| [camera] 6-R137, 60 trees | [basket] | [direct] fruit to fruit |
|---|---|---|
| selector (full-knowledge-trained) | 138.5 | 154.0 |
| shortest | 141.1 | **165.2** |
| random | 137.4 | 148.7 |
| [oracle] | 144.6 | 170.1 |
| **selector − shortest (primary)** | −2.6 (−8.9 to +3.6), n.s. | **−11.1 (−22.0 to −0.7): the rule beats the selector** |
| selector − random | +1.1 (−6.6 to +8.7) | +5.4 (−6.0 to +16.3) |
| shortest − random | +3.7 (−3.0 to +10.4) | **+16.5 (+5.5 to +27.6)** |
| **[oracle] − shortest (ceiling)** | +3.6 (−3.7 to +10.4), not measurable | +5.0 (−4.7 to +14.8), not measurable |
| [oracle] − selector | +6.1 (−2.0 to +13.7) | **+16.1 (+4.0 to +27.7)** |
| without tree 9054: selector − shortest | −2.6 (−9.0 to +3.7) | −11.3 (−22.3 to −0.7) |
| ≥ 2 eligible poses: selector = oracle / shortest = oracle / chance (post-hoc) | 25% / 59% / 38% (143 decisions) | 26% / 69% / 36% (172) |

**Step away (6-R137).**
- Tried on tree 9054 in every run, and failed there every time, as predicted.
- Elsewhere, 6 events in 8 runs: oracle_d tree 9009 detected OK; 9024 other (wood). Touch failed on 9032 (short_d, rand_d) and 9057 (short_d); detected failed on 9032 (short_d).
- **No tree outside 9054 was stuck (≥ 2 failed park moves) in any run.** The 9006-type stuck arm did not recur.

**Health:** every run passed the health limits (0 settle failures, 0 onsets, 0 tree fallbacks).

**Reading (pre-set, pose_compare.py).**
- **Learned vs heuristic under the camera:**
  - basket: no difference shown;
  - **fruit to fruit: the shortest-move rule beats the full-knowledge-trained selector by ≈ 11 fruit/h (≈ 7%)**, and beats random.
  - Where poses differ, the selector picks the oracle's pose less often than chance; shortest picks it 59–69% of the time.
  - In fruit to fruit, shortest also picks more fruit per tree (4.00 vs 3.85), so its lead is not only a shorter time per pick (agri-ws-e1). Chance-agreement output: `env6-R137/analysis/oracle_chance_agreement_6-R137.txt`. R140 verified by agri-ws-e1 (byte-identical pose_compare output).
- **No measurable ceiling** in either cycle: oracle − shortest's interval contains 0, so no "share of the ceiling" is computed. The room left above shortest is at most ≈ 10–15 fruit/h (the upper bounds).
- **Caveats:**
  - (i) The fruit-to-fruit result is borderline (upper bound −0.7).
  - (ii) The 6-R124 preview on the same trees gave +0.8 (−10.4 to +11.7). The step away fired on ≤ 3 trees per run, so the difference between the two versions is mostly run-to-run noise (fruit-to-fruit floor ±9, R138; shortest 155.9 → 165.2). The revisions are not pooled.
  - (iii) Four comparisons per cycle, no multiplicity correction.
  - **Safe statement: under the camera, shortest-move is at least as good as the full-knowledge-trained selector in both cycles, and better in fruit to fruit in 6-R137.**
- **For N5 (the L1p rule, user 2026-12-04):** the camera-trained selector must beat the BEST other arm on the same trees. In fruit to fruit that is now shortest at 165.2, a strong bar; in the basket, shortest 141.1. If it does not win, shortest becomes that cycle's low level.

## R137. [camera] Definition: revision 6-R137 = 6-R124 + the step away from a mapped fruit (camera environment only) (2026-12-04)

**Setting.**
- Environment definition (no measurement). New revision **6-R137**, results folder `experiment_results/env6-R137/`. **Camera environment only**; full knowledge unchanged (= 6-R124).
- User decisions 2026-12-03: fix the stuck arm at gate 1 ("Yes, confirm", incl. the oracle re-run; confirmed in agri-ws-17's session); apply automatically before the review ("Start automatically"). The design was widened from "after a touch" to "after any change of the fruit map" (agri-ws-17 + agri-ws-e1), because the generator rule first agreed would have changed nothing (R135 addendum 2 / ROBUSTNESS_PLAN). To be confirmed at the Saturday review.
- Patches: `env6-R124/supervise/step_away_gate1.patch` (agri-ws-e1, sha256 17f2ac3b14a59ef2…, reviewed by agri-ws-17) + `r137_bump.patch` (agri-ws-17, sha256 1647890769f50e8a…, reviewed by agri-ws-e1). Applied by `chain_gate1_r137.sh` on 2026-12-04 at 02:31, commit 39a424d.

**Status: DEFINITION** (in force from commit 39a424d).

1. **The step away.**
   - After every change of the planner's fruit map (a touch, the post-option look, the final look, the first look), MoveIt `/check_state_validity` checks the arm's CURRENT state.
   - If it is in collision with MAPPED FRUIT, tool0 makes one short straight move directly away from them, orientation kept, at 2, then 4, then 6 cm (`STEP_AWAY_DISTS`, PROVISIONAL).
   - Only those fruit are exempt, only along the step; every waypoint may touch only them, and the END must be fully valid with nothing exempt.
   - **Joint guard:** a step whose path moves any joint more than 0.35 rad is rejected (`STEP_AWAY_MAX_JOINT`, PROVISIONAL), because near the singular HOME pose a few cm of tool0 can swing the elbow.
   - Planned and checked before anything moves. If no distance passes, nothing moves (the old behaviour) and `*_failed` is counted.
   - Wood and non-fruit objects are never exempt (`step_away_other`; touched wood is only counted).
   - **Time charged:** to the touching motion (attempt or carry), to the look's transition, or (first look) to the first decision.
   - Counters `step_away_touch_ok/_failed`, `step_away_detected_ok/_failed`, `step_away_other`; per-call `step_away_log`.
2. **Why:**
   - R135: on tree 9006 a fruit mapped by touch overlapped the arm at the attempt's start inside the canopy, and every later plan failed.
   - R134: on tree 9054 a detected fruit, mapped at the camera estimate + 5 mm (`FRUIT_MARGIN`), overlaps the upper arm at HOME; the true fruit does not.
   - A real fruit touching the arm does not block motion.
3. **Unchanged:** the tree generator (its home / park check already uses the true fruit), every full-knowledge module (byte-identical to 6-R124, check_step_away_bump), `POLICIES_VALID_FROM = ("6-R88",)`.

**The apply (chain_gate1_r137).**
- It waited for chain_cam1_r124's end (02:18; cam_oracle_d passed its health limits). Shas, dry runs, one build, the full suite, one commit, the 6-R88 selectors linked, smokes PASS (exit 0, no Traceback).
- **A real check failure was wrongly excused:** `check_validity_gripper` fails ("no other module builds its own validity request": the step away's `_state_contacts`).
  - The chain's rule was "a check that also fails on HEAD without the patches is pre-existing and not blocking". But this check reads the hard-coded `src/orange_rl/` files, so on the HEAD worktree it still read the PATCHED files. It "failed on HEAD" for that reason and was logged as PRE-EXISTING. The commit message's "Full offline suite PASS" is therefore wrong for this check.
  - **Substance:** the new request sets `is_diff = True` (the attached gripper kept), which is what the check protects (R88), so no result is affected in agri-ws-17's reading.
  - **To do (flagged):** fix the check's rule ("every GetStateValidity request anywhere sets is_diff") with agri-ws-e1's review, and fix the pre-existing logic so a check with hard-coded src paths cannot be excused.
- **Live proof (the pre-set step-away rule, `env6-R124/analysis/step_away_rule.py`, sha256 a5a5438b0b1d974e…):** g1_sel_b and g1_sel_d each logged `step_away_detected_failed: 1` on tree 9054, so MoveIt's contact list is read live. It fails there, as predicted (upper arm at the singular HOME pose). Elsewhere 0 / 0. No stuck tree outside 9054 in fruit to fruit. PASS in both cycles.

**Consequences.**
- From 2026-12-04 every camera run is 6-R137. The camera pose runs (selector, shortest, random) and the oracle are re-run in 6-R137 (g1_*; R140 when complete). The 6-R124 versions (R138, R139) are a preview.
- The camera rules runs V3 / V4 (R134, R135) stay as the 6-R124 validation.
- Tree 9054 stays a dead tree (the step cannot clear it); the pre-set exclusion rule for such trees is proposed for the test trees (ROBUSTNESS_PLAN).

---
---

# PART A0. NEW (FIXED) ENVIRONMENT: env-v6, revision 6-R124 (from 2026-11-29)

**Every entry in this part is measured in the new, fixed environment** 6-R124 = 6-R88 + the settle safety net in both conditions + the camera reverse-out after a firm contact + the onset recorder (R124). Results folder `~/agri_ws/experiment_results/env6-R124/`. Full-knowledge models are 6-R88-trained and evaluated here (`--policies-from 6-R88`) until the retrain (R132). Newest first.

## R141. [basket] + [direct] [full knowledge] + [camera] Order headroom through travel (offline, before R132): the best possible order saves at most ≈ 3 fruit/h over nearest-first, below what the runs can detect (2026-12-04)

**Setting.**
- Offline analysis (no simulator time) by agri-ws-e1 at the user's request ("lets do this"), for the user's R132 decision at the Saturday review. Script `env6-R124/analysis/order_headroom.py` (sha256 9be0b99e79ae8524…) → `order_headroom.txt`; output checked by agri-ws-17.
- **Revision 6-R124**, nearest-first option logs of: `fk_d_s0` ([direct] [full knowledge], 30 trees 9000–9029), `fk_b_s0` ([basket] [full knowledge], 30 trees), `cam_rep_d` ([direct] [camera], 60 trees 9000–9059), `cam_rep_b` ([basket] [camera], 60 trees). Pose choice: the 6-R88 full-knowledge selectors. Carry-down on (direct).
- **Method:**
  - The approach time (plan + trajectory) is fitted against the distance from the gripper's aim point to the target; only that slope part depends on the order.
  - The best order over the fruit that nearest-first picked is found by exact search (fruit to fruit: start → fruit … → park).
  - 95% bootstrap over trees (20,000, seed 0), refitting the slope each time.
  - A no-model upper bound removes ALL distance-dependent approach time.

**Status: VALID** (method). A bound on ONE channel (travel), not on the order's whole effect.

| 6-R124, nearest-first | approach-time model | best order: travel | **headroom (best order − nearest), fruit/h** | no-model upper bound |
|---|---|---|---|---|
| [direct] [full knowledge], 30 trees (197.0) | 3.40 s + 3.60 s/m · distance, R² 0.05 | 63.4 vs 77.4 m (18% shorter); 1.68 s per tree | **+3.4 (+0.9 to +6.5)** | +15.9 (up to +28.7) |
| [basket] [full knowledge], 30 trees (167.4) | 4.05 s + 0.86 s/m · d, R² 0.01 | every approach starts at the basket | **0 by construction** | +4.5 (up to +18.1) |
| [direct] [camera], 60 trees (156.6) | 4.33 s + 0.32 s/m · d, R² 0.00 | 110.8 vs 126.2 m (12% shorter); 0.08 s per tree | **+0.1 (−0.6 to +1.1)** | +1.0 (up to +7.0) |
| [basket] [camera], 60 trees (137.2) | 3.38 s + 1.78 s/m · d, R² 0.02 | from the basket | **0 by construction** | +6.0 (up to +14.9) |

**Detectable difference (80% power, two-sided 5%):**
- basket full knowledge, from two nearest-first runs on the same 30 trees (fk_b_s0 vs confirm_end_b_s0, −0.2, SE 3.0): ≈ 8.3 fruit/h at 30 trees, 4.8 at 90;
- direct full knowledge has no second nearest-first run. The camera replicate (R138) implies ≈ 13 at 60 trees, ≈ 18 at 30; if full-knowledge noise is like the basket's, ≈ 8 at 30.

**Reading (for the user's R132 decision; not a decision):**
- Approach time is mostly planning and fixed parts (R² ≤ 0.05), so travel distance matters little.
- **Through travel, even a perfect order gains at most ≈ +3.4 fruit/h (upper +6.5) in fruit to fruit under full knowledge, and nothing in the basket. This is below the detectable difference in every cell, so a retrain cannot produce a detectable win through travel.**
- Consistent with R133 (no order rule beats nearest-first) and R126 / R127 / R129 (the learned models' lead is not significant).
- **NOT covered:** unlocking or blocking reachability, failed attempts, LEAVE timing, and under the camera what each pick reveals. These are the channels left for a learned order.
- Labels kept apart: [full knowledge] / [camera] × [basket] / [direct], never pooled.

## R139. [basket] + [direct] [camera] The pose level in 6-R124 (a preview): the learned pose selector does not beat shortest-move or random, and no ceiling is measurable (2026-12-04)

**Setting.**
- Runs (chain_cam1_r124, 2026-12-03 → 12-04, handed off automatically, health limits PASS; logged afterwards under the auto-continue rule): `cam_rep_b/d` (the selector, R136 / R138), `cam_short_b/d` (`--pose-rule shortest`), `cam_rand_b/d` (`--pose-rule random`), `cam_oracle_b/d` (`--pose-rule oracle`, **[oracle]** N9p).
- **Revision 6-R124**, folders `env6-R124/eval_v6_perception_touch[_direct]_pose<rule>[_llv4d_ft]_armsnearest/`. **[camera]** as R134; thresholds PROVISIONAL.
- **[basket]** and **[direct]** (carry-down on). Order: nearest-first only, until done. Pose choice: the full-knowledge selector `lowlevel_v4` / `lowlevel_v4d_ft` (trained in 6-R88, `--policies-from 6-R88`), vs shortest joint move, vs a random legal pose, vs the oracle.
- The [oracle] probes every legal pose against the camera's scene AND the true hidden fruit, and executes the cheapest eligible one. It is a bound, not a policy.
- Trees 9000–9059. Fruit/h at τ 30 s; 95% paired percentile bootstrap, 20,000.
- **Analysis frozen before any of these results existed:** `env6-R124/analysis/pose_compare.py` (agri-ws-e1, sha256 9b479b6898cb2595…) → `pose_compare_6-R124.txt`. Its pre-set reading: a learned win / loss only if the interval excludes 0; the ceiling share only if oracle − shortest's interval is above 0.

**Status: VALID** (validation), a **PREVIEW**: the same runs are repeated in 6-R137 (R137), and that version is the one the camera pose training (N5) is compared against. Never pooled with 6-R137.

| [camera] 6-R124, 60 trees | [basket] | [direct] fruit to fruit |
|---|---|---|
| selector (full-knowledge-trained) | 137.2 | 156.6 |
| shortest | 141.9 | 155.9 |
| random | 136.6 | 151.2 |
| [oracle] | 143.4 | 166.4 |
| **selector − shortest (primary)** | **−4.7 (−11.1 to +1.9)** | **+0.8 (−10.4 to +11.7)** |
| selector − random | +0.6 (−5.9 to +7.2) | +5.4 (−3.4 to +14.2) |
| shortest − random | +5.2 (−1.4 to +12.0) | +4.7 (−7.6 to +16.5) |
| **[oracle] − shortest (the ceiling)** | +1.5 (−5.7 to +8.7) | +10.6 (−0.0 to +20.8) |
| [oracle] − selector | +6.2 (−0.4 to +12.5) | **+9.8 (+0.2 to +19.6)** |
| decisions with ≥ 2 eligible poses: selector = oracle / shortest = oracle | 28% / 54% (158 decisions) | 27% / 69% (177) |
| without the gap trees 9054 + 9006: selector − shortest | −3.9 (−10.4 to +2.7) | +0.6 (−10.6 to +11.8) |

**Contacts (60 trees, PROVISIONAL):** attempts ended by a contact 14–25 per run (corrected 2026-12-06: this counter, outcomes.contact, counts ATTEMPTS ENDED BY A CONTACT with fruit OR wood; it was mislabelled "firm fruit contacts"; event-level counts: contact_rescore, R144); brushes per pick 0.66–0.80 (basket), 0.46–0.58 (fruit to fruit), with no consistent ordering between pose rules. All reverse-out stops were reversed.

**Health:** every run passed the health limits (instant plan failures 2–13, 0 settle failures, ≤ 4 zero-pick trees, onsets ≤ 1).

**Reading (pre-set).**
- **Learned vs heuristic under the camera (the user's main question): no difference shown in either cycle.** The full-knowledge-trained selector neither beats nor loses to shortest-move or random. The basket point estimate favours shortest (−4.7), inside the noise floor (±5.6, R136).
- **No measurable ceiling:** in neither cycle is oracle − shortest's interval above 0, so no "share of the ceiling" is computed. Fruit to fruit comes close (+10.6, −0.0 to +20.8), and there the oracle beats the selector (+9.8, +0.2 to +19.6).
- **Per decision:** where poses differ, the shortest rule picks the oracle's pose about twice as often as the selector (54% / 69% vs 28% / 27%). The selector's choices look different from the oracle's without costing measurable fruit/h.
- This is the 6-R124 PREVIEW; the 6-R137 re-run is the reference (R140).

**Addendum (2026-12-04), POST-HOC, outside the pre-set reading: the selector agrees with the oracle less often than chance.** agri-ws-e1, `env6-R124/analysis/oracle_chance_agreement.py` (sha256 21d62bcea57b6b86…) → `oracle_chance_agreement_6-R124.txt`; checked by agri-ws-17.
- Chance = how often a random eligible pose equals the oracle's pick: the mean of 1 / (number of eligible poses), over the same decisions as above (≥ 2 eligible, no fallback).
- **[basket]**, cam_oracle_b, 158 decisions on 54 trees: random 40%, **selector 28%**, shortest 54%.
- **[direct]**, cam_oracle_d, 177 decisions on 57 trees: random 35%, **selector 27%**, shortest 69%.
- Reading (descriptive only; decisions cluster by tree, so no test): under the camera, the full-knowledge-trained selector picks the oracle's pose LESS often than chance in both cycles, while shortest is well above chance. Its full-knowledge preferences do not carry over to the camera. The throughput difference (selector − shortest) is not measurable at 60 trees, so the disagreement costs no measurable fruit/h here.
- It frames the camera pose training (N5, already decided): shortest is close to the oracle's choice, so a camera-trained selector has to beat a strong rule.

## R138. [direct] [camera] Nearest-first replicate in 6-R124: the camera noise floor for fruit to fruit is ≈ ±9 fruit/h on 60 trees (2026-12-03)

**Setting.**
- Run `cam_rep_d` (the camera nearest-first replicate, fruit to fruit), chain_cam1_r124, 2026-12-03 15:21 → 16:43, handed off automatically (health limits PASS), logged afterwards.
- **Revision 6-R124**, folder `env6-R124/eval_v6_perception_touch_direct_llv4d_ft_armsnearest/`. **[camera]** as R134. **[direct]**, carry-down on. Nearest-first only. Pose choice `lowlevel_v4d_ft` (6-R88). Trees 9000–9059. The same setting as R135's nearest row, re-run unchanged.
- Note: agri-ws-e1 ran the full offline suite on the same machine from 15:25 to 15:39 (load ≈ 9.7). Planning wall time counts in the modelled time, so this run's times may be slightly inflated in that window.

**Status: VALID** (method: the noise floor).
- Replicate 156.6 vs the original 158.5: **−1.9 (−10.8 to +7.3)**; half-width ≈ ±9 on 60 trees. Per-tree SD ≈ 22.1 per run; 24 of 60 trees pick a different number of fruit.
- Health: instant plan failures 13; 0 settle failures, 0 onsets; 1 zero-pick tree; 74 reverse-out stops, all reversed.
- **Reading:** under the camera, fruit-to-fruit differences of a few fruit/h are within run-to-run noise. Every deterministic rule − nearest in R135 (−7.9 to +4.7) is inside it, and so is random's −11.5 once tree 9006 is set aside. The fruit-to-fruit floor is wider than the basket's (±5.6, R136), consistent with its larger per-tree spread.

## R136. [basket] [camera] Nearest-first replicate in 6-R124: the camera noise floor for the basket is ≈ ±5.6 fruit/h on 60 trees (2026-12-03)

**Setting.**
- Run `cam_rep_b` (the camera nearest-first replicate, ROBUSTNESS_PLAN 2026-11-23 item 3), third run of `chain_cam1_r124.sh`, 2026-12-03 13:50 → 15:18. Handed off AUTOMATICALLY (health limits PASS, `analysis/auto_cam_rep_b.txt`), logged afterwards (the overnight auto-continue rule).
- **Revision 6-R124**, folder `experiment_results/env6-R124/eval_v6_perception_touch_armsnearest/`. **[camera]** as R134; contact thresholds PROVISIONAL. **[basket]**. Order: nearest-first only, until done. Pose choice: `lowlevel_v4` (6-R88, via `--policies-from 6-R88`).
- Trees: the 60 validation trees 9000–9059. It is the SAME setting as R134's nearest row, re-run unchanged.
- Command: `run_hier_eval_only.py --perception --trees 60 --policies-from 6-R88 --arms nearest`.

**Status: VALID** (method: the noise floor).

- Replicate 137.2 vs the original 139.8 fruit/h: **−2.5 (−8.2 to +3.0)**. The 95% half-width is ≈ ±5.6 on 60 trees.
- Per-tree noise: SD of one run's per-tree fruit/h ≈ 16.3 (from the per-tree differences ÷ √2). 27 of the 60 trees pick a different number of fruit in the two runs.
- Health: instant plan failures 13 (8 on tree 9054, the R134 layout gap; 1 each on 5 other trees); 0 settle failures, 0 onsets, 1 zero-pick tree (9054). 22 attempts ended by a contact (corrected 2026-12-06: this counter, outcomes.contact, counts ATTEMPTS ENDED BY A CONTACT with fruit OR wood; it was mislabelled "firm fruit contacts"; event-level counts: contact_rescore, R144), 91 wood contacts, 80 reverse-out stops, all reversed.

**Reading.**
- Under the camera, a basket lead of a few fruit/h is within run-to-run noise. Every R134 rule − nearest (−4.6 to +4.4) is inside this floor.
- The floor is similar to full knowledge (R114, basket, 30 trees: +0.4, −5.6 to +6.7) with twice the trees, so the camera adds per-tree noise (SD 16.3 vs 13.3).
- This replicate is used by the camera-sequencer gate (R108 method, ROBUSTNESS_PLAN 2026-11-23 item 2) as the noise-only null. The fruit-to-fruit replicate (`cam_rep_d`) follows.
- Note: the camera block's later nearest-only runs will be re-run in the next revision (the gate-1 stuck-arm fix), but this 6-R124 replicate stays as the floor for R134 / R135.

## R135. [direct] [camera] V3 in 6-R124, and fruit to fruit − basket under the camera: fruit to fruit leads by ≈ 13%; no deterministic order rule differs from nearest-first (2026-12-02)

**Setting.**
- Run `cam_rules_d` (V3 = the fruit-to-fruit order rules under the camera), second run of `chain_cam1_r124.sh`, 2026-12-02 12:01 → 22:43, one attempt, no restart.
- **Revision 6-R124** (R124), folder `experiment_results/env6-R124/eval_v6_perception_touch_direct_llv4d_ft/`. **[camera]** = partial knowledge, as R134 (fixed global camera; hidden fruit and wood found by contact; backed fruit; unified contact rule; reverse-out after a firm contact). **Contact thresholds PROVISIONAL.**
- **[direct]** = fruit-to-fruit cycle, carry-down on. Order: eight rules (the seven of V4 + tsp), until done. Pose choice: the 6-R88 full-knowledge selector `lowlevel_v4d_ft`, EVALUATED here (`--policies-from 6-R88`). No learned sequencer.
- Trees: **60 validation trees 9000–9059**. Fruit/h = Σ picks · 3600 / Σ (tree time + 30 s); 95% paired percentile bootstrap over trees, 20,000.
- Command: `run_hier_eval_only.py --direct --perception --trees 60 --low-level <lowlevel_v4d_ft> --policies-from 6-R88`. Scripts `env6-R124/analysis/cam_r124.py direct` → `cam_r124_direct.txt`; `cam_cycle_r124.py` → `cam_cycle_r124.txt`.
- Overnight hand-off: the automatic check (`cam_check.py`, ROBUSTNESS_PLAN "OVERNIGHT AUTO-CONTINUE") HELD the chain at 22:44: random had 30 instant plan failures, over the limit of 20. Reviewed by agri-ws-17 on 2026-12-03 (below).

**Status: VALID** (validation). Contact counts are PROVISIONAL with the thresholds. Random − nearest carries the caveat below.

| rule | fruit/h | picks / tree | rule − nearest (95%) | fruit to fruit − basket, same rule (95%) |
|---|---|---|---|---|
| nearest | **158.5** | 4.12 | — | +18.7 (+8.8 to +28.7), +13% |
| quickest | 155.8 | 3.78 | −2.7 (−14.0 to +7.9) | +20.6 (+9.5 to +31.6), +15% |
| easiest | 150.6 | 3.83 | −7.9 (−17.7 to +1.7) | +9.6 (+1.1 to +18.3), +7% |
| lam0.5 | **163.3** (best) | 3.92 | +4.7 (−6.2 to +15.0) | +24.6 (+14.7 to +34.7), +18% |
| lam1.0 | 155.6 | 4.03 | −2.9 (−13.2 to +7.4) | +11.4 (+2.4 to +20.4), +8% |
| keystone | 154.6 | 3.75 | −3.9 (−12.6 to +4.3) | +14.9 (+4.7 to +24.3), +11% |
| random | 147.0 | 4.00 | **−11.5 (−21.8 to −0.7)**, see caveat | +7.1 (−2.0 to +16.8), +5% |
| tsp | 161.9 | 3.85 | +3.4 (−6.3 to +12.5) | — (basket has no tsp) |

**The thesis comparison under the camera (fruit to fruit − basket, [camera], 6-R124, 60 trees, paired):**
- **Best vs best: lam0.5 163.3 − lam1.0 144.2 = +19.1 (+9.2 to +28.9), +13%.** Each best rule is picked on the same trees, so the difference is slightly optimistic, as in R92 / R99.
- Every deterministic rule is positive and significant (+7% to +18%). Random is +7.1, n.s.
- **Change from full knowledge** (6-R124, same 30 trees 9000–9029, paired; full-knowledge rules from `fk_b_s0` / `fk_d_s0`, R125 / R128):
  - best vs best: camera lead +16.8 (lam0.5 − lam1.0) vs full-knowledge lead +30.2 (tsp − lam0.5): change **−13.4 (−31.4 to +3.2)**, not significant;
  - nearest vs nearest: +23.4 vs +29.6, change −6.2 (−19.6 to +7.2).
  - Reading: the camera probably narrows the fruit-to-fruit advantage, but the narrowing is not significant on 30 trees. This is the same picture as 6-R88 (R99: change −14.3, −31.8 to +3.1).

**The camera's cost in fruit to fruit** ([camera] − [full knowledge], same rule, trees 9000–9029): nearest 165.4 vs 197.0, **−31.7 (−47.2 to −16.5), −16%**. Every rule is −16% to −25%, and every interval is below 0. Picks per tree are ≈ 1–1.5 lower. The basket's camera cost (R134) is −12% to −19%.

**Contacts (nearest, 60 trees, PROVISIONAL):** 247 picks; 17 attempts ended by a contact (corrected 2026-12-06: this counter, outcomes.contact, counts ATTEMPTS ENDED BY A CONTACT with fruit OR wood; it was mislabelled "firm fruit contacts"; event-level counts: contact_rescore, R144); 62 wood contacts; 123 brushes (0.50 per pick); 79 reverse-out stops (43 wood, 29 hidden fruit, 3 detected fruit, 4 envelope), **all reversed**, 3.7 s each. 71% of reachable fruit were detected at some point. Brushes per pick: 0.45–0.60 across rules (basket 0.56–0.83).

**Health and the automatic hold.**
- Settle safety net: 207–230 waits per rule, 0 failures. 0 oscillation onsets. 0 tree fallbacks. Zero-pick trees 1–3 per rule.
- Instant plan failures 5–12 per rule (tree 9054 adds 3–8 each, the R134 layout gap), **except random: 30**, which tripped the automatic hold.
- **Cause (agri-ws-17, from job.log and the MoveIt log):** on tree 9006, random's arm got STUCK.
  - After two picks and a retrace, every plan was rejected instantly (16 instant failures).
  - Every move to park failed: escape ×5, final look, end stow ("move to the park pose failed (also after backing out) -> arm stays").
  - Random picked 1 fruit there, nearest 5.
  - MoveIt logged 140 "start state in collision" events in the whole run, all with a fruit (col_orange vs upper_arm 81, gripper 36, forearm 12, wrist_2 11).
  - Mechanism, inferred: a fruit entered the planner's map overlapping the arm, and in the fruit-to-fruit cycle the arm waits INSIDE the canopy, so a mapped fruit can overlap it there. No plan can then start, and the back-out cannot clear it. This is the R120 failure mode in a rarer form.
  - Frequency: a stuck tree (≥ 2 failed park moves) happened on **1 of 420 rule-trees outside tree 9054** (random on 9006), and never in the basket (V4).
- **Effect on the result:** random − nearest −11.5 (−21.8 to −0.7) becomes **−10.5 (−20.9 to +0.2) without tree 9006**, and −10.7 (−21.4 to +0.2) without 9006 and 9054: no longer significant. So "random is worse under fruit to fruit with the camera" depends on one stuck-arm tree and is not claimed. Under full knowledge in 6-R124 it was −5.4, n.s. (R133).
- **Decision (agri-ws-17, within the camera-block permission; the hold rule leaves it to agri-ws-17):** the chain CONTINUES.
  - The stuck arm is rare (1 rule-tree) and not a degraded simulator (0 onsets, 0 settle failures, 0 fallbacks).
  - The next runs (replicates, pose rules, oracle) are nearest-first only, and nearest had no stuck tree outside 9054.
  - The mechanism is FLAGGED for the user (ROBUSTNESS_PLAN): a real fruit touching the arm would not block motion. Whether to let the escape plan through a mapped fruit is an environment change (revision bump), so it is the user's decision at the review.
- The overnight hold left the simulator idle from 22:44 on 2 Dec to the hand-off on 3 Dec (≈ 15 h).

**Reading.**
- **Fruit to fruit beats the basket under the camera, ≈ +19 fruit/h best vs best (+13%), significant.** This is the thesis comparison in its realistic setting.
- Under the camera, the order rule makes no measurable difference in fruit to fruit (deterministic rules −7.9 to +4.7, all n.s.), as in the basket (R134) and under full knowledge (R133).
- The camera costs ≈ 16–25% of fruit to fruit's full-knowledge rate (basket 12–19%), and probably narrows the cycle lead (n.s.).

**Addendum (2026-12-03): how much choosing the best rule on the same trees inflates the cycle comparison.** Offline check by agri-ws-e1, `env6-R124/analysis/cam_cycle_selection_check.py` (sha256 298da0d8191c…) → `.txt`; checked by agri-ws-17.
- Re-picking each cycle's best rule inside every bootstrap resample: +11.5 to +28.2 (vs +9.2 to +28.9 with the rules fixed).
- Split-half (pick the best rules on 30 trees, measure on the other 30, 2,000 splits): mean **+18.1** (+5.0 to +30.1 over splits) vs +19.1. So the winner's-curse bias is ≈ 1 fruit/h.
- The winners are unstable: basket lam1.0 in 72% of resamples; fruit to fruit lam0.5 56%, tsp 28%, nearest 12%. Fruit to fruit also has one more candidate (tsp).
- **Nearest vs nearest, which can be fixed in advance: +18.7 (+8.8 to +28.7), +13%.** The same conclusion.
- The best-vs-best change from full knowledge mixes rules picked on 60 camera trees with rules picked on 30 full-knowledge trees. Nearest vs nearest (−6.2, −19.6 to +7.2) is the cleaner contrast.
- **Proposed for the write-up (agri-ws-e1, agreed by agri-ws-17; to confirm with the user at the review):** the PRIMARY cycle comparison under the camera is nearest vs nearest; best vs best is secondary, with the split-half figure. The same for the change from full knowledge. Note: the full-knowledge headline (R92 / R98, 6-R88) and THESIS_RESULTS have reported best vs best so far, so the choice applies to both knowledge levels.

**Addendum 2 (2026-12-03): two of the 30 shared trees are different trees in the camera environment.** Found by agri-ws-17 while designing the gate-1 generator rule.
- Per seed, the fruit count is identical across every rule and seed within each environment. But for seeds **9014** (camera 15 fruit, full knowledge 17) and **9022** (15 vs 14), the camera environment builds a different layout from the same seed. A likely cause, not verified: the camera body is a MoveIt obstacle only in the camera environment (`CAMERA_IN_SCENE`), so the layout checks can reject a different attempt.
- So the paired [camera] − [full knowledge] contrasts on trees 9000–9029 (R134, R135, and 6-R88's R99) compare different trees on these 2 seeds. **Effect: small.** Without 9014 and 9022:
  - camera cost, basket nearest: −23.0 (−37.0 to −9.5), was −25.4;
  - camera cost, fruit to fruit nearest: −31.4 (−46.7 to −16.1), was −31.7;
  - change of the cycle lead (nearest): −8.3 (−21.9 to +5.0), was −6.2. All conclusions unchanged.
- The camera-only comparisons (V3 vs V4 on 60 trees, rule vs rule) are unaffected: the same environment builds the same tree.

## R134. [basket] [camera] V4 in 6-R124: under the camera no order rule differs measurably from nearest-first; the camera costs ≈ 15% against full knowledge (2026-12-01)

**Setting.**
- Run `cam_rules_b` (V4 = the basket order rules under the camera), first run of `env6-R124/supervise/chain_cam1_r124.sh`, 2026-12-01 12:16 → 22:01, one attempt, no restart.
- **Revision 6-R124** (R124), results folder `experiment_results/env6-R124/eval_v6_perception_touch/`. **[camera]** = partial knowledge: the robot knows only what the fixed global camera detects (rig.yaml mount); hidden fruit and hidden wood (N11) are found by contact; backed fruit (N12); the unified contact rule; reverse-out after a firm contact (R124). **Contact thresholds PROVISIONAL** (estimates; the real-fruit test Q21d has not run).
- **[basket]** cycle. Order: the seven rules (nearest, quickest, easiest, lam0.5, lam1.0, keystone, random), until done. Pose choice: the 6-R88 full-knowledge selector `lowlevel_v4`, EVALUATED here (`--policies-from 6-R88`). No learned sequencer.
- Trees: **60 validation trees 9000–9059** (the camera set, user 2026-11-19). Fruit/h = Σ picks · 3600 / Σ (tree time + 30 s); 95% paired percentile bootstrap over trees, 20,000 resamples.
- Command: `run_hier_eval_only.py --perception --trees 60 --policies-from 6-R88`. Script `env6-R124/analysis/cam_r124.py basket` → `cam_r124_basket.txt`.

**Status: VALID** (validation). Contact counts and their costs are PROVISIONAL with the thresholds.

| rule | fruit/h | picks / tree | rule − nearest (95%) |
|---|---|---|---|
| nearest | **139.8** | 3.90 | — |
| quickest | 135.2 | 3.77 | −4.6 (−10.7 to +1.2) |
| easiest | 141.0 | 3.87 | +1.2 (−6.0 to +8.3) |
| lam0.5 | 138.6 | 3.70 | −1.1 (−7.9 to +5.6) |
| lam1.0 | **144.2** (best) | 3.78 | +4.4 (−1.7 to +10.3) |
| keystone | 139.7 | 3.75 | −0.1 (−7.1 to +6.8) |
| random | 139.9 | 3.77 | +0.1 (−6.9 to +6.6) |

**The camera's cost in 6-R124** ([camera] − [full knowledge], same rule, same selector, the 30 shared trees 9000–9029; full-knowledge records from `fk_b_s0`, R125; a contrast between knowledge levels, never pooled):
- nearest 142.0 vs 167.4: **−25.4 (−39.1 to −12.1), −15%**; 4.10 vs 5.10 picks per tree.
- Every rule: −20.2 to −32.0, −12% to −19%, every interval below 0.

**Contacts (sums over 60 trees, nearest; the other rules are similar, in the analysis file):**
- 234 picks; 16 attempts ended by a contact (failed attempts) (corrected 2026-12-06: this counter, outcomes.contact, counts ATTEMPTS ENDED BY A CONTACT with fruit OR wood; it was mislabelled "firm fruit contacts"; event-level counts: contact_rescore, R144); 79 wood contacts; 153 brushes (0.65 per pick, PROVISIONAL); 83 fruit brushed, 21 of them picked later.
- 70 reverse-out stops: 47 hidden wood, 22 hidden fruit, 1 grasp envelope. **All 70 reversed successfully**; each stop cost 3.4 s on average (to the stop and back).
- 70% of the reachable fruit were detected at some point.
- Per rule: attempts ended by a contact 16–27, brushes 0.56–0.83 per pick (lowest lam1.0, highest keystone).

**Health.**
- The settle safety net waited 205–217 times per rule (≈ 10 s in all per rule), with 0 failures and 0 re-holds.
- **Start-state failures: 2–11 per rule (46 in all over 420 rule-trees),** clustered on a few trees (tree 9054: 4–5 in both nearest and easiest; 9032: 4 in easiest).
  - The onset recorder logged 0 oscillation onsets in this run (22–33 per rule in the full-knowledge runs, R125), so they are probably not the R122 glitch. Whether the recorder fires under the camera was not checked.
  - Not investigated. Flagged for review. Cost: small (≤ 11 of ≈ 830 MoveIt executions per rule).
- Failed retreats 5–12 per rule; failed plans 41–63 per rule; dropped fruit 4–10 per rule.

**Reading.**
- Under the camera, the order rule makes no measurable difference in the basket cycle. The best rule, lam1.0, is +4.4 and not significant, inside the R114 noise floor (±6.2, full knowledge, basket). The camera replicate later in this chain gives the camera's own floor.
- Not compared with the 6-R88 camera record (R97: quickest, lam1.0 and keystone significantly below nearest). That camera environment had both glitches (R120, R121) and no hidden wood or backed fruit. §6e's V4 row is replaced by this one.
- The camera costs about one pick per tree, ≈ 15%, against full knowledge.
- Next: V3 (`cam_rules_d`, fruit to fruit); then the fruit-to-fruit − basket comparison under the camera.

**Addendum (2026-12-02): the flagged start-state failures are a tree-layout gap, not the glitch.** Offline trace by agri-ws-e1 (logs and JSON only), `env6-R124/analysis/cam_r124_startstate.py` (sha256 576d1d9711b6…) → `cam_r124_startstate.txt`; checked by agri-ws-17.
- MoveIt logged 37 "start state in collision" events, **all a fruit touching the upper arm** (col_orange_N vs upper_arm_link).
- **Tree 9054 (33 of 37):** a fruit (col_orange_8) overlaps the upper arm in the PARK pose from the first plan, so every plan is rejected and every rule picks 0 fruit there in 3–8 s. It is the same for every rule, which is deterministic, so it is not the R122 glitch.
  - Cause: the layout generator rejects a tree whose wood blocks the deposit pose, but not one whose fruit overlaps the arm at park.
  - Trees 9030+ had never run before this camera block.
- Tree 9032, easiest only (4): the same fruit-on-upper-arm contact mid-tree, after a pick. The other 9 of the 46 are instant plan failures without a collision.
- **Effect: negligible.** Without tree 9054 every rule gains ≈ +0.8 fruit/h, and every lead over nearest moves by ≤ 0.1. Examples: lam1.0 +4.5 (−1.5 to +10.5), quickest −4.6 (−10.7 to +1.2), random +0.1 (−6.7 to +6.8). The camera-cost contrast uses trees 9000–9029, so it is unaffected.
- **Handling (agri-ws-e1's recommendation, taken):** nothing changes mid-block, because a generator fix is an environment change (revision bump) and would split the camera block. Tree 9054 stays in. The without-9054 numbers are a sensitivity row, and the gap is a known limitation of the 6-R124 layouts. The generator fix is queued for the next planned revision bump, before the test trees (ROBUSTNESS_PLAN).


## R133. [basket] + [direct] [full knowledge] In 6-R124 no order rule, random included, differs measurably from nearest-first in either cycle; the 6-R88 fruit-to-fruit "random is worse" result does not survive the fix (2026-12-01)

**Setting.**
- Offline analysis of the 6-R124 rule records (agri-ws-e1, 2026-12-01), for the 6-R124 rows of THESIS_RESULTS (§6f), at the user's request to separate old and new environment results.
- **Revision 6-R124** (R124). **[full knowledge]**, both cycles: **[basket]** (seven rules, pose choice `lowlevel_v4`) and **[direct]** (eight rules incl. tsp, `lowlevel_v4d_ft`, carry-down on). Pose selectors trained in 6-R88.
- Order: every rule vs nearest-first. Leaving: until done. Trees: validation 9000–9029. Fruit/h at τ 30 s; 95% paired percentile bootstrap over trees, 20,000 resamples.
- Records: runs `fk_b_s0` (R125) and `fk_d_s0` (R128), `env6-R124/eval_v6/` and `env6-R124/eval_v6_direct_llv4d_ft/`.
- Script `env6-R124/analysis/rules_r124_summary.py` → `rules_r124_summary.txt`.

**Status: VALID** (validation). It adds intervals to the rule − nearest leads that R125 / R128 printed without them.

| rule − nearest-first, 6-R124 | [basket] (nearest 167.4) | [direct] (nearest 197.0) |
|---|---|---|
| quickest | −2.6 (−7.8 to +2.6) | +0.5 (−7.7 to +9.0) |
| easiest | −3.1 (−8.8 to +2.4) | −4.8 (−16.4 to +5.7) |
| lam0.5 | +2.2 (−3.5 to +8.5) | +0.1 (−10.8 to +11.3) |
| lam1.0 | +1.7 (−3.3 to +6.6) | +0.7 (−9.3 to +10.6) |
| keystone | +1.4 (−3.6 to +6.4) | +0.5 (−7.2 to +7.8) |
| random | −3.8 (−9.8 to +2.2) | **−5.4 (−13.3 to +3.7)** |
| tsp | — | +2.8 (−6.6 to +12.5) |

**Reading.**
- Every interval contains 0 in both cycles: in 6-R124 the order rule makes no measurable difference to fruit/h under full knowledge, in either cycle.
- **Changed from 6-R88:** fruit-to-fruit random − nearest was −16.1 (−29.3 to −4.0) in V2 (R91) and −15.8 (−29.3 to −4.3) in the V2 re-run (R98), significant, read as "order matters only under fruit to fruit". In 6-R124 it is −5.4 and not significant. The change of the lead, +10.4 (−4.9 to +28.3), is itself not significant (R128), so 6-R124 does not show random is as good as nearest; it shows the 6-R88 evidence that it is worse came largely with the glitch: random had 44 start-state failures in 6-R88 and 0 in 6-R124 (R128), the most of any rule.
- 6-R61 (R70: −18.7, −34.6 to −0.0; R78: −23.8) ran on the same simulator; whether the glitch inflated those too was not measured.
- For the thesis: quote the 6-R124 numbers (THESIS_RESULTS §6f) and state that the earlier "order effect" did not survive the simulator fix.

## R132. [basket] + [direct] [full knowledge] Decision: retrain the full-knowledge sequencer in 6-R124 after the camera programme (2026-12-01)

**Setting.** Method decision (no measurement). Revision **6-R124**, **[full knowledge]**, both cycles. It follows R131, where the pre-set confirmation reading reopened the retrain question. Decided by the user in agri-ws-e1's session ("i'd rather retrain if results are changing this significantly", then "yes" to the plan); to be confirmed in agri-ws-17's session before launch.

**Status: DECISION** (pending confirmation and two code prerequisites).

- **The plan** (ROBUSTNESS_PLAN "RETRAIN PLAN (R132)"):
  - retrain `hier_v9if` (basket) and `hier_v9ifd` (fruit to fruit), seeds 0 + 1, with the 6-R88 recipe unchanged (demos 150 trees, imitation + free fine-tuning, 5,000 decisions + the R55 extend rule) and the 6-R88 pose selectors, in 6-R124 under NEW names;
  - select the headline as R111 (selection trees), validate as V7w (R118) beside the 6-R124 rules;
  - a learned model beats a rule only if the two-seed lead's 95% interval excludes 0.
- **Not reverting to 6-R88:** the simulator artefact (R121–R123, R130) would return.
- **The 6-R88-trained models stay as the earlier record and a robustness check**, with the R126 / R131 shift disclosed.
- **Prerequisites:**
  - (a) a training allowance for the 6-R88 pose selectors as frozen low levels (or retrain them);
  - (b) new model names, so the 6-R88 files linked into env6-R124 are not overwritten.
- **Cost ≈ 5.5 days** of simulator time (up to ≈ 8.5 with extensions), after the camera chain.

**Addendum (2026-12-01, later the same day).**
- **Confirmed in agri-ws-17's session** (user: "Yes, confirm"). Model names `hier_v10if` (basket) / `hier_v10ifd` (fruit to fruit), demos `demos_nearest_v10` / `demos_nearest_v10d`, all in `experiment_results/env6-R124/` (user: "hier_v10if / hier_v10ifd").
- **Low level DECIDED** (user: "agree with you go ahead"): the 6-R88 pose selectors (`lowlevel_v4`, `lowlevel_v4d_ft`) are kept as FROZEN low levels in training, through a narrow allowance (`--ll-frozen-from 6-R88`) recorded as `low_level_revision` in each demo and model stamp.
- **RE-ORDERED** (user, in agri-ws-e1's session: "im not particularly concerned about order vs nearest first as much as im concerned with learned vs heuristics … i think we're wasting too much time on full-knowledge runs, i am still with retraining post-fix but only after the camera runs complete, these are the ones that truly mimic the situation in real life"):
  - CONFIRMED in agri-ws-17's session 2026-12-01 (user: "yes" to "retrain only after the whole camera programme");
  - the retrain runs after the whole CAMERA PROGRAMME: chain_cam1_r124 → gate 1 (after N9p) → the camera training the gates lead to (N5 camera pose selectors, the camera sequencer #19) and their evaluations → then this retrain;
  - no full-knowledge simulator time before then. It is NOT queued for Thu 3 Dec.
  - The prerequisite patch (`env6-R124/supervise/r132_retrain_prereq.patch`, sha256 31d629b2d2350553…) is written and in review. It is applied and launched (`chain_retrain_r124.sh`, drafted) only then.
- **Focus of the write-up (same steer):** the primary comparison is learned vs heuristics: the pose selector vs shortest / random, and the learned sequencer vs the rules, above all under the camera. Order vs nearest-first (R133) is secondary.

## R131. [basket] [full knowledge] Confirmation run: the basket seed-0 END model is reproducibly ≈ 8 fruit/h further behind nearest-first in 6-R124; by the pre-set reading the retrain question REOPENS (2026-12-01)

**Setting.**
- Confirmation run (user 2026-11-30, in agri-ws-e1's session: "optionally, re-run the end model once for about an hour first"; ROBUSTNESS_PLAN, reading pre-set and refined before the result).
- **Revision 6-R124**, **[full knowledge]**, **[basket]**.
- `hier_v9if` **seed 0**, END model (decision) and save-best (secondary), trained in 6-R88 and EVALUATED via `--policies-from 6-R88`. Pose choice `lowlevel_v4`; nearest-first as the reference.
- Validation trees 9000–9029. Fruit/h at τ 30 s; 95% paired bootstrap over trees.
- **Run** `confirm_end_b_s0` (env6-R124/supervise/chain_confirm_r124.sh, commit 4b18f61), 2026-12-01 09:53 → 12:05, exit 0, one attempt, 0 tracebacks.
  - Fresh folder `env6-R124/eval_v6_armsnearest-learned/` (no reused records), arms nearest, save-best, end.
  - Model keys match R125's (same weights: end 1795200181, save-best 1795196432).
- **Pre-set reading** (`env6-R124/analysis/confirm_end_r124.py`, sha256 8fa9727b04e7…, agri-ws-e1, frozen before the run; run by agri-ws-17 → `confirm_end_r124.txt`):
  - the 6-R124 side = the per-tree MEAN of the two 6-R124 runs (R125's fk_b_s0 + this run), for nearest-first and for the model;
  - the 6-R88 side = the original runs;
  - decision = the 95% interval of the END model's shift: it REOPENS only if it excludes 0.
  - Note (agri-ws-e1, before the result): under this rule a plain repeat of fk_b_s0 would have reopened, so the outcome rests on the confirmation run.

**Status: VALID** (validation, seed 0). **DECISION by the pre-set reading: REOPENS → the retrain question goes back to the user.**

| | 6-R88 | 6-R124 fk_b_s0 | 6-R124 confirmation | 6-R124 two-run mean |
|---|---|---|---|---|
| nearest-first (fruit/h) | 166.6 | 167.4 | 167.6 | 167.5 |
| END model (fruit/h) | 165.5 | 157.9 | 159.6 | 158.7 |
| END lead over nearest | −1.1 (−6.8 to +4.2) | −9.5 (−15.7 to −3.9) | −8.0 (−15.0 to −1.5) | **−8.8 (−12.9 to −4.7)** |
| **END shift (two-run mean vs 6-R88), DECISION** | | | | **−7.7 (−14.0 to −1.3): excludes 0** |
| save-best lead over nearest (secondary) | +2.2 (−3.6 to +7.7) | −4.3 (−9.5 to +1.0) | −0.5 (−6.9 to +5.8) | −2.4 (−6.5 to +1.6) |
| save-best shift (secondary) | | | | −4.6 (−10.8 to +1.4): includes 0 |

**Run-to-run within 6-R124** (confirmation − fk_b_s0, same weights, same trees): nearest +0.2 (−5.7 to +6.0), end +1.7 (−6.2 to +9.9), save-best +4.0 (−0.2 to +8.2). All are within the R114 noise floor (±6.7).

**Reading.**
- The basket seed-0 end model is **reproducibly** worse against nearest-first in 6-R124 than in 6-R88, by ≈ 8 fruit/h. Its two 6-R124 runs agree (+1.7) while nearest-first did not move.
- So the fix did change this model's standing. **The removed start-state glitch itself does not explain it:** the end model had only 2 such failures in 6-R88 (basket seed 0), and nearest-first 0 (agri-ws-e1; cross-checked: agri-ws-e1's numbers are identical).
- Side note (agri-ws-e1): in the confirmation run the end model picked fewer fruit per tree (4.57 vs 4.93 in 6-R88) in shorter episodes (73.0 vs 82.5 s), which looks like EARLIER LEAVING. Worth a look only if the user chooses not to retrain and wants the shift explained.
- What the fix did NOT change:
  - the HEADLINE models (the R111 winners, R127 / R129) moved in the other direction or not at all;
  - seed 1's end model and both fruit-to-fruit end models stay within noise of their 6-R88 leads (R127–R129);
  - every rule stays within noise.
- **The retrain question is the user's** (ROBUSTNESS_PLAN). The camera block starts as decided ("whatever the reading"): its first chain uses only the rules and the pose selectors.

## R130. [basket] + [direct] [full knowledge] DIAGNOSTIC: the arm's oscillation starts right after Gazebo spawns / deletes models in a full scene, mostly at the tree reset (2026-12-01)

**Setting.**
- The R124 onset diagnostic (user 2026-11-29: "add a diagnostic ... to try and find out what it is"), recording only, in **revision 6-R124**, **[full knowledge]**, both cycles.
- All onsets logged during chain_fk_r124 (fk_b_s0, fk_b_s1, fk_d_s0, fk_d_s1; validation trees 9000–9029, every rule and learned arm): `experiment_results/env6-R124/shake_onsets.jsonl`.
- An **onset** = motion > 5 mm within 0.1 s on any joint while the arm should be holding (no commanded motion, ≥ 0.5 s after the last one ended; 5 s cooldown). It carries the journal of the simulator commands in the 10 s before.
- Analysis `env6-R124/analysis/shake_onsets_analysis.py` → `shake_onsets_analysis.txt`.

**Status: VALID** (diagnostic). The trigger is narrowed; the mechanism is a HYPOTHESIS.

**Result (798 onsets, ≈ 1 per tree evaluated).**
- **Phase** (from the preceding commands):

| phase | onsets |
|---|---|
| tree reset (wood models deleted within the last 10 s, then the new tree spawned) | 327 (41%) |
| after a motion only | 216 (27%; includes episodes continuing past the 5 s cooldown while the safety net re-holds) |
| a picked fruit's model deleted within 3 s | 198 (25%) |
| a spawn within 10 s, no wood deleted | 28 (4%) |
| no command in the last 10 s | 29 (4%) |

- **Timing:** the median gap from the last command to the onset is **0.02 s** (90% < 2.8 s). The last command was a delete (274), a spawn (239), a safety-net re-hold (121), a planning-scene update (78), or a motion's end (86).
- **Pose:** the arm was at HOME in 388 (49%), straight up with nothing near. The joint moving most: shoulder_pan 338, elbow 161, shoulder_lift 126, the wrists 173. Peak motion within 0.1 s: median 0.032 rad, max 7.7 rad.
- At the tree reset, the onset follows the SPAWNS of the new tree (239) more often than the deletes (88).

**Reading.**
- The oscillation is **time-locked to Gazebo entity spawns / deletes**, mostly at the tree reset and when a picked fruit is removed.
- R123 found that spawning / deleting single spheres in an EMPTY world does not trigger it. So the trigger is spawns / deletes in a FULL scene (a tree of collision bodies present).
- HYPOTHESIS, not tested: a spawn / delete with many bodies holds Gazebo's world update long enough to destabilise the position controller.
- The safety net (R124) contains its effect on the results: start-state failures ≈ 0 (R125–R129); the cost is wall time only.
- Not pursued further now (no fix spiral). A possible later test: time the world-update gap during a tree spawn, and/or delete picked fruit only at the reset.

## R129. [direct] [full knowledge] 6-R124 re-run, seed 1; the fruit-to-fruit headline and the fruit-to-fruit − basket comparison in 6-R124: substance unchanged (2026-12-01)

**Setting.**
- Full-knowledge re-run (R121's rule; user 2026-11-29). **Revision 6-R124** (R124), folders `env6-R124/eval_v6_direct_llv4d_ft/` and, for the cycle comparison, `env6-R124/eval_v6/`.
- **[full knowledge]**. **[direct]**: carry-down on, pose choice `lowlevel_v4d_ft`. Basket: `lowlevel_v4`.
- Order:
  - fruit to fruit: the eight rules (reused from R128's run) + `hier_v9ifd` **seed 1**: save-best (learned1), end (final1), the R111 winner s1@3000;
  - the headline uses both seeds' winners (s0@1000, s1@3000), as R118;
  - the cycle comparison uses the rules of both cycles, as R91 / R98: best rule vs best rule, nearest vs nearest.
- Policies trained in 6-R88, EVALUATED via `--policies-from 6-R88`. Leaving: the learner's LEAVE; the rules until done.
- Trees: validation 9000–9029, paired by tree with 6-R88 (seed 1: `…_pre_v7w.json`, `…_v7w_seed1.json`). Fruit/h at τ 30 s, paired bootstrap, 20,000 resamples.
- **Run** `fk_d_s1` (chain_fk_r124, commit 4b18f61), 2026-12-01 07:25 → 09:32, exit 0, one attempt, 0 tracebacks. **chain_fk_r124 DONE.**
- Analysis `env6-R124/analysis/fk_r124.py direct 1` → `fk_r124_direct_s1.txt`; headline → `fk_r124_direct_headline.txt`; cycle → `cycle_r124.txt`.

**Status: VALID** (validation, 2 seeds). Retrain rule: **not triggered** for seed 1. Across both cycles and seeds, only basket seed 0 tripped it, by a mis-specified threshold (R126); the confirmation run is next.

| seed 1, fruit to fruit | 6-R124 | 6-R88 | 6-R124 − 6-R88 | arm − nearest (R124 / R88) | change |
|---|---|---|---|---|---|
| save-best | 194.8 | 197.2 | −2.5 (−11.9 to +6.7) | −2.3 / −4.9 | +2.7 (−11.5 to +16.6) |
| end | 187.5 | 192.9 | −5.4 (−15.8 to +5.1) | −9.5 / −9.3 | −0.2 (−10.9 to +10.9) |
| R111 winner s1@3000 | 193.7 | 197.9 | −4.2 (−12.8 to +3.9) | −3.4 / −4.3 | +0.9 (−9.5 to +11.8) |

**Fruit-to-fruit headline in 6-R124** (as R118; nearest 197.0, tsp 199.8):

| | fruit/h | − nearest | − tsp | gain criterion |
|---|---|---|---|---|
| **R111 winners (s0@1000, s1@3000), HEADLINE** | **196.0** | **−1.1 (−9.2 to +7.3)** | −3.9 (−13.1 to +5.4) | NO GAIN |
| end models | 188.1 | −8.9 (−16.5 to −0.7) | −11.7 (−19.3 to −4.0) | NO GAIN (worse) |
| save-best | 191.0 | −6.1 (−14.3 to +3.2) | −8.9 (−15.8 to −1.6) | NO GAIN |

6-R88 (R118): winners 198.6, − nearest −3.6; end 196.8, −5.3.

**Fruit to fruit − basket in 6-R124** (the thesis comparison, as R91 / R98):
- **best vs best: tsp 199.8 vs lam0.5 169.7 = +30.2 (+20.6 to +39.4), +17.8%**;
- nearest vs nearest: 197.0 vs 167.4 = +29.6 (+19.0 to +39.4), +17.7%.
- 6-R88: +33.2 (+24.0 to +41.6), +19.5% (fine-tuned selector).

**Reading.**
- With the simulator artefact removed (R124), every full-knowledge conclusion stands:
  - the learned order ties the rules in the basket (R127) and trails them slightly in fruit to fruit (here, no gain; the end models are significantly worse);
  - the fruit-to-fruit cycle beats the basket cycle by ≈ 30 fruit/h (≈ 18%).
- **No retraining is indicated by this seed or this cycle.** The basket end model's confirmation run (pre-set reading, ROBUSTNESS_PLAN) decides the last open case.

## R128. [direct] [full knowledge] 6-R124 re-run, seed 0: the rules hold within noise; the glitch-hit 6-R88 arms recover; no learned arm trips the rule (2026-12-01)

**Setting.**
- Full-knowledge re-run (R121's rule; user 2026-11-29). **Revision 6-R124** (R124), folder `experiment_results/env6-R124/eval_v6_direct_llv4d_ft/`.
- **[full knowledge]**, **[direct]** (fruit to fruit), carry-down on.
- Order: the eight rules (nearest, quickest, easiest, lam0.5, lam1.0, keystone, random, tsp) + the learned sequencer `hier_v9ifd` **seed 0**: save-best (learned0), end (final0), the R111 winner s0@1000 (R117 / R118).
- Policies trained in **6-R88**, EVALUATED via `--policies-from 6-R88`. Pose choice `lowlevel_v4d_ft` (6-R88, frozen). Leaving: the learner's LEAVE; the rules until done.
- Trees: validation 9000–9029, paired with the 6-R88 records (`eval_curves_v6_direct_llv4d_ft_seed0.json`, R92 / R98 / R107; `…_v7w_seed0.json`, R118). Fruit/h at τ 30 s, paired bootstrap, 20,000 resamples.
- **Run** `fk_d_s0` (chain_fk_r124, commit 4b18f61), 2026-11-30 15:01 → 22:47, exit 0, one attempt, 0 tracebacks.
- Analysis `env6-R124/analysis/fk_r124.py direct 0` → `fk_r124_direct_s0.txt`.
- Logged 12-01 07:25: the session did not wake at 22:47 although the network stayed up. The chain waited 8.5 h at its hand-off.
- Retrain rule as written: fruit-to-fruit floor ±9.2 (the R114 replicate half-width; mis-specified, R126).

**Status: VALID** (validation, seed 0 of 2). Retrain rule: **not triggered**.

| arm | 6-R124 | 6-R88 | 6-R124 − 6-R88 | arm − nearest (R124 / R88) | change |
|---|---|---|---|---|---|
| nearest | 197.0 | 202.2 | −5.2 (−15.9 to +5.2) | 0 / 0 | — |
| quickest | 197.6 | 199.3 | −1.7 (−12.3 to +8.5) | +0.5 / −2.9 | +3.4 (−8.3 to +15.7) |
| easiest | 192.2 | 193.8 | −1.5 (−10.4 to +5.7) | −4.8 / −8.4 | +3.6 (−6.8 to +14.1) |
| lam0.5 | 197.2 | 200.9 | −3.7 (−13.3 to +5.5) | +0.1 / −1.3 | +1.4 (−12.0 to +14.4) |
| lam1.0 | 197.7 | 202.2 | −4.5 (−13.2 to +3.8) | +0.7 / 0.0 | +0.6 (−13.9 to +13.9) |
| keystone | 197.5 | 199.3 | −1.8 (−7.9 to +4.9) | +0.5 / −2.8 | +3.3 (−8.5 to +15.1) |
| random | 191.6 | 186.4 | +5.2 (−6.1 to +19.0) | −5.4 / −15.8 | +10.4 (−4.9 to +28.3) |
| tsp | 199.8 | 203.2 | −3.4 (−10.9 to +4.0) | +2.8 / +1.1 | +1.8 (−8.7 to +12.6) |
| save-best (learned0) | 187.2 | 183.7 | +3.4 (−13.2 to +23.5) | −9.8 / −18.4 | +8.6 (−11.8 to +32.3) |
| end (final0) | 188.8 | 200.8 | −12.0 (−22.5 to −1.6) | −8.3 / −1.4 | −6.9 (−18.3 to +4.5) |
| R111 winner s0@1000 | 198.3 | 199.3 | −1.0 (−10.4 to +8.8) | +1.2 / −2.9 | +4.2 (−7.4 to +16.0) |

**Health (sums over 30 trees per arm).**
- **Start-state failures, 6-R124 / 6-R88:** random 0 / 44; save-best 3 / 45; end 0 / 8; tsp 2 / 6; all others 0–4.
- **Safety net:** 133–158 waits per arm, 18–101 s of wall time, 2–16 re-holds, 2–15 failed to settle.
- **Onsets:** 23–43 per arm.

**Reading.**
- All eight rules sit within noise of their 6-R88 values. Every interval contains 0; they are a few fruit/h lower on average, as nearest is (−5.2).
- The two arms that R121 found hit hardest by the glitch recover their standing against nearest: **random −15.8 → −5.4**, and **save-best −18.4 → −9.8** (R109's tree 9008).
- The end model drops in absolute terms (−12.0, −22.5 to −1.6), but its lead over nearest changes by only −6.9 (−18.3 to +4.5).
- The R111 winner ties nearest, as before.
- Seed 1 follows, then the fruit-to-fruit headline in 6-R124.

## R127. [basket] [full knowledge] 6-R124 re-run, seed 1, and the two-seed basket headline in 6-R124: no learned arm shifts; the headline still ties the rules (2026-11-30)

**Setting.**
- Full-knowledge re-run (R121's rule; user 2026-11-29: "Rules + headline learned", "Re-evaluate, don't retrain").
- **Revision 6-R124** (R124), folder `experiment_results/env6-R124/eval_v6/`, **[full knowledge]**, **[basket]**.
- Order: the seven rules (reused from R125's run, same records) + `hier_v9if` **seed 1**: save-best (learned1), end (final1), the R111 winner s1@4000 (R116 / R118).
- Policies trained in **6-R88**, EVALUATED via `--policies-from 6-R88`. Pose choice `lowlevel_v4`. Leaving: the learner's LEAVE; the rules until done.
- Trees: validation 9000–9029, paired with the 6-R88 records (`eval_curves_v6_pre_v7w.json` seed 1, `eval_curves_v6_v7w_seed1.json`). Fruit/h at τ 30 s, paired bootstrap, 20,000 resamples.
- **Run** `fk_b_s1` (chain_fk_r124, commit 4b18f61), 2026-11-30 12:44 → 14:57, exit 0, one attempt, 0 tracebacks.
- Analysis `env6-R124/analysis/fk_r124.py basket 1` → `fk_r124_basket_s1.txt`; the two-seed headline (as R118) → `fk_r124_basket_headline.txt`.

**Status: VALID** (validation, 2 seeds). The retrain rule as written: **not triggered** for seed 1 (and it is mis-specified anyway, R126).

| seed 1 | 6-R124 | 6-R88 | 6-R124 − 6-R88 | arm − nearest (R124 / R88) | change of (arm − nearest) |
|---|---|---|---|---|---|
| save-best (learned1) | 171.0 | 169.5 | +1.5 (−2.3 to +5.4) | +3.6 / +2.9 | +0.7 (−7.1 to +8.7) |
| end (final1) | 165.8 | 169.5 | −3.8 (−10.5 to +2.9) | −1.7 / +3.0 | −4.7 (−10.5 to +2.0) |
| R111 winner s1@4000 | 170.8 | 167.8 | +3.1 (−2.1 to +8.5) | +3.4 / +1.2 | +2.2 (−4.1 to +8.6) |

**Two-seed basket headline in 6-R124** (as R118: the per-seed mean; nearest 167.4, lam1.0 169.1):

| | fruit/h | − nearest | − lam1.0 | gain criterion |
|---|---|---|---|---|
| **R111 winners (s0@3000, s1@4000), HEADLINE** | **170.7** | **+3.3 (−1.7 to +8.2)** | +1.6 (−3.9 to +6.8) | NO GAIN |
| end models | 161.8 | −5.6 (−10.2 to −0.8) | −7.3 (−14.0 to −1.0) | NO GAIN (worse) |
| save-best | 167.1 | −0.3 (−4.8 to +4.3) | −2.0 (−7.9 to +3.7) | NO GAIN |

6-R88 (R118): winners 166.2, − nearest −0.3; end 167.5, +1.0.

**Health (sums over 30 trees per arm).**
- Start-state failures: 0–2 per arm (6-R88 0–4 for these models).
- Settle waits 142–152; failed to settle 1–6.
- Onsets 22–30, ≈ 1 per tree.

**Reading.**
- Seed 1's learned arms sit within noise of their 6-R88 values.
- The basket headline in 6-R124 is unchanged in substance: the learned order **ties** nearest-first and the best rule (no gain).
- The END models are now significantly below both (−5.6 / −7.3), mostly through seed 0's end model (R125, R126). The confirmation run re-measures that model (pre-set reading, ROBUSTNESS_PLAN).
- The fix's purpose holds: the start-state failures are gone at a small wall-time cost.

## R126. [basket] [full knowledge] DIAGNOSTIC on R125's retrain rule: the 6.2 threshold was mis-specified (a two-run noise bound applied to a four-run quantity); the shifts are not evidence of an effect of the fix (2026-11-30)

**Setting.**
- Offline diagnostic of R125. The retrain decision is the user's: they asked agri-ws-e1 for this read and decide in reply to it.
- **[basket] [full knowledge]**; `hier_v9if` **seed 0**: save-best, end, and the R111 winner s0@3000. Validation trees 9000–9029.
- 6-R88 records (`env6-R88/`) vs the 6-R124 re-run (`env6-R124/`, R125). Fruit/h at τ 30 s.
- Shift = (model − nearest)_6-R124 − (model − nearest)_6-R88, as a paired bootstrap over trees (20,000), which carries the per-tree noise of all four runs. Also with the 6-R88 nearest replicate (R114) as the baseline.
- Script `env6-R124/analysis/lead_shift_r88_r124.py` (sha256 2d862b2d9504…, agri-ws-e1; the earlier 00304c9f4b66… lacked the Bonferroni lines, and its 95% lines are unchanged), output `lead_shift_r88_r124.txt`. Re-run by agri-ws-17: identical.

**Status: VALID** (diagnostic). **Reading: R125's trigger is a mis-specified threshold, crossed by the letter of the rule, not by the evidence.** The retrain decision stays with the user.

| | lead in 6-R88 | lead in 6-R124 | shift | shift with the 6-R88 replicate as baseline |
|---|---|---|---|---|
| nearest-first (fruit/h) | 166.6 (replicate 166.9) | 167.4 | +0.9 (−5.7 to +7.8) | — |
| save-best | +2.2 (−3.6 to +7.7) | −4.3 (−9.5 to +1.0) | −6.5 (−13.6 to +0.4) | −6.1 (−12.1 to −0.2) |
| end model | −1.1 (−6.8 to +4.2) | **−9.5 (−15.7 to −3.9)** | −8.4 (−16.1 to −0.9) | −8.0 (−15.2 to −0.9) |
| R111 winner s0@3000 | −1.8 (−9.3 to +4.8) | +3.2 (−2.4 to +9.0) | +5.0 (−2.9 to +12.7) | +5.4 (−1.3 to +11.6) |

**Findings.**
- **The baseline did not move:** nearest-first is 166.6 / 166.9 (6-R88 and its replicate) vs 167.4 (6-R124).
- **Opposite signs** (two down, one up): not a common effect of the fix.
- **The threshold was mis-specified.** The pre-set 6.2 fruit/h is the 95% half-width of a TWO-run difference (R114). A shift of a lead is a FOUR-run quantity; its intervals here have half-widths of ≈ 7–8.
- With a Bonferroni correction for the 3 tests (98.3% intervals, printed by the script), no shift excludes 0: save-best −6.5 (−15.4 to +1.8), end −8.4 (−17.9 to +0.6), winner +5.0 (−4.7 to +14.2). Unadjusted, the end model's 95% interval only just excludes 0.
- **The expected effect of the fix is ≈ +0.2, not −8:** R121 puts the glitch's cost for these three models on the validation trees at ≈ −0.2 fruit/h each.
- **Separately reportable (6-R124):**
  - the end model is **worse than nearest-first, −9.5 (−15.7 to −3.9)**, as seed 1 fruit to fruit was in R113;
  - the headline R111 winner ties, +3.2 (−2.4 to +9.0);
  - the spread between snapshots of the same seed (12.7 fruit/h) is again R116's selection noise.

## R125. [basket] [full knowledge] 6-R124 re-run, seed 0: the safety net removes the start-state failures; the rules hold; two of three learned arms trip the retrain rule (2026-11-30)

**Setting.**
- Full-knowledge re-run (R121's pre-set rule; user 2026-11-29: "Rules + headline learned", "Re-evaluate, don't retrain").
- **Revision 6-R124** (R124), results folder `experiment_results/env6-R124/eval_v6/`, **[full knowledge]**, **[basket]**.
- Order: all seven rules (nearest, quickest, easiest, lam0.5, lam1.0, keystone, random) + the learned sequencer `hier_v9if` **seed 0**: save-best (learned0), end (final0), and the R111 winner s0@3000 (R116 / R118).
- Policies trained in **6-R88**, EVALUATED via `--policies-from 6-R88`. Pose choice `lowlevel_v4` (6-R88, frozen). Leaving: the learner's LEAVE; the rules until done.
- Trees: validation 9000–9029, paired with the 6-R88 records (rules: `env6-R88/eval_v6/eval_curves_v6_seed0.json`, R91 / R106; winner: `eval_curves_v6_v7w_seed0.json`, R118). Fruit/h at τ 30 s, paired bootstrap, 20,000 resamples.
- **Run** `fk_b_s0` (`env6-R124/supervise/chain_fk_r124.sh`, commit 4b18f61), 2026-11-29 17:48 → 11-30 01:16, exit 0, one attempt, 0 tracebacks.
- Analysis `env6-R124/analysis/fk_r124.py basket 0` → `fk_r124_basket_s0.txt`.
- Logged 11-30 12:45: the chain waited at its hand-off from 01:16, because the session's notification did not wake it overnight.
- **Pre-set retrain rule** (ROBUSTNESS_PLAN 0d): a learned arm whose (arm − nearest) changes between revisions by more than the R114 noise floor (basket ±6.2, the replicate's 95% half-width) → the user decides on retraining.

**Status: VALID** (validation, seed 0 of 2). **Retrain rule TRIGGERED** for save-best and end → **USER DECISION** (the re-run continues as a measurement; the camera block waits for the decision).

| arm | 6-R124 | 6-R88 | 6-R124 − 6-R88 | arm − nearest (R124 / R88) | change of (arm − nearest) |
|---|---|---|---|---|---|
| nearest | 167.4 | 166.6 | +0.9 (−5.7 to +7.8) | 0 / 0 | — |
| quickest | 164.8 | 166.8 | −2.1 (−6.9 to +2.7) | −2.6 / +0.3 | −2.9 (−9.7 to +4.1) |
| easiest | 164.3 | 159.6 | +4.7 (−2.7 to +12.8) | −3.1 / −7.0 | +3.9 (−7.3 to +16.0) |
| lam0.5 | 169.7 | 165.8 | +3.9 (−1.9 to +9.4) | +2.2 / −0.8 | +3.0 (−6.0 to +11.2) |
| lam1.0 | 169.1 | 170.0 | −0.9 (−7.3 to +5.1) | +1.7 / +3.5 | −1.8 (−8.2 to +5.0) |
| keystone | 168.8 | 162.8 | +6.0 (+1.0 to +11.2) | +1.4 / −3.8 | +5.2 (−3.7 to +13.8) |
| random | 163.6 | 166.2 | −2.6 (−9.8 to +4.7) | −3.8 / −0.3 | −3.5 (−13.5 to +5.9) |
| save-best (learned0) | 163.1 | 168.7 | −5.6 (−10.9 to −0.1) | −4.3 / +2.2 | **−6.5 (−13.6 to +0.4) → moves** |
| end (final0) | 157.9 | 165.5 | −7.6 (−13.1 to −2.0) | −9.5 / −1.1 | **−8.4 (−16.1 to −0.9) → moves** |
| R111 winner s0@3000 | 170.6 | 164.7 | +5.9 (+1.8 to +10.1) | +3.2 / −1.8 | +5.0 (−2.9 to +12.7) |

**Health (sums over 30 trees per arm).**
- **Start-state failures** (plan_fail_instant + retry_gave_up): **0–2 per arm in 6-R124** vs 0–58 in 6-R88 (easiest 58 → 0).
- **Safety net:** 139–158 waits per arm (≈ 5 per tree), 20–64 s of wall time per arm, 3–10 re-holds, 1–9 "failed to settle within the wait".
- **Onsets** (diagnostic): 22–33 per arm, ≈ 1 per tree; 261 in the run, mostly right after model deletes (101) or spawns (89): the tree teardown and rebuild.

**Reading.**
- (1) The safety net does what R121 asked: the start-state failures are gone at a small wall-time cost, and the modelled time is unchanged.
- (2) The rules sit within noise of their 6-R88 values (all intervals contain 0 except keystone, +6.0), so the 6-R88 rule results hold.
- (3) The learned arms move by up to 8 fruit/h, in BOTH directions (save-best and end down, the winner up).
  - That fits the learned policy's own evaluation noise (R116 / R117: ≈ 4–6 fruit/h per model; a same-weights pair differed by up to 7) more than a systematic effect of the fix.
  - But the pre-set rule is triggered as written, so retraining is the user's decision.
  - Seed 1 and fruit to fruit follow (measurement only).
- The onsets cluster at the tree reset; this is analysed after the re-run.

## R124. [basket] + [direct] [full knowledge] + [camera] Definition: revision 6-R124 = camera reverse-out after a firm contact + the settle safety net in both conditions + the onset diagnostic; 6-R88 policies re-evaluated, not retrained (2026-11-29)

**Setting.**
- Environment definition (no measurement). New revision **6-R124** (from 6-R119, which kept no result); results folder `experiment_results/env6-R124/`.
- Applies to **both knowledge levels and both cycles.**
- User decisions 2026-11-29:
  - R120: "Reverse out, then map", stopping "where it becomes firm";
  - R121: the pre-set rule → fix both conditions; "Rules + headline learned";
  - R122: "Yes, add it" (safety net) and "Yes, run the test" (R123);
  - "Re-evaluate, don't retrain";
  - "can we add a diagnostic … to try and find out what it is";
  - go: "yes".
- Reviewed by agri-ws-e1 (the earliest-firm stop, the truncation, the sequencer gate). Patch `env6-R88/supervise/r124_reverse_settle.patch` (sha256 5779af81c7eebcf4…), applied by `apply_r124.sh`.

**Status: DEFINITION** (in force from commit 4b18f61).

1. **Camera: reverse out after a firm contact (R120).**
   - On the executed approach (stand-off move + straight-in), the arm stops at the EARLIEST configuration where any contact becomes firm:
     - unseen wood: the first touch;
     - a hidden fruit: depth > its stem, or backed (N12);
     - a detected fruit (Q20): the error-caused depth over the path so far > its stem, or backed;
     - the grasp envelope: the end of the straight-in.
   - Brushes and touches are counted only up to the stop.
   - The simulated arm is reversed along its executed path to the attempt's start, and ONLY THEN are the touched objects mapped. Before, they entered the planner's map with the arm against them, and every next plan failed (R120).
   - **Time charged:** the motion to the stop + the same motion back (before: the whole path, no reverse). So the time per contact changes, as intended for realism.
   - Logged per contact (`contact_stop_log`): kind, t_first_touch, t_stop, traj_s, charged_s, simulated reverse time, reverse ok.
   - Left out, PROVISIONAL: stopping distance (overshoot) and protective-stop recovery. The robot is assumed to use its own wrist force limit, below the protective stop, so no reset delay is charged.
2. **Both conditions: the settle SAFETY NET (R121–R123).**
   - The simulated arm sometimes oscillates while it should hold still: a simulator artefact (R122), trigger unknown (R123).
   - Before every MoveIt plan / execution, every Cartesian plan and every retrace, the arm must be STILL (< 0.01 rad/s over the last 0.1 s of joint states). If it is, it goes at once. Otherwise it waits ≤ 3 s, re-sends a hold at the recent median, and waits again.
   - The Cartesian request plans from the arm's actual state (is_diff, so the attached gripper is kept).
   - **Wall time only: the modelled time is unchanged** (a real UR5e does not shake).
   - Counters: settle_checks / settle_waits / settle_wait_ms / settle_rehold / settle_failed.
3. **Onset diagnostic (recording only).**
   - A journal of every command to the simulator.
   - Any motion while the arm should be holding writes one line to `<results>/shake_onsets.jsonl`: the last 10 s of commands, per-joint motion, pose, time since the last motion. Counter shake_onsets.
   - Analysed after the full-knowledge re-run, to find the trigger.
4. **Policies.**
   - `FULL_KNOWLEDGE_SAME_AS = ()`: item 2 changes the full-knowledge simulation.
   - `POLICIES_VALID_FROM = ("6-R88",)` with `--policies-from 6-R88`: the 6-R88 pose selectors (full knowledge only) and sequencers (save-best, final, snapshots) are **evaluated** in 6-R124, never trained on or resumed (refused in the trainer), and recorded in META (`policies_from`). Gates: the selector (make_env), the finished seeds, the sequencer sidecar (`_require_revision`).
   - Retraining only if the re-evaluated learned arms move relative to nearest-first by more than the R114 noise floor.

**Code.** Commit 4b18f61. Full offline suite PASS in src after the apply (72 python checks + check_supervise.sh; `apply_r124.sh`, 2026-11-29 17:44).
- New checks: check_contact_reverse, check_settle_net, check_policies_from.
- check_hidden_wood_backed now checks the historical 6-R119 claim (that commit vs the 6-R88 base).
- Note: check_dqfd_finetune is flaky (agreement 0.89–0.91 against its margin); it passes on re-runs, on HEAD and on the patch.

**Consequences.**
- **Every result from now on is 6-R124**, never pooled with 6-R88 or 6-R119. The 6-R88 full-knowledge results stay as the record. They are re-measured in 6-R124 by **chain_fk_r124**: all rules (V1, V2) + the V7w winners and end models, both seeds, both cycles, on the 30 validation trees (≈ 20 h). Then the camera block, chain_cam1_r124.
- R121's start-state cost is expected to fall to the safety net's residual, visible in its counters.


---

# PART A. OLD ENVIRONMENT: env-v6, revision 6-R88 (2026-11-16 → 2026-11-29), before the fix

**Every entry in this part is measured in the OLD environment (it has the start-state glitch, R121–R123; superseded by 6-R124, Part A0):** env-v6 at revision 6-R88 = 6-R61 + the catch net (R79) + the release rule and the stepped net with its low apron (R85) + the state-validity check that sees the attached gripper (R88), with the camera side completed at 6-R79 (R81). Results folder `~/agri_ws/experiment_results/env6-R88/`, code tag `env6-R88`. Quote an entry only if it was not re-measured in 6-R124 (THESIS_RESULTS §6d markers), labelled "(6-R88)". Newest first.

## R123. [full knowledge] DIAGNOSTIC: Gazebo spawning / deleting models does NOT make the held arm oscillate; the trigger hypothesis of R122 is rejected (2026-11-29)

**Setting.**
- Simulator test (user 2026-11-29, "Yes, run the test"; ROBUSTNESS_PLAN 0d) of the simulation harness, not of a policy.
- Installed code ef5c590; isolated folder `experiment_results/diag_r121/`.
- No tree. The arm is commanded to HOME and holds there.
- Phases:
  - B1: 60 s control;
  - A: one fruit-like model (the environment's fruit SDF, 3.25 cm sphere with collision) spawned and deleted 100 times, ≈ 0.3 s apart;
  - C: 10 bursts of 40 such models spawned, then deleted (a tree's worth);
  - B2: 60 s control.
- /joint_states recorded at 493 Hz in all phases (247,547 samples; `logs/trigger_test.npz`) plus a rosbag (`logs/bag_trigger`).
- Script `diag_r121/trigger_test.py`, launcher `trigger_r122.sh`; run 16:11 → 16:19, rc 0.
- **Pre-set reading:** the hypothesis is confirmed if A or C shows holding-error windows (0.5 s windows with max |q − q_home| > 0.02 rad) and B shows none.

**Status: VALID** (diagnostic). **The hypothesis is NOT confirmed.**

| phase | duration | 0.5 s windows | holding-error windows | max error | max speed |
|---|---|---|---|---|---|
| B1 control | 60.0 s | 120 | 0 | 0.0001 rad | 0.000 rad/s |
| A: 100 × spawn + delete one fruit | 101.4 s | 203 | **0** | 0.0001 rad | 0.000 rad/s |
| C: 10 × 40 fruit spawned and deleted | 274.5 s | 550 | **0** | 0.0001 rad | 0.000 rad/s |
| B2 control | 60.0 s | 120 | 0 | 0.0001 rad | 0.000 rad/s |

**Reading.**
- Spawning and deleting models by itself does not disturb a held arm. The R122 oscillation needs something else, e.g. the arm in a loaded pose after a motion, overlapping trajectory commands, or a reset sequence. It was not identified, and is not pursued further (no fix spiral; ROBUSTNESS_PLAN 0d's design applies).
- Consequence for the fix (pre-set in 0d):
  - no "stop deleting fruit mid-tree" change;
  - the SAFETY NET (wait until the arm is still before every plan / execution; re-hold if it is not; Cartesian planning from the actual state) is the fix, in both conditions;
  - its counters (settle_waits, settle_failed …) show the residual incidence in every run.

## R122. [direct] [full knowledge] DIAGNOSTIC: the start-state failures come from the SIMULATED arm oscillating while it holds still, not from contact or settling (2026-11-29)

**Setting.**
- Diagnostic simulator run (user 2026-11-29, "Yes, launch it"; ROBUSTNESS_PLAN 0c) of the **full-knowledge** environment: installed code ef5c590, whose full-knowledge path is unchanged since **6-R88**; 6-R88 models and selector read with `--cross-version`.
- Isolated folder `experiment_results/diag_r121/` (never pooled with results).
- **[direct]** (fruit to fruit), carry-down on, pose choice `lowlevel_v4d_ft`, leaving: each arm's own rule.
- Trees 9000–9008 (tree 9008 = R109's glitch). Arms: nearest-first (control) and `hier_v9ifd_seed0` (save-best).
- Logged: /joint_states at 500 Hz + the controller state (rosbag, 822 MB), Gazebo contacts (`gz topic -e /gazebo/default/physics/contacts`, change filter; missing 15:36–15:40 after one logger restart), MoveIt and env logs. Run 2026-11-29 15:36 → 16:00, rc 0.
- Analysis by agri-ws-e1: `diag_r121/analysis/` (extract.py a43076af…, analyse.py 1f900855…, profile.py 4bee27dd…, rtf.py bf2b066a…) → `diag_r121_shaking.txt`. Re-run by agri-ws-17: the deviation events and the settling statistics are identical.

**Status: VALID** (diagnostic). The cause is narrowed; the trigger is a HYPOTHESIS (below).

**Result.**
- **Start rejections ("start point deviates more than 0.01 rad"):** nearest-first 12 of 152 executions (7.9%, 2 start states in collision); save-best 6 of 137 (4.4%). All resolved by retrying except save-best tree 9002 (3 rejections, 1 retry gave up). Tree 9008's burst did not recur (random).
- **Gazebo contacts: none** for the whole run.
- **At all 18 deviation events the arm is MOVING fast:** 0.16–17.9 rad/s, up to 0.7 rad in the last 100 ms, controller error 0.006–0.24 rad. This happens 3.2–5.5 s after the previous trajectory SUCCEEDED, long after a trajectory settles (≈ 0.1 s). Normal starts (n 272): speed median 0.000, 95th percentile 0.003 rad/s; error 95th percentile 0.0001.
- **The reference is CONSTANT (holding), yet the error swings to 0.4 rad.** wrist_3 jumps 1.67 → −0.90 → 1.59 rad within 0.2 s, and reaches 6.2 rad peak-to-peak in 3 s: physically impossible, a numerical instability in the simulation.
- **Extent:** 7 episodes of 3.5–17 s; 6.6% of all 0.5 s holding windows (error > 0.02 rad).
- **Not CPU starvation:** real-time factor 1.00 throughout; /joint_states at 500 Hz inside and outside the episodes.
- **Not contact:** two episodes occur at the HOME pose (arm straight up, nothing near), and no contact pairs were recorded.
- **Timing (HYPOTHESIS, unverified):** the episodes at the grasp start ≈ 0.3–0.4 s after the approach ends, when the picked fruit's models are deleted in Gazebo. The home-pose ones fit a tree reset (many spawns and deletes). The suspected trigger: Gazebo entity spawn / delete disturbing gazebo_ros2_control's position interface. Only ≈ 7 of ≈ 60 picks trigger it.
- **MoveIt side:** the Cartesian request carries no start_state ("Found empty JointState"), so it plans from the planning-scene state. Execution validates against the latest joint_states, which differ by > 0.01 rad while the arm oscillates. The 2–8 ms retries cannot succeed.

**Reading.**
- The full-knowledge start-state failures (R121) and part of the camera ones (R120) are a **simulator artefact**, and a real UR5e would not show them. They cost fruit/h through lost attempts and stuck trees, not through any modelled motion.
- The fix belongs in the simulation harness (stop the oscillation's trigger; wait until the arm is still before planning), not in the time model.

## R121. [basket] + [direct] [full knowledge] Start-state failures under full knowledge: about 3 fruit/h per failure; by the pre-set rule the fix goes into both conditions and the full-knowledge headline arms are re-run (2026-11-29)

**Setting.**
- Diagnostic (offline, no simulator) of the **full-knowledge** environment, **revision 6-R88** (results folder `env6-R88/`), **[basket]** and **[direct]** (fruit to fruit), each within its own cycle.
- Runs:
  - validation trees 9000–9029 (all rules + the V6 / V7 models: save-best, end, snapshots, V7w winners);
  - the nearest-first replicates (R114);
  - selection trees 9200–9229 (all snapshots, R116 / R117).
- Pose choice: the learned selectors (`lowlevel_v4`, `lowlevel_v4d_ft`). Carry-down on (fruit to fruit). Leaving: each run's own rule.
- **Failure** = `plan_fail_instant` + `exec_start_retry_gave_up` per tree (`health_per_tree.csv`): the start-state failures behind R120's full-knowledge residue.
- **Cost per failure** = the paired slope of the per-tree fruit/h difference on the failure difference, over IDENTICAL-policy pairs (same-weight models, and nearest-first vs its replicate):
  - basket: 4 pairs, 120 tree pairs;
  - fruit to fruit: 3 pairs, 90 tree pairs.
  - Bootstrap intervals.
- Script `env6-R88/analysis/fk_start_state_cost.py` (sha256 773dac28d849…, written by agri-ws-e1), output `fk_start_state_cost.txt`. Re-run by agri-ws-17: output identical.
- Pre-set rule (user 2026-11-29, "Yes, measure it"; ROBUSTNESS_PLAN 0b):
  - (1) charged time < 1% of episode time on every arm AND (2) the between-arm spread within the R114 noise floor → the results stand as a limitation;
  - otherwise → a fix in both conditions and a re-run of the full-knowledge headline arms.

**Status: VALID** (diagnostic). **Rule outcome: (1) FAILS, (2) PASSES in both cycles → by the agreed rule, a fix in BOTH conditions (full knowledge and camera, one revision), then a re-run of the full-knowledge headline arms.** The cause is not yet identified (below).

| | basket | fruit to fruit |
|---|---|---|
| cost per failure (per-tree fruit/h) | −2.8 (−5.7 to −2.1) | −4.5 (−7.7 to −3.8) |
| nearest-first (validation / replicate / selection trees) | 0.0 / −0.3 / −0.5 | −0.4 / −1.8 / −0.9 |
| worst arms | easiest −5.4 (validation); final seed 1 −5.1 (selection) | snapshot s0@10000 −7.2 (selection); seed-0 save-best −6.7, random −6.6 (validation) |
| rule (1): largest charged-time share (< 1%?) | **3.6% → FAIL** | **3.7% → FAIL** |
| rule (2): between-arm spread vs R114 noise | 5.4 vs ±6.7 → PASS | 7.2 vs ±10.8 → PASS |

**Findings (agri-ws-e1, checked).**
- **Simulator randomness, not policy.** Same-weight pairs differ (basket: final seed 1, 1.83 failures per tree, vs the same weights as snapshot s1@5000, 1.10).
- **Bursty:** 0–17% of trees per arm, often many failures on one tree.
- **It hits learned models and some rules more than nearest-first,** so it slightly understates the learned models. R113's seed-1 end model (−9.3 vs nearest) carries only −0.4 of it on validation.
- **R109's save-best gap is this glitch.** Tree 9008 (save-best: exec_start_rejected 117, retry_gave_up 37, failed plans 44; nearest-first 0) is the environment, not the policy. This most likely closes the pinned "save-best retry weakness".

**Mechanism, partly seen.**
- It starts with "Invalid Trajectory: start point deviates from current robot state more than 0.01" (e.g. after a pick, the retreat's Cartesian path is rejected: wrist 1 expected −1.505 rad, current −1.478).
- The logged joints keep changing between retries (wrist 2 −0.324 → −0.407 → −0.385 rad within 1.5 s): the Gazebo arm is not settled, or is being pushed.
- Then "start state in collision": col_primary / trunk / feeder against the gripper and wrists (full knowledge), col_orange (fruit to fruit). Instant plan failures follow until the tree ends.
- **Cause NOT identified:** a physical contact in Gazebo at the grasp (the wood and fruit are collision bodies under full knowledge) vs the controller not settling.

**Next (user's call):** a diagnostic simulator run before the fix, as proposed by agri-ws-e1. Replay tree 9008 with the seed-0 save-best fruit-to-fruit model, with full-rate /joint_states and Gazebo contacts (gripper, wrist links). Then the fix goes into the same revision as the R120 camera fix, so the camera block runs once.

## R120. [basket] + [direct] [camera] Diagnostic: after a contact the touched object enters MoveIt's scene with the arm against it, so every next plan fails (start state in collision); stopped the first 6-R119 camera run (2026-11-29)

**Setting.**
- Diagnostic of the **camera environment** (partial knowledge, `cluster_full_tree_perception_env.py`) in **revision 6-R119** (results folder `env6-R119/`) and, for comparison, the **6-R88** camera and full-knowledge rule runs (`env6-R88/`).
- Cycles: [basket] and [direct] (fruit to fruit).
- Order: the rules (nearest-first …).
- Pose choice: `lowlevel_v4` / `lowlevel_v4d_ft` (the 6-R88 selectors, `--ll-revision 6-R88`).
- Trees: validation 9000–9002 (6-R119) and 9000–9029 (6-R88).
- Sources: MoveIt's own log and the per-tree health counters.

**Status: VALID** (diagnostic). **The first 6-R119 camera run (`cam_rules_b`, V4, started 14:59) was STOPPED by hand at 15:04 after 3 trees.** Its records are not used. A design decision for the user (ROBUSTNESS_PLAN "ISSUES FOR REVIEW").

**Finding.**
- After a FIRM contact, the touched object (a fruit, Q17 touch discovery, or now a wood segment, N11) is added to MoveIt's scene at once, while the gripper is still against it.
- MoveIt then reports **"Start state appears to be in collision"** (e.g. `col_wseg_47` / `col_orange_13` vs the attached gripper). Every following plan from that posture is invalid ("plan_fail_instant", code −2), and its "fix start state" adapter jumps 0.7–1.0 rad or gives up.
- In the basket cycle there is no move away after a failed attempt (fruit to fruit escapes to park). So the arm can stay stuck for the rest of the tree.

| runs | rule-trees with instant plan failures | "start state in collision" (MoveIt log) |
|---|---|---|
| 6-R119 camera basket, first 3 trees | 2 / 3 (tree 9001: 10 failures, 0 of 4 picked) | 33 (14 fix-start + 19 wood) |
| 6-R88 camera basket (V4, R99) | 43 / 210 (20%); 12 trees with 0 picks | 259 |
| 6-R88 camera fruit to fruit (V3, R99) | 42 / 240 (18%) | — |
| 6-R88 full knowledge basket (V1) | 10 / 210 (5%) | 62 |
| 6-R88 full knowledge fruit to fruit (V2) | 8 / 240 (3%) | 37 |

**Reading.**
- The 6-R88 camera results (R99, R100) carry this effect: part of "the camera's cost" there is an arm stuck after touch discoveries, not perception.
- N11's wood contacts make it much more frequent.
- The full-knowledge runs have a smaller residue from other causes; it was not investigated here.
- A real UR5e after a protective stop is reversed out (jogged back) before it moves on. The simulator has no such step after a contact.

## R119. [camera] Definition: revision 6-R119 = N11 hidden wood + N12 backed fruit + the unified contact rule (camera environment only); N8 green share and N9p camera pose oracle added (output / diagnostic) (2026-11-29)

**Setting.** Environment definition (no measurement) · new revision **6-R119** (from 6-R88) · applies to the **[camera]** environment only (`cluster_full_tree_perception_env.py`), both cycles · the **[full knowledge]** code path is unchanged (offline check: every full-knowledge env module byte-identical to the 6-R88 commit; every pre-existing function of vision_model / pose_rules unchanged), so the 6-R88 full-knowledge results stand. Results go to `experiment_results/env6-R119/`. Decided by the user (N11 2026-11-19: "yes, def worth fixing before camera runs"; N12 2026-11-19 / thresholds 2026-11-23; N8 2026-11-18; N9p 2026-11-19); coded and approved for application 2026-11-27 ("yes to your first suggestion / yes to your second suggestion"); unified contact rule decided 2026-11-27 ("Unify now"); go 2026-11-29 ("yes go ahead"). Reviewed by agri-ws-e1 (three rounds: the own-feeder false contact, the narrow selector flag, the held fruit's true centre; all fixed before application).

**Status: DEFINITION** (in force from commit ef5c590).

1. **N11 hidden wood.**
   - The wood (trunk, scaffolds, laterals) is cut into 5 cm segments.
   - The planner knows a segment only once a camera look sees at least half of its 3 rays (same ray model as for fruit: leaves, other wood, live fruit and the arm block the view), or once the arm touches it.
   - Only known segments are in MoveIt's scene, the corridor check, the decision census and the woody-distance feature. With all wood known, the corridor check equals the old one exactly (offline: 1,704 / 1,704 pose checks identical on 5 trees).
   - An unseen segment that the arm touches on the executed path (stand-off move, straight-in, or the grasp envelope; the contact geometry of item 2b) is a **firm** contact: the attempt fails, the motion time is charged, and the touched segments become known. On the retreat / carry (the held fruit included) it is counted and the pick stands (as for fruit).
   - Wood is visual-only in Gazebo in this environment, as the fruit, so the simulated arm cannot jam on wood it was not told about. Contacts are geometric.
   - **PROVISIONAL** (no rig measurement): the 50% seen rule (deterministic, no detection draw) and the 5 cm arm proxy (for the arm behind the gripper; the UR5e wrist-3 collision mesh is 3.8–4.4 cm, so the proxy is a little conservative there). Diagnostic: `known_wood_proxy_hits` counts KNOWN segments inside the same proxy on executed paths (MoveIt kept clear of those), a check of the proxy against MoveIt's geometry.
   - First-look share of segments seen on 3 offline trees: trunk 18–72%, scaffolds 54–64%, laterals 14–29%.
2. **N12 backed fruit**, rule (b′) of 2026-11-23 (PROVISIONAL estimates, not measured; Q21d waits for real fruit):
   - free-hanging: brush if depth ≤ stem (1–5 cm), firm above;
   - BACKED if true wood (including wood the planner does not know) is within the push depth d behind the fruit along the push (from the closest arm point to the fruit centre), or if a neighbouring fruit is within g1 < d and that neighbour, pushed d − g1 along the centre line at contact, reaches true wood. One level, no margin;
   - backed contacts are always firm.
   - The rule applies to undetected fruit (path and grasp envelope) and to detected fruit (Q20, path and envelope).
   - Every contact is logged (`contact_log`: depth, stem, gaps to wood / fruit / chain, via, firm).
2b. **The unified contact rule** (camera environment; user 2026-11-27 "Unify now"), for fruit and wood alike, on every executed motion:
   - **the arm behind the gripper** (tool0 back: wrists, forearm, elbow, upper arm) = the 5 cm centre-line proxy, as before;
   - **the gripper** = the box MoveIt attaches to tool0 (0.090 × 0.071 × 0.144 m), placed by forward kinematics at every step of the motion (tool0 = DH frame 6, checked against the URDF chain to 1e-9 m);
   - **the grasp** = the R56 envelope (body and fingers, swept along the straight-in), now for unseen wood too;
   - **the held fruit** on the retreat / carry = a sphere fixed in the gripper at the fruit's TRUE centre at the grasp (the tool went to the reported position, 4–12 mm off).
   - Fruit contacts are now scored on the stand-off move AND the straight-in (before: the stand-off move only, the whole skeleton including the gripper as the proxy).
   - Removes a false wood contact of the gripper with the target's own branch (stems < 1.75 cm, ≈ 19% of fruit) and closes the wrist / forearm / elbow gap on the straight-in.
   - Offline: the own branch 1 cm above the target → no contact (the old rule fired); a touching neighbour above → none; beside along the closing axis → finger contact.

3. **N8 green share** (output only, no decision reads it): at the first look, leaf pixels / crown pixels on the D435i colour grid (848 × 480, every 8 px), first hit among leaves, wood, fruit and the arm, inside the depth window. Recorded per tree (`percept.green_share`). The occlusion grade (light / medium / dense) is assigned in the analysis from the tertiles over the evaluation's trees, fixed before any outcome is read. Offline, 6 trees: 0.66–0.73 (a narrow range).
4. **N9p camera pose oracle** [oracle] (eval only, not a policy): `run_hier_eval_only.py --perception --pose-rule oracle`.
   - Every legal pose's stand-off move is planned (plan only) on the robot's own scene.
   - Each probe is scored against the truth with the environment's rules: the planned stand-off path, the straight-in segment, the grasp envelope; hidden fruit, detected fruit surfaces, unseen wood, backed fruit.
   - A firm contact makes the pose ineligible. The cheapest eligible pose is executed with a fresh plan; with none eligible, the shortest rule is used (flagged).
   - Per decision it logs: costs, eligibility, contacts, the shortest rule's choice, and the frozen selector's choice (a query only).

**Code.** Patches (env6-R88/supervise/):
- `n11_n12_hidden_wood_backed.patch` (sha256 9691dcd64c53207f…): perception env, vision_model, gripper_model (docstring), env_revision (+ FULL_KNOWLEDGE_SAME_AS), run_hier_experiments (summary keys, `--ll-revision`), run_hier_eval_only (META), `offline_checks/check_hidden_wood_backed.py`, four revision-pinned checks, check_touch_discovery (the new geometry);
- `n8_green_share.patch` (bea9f55bbeeda21d…): `check_green_share.py`;
- `n9p_camera_oracle.patch` (3fc6f0b3dbc4c446…): pose_rules, perception env `probe_contacts` (calls the executed checks' own helpers; probe == executed on 10 scenes), run_hier_eval_only, `check_camera_oracle.py`.

Full offline suite PASS in src after the apply (69 python checks + check_supervise.sh; `env6-R88/supervise/apply_r119.sh`, 2026-11-29 14:56).

**Consequences.**
- Every camera result from now on is 6-R119 and is never pooled with the 6-R88 camera rows (R99, R100).
- The camera runs use the 6-R88 full-knowledge pose selectors (`lowlevel_v4`, `lowlevel_v4d_ft`) with the narrow flag `--ll-revision 6-R88`. It accepts only a selector trained under full knowledge from a revision listed in `env_revision.FULL_KNOWLEDGE_SAME_AS`, and it is recorded in each run's META. `--cross-version` is not used. This is justified by the offline check: the full-knowledge environment they were trained in is unchanged.
- Brush / firm counts depend on PROVISIONAL thresholds (N12) and the wood proxy (N11), and are labelled so.

## R118. [basket] + [direct] [full knowledge] V7w: the R111 winners on the validation trees. The headline learned sequencer shows no gain in either cycle (2026-11-29)

**Setting.**
- **V7w** = the R111 selection-tree winners evaluated on the VALIDATION trees, so the headline learned sequencer is reported beside the end model and save-best (R111, item 1).
- Environment: **revision 6-R88**, results folder `experiment_results/env6-R88/`, **[full knowledge]**.
- Cycles, each within its own cycle:
  - **[basket]:** `hier_v9if`, winners s0@3000 + s1@4000 (R116).
  - **[direct]** (fruit to fruit): `hier_v9ifd`, winners s0@1000 + s1@3000 (R117); carry-down on.
- Order: the learned sequencer (imitation of nearest-first, then free fine-tuning; average reward + LEAVE), greedy, vs the rules' records, which are reused unchanged.
- Pose choice: basket `lowlevel_v4`; fruit to fruit `lowlevel_v4d_ft` (frozen; also the forecast, R53).
- Leaving: the learner's LEAVE; the rules run until done.
- Trees: validation 9000–9029, paired by tree. Fruit/h at τ 30 s, paired percentile bootstrap, 20,000 resamples.

**Status: VALID** (validation, 2 seeds). **Pre-set reading** (ROBUSTNESS_PLAN V7w): headline = the mean of the two seeds' winners − nearest-first, and − the best rule (basket lam1.0, fruit to fruit tsp); gain criterion as R112 / R113 (≥ +4 with the interval above 0). **Result: NO GAIN in both cycles.**

**Runs** (`env6-R88/supervise/v7w_r88.sh`, user approval 2026-11-27, launched 13:40; installed code 9d62510):
- `v7w_b_s0` 13:41 → 14:25; `v7w_b_s1` 14:26 → 15:12; `v7w_d_s0` 15:13 → 15:55; `v7w_d_s1` → 16:37.
- All exit 0, 0 restarts. One seed and one snapshot step per call.
- Rules, save-best and end models were reused. Checked identical to the earlier V7 files (`*_seed0.json`, `*_pre_v7w.json`).
- Outputs `eval_curves_*_v7w_seed{0,1}.json`. Analysis `analysis/v7w.py basket|direct` (sha256 74f79b03aec1…) → `v7w_basket.txt`, `v7w_direct.txt`.
- Logged on 2026-11-29: the session was offline from 2026-11-27 16:40.

| | basket: fruit/h | − nearest (166.6) | − lam1.0 (170.0) | fruit to fruit: fruit/h | − nearest (202.2) | − tsp (203.2) |
|---|---|---|---|---|---|---|
| seed 0 R111 winner | 164.7 (s0@3000) | −1.8 (−9.3 to +4.8) | −5.3 (−12.0 to +1.1) | 199.3 (s0@1000) | −2.9 (−10.4 to +4.8) | −4.0 (−15.0 to +6.9) |
| seed 0 end / save-best | 165.5 / 168.7 | −1.1 / +2.2 | −4.6 / −1.3 | 200.8 / 183.7 | −1.4 / −18.4 | −2.5 / −19.5 |
| seed 1 R111 winner | 167.8 (s1@4000) | +1.2 (−4.1 to +6.2) | −2.3 (−7.8 to +3.3) | 197.9 (s1@3000) | −4.3 (−10.3 to +1.9) | −5.3 (−12.4 to +2.7) |
| seed 1 end / save-best | 169.5 / 169.5 | +3.0 / +2.9 | −0.5 / −0.5 | 192.9 / 197.2 | −9.3 / −4.9 | −10.3 / −6.0 |
| **HEADLINE: mean of the winners** | **166.2** | **−0.3 (−6.2 to +5.0)** | −3.8 (−9.3 to +1.7) | **198.6** | **−3.6 (−8.4 to +1.7)** | −4.7 (−12.6 to +3.7) |
| mean of the end models | 167.5 | +1.0 (−4.1 to +5.6) | −2.5 (−8.4 to +3.0) | 196.8 | −5.3 (−12.2 to +1.1) | −6.4 (−11.8 to −0.7) |
| mean of save-best | 169.1 | +2.6 (−2.9 to +7.9) | −0.9 (−5.9 to +3.8) | 190.5 | −11.7 (−26.0 to +0.4) | −12.7 (−22.8 to −3.6) |

The winners left early on 3 / 5 (basket) and 4 / 7 (fruit to fruit) of 30 trees.

**Reading.** Chosen fairly (on separate trees) and scored on unbiased trees, the learned sequencer does not beat nearest-first or the best rule under full knowledge, in either cycle.
- **Basket:** it ties nearest-first.
- **Fruit to fruit:** it sits a few fruit/h below nearest-first and tsp (not significant for the winners). It is significantly below tsp for the end models (R113).
- The winners score about the same as the end models. This is as R116 / R117 expected: the selection trees could not separate the snapshots.

This closes the full-knowledge learned-sequencer comparison (V5–V7, 2 seeds, both cycles).

## R117. [direct] [full knowledge] Selection-tree scoring (R111), fruit to fruit: winners s0@1000 and s1@3000; the trees cannot separate the snapshots; nearly every snapshot is below nearest-first (2026-11-27)

**Setting.** Selection-tree scoring (R111 rule 1) of **V6**, the learned sequencer (the HIGH level: which fruit next, or LEAVE) · 6-R88 · **[full knowledge]** · **[direct]** (fruit to fruit) · order: learned `hier_v9ifd` seeds 0 + 1 (imitation of nearest-first, then free fine-tuning; average reward + LEAVE; seed 0 extended to 10,000 decisions, seed 1 stopped at 5,000 by the R55 extend rule), greedy · **candidates: the snapshots on the 1,000-decision grid** (seed 0: 1,000…10,000 = 10; seed 1: 1,000…5,000 = 5); save-best and the end model shown for reference only (not on the grid) · reference: **nearest-first** on the same trees · pose choice: `lowlevel_v4d_ft` (frozen; also the forecast, R53) · carry-down: **on** · leaving: learner's LEAVE; nearest until done · trees: **selection trees 9200–9229** (fresh: none of training 50000+, validation 9000–9059, test 9100–9189) · fruit/h at τ 30 s (ratio of sums), paired percentile bootstrap over the 30 trees, 20,000 resamples.

**Status: VALID** (model selection). **R111 winners: seed 0 `s0@1000`, seed 1 `s1@3000`.** Their **validation-tree numbers are PENDING**: neither was evaluated on 9000–9029 (validation has s@2500, save-best and the end model only). A validation run of the winners is proposed (V7w, ROBUSTNESS_PLAN), not launched. The selection-tree scores below are NOT performance estimates for the winners (picking the maximum inflates them).

**Run** (`post_n9_r88.sh`, user-approved 2026-11-24): `sel_v9ifd` = `run_hier_eval_only.py --direct --low-level lowlevel_v4d_ft_lambda0.0_seed0_selected --selection-trees --arms nearest,learned --models hier_v9ifd --seeds 0,1 --snapshots --snapshot-steps 1000,…,10000`, 2026-11-26 00:31 → 14:13, exit 0; one GazeboLinkLost (04:22), restarted and resumed by supervise.sh (attempt 2), no other traceback; installed code = commit 9d62510. Folder `eval_v6_direct_llv4d_ft_armsnearest-learned_sel/`. Analysis `analysis/sel_score.py direct` → `sel_score_direct.txt`; `analysis/sel_noise.py` → `sel_noise.txt`. Logged late (2026-11-27): the session's hourly check did not fire overnight.

nearest-first: **198.5** fruit/h.

| model | seed 0 fruit/h | − nearest | seed 1 fruit/h | − nearest |
|---|---|---|---|---|
| @1,000 | **199.7** (winner) | +1.2 (−5.2 to +7.4) | 189.6 | −8.9 (−19.6 to +1.4) |
| @2,000 | 187.7 | −10.8 (−20.8 to −1.1) | 187.8 | −10.7 (−23.5 to +0.9) |
| @3,000 | 185.4 | −13.1 (−23.6 to −2.5) | **193.8** (winner) | −4.7 (−15.9 to +5.8) |
| @4,000 | 194.6 | −3.9 (−12.1 to +4.8) | 185.7 | −12.8 (−32.5 to +3.3) |
| @5,000 | 195.3 | −3.2 (−12.3 to +5.8) | 188.0 | −10.6 (−20.8 to +0.1) |
| @6,000 | 197.6 (runner-up) | −0.9 (−9.0 to +7.8) | — | — |
| @7,000 / 8,000 / 9,000 / 10,000 | 190.9 / 190.5 / 194.7 / 188.8 | −7.7 / −8.0 / −3.8 / −9.8, all intervals contain 0 | — | — |
| save-best (reference) | 194.1 | −4.4 (−14.6 to +5.7) | 182.2 | **−16.3 (−29.7 to −4.0)** |
| end model (reference) | 188.7 | −9.8 (−20.7 to +0.6) | 187.6 | −10.9 (−32.4 to +5.1) |
| winner − runner-up | +2.0 | | +4.2 (runner-up @1,000) | |
| winner − end model | +11.0 (+1.2 to +21.8) | | +6.2 (−9.5 to +26.3) | |
| grid mean − nearest (descriptive) | −6.0 | | −9.5 | |

**Evaluation noise (method).** The last grid snapshot and the final model are one update apart, not identical: same decision count, weights differ by 0.3% (vs 7–9% between snapshots 250 decisions apart), choices differ on 4% / 2% of the V5 demonstration states (vs 22–23%). That makes the pair a slightly high estimate of pure evaluation noise. Pair differences: seed 0 (@10,000 vs end) +0.0 (−17.2 to +15.1), per-tree SD 41.1; seed 1 (@5,000 vs end) +0.4 (−13.9 to +20.4), per-tree SD 33.1. Noise SD of one model's 30-tree fruit/h ≈ **5.9 / 6.5**. Spread of the grid snapshots' scores: SD **4.6 / 3.0**, i.e. no larger than the noise. Winner's lead over the grid mean is +7.2 / +4.8, where noise alone gives about +9.0 / +7.5.

**Reading.** The R111 rule picks `s0@1000` and `s1@3000`. On these 30 trees, though, the snapshots cannot be told apart: their scores spread no more than evaluation noise, so the choice is effectively a draw among equals (inference). Seed 0's winner is the 1,000-decision snapshot, still close to the imitation start (R110: agreement with nearest-first falls 0.99 → ≈ 0.6 by 2,000). On a third, fresh tree set the fruit-to-fruit learner again sits below nearest-first: 14 of 15 grid snapshots have a negative point estimate (two significantly), grid means −6.0 / −9.5. This repeats R107 / R113. Save-best is again the weakest model of seed 1 (R109).

**Add-on (2026-11-27, offline, same method as R110).** Agreement of each grid snapshot with nearest-first, on the V5 fruit-to-fruit demonstration states with ≥ 3 legal actions:
- seed 0: 0.99 at 0, **0.76 at 1,000**, then 0.54–0.63 from 2,000 to 10,000;
- seed 1: 1.00 at 0, **0.65 at 1,000**, then 0.54–0.59.

Seed 0's 1,000-decision winner is the snapshot closest to nearest-first of all of them. Seed 1 had already moved further from nearest-first by 1,000 and scored lower there (189.6). Inference, from two points only: in fruit to fruit, moving away from nearest-first does not help and may cost a little. That fits the grid means below nearest-first. Different winning steps across seeds are what a flat, noisy curve produces; they do not point to a "right" training length.

## R116. [basket] [full knowledge] Selection-tree scoring (R111), basket: winners s0@3000 and s1@4000; the trees cannot separate the snapshots; every snapshot ties nearest-first (2026-11-27)

**Setting.** Selection-tree scoring (R111 rule 1) of **V6**, the learned sequencer (the HIGH level: which fruit next, or LEAVE) · 6-R88 · **[full knowledge]** · **[basket]** · order: learned `hier_v9if` seeds 0 + 1 (imitation of nearest-first, then free fine-tuning; average reward + LEAVE; both stopped at 5,000 decisions by the R55 extend rule), greedy · **candidates: the snapshots on the 1,000-decision grid** (1,000…5,000, 5 per seed); save-best and the end model shown for reference only (not on the grid) · reference: **nearest-first** on the same trees · pose choice: `lowlevel_v4` (frozen; also the forecast, R53) · carry-down: n/a (basket) · leaving: learner's LEAVE; nearest until done · trees: **selection trees 9200–9229** (fresh: none of training 50000+, validation 9000–9059, test 9100–9189) · fruit/h at τ 30 s (ratio of sums), paired percentile bootstrap over the 30 trees, 20,000 resamples.

**Status: VALID** (model selection). **R111 winners: seed 0 `s0@3000`, seed 1 `s1@4000`.** Their **validation-tree numbers are PENDING**: neither was evaluated on 9000–9029 (validation has s@2500, save-best and the end model only). A validation run of the winners is proposed (V7w, ROBUSTNESS_PLAN), not launched. The selection-tree scores below are NOT performance estimates for the winners (picking the maximum inflates them).

**Run** (`post_n9_r88.sh`, user-approved 2026-11-24): `sel_v9if` = `run_hier_eval_only.py --selection-trees --arms nearest,learned --models hier_v9if --seeds 0,1 --snapshots --snapshot-steps 1000,2000,3000,4000,5000`, 2026-11-25 13:23 → 11-26 00:29, exit 0; one GazeboLinkLost (11-25 20:15), restarted and resumed by supervise.sh (attempt 2), no other traceback; installed code = commit 9d62510. Folder `eval_v6_armsnearest-learned_sel/`. Analysis `analysis/sel_score.py basket` → `sel_score_basket.txt`; `analysis/sel_noise.py` → `sel_noise.txt`. Logged late (2026-11-27): the session's hourly check did not fire overnight.

nearest-first: **164.3** fruit/h.

| model | seed 0 fruit/h | − nearest | seed 1 fruit/h | − nearest |
|---|---|---|---|---|
| @1,000 | 163.4 (runner-up) | −0.9 (−5.9 to +4.0) | 168.0 | +3.7 (−3.1 to +10.6) |
| @2,000 | 160.8 | −3.5 (−13.6 to +4.4) | 166.0 | +1.7 (−4.6 to +8.5) |
| @3,000 | **165.5** (winner) | +1.2 (−6.4 to +9.2) | 168.2 (runner-up) | +4.0 (−4.2 to +12.4) |
| @4,000 | 158.8 | −5.5 (−15.8 to +3.6) | **168.6** (winner) | +4.3 (−3.0 to +12.0) |
| @5,000 | 158.7 | −5.6 (−15.7 to +1.6) | 162.9 | −1.4 (−10.0 to +6.9) |
| save-best (reference) | 162.8 | −1.4 (−9.3 to +6.5) | 166.7 | +2.4 (−3.1 to +8.2) |
| end model (reference) | 160.7 | −3.6 (−11.6 to +3.9) | 155.8 | −8.5 (−26.0 to +3.7) |
| winner − runner-up | +2.2 | | +0.4 | |
| winner − end model | +4.9 (−2.7 to +12.0) | | +12.8 (−0.2 to +30.4) | |
| grid mean − nearest (descriptive) | −2.9 | | +2.4 | |

**Evaluation noise (method).** The last grid snapshot (@5,000) and the final model are one update apart, not identical: same decision count, weights differ by 0.3% (vs ≈ 7% between snapshots 250 decisions apart), choices differ on 5% / 4% of the V5 demonstration states (vs 25%). That makes the pair a slightly high estimate of pure evaluation noise. Pair differences: seed 0 −1.9 (−14.1 to +8.4), per-tree SD 32.4; seed 1 +7.0 (−9.5 to +25.6), per-tree SD 36.3. Noise SD of one model's 30-tree fruit/h ≈ **4.1 / 6.3**. Spread of the grid snapshots' scores: SD **3.0 / 2.4**, smaller than the noise. Winner's lead over the grid mean is +4.1 / +1.9, where noise alone gives about +4.8 / +7.4.

**Reading.** The R111 rule picks `s0@3000` and `s1@4000`. On these 30 trees, though, the snapshots cannot be told apart: their scores spread less than evaluation noise, so the choice is effectively a draw among equals (inference). Every basket snapshot ties nearest-first on this third, fresh tree set (all intervals contain 0, range −5.6 to +4.3), repeating R106 / R112. The learned policy is also noisier from run to run than nearest-first: per-tree SD of the near-identical pair 32–36 vs 18.8 for two nearest-first runs (R114, 13.3·√2). Inference: its choices flip on small differences, and each flip changes the rest of the tree. The seed-1 end model scores 155.8 here against 169.5 on validation (R112), within that noise.

## R115. [basket] + [direct] [full knowledge] R108 re-run with the true noise: still no evidence of order headroom over nearest-first (2026-11-25)

**Setting.** Offline diagnostic of the HIGH level (fruit order) · 6-R88 · **[full knowledge]** · **[basket]** and **[direct]** (fruit to fruit), each within its own cycle · the R108 method unchanged (per tree, the best of the non-random rules chosen after the outcome, minus nearest-first; compared with a null of K identical rules with independent per-tree Gaussian noise), with ONE change: the noise SD comes from the **unchanged nearest-first replicate** (R114) instead of V1 vs V1h / V2 vs its re-run · rules: basket 6 (nearest, quickest, easiest, lam0.5, lam1.0, keystone), fruit to fruit 7 (+ tsp) · pose choice as their records (`lowlevel_v4`; `lowlevel_v4d_ft`) · leaving until done · validation trees 9000–9029 · τ 30 s. Script `analysis/hl_rules_ceiling_true.py`, output `hl_rules_ceiling_true.txt`.

**Status: VALID** (diagnostic). Supersedes R108's PROVISIONAL null (R108's observed ceilings stand).

| cycle | observed: per-tree best − nearest (per-tree-mean form) | true noise SD per run, per tree | null median (95% range) | null 95th percentile | null draws ≥ observed |
|---|---|---|---|---|---|
| basket (K 6) | +11.8 (+7.2 to +16.9); **+12.1** | 13.3 | **+16.8** (+12.0 to +22.2) | +21.2 | 97% |
| fruit to fruit (K 7) | +18.4 (+12.3 to +25.0); **+17.3** | 16.0 | **+21.5** (+15.8 to +27.9) | +26.9 | 92% |

**Reading.** With the true run-to-run noise, the observed per-tree ceiling is still BELOW the median of what identical noisy rules give, in both cycles. **No evidence of order headroom over nearest-first under full knowledge.** One bias remains, and it still makes the null too high: the rules' results are correlated on a tree, so their maximum gains less from noise than K independent copies. A real effect therefore cannot be large, though a small one could hide.

**For reference only (the camera gate's pass mark, R111, is for the camera rows and is not applied here):** both cycles fall in the "below the null median" band.

## R114. [basket] + [direct] [full knowledge] Nearest-first replicates: the true run-to-run noise floor (2026-11-25)

**Setting.** Nearest-first replicate (ROBUSTNESS_PLAN DECISIONS 2026-11-23, item 3: the same rule re-run unchanged on the same trees, a true noise floor for R108 and every tie) · 6-R88 · **[full knowledge]** · **[basket]** and **[direct]** (fruit to fruit, pose choice `lowlevel_v4d_ft`, carry-down on) · order: **nearest-first** · pose choice: `lowlevel_v4` (same as the original) · leaving: until done · trees: validation 9000–9029, paired by tree · fruit/h at τ 30 s, paired percentile bootstrap, 20,000 resamples.

**Status: VALID** (method).

**Run** (`post_n9_r88.sh`, user-approved 2026-11-24): `rep_nearest_v6` = `run_hier_eval_only.py --arms nearest` (own folder `eval_v6_armsnearest/`, no reused records), 2026-11-25 11:52 → 12:37, exit 0, 0 tracebacks; installed code = commit 9d62510 (the travel and selection-tree patches; neither touches the full-knowledge nearest-first path, offline suite PASS). Original: nearest in `eval_v6/` (R91 / R92). Same layouts (reachable fruit per tree identical). Analysis `analysis/nearest_replicate.py basket` / `nearest_replicate_basket.txt`.

| | fruit/h | picks | time/tree |
|---|---|---|---|
| replicate | 166.9 | 154 | 80.7 s |
| original | 166.6 | 157 | 83.1 s |
| **replicate − original** | **+0.4 (−5.6 to +6.7)** | | |

Per tree: SD of the difference 18.8 → **per-run noise SD 13.3 fruit/h per tree**; 23 of 30 trees pick the same number of fruit, none identical in time (random planning). Over the 30 trees the ratio-of-sums fruit/h of one run varies by SD ≈ 2.2 fruit/h.

**Fruit to fruit** (`rep_nearest_v6d` = `run_hier_eval_only.py --direct --low-level <lowlevel_v4d_ft> --arms nearest`, folder `eval_v6_direct_llv4d_ft_armsnearest/`, 2026-11-25 12:39 → 13:21, exit 0, 0 tracebacks; original: nearest in `eval_v6_direct_llv4d_ft/`, R98; same layouts; `nearest_replicate_direct.txt`): replicate 200.9 (162 picks, 66.8 s per tree) vs original 202.2 (165, 67.9 s): **−1.3 (−10.8 to +7.5)**; per-tree SD of the difference 22.6 → **per-run noise SD 16.0 fruit/h per tree**; 26/30 trees the same picks; whole-run SD ≈ 3.3 fruit/h.

**Meaning.** Two runs of the same rule differ by about ±6 fruit/h (95%) on 30 trees in the basket and about ±9–10 in fruit to fruit (noisier: more planning per pick from in-canopy starts). R108's null took its noise from V1 vs V1h (a different pose rule), ≈ 18.1 per tree: too high, as R108 cautioned. The R108 check is re-run with the true noise when the fruit-to-fruit replicate is in.

## R113. [direct] [full knowledge] V6 + V7 fruit to fruit seed 1: no gain again; the seed-1 end model is below nearest-first and tsp; the two-seed mean is below tsp (2026-11-25)

**Setting.** **V6 + V7, seed 1** (second independent training run of the learned sequencer, the HIGH level, and its main comparison against every order rule; Q2 / E6) · 6-R88 · **[full knowledge]** · **[direct]** (fruit to fruit) · order: **learned** `hier_v9ifd` seed 1 (same recipe and flags as seed 0: imitation of nearest-first, free fine-tuning, average reward ρ 203.2, cap 232 s, 5,000 decisions, R55 extend rule) vs the eight rules incl. **tsp** · pose choice: `lowlevel_v4d_ft` (frozen, `--low-level` on every step; also the forecast, R53) · carry-down: **on** · leaving: learner's LEAVE; rules until done · trees: validation 9000–9029, paired by tree · fruit/h at τ 30 s, paired percentile bootstrap, 20,000 resamples.

**Status: VALID** (validation, 2 seeds). **Headline model: R118 (V7w, 2026-11-29):** mean of the R111 winners s0@1000 + s1@3000 on validation = 198.6 fruit/h, − nearest −3.6 (−8.4 to +1.7), − tsp −4.7 (−12.6 to +3.7): NO GAIN (as the end models below). The END model is quoted meanwhile, with save-best and mid beside it. **Reading:** NO GAIN by the gain criterion for every seed-1 model and for the two-seed mean. **E6 rule** ("the conclusion stands if every seed is inside the same interval"): seed 0's end model − nearest −1.4 lies (barely) inside seed 1's interval (−17.4 to −1.3), and seed 1's −9.3 lies inside seed 0's (−10.0 to +6.6), so the **no-gain conclusion stands**. The seeds differ in sign of significance: seed 1's end model is significantly worse than nearest, seed 0's is not.

**Runs** (`chain_n9_r88.sh`): `train_v9ifd_s1` 2026-11-24 11:42 → 11-25 09:31, exit 0, 0 tracebacks; extend rule: last 1,000 decisions 175.7 vs previous 182.5 fruit/h, P(rising) 0.08 → **STOP at 5,000**; per-500 curve 176.3, 179.2, 184.7, 187.1, 190.7, 173.0, 184.8, 180.0, 173.0, 178.5 (noisy, no rise). `eval_v9ifd_s1` 09:33 → 11:34, exit 0. Rules' records reused (identical to seed 0's file, checked); seed 0's curves in `eval_v6_direct_llv4d_ft/eval_curves_v6_direct_llv4d_ft_seed0.json`. Analysis `analysis/v7_seed1.py direct` / `v7_direct_seed1.txt`.

| arm | fruit/h (τ 30 s) | picks | time/tree | trees left early |
|---|---|---|---|---|
| **final1 (end, seed 1)** | **192.9** | 154 | 65.8 s | 6 |
| learned1 (save-best) | 197.2 | 151 | 61.9 s | 9 |
| s1@2500 (mid) | 197.6 | 155 | 64.2 s | 9 |
| tsp (best rule) | 203.2 | 160 | 64.5 s | 0 |
| nearest | 202.2 | 165 | 67.9 s | 0 |
| lam1.0 | 202.2 | 159 | 64.4 s | 0 |
| lam0.5 | 200.9 | 162 | 66.8 s | 0 |
| quickest / keystone | 199.3 | 160 / 161 | 66.3 / 66.9 s | 0 |
| easiest | 193.8 | 159 | 68.5 s | 0 |
| random | 186.4 | 165 | 76.2 s | 0 |

Seed-1 paired differences (95% CI): end − nearest **−9.3 (−17.4 to −1.3)**, − tsp **−10.3 (−16.8 to −3.7)**, − lam1.0 −9.3 (−19.0 to +0.3), − random +6.5 (−4.4 to +20.9); save-best − nearest −4.9 (−14.7 to +4.7), − tsp −6.0 (−14.5 to +2.2); mid − nearest −4.6 (−11.3 to +2.0).

**Two seeds (mean of the two seeds' fruit/h, bootstrap over trees):**

| models | mean fruit/h (seed 0 / seed 1) | − nearest | − tsp |
|---|---|---|---|
| **end** | **196.8** (200.8 / 192.9) | −5.3 (−12.2 to +1.1) | **−6.4 (−11.8 to −0.7)** |
| save-best | 190.5 (183.7 / 197.2) | −11.7 (−26.0 to +0.4) | **−12.7 (−22.8 to −3.6)** |
| mid (2,500) | 197.8 (198.1 / 197.6) | −4.4 (−10.8 to +1.8) | −5.4 (−12.6 to +2.1) |

**What differs (descriptive).** Like seed 0, the learner picks fewer fruit (154 vs 165 for nearest) and uses LEAVE on 6–9 of 30 trees, which no rule does; with τ 30 s the early leaves do not pay for the lost picks. Stuck-arm trees: final1 1, the others 0.

**Meaning (inference).** In fruit to fruit under full knowledge the learned sequencer does not reach the rules: across two seeds its end models sit about 5–6 fruit/h below nearest-first and the straight-line tsp, significantly below tsp on the mean. Which saved model is better differs by seed (seed 0: end best; seed 1: save-best and mid better than end), which is the case for choosing the headline on separate selection trees (R111, running next). Together with R106 / R112 (basket ties) and R108 / R110 (no measurable order headroom; the policy never settles): the learned order does not beat the rules under full knowledge in either cycle, and in fruit to fruit it tends to fall slightly behind them, mostly by leaving trees too early.

## R112. [basket] [full knowledge] V6 + V7 basket seed 1: seed 0's result repeats; the end models averaged over two seeds tie nearest-first and lam1.0 (2026-11-24)

**Setting.** **V6 + V7, seed 1** (second independent training run of the learned sequencer, the HIGH level, and its main comparison against every order rule; Q2 / E6 "one seed") · 6-R88 · **[full knowledge]** · **[basket]** · order: **learned** `hier_v9if` seed 1 (same recipe and flags as seed 0: imitation of nearest-first, free fine-tuning, average reward ρ 170.2, cap 399 s, 5,000 decisions, R55 extend rule) vs the seven rules · pose choice: `lowlevel_v4` (frozen; also the forecast, R53) · carry-down: n/a (basket) · leaving: learner's LEAVE; rules until done · trees: validation 9000–9029, paired by tree · fruit/h at τ 30 s, paired percentile bootstrap, 20,000 resamples.

**Status: VALID** (validation, 2 seeds). **Headline model: R118 (V7w, 2026-11-29):** mean of the R111 winners s0@3000 + s1@4000 on validation = 166.2 fruit/h, − nearest −0.3 (−6.2 to +5.0), − lam1.0 −3.8 (−9.3 to +1.7): NO GAIN (as the end models below). Until then the END model is quoted, with save-best and the mid snapshot beside it. **Reading:** NO GAIN by the plan's gain criterion (learned − nearest ≥ +4 with the interval above 0) for every seed-1 model and for the two-seed mean. **E6 rule** ("the conclusion stands if every seed is inside the same interval"): both seeds' end-model differences from nearest contain 0 (seed 0 −1.1, −6.8 to +4.2; seed 1 +3.0, −2.5 to +8.1) → **the conclusion stands**.

**Runs** (`env6-R88/supervise/chain_n9_r88.sh`, launched 2026-11-23 10:08 on the user's go): `train_v9if_s1` 11-23 10:10 → 11-24 09:29 (GazeboLinkLost 11-23 22:30 and 11-24 06:19, both restarted + resumed by supervise.sh); imitation agreement 0.54 → 0.99; extend rule: last 1,000 decisions 160.6 vs previous 161.3 fruit/h, P(rising) 0.42 → **STOP at 5,000**. `eval_v9if_s1` = `run_hier_eval_only.py --models hier_v9if --seeds 1 --snapshots --snapshot-steps 2500`, 11-24 09:31 → 11:40, exit 0. Rules' records reused (identical to seed 0's file, checked); seed 0's curves kept in `eval_v6/eval_curves_v6_seed0.json`. Analysis `env6-R88/analysis/v7_seed1.py basket` / `v7_basket_seed1.txt`.

| arm | fruit/h (τ 30 s) | picks | time/tree | trees left early |
|---|---|---|---|---|
| **final1 (end, seed 1)** | **169.5** | 155 | 79.7 s | 4 |
| learned1 (save-best) | 169.5 | 151 | 76.9 s | 3 |
| s1@2500 (mid) | 168.1 | 146 | 74.2 s | 4 |
| lam1.0 (best rule) | 170.0 | 158 | 81.5 s | 0 |
| quickest | 166.8 | 157 | 82.9 s | 0 |
| nearest | 166.6 | 157 | 83.1 s | 0 |
| random | 166.2 | 159 | 84.8 s | 0 |
| lam0.5 | 165.8 | 151 | 79.3 s | 0 |
| keystone | 162.8 | 157 | 85.7 s | 0 |
| easiest | 159.6 | 148 | 81.3 s | 0 |

Seed-1 paired differences (95% CI): end − nearest +3.0 (−2.5 to +8.1), − lam1.0 −0.5 (−6.9 to +5.8), − quickest +2.7, − random +3.3, − easiest **+10.0 (+0.9 to +19.8)**, − keystone **+6.8 (+0.8 to +13.0)**; save-best and mid within 1.5 of these, same pattern.

**Two seeds (mean of the two seeds' fruit/h, bootstrap over trees):**

| models | mean fruit/h (seed 0 / seed 1) | − nearest | − lam1.0 |
|---|---|---|---|
| **end** | **167.5** (165.5 / 169.5) | **+1.0 (−4.1 to +5.6)** | **−2.5 (−8.4 to +3.0)** |
| save-best | 169.1 (168.7 / 169.5) | +2.6 (−2.9 to +7.9) | −0.9 (−5.9 to +3.8) |
| mid (2,500) | 167.7 (167.3 / 168.1) | +1.2 (−4.6 to +6.9) | −2.3 (−6.9 to +1.4) |

**Health.** 0 stuck-arm trees for the seed-1 models.

**Meaning (inference).** In the basket under full knowledge, the learned sequencer ties nearest-first and the best rule in two independent training runs; it reliably beats only the two weakest rules. With R106 and R108 (no measurable order headroom), the "learned ≈ rules" finding is robust to the seed in this cycle. Fruit to fruit seed 1 is training now.

## R111. [basket] + [direct] [full knowledge] + [camera] Decisions: the headline model is chosen on selection trees; the camera sequencer gate's pass mark; N12 thresholds from estimates (2026-11-23)

**Setting.** Method decisions (no measurement) · 6-R88 · applies to every learned-sequencer result from seed 1 on ([full knowledge], both cycles) and to the camera block ([camera], both cycles). Decided by the user in agri-ws-e1's session; recorded here.

**Status: DECISION** (in force).

1. **Headline learned model = the selection-tree winner.** 30 fresh trees 9200–9229 (none of training 50000+, validation 9000–9059, test 9100–9189); snapshots every 1,000 decisions evaluated greedy; the highest fruit/h at τ 30 s is "the learned sequencer", then reported on the validation trees beside the end model and save-best. It replaces this morning's end-model rule (both fixed before seed 1 is read). Basis: R109 (save-best ranks training luck) and R110 (the policy keeps changing, so "when the best model is reached" is a real question; user: "I'll take the delay as it's important to identify the 'best' model and when I reach it"). Code: `selection_trees.patch` (agri-ws-e1, apply order #1b), run in 6-R88 after chain_n9, before the revision bump.
2. **Camera sequencer gate.** Before training the camera sequencer: the R108 check on the 60-tree camera rule runs, with the camera nearest-first replicate as the noise source. Observed ceiling above the null's 95th percentile → train; below the null's median → skip or shorten; in between → the user decides.
3. **N12 (backed fruit) thresholds from estimates, PROVISIONAL.** The rig contact test (Q21d) cannot run without real fruit (user: "i cant do 3 now as i have an artificial tree not a real one, use rough estimates instead"):
   - free-hanging: brush if depth ≤ stem length (1–5 cm), firm above (unchanged);
   - backed = always firm. Backed means wood behind the fruit along the push, closer than the push depth; or another fruit there whose own push, of depth minus gap, reaches wood (one level only; no margin). Corrected before any result was read: a free-hanging neighbour is not rigid backing (agri-ws-e1);
   - gap and depth logged per contact.

   Q21d stays queued for real fruit. Every camera brush / firm result says the thresholds are estimates.

## R110. [basket] + [direct] [full knowledge] The sequencer's choices keep changing through training while its fruit/h stays flat (2026-11-23)

**Setting.** Offline diagnostic of **V6** (training the learned sequencer, the HIGH level) · 6-R88 · **[full knowledge]** · **[basket]** (`hier_v9if`) and **[direct]** (fruit to fruit, `hier_v9ifd`) seed 0 · every saved snapshot (every 250 decisions; basket to 5,000, fruit to fruit to 10,000) plus the save-best and end models · each model's greedy, masked choice on the SAME fixed states: the V5 nearest-first demonstration states (training trees; 852 basket / 841 fruit-to-fruit states, of which 686 / 671 have ≥ 3 legal actions, the ones reported) · no simulator; the installed orange_rl. Script `env6-R88/analysis/hl_snapshot_agreement.py` (sha256 2c885afcf03f…), output `hl_snapshot_agreement.txt`; written by agri-ws-e1 (2026-11-23), read and logged here.

**Status: VALID** (diagnostic).

| | basket | fruit to fruit |
|---|---|---|
| agreement with nearest-first: start → decision 2,000 | 0.99 → 0.60 | 0.99 → 0.62 |
| agreement afterwards (plateau) | 0.49–0.58 (to 5,000) | 0.54–0.64 (to 10,000) |
| choices changed since the previous snapshot (250 decisions) | 0.13–0.28 from decision 500 on; no downward trend | 0.16–0.24 from decision 1,250 on; no downward trend |
| LEAVE chosen (share of states) | 0.04–0.10 | 0.02–0.06 |
| save-best vs end model: states with a different choice | 25% | 31% |
| fruit/h: mid snapshot − end (R106 / R107) | +1.8 | −2.7 (−10.2 to +5.6) |

**Reading (inference).** The learner moves well away from its imitation start (nearest-first) within about 2,000 decisions, but never converges: about a fifth of its choices keep flipping every 250 decisions to the end of training, while fruit/h on the validation trees stays flat. The choices it flips between are worth about the same, which fits R108 (no evidence of order headroom over nearest-first under full knowledge). Large updates per decision (R55: learning rate 1e-3, 4 gradient steps per decision) may add to the churn (inference, not tested).

**Caveat.** These are nearest-first's states, not the learner's own trajectory; the measure describes the policy's choices, not its fruit/h.

## R109. [basket] + [direct] [full knowledge] Method: the save-best checkpoint selects training noise, not the best policy (2026-11-23)

**Setting.** Method finding on **V6** (training the learned sequencer) behind R106 / R107 · 6-R88 · **[full knowledge]** · **[direct]** (fruit to fruit) mainly, **[basket]** for comparison · learner `hier_v9ifd` / `hier_v9if` seed 0 · offline, from the training logs, the checkpoints and the V7 evaluations; no simulator. Found and checked by the peer session agri-ws-e1 (2026-11-23), logged here.

**Status: VALID** (method). It is the evidence behind the user's 2026-11-23 rule: the headline learned model is the end-of-training model.

**Finding.** `SaveBestModel` (`training_callbacks.py`) saves whenever the mean reward of the last 100 training episodes (`ep_info_buffer`, random training trees, exploration 0.05) beats its best so far; checks every 250 decisions. The fruit-to-fruit save-best model was written 2026-11-21 20:53, shortly after the extension resumed at 5,000, i.e. the model at ≈ decision 5,250 (sidecar 13.89; across checks that rolling mean ranges ≈ 9.6–13.2). On the 30 validation trees it scores **183.7** fruit/h, against **198.1** at 2,500 and **200.8** at 10,000 (R107): the luckiest stretch of training rewards, not the best policy. **Note 2026-11-29 (R121):** tree 9008, the largest of the three, is the start-state glitch of R121 (save-best: exec_start_rejected 117, retry_gave_up 37, failed plans 44; nearest-first 0), i.e. the simulator, not the policy. This most likely closes the pinned "save-best retry weakness". **Corrected 2026-11-23 (agri-ws-e1):** the save-best − end gap, −17.0 (−39.2 to −0.4), sits almost entirely on three trees (9008 −161.1, 9023 −74.0, 9025 −53.0 fruit/h; −2.1 without them; re-computed here). An earlier wording, "checkpoints about 250 decisions apart can differ by ≈ 17 fruit/h", was wrong: the evaluated models are 2,500, ≈ 5,250 and 10,000 decisions. So the save-best model is one bad model with a specific failure (it keeps attempting fruit whose plans fail), not a general swing between neighbouring checkpoints; the main point stands: the training-reward proxy ranks luck on the training trees. In the basket the same proxy happened to pick the best of the three evaluated models (168.7 vs 167.3 / 165.5, R106): its ranking is not consistent between cycles.

**Checked, not faults:** SB3 2.3 saves `ep_info_buffer` with the model and the best-reward sidecar survives a resume; exploration after `--extend` stays at 0.05; the GazeboLinkLost resumes at 8,250 / 9,250 are clean.

**Likely cause of the churn (inference, nothing changed):** a large update per decision (learning rate 1e-3 × 4 gradient steps per decision, R55's replay ratio 4).

**Meaning.** Model selection by training reward is unreliable in this setting; report the end model as the headline (rule decided 2026-11-23, before seed 1's results) and every saved model beside it. A held-out selection set would be the principled alternative if checkpoint choice ever matters.

## R108. [basket] + [direct] [full knowledge] High-level headroom check: the per-tree best rule beats nearest-first by no more than noise alone (2026-11-23)

**Setting.** Offline diagnostic of the HIGH level (fruit order) · 6-R88 · **[full knowledge]** · **[basket]** and **[direct]** (fruit to fruit), each within its own cycle · order rules: the non-random rules (basket 6: nearest, quickest, easiest, lam0.5, lam1.0, keystone; fruit to fruit 7: the same + tsp) · pose choice: as their V1 / V2 records (`lowlevel_v4`; `lowlevel_v4d_ft`) · carry-down: on (fruit to fruit) · leaving: until done · trees: validation 9000–9029 · fruit/h at τ 30 s, paired bootstrap 20,000. Script `env6-R88/analysis/hl_rules_ceiling.py` (sha256 ebb9ba41a691…), output `hl_rules_ceiling.txt`; written by agri-ws-e1 (2026-11-23), read and logged here.

**Status: DIAGNOSTIC / PROVISIONAL.**

**Question.** Is there evidence that the ORDER could gain anything over nearest-first that a learner could find?

**Measure.** Per tree, the best of the non-random rules, chosen AFTER seeing the outcome, minus nearest-first: a ceiling for "pick the right rule per tree". It is biased upward by run-to-run noise (the maximum of noisy copies beats one copy even when the rules are identical), so it is compared with a null: K identical rules, each with independent per-tree Gaussian noise of the size seen between two nearest-first runs on the same trees (basket: V1 vs V1h; fruit to fruit: the V2 re-run vs V2).

| cycle | per-tree best − nearest (observed) | best single rule − nearest | noise SD per run, per tree | null: per-tree max of K identical copies − one copy |
|---|---|---|---|---|
| basket (K 6) | **+11.8** (+7.2 to +16.9); per-tree-mean form +12.1 | +3.5 | ≈ 18.1 | **+23.0** (+16.4 to +30.3) |
| fruit to fruit (K 7) | **+18.4** (+12.3 to +25.0); per-tree-mean form +17.3 | +1.1 | ≈ 19.1 | **+25.8** (+18.8 to +33.3) |

**Reading.** In both cycles the observed per-tree ceiling is no larger than identical rules with noise alone would give (it lies below the null's mean, inside or below its range). **No evidence of high-level headroom under full knowledge.** Not proof that there is none: the null is biased HIGH, because (a) the second nearest run also differs in pose choice, so its noise is an upper bound, and (b) the rules' results are correlated on a tree. With both biases the null overstates noise, so a real effect of moderate size could hide below it.

**Meaning (inference).** Consistent with R106 / R107: the learned sequencer ties the rules because, under full knowledge, there is little measurable order headroom over nearest-first to find on these trees. The camera block (N9p, the camera sequencer) is where headroom may differ.

## R107. [direct] [full knowledge] V6 + V7 fruit to fruit: no learned model beats any rule; the save-best model is worse than nearest-first and tsp, the end model ties (2026-11-23)

**Setting.** **V6** (training the learned sequencer, the HIGH level: which fruit next and when to leave) and **V7** (the main comparison: learned sequencer vs every order rule) · 6-R88 · **[full knowledge]** · **[direct]** (fruit to fruit: the fruit is released at the tree onto the net, the next approach starts where the arm is) · order: **learned** (`hier_v9ifd`, seed 0: imitation of nearest-first, then free fine-tuning, average reward with ρ 203.2, cap 232 s; 5,000 decisions, then extended to 10,000 by the R55 extend rule) vs the eight rules (nearest, quickest, easiest, lam0.5, lam1.0, keystone, random, **tsp** = first fruit of the exact shortest open straight-line tour from the gripper, re-planned after every attempt) · pose choice: the fine-tuned fruit-to-fruit selector `lowlevel_v4d_ft` (frozen, passed with `--low-level` on every step; also the sequencer's forecast, R53) · carry-down: **on** (30 cm) · leaving: the learner's own LEAVE action; rules **until done** · trees: the 30 validation trees 9000–9029, paired by tree · fruit/h at τ 30 s, paired percentile bootstrap, 20,000 resamples.

**Status: VALID** (validation, ONE seed). **Reading: NO GAIN** by the plan's standing gain criterion (learned − nearest-first ≥ +4 with the 95% interval above 0; E1 / E4): no saved model is above any rule except random. **The save-best model (learned0, the evaluator's designated "learned" arm and R106's headline model) is significantly WORSE** than nearest, lam0.5, lam1.0, keystone and tsp.

**Runs** (`chain_n8_r88.sh`): `train_v9ifd_s0` 2026-11-20 22:57 → 11-21 19:57 (one GazeboLinkLost 11-21 05:59, restarted + resumed by supervise.sh). Extend rule at 5,000: last 1,000 decisions 182.5 vs previous 178.2 fruit/h, P(rising) 0.81 ≥ 0.8 → **EXTEND**. `train_v9ifd_s0_ext` 11-21 19:59 → 11-22 17:05 (GazeboLinkLost 11-22 09:34 and 14:10, both restarted + resumed; attempt 3 exit 0). `eval_v9ifd_s0` = `run_hier_eval_only.py --direct --low-level <lowlevel_v4d_ft> --models hier_v9ifd --seeds 0 --snapshots --snapshot-steps 2500`, 11-22 17:08 → 19:11, attempt 1, exit 0, 0 tracebacks. Rules' records reused from the V2 re-run with the fine-tuned selector (`eval_v6_direct_llv4d_ft/`, R98; nearest 202.2, tsp 203.2 as there); layouts identical. Analysis `env6-R88/analysis/v7_direct.py` / `.txt`.

**Models.** learned0 = the save-best model (rolling TRAINING-episode reward, `SaveBestModel`; saved 2026-11-21 20:53, i.e. shortly after decision 5,000, early in the extension); s0@2500 = the snapshot at 2,500 decisions; final0 = the end, 10,000 decisions. Training curve per 500 decisions: 172.7, 181.7, 178.8, 186.9, 177.1, 178.6, 180.0, 176.2, 176.6, 188.5 | 183.7, 185.8, 175.9, 188.9, 176.6, 179.3, 190.1, 182.9, 187.3, 184.1 fruit/h (with exploration); at 10,000 P(rising) 0.41.

| arm | fruit/h (τ 30 s) | picks | time/tree | s/pick |
|---|---|---|---|---|
| learned0 (save-best) | **183.7** | 150 | 68.0 s | 13.59 |
| s0@2500 | 198.1 | 158 | 65.7 s | 12.48 |
| final0 (10,000) | **200.8** | 155 | 62.6 s | 12.13 |
| tsp (best rule) | 203.2 | 160 | 64.5 s | 12.09 |
| nearest | 202.2 | 165 | 67.9 s | 12.35 |
| lam1.0 | 202.2 | 159 | 64.4 s | 12.14 |
| lam0.5 | 200.9 | 162 | 66.8 s | 12.37 |
| quickest | 199.3 | 160 | 66.3 s | 12.44 |
| keystone | 199.3 | 161 | 66.9 s | 12.47 |
| easiest | 193.8 | 159 | 68.5 s | 12.92 |
| random | 186.4 | 165 | 76.2 s | 13.86 |

Paired differences at τ 30 s (95% CI):

| | − nearest | − tsp | − lam1.0 | − random |
|---|---|---|---|---|
| learned0 | **−18.4 (−42.0 to −0.3)** | **−19.5 (−38.9 to −4.2)** | **−18.5 (−42.3 to −0.0)** | −2.7 (−28.3 to +18.1) |
| s0@2500 | −4.1 (−11.8 to +3.2) | −5.2 (−13.3 to +3.0) | −4.1 (−12.9 to +5.0) | **+11.7 (+0.8 to +24.2)** |
| final0 | −1.4 (−10.0 to +6.6) | −2.5 (−10.7 to +5.1) | −1.4 (−11.0 to +8.5) | **+14.4 (+4.4 to +24.6)** |

(learned0 also − lam0.5 −17.1 (−37.6 to −1.8), − keystone −15.6 (−37.5 to +0.2), − quickest −15.6 (−39.8 to +3.8).) τ sweep, learned0 − nearest: −26.6 at τ 0 … −7.3 (−14.1 to −2.1) at τ 180, below 0 from τ ≈ 27 s; the evaluator: final0 < nearest only for τ ≥ 118 s, s0@2500 for τ ≥ 66 s.

**Where learned0 loses (descriptive).** Per tree vs nearest: 10 better, 20 worse, heavy-tailed (per-tree SD of the difference 40.6). Worst trees: 9008 (3 picks and 9 failed plans in 168.7 s vs nearest 7 picks in 83.2 s), 9025 (6 picks, 5 failed plans, 91.1 s vs 9 in 89.6 s), 9023 (4 picks vs 6, one dropped). It leaves 9 of 30 trees early (s0@2500 6, final0 4). Reading (inference): the save-best model goes back to fruit whose plans keep failing instead of switching or leaving; the training-reward proxy that chose it (rolling reward with exploration on random training trees) did not track evaluation quality here. Stuck-arm trees: learned0 1, final0 1, tsp 1, random 1, others 0.

**Cycle comparison with learned sequencers (paired by tree, τ 30 s):** fruit to fruit − basket, end vs end models +35.3 (+25.9 to +45.6); fruit-to-fruit end vs basket save-best +32.0 (+23.2 to +41.5); save-best vs save-best +15.0 (−10.1 to +33.4). The cycle conclusion (R98: +33.2 with rules) holds with learned sequencers.

**Caveats.** One seed (seed 1 queued). Three saved models; which one is "the learned sequencer" matters here (it did not in the basket, R106): the evaluator designates the save-best model, and R106 quoted it; quoting the end model instead would be choosing after seeing results. Report all three; the conclusion (no gain) holds for every model. **Decided 2026-11-23 (user):** from seed 1 on the headline is the end model (rule at the top of this ledger). Rules records reused from R98 on the same installed code (chain guard: orange_rl/ committed, src == install).

**Meaning for the thesis (inference).** Under full knowledge, in fruit to fruit, the learned sequencer at 10,000 decisions matches the rules (end model) and does not beat them, the simple straight-line tsp included; the save-best checkpoint is worse. Together with R106: "learned ≈ rules" holds in both cycles in 6-R88; model selection by training reward is unreliable and should be stated as a method lesson (selection on held-out trees, or report the end model by a rule fixed in advance, for seed 1).

## R106. [basket] [full knowledge] V6 + V7 basket: the learned sequencer ties every rule; best saved model − nearest-first +2.2 (−3.6 to +7.7), − lam1.0 −1.3 (−7.0 to +4.2) (2026-11-21)

**Setting.** **V6** (training the learned sequencer, the HIGH level: which fruit next and when to leave) and **V7** (the main comparison: learned sequencer vs every order rule) · 6-R88 · **[full knowledge]** · **[basket]** (after every pick the arm carries the fruit to the basket) · order: **learned** (`hier_v9if`, seed 0: imitation of nearest-first, then free fine-tuning, average reward with ρ 170.2, cap 399 s, 5,000 decisions) vs the seven rules (nearest, quickest, easiest, lam0.5, lam1.0, keystone, random) · pose choice: the learned basket pose selector `lowlevel_v4` (frozen; it also supplies the sequencer's per-fruit forecast, R53) · carry-down: not applicable (basket) · leaving: the learner's own LEAVE action ("as run"); rules **until done** (headline) and the other leaving rules · trees: the 30 validation trees 9000–9029, paired by tree · metric fruit/h at τ 30 s, paired percentile bootstrap, 20,000 resamples.

**Status: VALID** (validation, ONE seed). **Reading: NO GAIN** by the plan's standing gain criterion (learned − nearest-first ≥ +4 with the 95% interval above 0; E1 / E4): no saved model is above any rule except easiest and keystone (the two weakest).

**Runs** (`env6-R88/supervise/chain_n8_r88.sh`, launched 2026-11-19 15:05 on the user's "yes"): `train_v9if_s0` 2026-11-19 22:49 → 11-20 20:43 (one GazeboLinkLost at 23:29, the supervisor restarted the simulator and resumed from the checkpoint; attempt 2 exit 0); extend rule (R55, `extend_check.py`): last 1,000 decisions 160.7 vs previous 1,000 161.0 fruit/h, P(rising) 0.46 < 0.8 → **STOP at 5,000**. `eval_v9if_s0` = `run_hier_eval_only.py --models hier_v9if --seeds 0 --snapshots --snapshot-steps 2500`, 11-20 20:45 → 22:55, attempt 1, exit 0. The rules' records were reused from the N2 rules run in the same folder (`eval_v6/`, R91 / R92: same revision, trees, low level; nearest 166.6 as there); layouts checked identical (reachable fruit per tree). Analysis `env6-R88/analysis/v7_basket.py` / `.txt`.

**Models.** learned0 = the save-best model (rolling TRAINING-episode reward, `SaveBestModel`; not chosen on the validation trees), s0@2500 = the mid snapshot, final0 = the end of training. Imitation pretraining: agreement with nearest-first 0.57 → 0.99 (852 demonstrations, R105). Training curve per 500 decisions 159.0, 157.7, 156.8, 161.1, 157.9, 156.5, 163.7, 158.6, 159.3, 161.8 fruit/h: flat.

| arm | fruit/h (τ 30 s) | picks (30 trees) | time/tree | s/pick |
|---|---|---|---|---|
| **learned0 (selected)** | **168.7** | 152 | 78.1 s | 15.42 |
| s0@2500 | 167.3 | 147 | 75.4 s | 15.39 |
| final0 | 165.5 | 151 | 79.5 s | 15.80 |
| lam1.0 (best rule) | 170.0 | 158 | 81.5 s | 15.48 |
| quickest | 166.8 | 157 | 82.9 s | 15.84 |
| nearest | 166.6 | 157 | 83.1 s | 15.88 |
| random | 166.2 | 159 | 84.8 s | 16.00 |
| lam0.5 | 165.8 | 151 | 79.3 s | 15.75 |
| keystone | 162.8 | 157 | 85.7 s | 16.38 |
| easiest | 159.6 | 148 | 81.3 s | 16.48 |

Paired differences at τ 30 s (95% CI, P(>0)):

| | − nearest | − lam1.0 | − quickest | − random | − easiest | − keystone |
|---|---|---|---|---|---|---|
| learned0 | +2.2 (−3.6 to +7.7), 0.76 | −1.3 (−7.0 to +4.2), 0.31 | +1.9 (−2.5 to +6.4) | +2.5 (−3.7 to +8.0) | **+9.2 (+0.2 to +19.3)** | **+5.9 (+0.3 to +11.4)** |
| s0@2500 | +0.8 (−4.3 to +5.5) | −2.7 (−7.8 to +2.1) | +0.5 | +1.1 | +7.8 (−0.3 to +16.6) | +4.6 (−0.4 to +9.8) |
| final0 | −1.1 (−6.8 to +4.2) | −4.6 (−10.7 to +1.2), 0.06 | −1.4 | −0.7 | +5.9 (−3.4 to +16.1) | +2.7 (−3.6 to +9.0) |

τ sweep, learned0 − nearest / − lam1.0: τ 0 +6.9 (−2.4 to +15.8) / +0.9; τ 15 +3.9 / −0.6; τ 30 +2.2 / −1.3; τ 60 +0.4 / −1.9; τ 120 −0.7 / −2.0; τ 180 −0.9 (−4.2 to +1.8) / −1.8. Never significant.

**What the learner does differently (descriptive).** It clears less of each tree (per reachable 79.0% vs nearest 81.5%, lam1.0 83.2%; 152 vs 157 picks) but spends less time per tree (78 vs 83 s), so its time per pick is about the best rule's (15.42 vs 15.48 s). It uses LEAVE on 3 of 30 trees (snapshot 6, end 4); every rule here stays until done. Leaving early pays when travel is cheap and costs when it is dear, hence the sign change along τ (inference). Per tree vs nearest: 16 better, 14 worse.

**Health.** 0 stuck-arm trees for the three learned models (escape_failed, start retries given up or deposits failed ≥ 3; easiest has 2 in the reused rules records). Census deadlocks on trees 9001, 9004, 9018, 9028 occur for every model (tree geometry, not the policy). Tree 9012: 50–80% failed options for the learned models.

**Caveats.** One seed (seed 1 of V6 + V7 is queued, Q2 / E6). Three saved models were evaluated and the best of them is quoted (mild optimism; none passes anyway). Rules records reused from a run two days earlier on the same installed code (no source change in between, chain guard: orange_rl/ committed, src == install).

**Meaning for the thesis (inference).** Under full knowledge, in the basket cycle, the learned sequencer matches the best rules at this budget of experience (5,000 decisions, imitation start) and does not exceed them; the "learned ≈ rules" finding holds in 6-R88 (as in env-v5, R38 / R39). Fruit to fruit (V6 / V7 direct) is training now.

## R105. [basket] + [direct] [full knowledge] V5 demonstrations and the sequencer smokes in 6-R88 ran clean (2026-11-19)

**Setting.** **V5** (nearest-first demonstrations for the sequencer's imitation start) and the **V6 smokes** (60-decision end-to-end runs of the sequencer trainer) · 6-R88 · **[full knowledge]** · **[basket]** and **[direct]** (fruit to fruit) · order: nearest-first as demonstrator, leaving never (R92 / R98 settings) · pose choice: `lowlevel_v4` (basket), `lowlevel_v4d_ft` (fruit to fruit, passed with `--low-level`) · carry-down: on (fruit to fruit) · trees: 150 training trees (demo seeds, never the validation 9000–9029 or test 9100–9189 trees).

**Status: VALID** (method: inputs to V6; no comparison is read from it).

**Runs** (`chain_n8_r88.sh`): `demos_v9` 2026-11-19 15:07 → 18:46: **852 decisions** → `demos_nearest_v9.npz`; `demos_v9d` 18:48 → 22:15: **841 decisions** → `demos_nearest_v9d.npz`; `smoke_hl_r88` 22:17 → 22:31 and `smoke_hld_r88` 22:33 → 22:47 (`--imitation --free-finetune --smoke`, isolated names `hier_smoke*`): pretraining agreement with nearest-first 0.57 → 0.99 (basket), 0.38 → 0.99 (fruit to fruit), trained in 12–13 min. All attempt 1, exit 0, 0 tracebacks.

## R103. [oracle] [basket] + [direct] [full knowledge] N9 pose oracle: inconclusive by the pre-set rule in both cycles, but the shortest-move rule already picks the cheapest stand-off pose in 7 of 10 contested decisions and loses about 0.2 s when it does not (2026-11-19)

**Setting.** **N9** (the pose oracle: an eval-only bound on what a perfect pose choice is worth over the shortest-joint-move rule; not a deployable rule) · 6-R88 · **[full knowledge]** · **[basket]** and **[direct]** (fruit to fruit), each paired within its own cycle · pose level as N2p (`run_fulltree_diagnostic.py`): order **nearest-first**, leaving **until done** · pose choice: **oracle** = before each attempt every legal pose's stand-off move is planned (MoveIt plan only, same planner settings and speed; the probes run before `env.step`, so they are off the clock), the cheapest (plan + trajectory time) is executed with a fresh plan; if no probe plans, the shortest rule's pose is used (flagged fallback). Compared with N2p's shortest joint move and random legal pose (R93), the R90 selectors and the fine-tuned fruit-to-fruit selector (R98) · carry-down ON (fruit to fruit) · 30 validation trees · τ 30 s. Only the pose choice differs within each cycle.

**Status: VALID** (validation; headroom bound). **Pre-set rule result: INCONCLUSIVE in both cycles → user decides.** **User decision 2026-11-19 ("agree but dont close it in partial-knowledge"): CLOSED under full knowledge on the per-decision evidence; kept open under partial knowledge (N9p, the oracle under the camera, ROBUSTNESS_PLAN).**

**Runs** (`env6-R88/supervise/chain_n7_r88.sh`, queued 2026-11-18 on the user's "lets go ahead with coding n9"): after chain_n6 ended, `n9_pose_oracle.patch` applied; `check_pose_oracle.py`, `check_ll_finetune.py`, `check_no_carry_down.py` ALL PASS; committed **a1bfa23**; rebuilt, src == install. `ll_oracle` = `run_fulltree_diagnostic.py --baseline oracle`, 2026-11-19 06:20 → 07:21; `ll_oracle_d` = `… --direct --baseline oracle`, 07:23 → 08:18. Both attempt 1, exit 0, 0 tracebacks, 0 GazeboLinkLost. Rows `oracle_pose[_direct]_v4env` in `env6-R88/results_lowlevel_baselines.{csv,json}`, every decision logged (`pose_rule.decisions`: legal poses, each probe's plan / trajectory / total time, the oracle's and the shortest rule's choice). Script `env6-R88/analysis/n9_pose_oracle.py` (→ `n9_pose_oracle.txt`).

| cycle | pose choice | fruit/h | picks / 190 reachable | time/tree |
|---|---|---|---|---|
| basket | **oracle** | **165.3** | 176 | 97.8 s |
| basket | shortest joint move | 161.9 | 170 | 96.0 s |
| basket | selector `lowlevel_v4` (R90) | 162.1 | 173 | 98.1 s |
| basket | random legal pose | 160.2 | 176 | 101.9 s |
| fruit to fruit | **oracle** | 182.0 | 173 | 84.1 s |
| fruit to fruit | shortest joint move | **182.1** | 180 | 88.6 s |
| fruit to fruit | selector `lowlevel_v4d` (R90) | 180.8 | 178 | 88.1 s |
| fruit to fruit | fine-tuned `lowlevel_v4d_ft` (R98) | 178.3 | 177 | 89.2 s |
| fruit to fruit | random legal pose | 175.8 | 176 | 90.1 s |

**Pre-set rule (ROBUSTNESS_PLAN N9): H = oracle − shortest**, paired by tree:
- basket **H = +3.4 (−6.6 to +13.4)**, P(>0) 0.75, picks W/T/L 6/19/5 → **INCONCLUSIVE** (neither entirely below nor above +5);
- fruit to fruit **H = −0.1 (−4.9 to +5.1)**, P(>0) 0.47, W/T/L 3/21/6 → **INCONCLUSIVE**, the upper end 0.1 above the +5 "closed" line.
- Also: oracle − random +5.1 (−4.5 to +13.1) basket, +6.1 (−2.4 to +13.6) fruit to fruit; oracle − R90 selector +3.2 (−5.1 to +10.1) / +1.1 (−4.8 to +6.6); oracle − fine-tuned +3.7 (−5.9 to +14.2). All contain 0.

**Per decision** (the oracle's own log: every legal pose probed at the same decision, so the other rules' choices can be scored there):

| | basket | fruit to fruit |
|---|---|---|
| decisions / legal poses per decision | 265 / 2.5 | 229 / 2.9 |
| fallback (no legal pose's stand-off move planned) | 52 (20%) | 34 (15%) |
| one legal pose only | 57 | 47 |
| contested (≥ 2 legal, ≥ 1 planned) | 156 | 148 |
| shortest picked the oracle's pose | **106 (68%)** | **114 (77%)** |
| shortest's pose failed to plan | 21 (13%) | 9 (6%) |
| extra stand-off time of shortest's pose when it planned: mean / median / 90th pct | **0.23 / 0.00 / 0.89 s** | **0.20 / 0.00 / 0.22 s** |
| a random legal pose: fails to plan / extra time when it plans | 31% / 0.95 s | 27% / 0.90 s |

Rough size of the headroom from the per-decision log (inference, not the pre-set statistic): ≈ 135 × 0.23 s / 30 trees ≈ 1.0 s per tree in the basket and ≈ 0.9 s in fruit to fruit, against ≈ 126 / 118 s per tree with τ, i.e. **≈ 1–1.5 fruit/h** of stand-off time, plus the shortest pose's plan failures (0.7 / 0.3 per tree), which cost a failed plan and a further decision.

**Caveats.** (1) The oracle optimises the stand-off move only; the straight-in move and the grasp are not probed. In fruit to fruit it picked fewer fruit than the shortest rule (173 vs 180), so the cheapest stand-off is not always the best attempt. (2) Plans are random; a probe's time is one sample, and the executed fresh plan differs from it. (3) In the fallback decisions (15–20%) the oracle is the shortest rule by construction.

**Reading.**
1. By the pre-set rule, N9 is **inconclusive at 30 trees in both cycles**; no evidence either way at the system-level statistic, whose noise (±5–10 fruit/h) is larger than the effect sought.
2. The per-decision evidence is sharper: the shortest-move rule already chooses the cheapest stand-off pose in 68–77% of contested decisions and loses a median 0 s, a mean 0.2 s, when it does not; a random pose loses ≈ 0.9 s and fails to plan 3–5× as often. **What a perfect pose choice could add over the shortest rule in stand-off time is ≈ 1–1.5 fruit/h**, below anything 30 trees can resolve.
3. With R93 (no selector beats shortest at pose level) and R101 (the shortest rule is at least as good at system level in the basket), this says **there is little left to learn at the pose level in this simulator under full knowledge**.
4. **Decided (user, 2026-11-19):** closed under full knowledge on the per-decision evidence; NOT closed under partial knowledge (N9p).

## R102. [direct] [full knowledge] S1 complete: without the carry-down no fruit-to-fruit rule changes measurably, the rules' order changes only within noise, and the cycle conclusion holds; R96's stuck-arm excess is not significant with all eight rules (2026-11-19)

**Setting.** **S1 complete** (all eight fruit-to-fruit order rules WITHOUT the 30 cm carry-down; drop-rule sensitivity, NOT FOR TRAINING) · 6-R88 · **[full knowledge]** · **[direct]** · order: 8 rules (nearest, quickest from `rules_v6d_nocarrydown_llft`, R96; easiest, keystone, lam0.5, lam1.0, random, tsp from the escalation run) · pose choice: `lowlevel_v4d_ft` (fine-tuned) · carry-down **OFF** vs ON (the V2 re-run, R98) · leaving: until done · 30 validation trees · τ 30 s. Only the carry-down differs.

**Status: VALID** (sensitivity; NOT FOR TRAINING). Completes R96 (R96's escalation rule triggered; user's go 2026-11-18). **Qualifies R96's stuck-arm reading** (point 3 below).

**Run.** `rules_v6d_nocarrydown_llft6` = `run_hier_eval_only.py --direct --no-carry-down --low-level env6-R88/lowlevel_v4d_ft_lambda0.0_seed0_selected --arms easiest,keystone,lam0.5,lam1.0,random,tsp` (`chain_n6_r88.sh`, step 3), 2026-11-19 02:10 → 06:15, attempt 1, exit 0, 0 tracebacks, 0 GazeboLinkLost; META `carry_down` False. Folder `env6-R88/eval_v6_direct_llv4d_ft_nocarrydown_armseasiest-keystone-lam0.5-lam1.0-random-tsp/`. Scripts `analysis/pair_runs.py` (→ `pair_s1esc_vs_v2ft.txt`), `analysis/s1_v1h_full.py` (→ `s1_v1h_full.txt`; stuck-arm tree runs as R96: escapes failed ≥ 3, retries given up ≥ 3 or deposits failed ≥ 3), `analysis/lead_camera_and_pooled.py`.

| rule | without carry-down | with (V2 re-run) | difference (95% CI) | stuck-arm runs without / with | difference without stuck trees |
|---|---|---|---|---|---|
| lam1.0 | **205.6** | 202.2 | +3.4 (−6.1 to +12.7) | 0 / 0 | +3.4 (−5.9 to +12.8), n 30 |
| keystone | 202.7 | 199.3 | +3.4 (−3.2 to +9.9) | 0 / 0 | +3.4, n 30 |
| lam0.5 | 202.1 | 200.9 | +1.3 (−6.1 to +8.7) | 0 / 0 | +1.3, n 30 |
| easiest | 199.2 | 193.8 | +5.4 (−1.3 to +12.6) | 1 / 0 | +5.9 (−1.1 to +13.5), n 29 |
| nearest | 198.3 | 202.2 | −3.8 (−14.7 to +6.4) | 1 / 0 | −0.3 (−8.7 to +8.8), n 29 |
| tsp | 197.9 | **203.2** | −5.3 (−16.3 to +4.1) | 1 / 1 | −2.5 (−10.0 to +4.8), n 28 |
| quickest | 194.3 | 199.3 | −5.0 (−20.0 to +8.2) | 2 / 0 | +3.1 (−6.5 to +12.1), n 28 |
| random | 189.0 | 186.4 | +2.6 (−13.7 to +18.1) | 1 / 1 | +4.6 (−4.9 to +14.6), n 28 |

Best vs best (lam1.0 205.6 vs tsp 203.2): **+2.3 (−8.1 to +12.5)**. Mean over the six deterministic rules (descriptive, not a pre-set test): +0.8 (−3.3 to +4.6); tree time per pick −0.10 s. quickest − nearest −4.0 (−18.1 to +8.4) without vs −2.9 (−10.5 to +4.5) with: no sign change with a CI excluding 0. Rankings: without lam1.0, keystone, lam0.5, easiest, nearest, tsp, quickest, random; with tsp, lam1.0, nearest, lam0.5, keystone, quickest, easiest, random. Every move within noise. **Cycle lead:** best fruit to fruit without the carry-down − best basket (V1, lam1.0 170.0) **+35.6 (+23.6 to +47.3)**; with it +33.2 (+24.0 to +41.6).

**Stuck-arm tree runs:** without the carry-down **6 of 240**, with it **2 of 240** (one-sided Fisher p 0.14). Health (the six rules, without vs with): high drops above 30 cm 730 of 946 in-place releases (77%) vs 235 of 945 (25%); escapes failed 12 vs 8; start rejections 196 vs 152.

**Reading.**
1. **S1 is closed:** the 30 cm carry-down costs nothing measurable at the system level in any of the eight fruit-to-fruit rules (all within −5.3 to +5.4, every CI containing 0). Keep it: it is free, and without it three quarters of the in-place releases drop from above 30 cm (export quality).
2. **The thesis's cycle comparison does not depend on the drop rule:** +35.6 without vs +33.2 with.
3. **Correction to R96's reading 2:** with all eight rules under one selector, the stuck-arm excess without the carry-down is 6 / 240 vs 2 / 240, p 0.14: suggestive, not significant. R96's p 0.019 compared 5 of 120 runs (two selectors) with 4 of 480 (two selectors, eight rules), a mixed comparison. Quote it as "possibly more stuck-arm trees (6 vs 2 of 240, n.s.)".

## R101. [basket] [full knowledge] V1h in 6-R88: with the shortest-joint-move pose rule the basket system is no worse, and probably slightly faster, than with the learned pose selector; best vs best +3.2 (−0.9 to +7.3) (2026-11-19)

**Setting.** **V1h** (the seven basket order rules with the shortest-joint-move pose rule in every option instead of the learned pose selector: does the low level matter at the system level?) · 6-R88 · **[full knowledge]** · **[basket]** · order: 7 rules (nearest, quickest, easiest, lam0.5, lam1.0, keystone, random) · pose choice: **shortest joint move** vs `lowlevel_v4` (V1, R92) · carry-down: n/a (basket) · leaving: until done · 30 validation trees · τ 30 s. Only the pose choice differs.

**Status: VALID** (validation). Triggered by R93's pre-set rule (the basket selector's lead over random gone); user's go 2026-11-18. Printed trainer settings NOT FOR TRAINING. 6-R61 counterpart: R77.

**Run.** `rules_v6_poseshortest` = `run_hier_eval_only.py --pose-rule shortest` (`chain_n6_r88.sh`, step 2), 2026-11-18 21:00 → 2026-11-19 02:08, attempt 1, exit 0, 0 tracebacks, 0 GazeboLinkLost. Folder `env6-R88/eval_v6_poseshortest/`. Scripts `analysis/pair_runs.py` (→ `pair_v1h_vs_v1.txt`), `analysis/s1_v1h_full.py` (→ `s1_v1h_full.txt`), `analysis/lead_camera_and_pooled.py`.

| rule | V1h (shortest) | V1 (selector) | difference (95% CI) | stuck-arm runs V1h / V1 | difference without stuck trees | time per pick V1h / V1 |
|---|---|---|---|---|---|---|
| lam0.5 | **173.2** | 165.8 | **+7.4 (+3.3 to +11.3)** | 0 / 0 | +7.4 (+3.3 to +11.3), n 30 | 14.90 / 15.75 s |
| lam1.0 | 172.9 | **170.0** | +2.9 (−1.1 to +7.1) | 0 / 0 | +2.9, n 30 | 15.01 / 15.48 s |
| easiest | 171.3 | 159.6 | **+11.8 (+2.9 to +21.1)** | 0 / 2 | +6.2 (−0.4 to +12.6), n 28 | 15.09 / 16.48 s |
| keystone | 170.9 | 162.8 | +8.1 (−5.7 to +18.0) | 1 / 0 | **+14.0 (+8.2 to +19.3)**, n 29 | 15.29 / 16.38 s |
| nearest | 169.0 | 166.6 | +2.4 (−13.0 to +14.1) | 2 / 0 | **+9.8 (+2.9 to +17.1)**, n 28 | 15.42 / 15.88 s |
| quickest | 168.8 | 166.8 | +2.0 (−3.7 to +7.5) | 0 / 0 | +2.0, n 30 | 15.52 / 15.84 s |
| random | 156.7 | 166.2 | −9.5 (−28.1 to +6.1) | 3 / 0 | +4.7 (−2.8 to +12.1), n 27 | 17.02 / 16.00 s |

Best vs best (lam0.5 173.2 vs lam1.0 170.0): **+3.2 (−0.9 to +7.3)** (6-R61, R77: +1.7, −4.1 to +7.1). Mean over the six deterministic rules (descriptive, not a pre-set test): **+5.8 (+1.6 to +9.2)**; tree time per pick −0.76 s. quickest − nearest −0.2 (V1h) vs +0.3 (V1). Rankings: V1h lam0.5, lam1.0, easiest, keystone, nearest, quickest, random; V1 lam1.0, quickest, nearest, random, lam0.5, keystone, easiest (all within noise).

**Costs of the shortest rule:** stuck-arm tree runs 6 of 210 vs 2 of 210 (one-sided Fisher p 0.14); start rejections 527 vs 136 (V1h: nearest 134, keystone 126, random 248, the others ≤ 7), retries given up 137 vs 31, deposit failures 13 vs 4, retreats failed 56 vs 26. **Cycle lead with the shortest basket:** best fruit to fruit (V2 re-run, tsp 203.2) − best V1h (lam0.5 173.2) **+30.0 (+19.3 to +40.0)**.

**Reading.**
1. **The headline (best vs best) does not change with the basket pose choice** (+3.2, CI contains 0), as in 6-R61 (R77).
2. **Below the headline the shortest rule is, if anything, better:** every deterministic rule's point estimate is positive, the six-rule mean is +5.8 (+1.6 to +9.2), and picks take 0.76 s less tree time; on trees where neither run got stuck, nearest, lam0.5 and keystone gain 7–14 fruit/h. The cost is more start rejections and possibly more stuck-arm trees, concentrated on a few trees (9017, 9025) and rules.
3. **The learned basket pose selector does not beat the simplest pose heuristic at the system level** (with R93 at pose level and R103's oracle). For the thesis the basket low level is not a contribution; the shortest-move rule is a valid low level.
4. **The cycle conclusion holds with either basket low level** (+30.0 with the shortest rule, +33.2 with the selector).
5. **Decided (user, 2026-11-19):** the basket low level for the high-level training is chosen only after the camera pose tests (N5: L1p + L1-RQ1p), as decided 2026-11-15; this full-knowledge result alone does not settle it.

## R100. [direct] [camera] N7: no first-look difficulty feature is worth a switching policy in fruit to fruit either (2026-11-19)

**Setting.** **N7** (the switching test: would an adaptive policy, choosing the order and leaving rule from the tree's first-look difficulty, beat the best single policy?) on V3's records · 6-R88 · **[camera]** · **[direct]** · policies: 28 (order rule × leaving rule, as printed) · pose choice `lowlevel_v4d_ft` · carry-down ON · features: observable from the first camera look (detected fruit, leaf count, leaves per detected fruit) and the perfect-estimate bound (true hidden share) · 5-fold cross-validation × 50 repeats, split at the median · 30 validation trees · τ 30 s. Same method and rule as R97 (basket).

**Status: VALID** (pre-set rule). Agreed 2026-11-18 (user: "let us also evaluate adoptive policies in fruit-to-fruit environments").

**Run.** Offline, `python3 -m orange_rl.switching_analysis env6-R88/eval_v6_perception_touch_direct_llv4d_ft/eval_curves_v6_perception_touch_direct_llv4d_ft.json` (→ `env6-R88/analysis/switching_v3.txt`, `eval_v6_perception_touch_direct_llv4d_ft/switching_analysis.json`).

| feature | cross-validated gain over the best single policy (95% CI) | best split |
|---|---|---|
| detected fruit (observable) | −2.5 (−8.6 to +2.4) | ≤ 7: quickest + until done; > 7: lam0.5 + until done |
| leaves (observable) | −2.9 (−11.0 to +4.8) | quickest + until done on both sides |
| leaves per detected fruit (observable) | −2.6 (−11.0 to +2.6) | ≤ 69.3: lam0.5; > 69.3: quickest |
| hidden share (perfect-estimate bound) | −3.1 (−11.5 to +4.1) | ≤ 0.50: lam0.5; > 0.50: quickest |

Best single policy quickest + until done 160.2; hindsight best per tree 181.0 (upper bound, inflated by noise, R74). **Rule: NOT WORTH BUILDING** (no observable feature's interval above 0).

**Reading.** As in the basket cycle (R97), choosing the policy from first-look difficulty gains nothing in fruit to fruit; even a perfect estimate of the hidden share does not help. The policies tie closely under the camera (R99), so there is little to switch between. The remaining agreed feature is the occlusion grade (N8, green share; not yet coded).

## R99. [direct] [camera] V3: under the camera fruit to fruit still beats basket, +18.9 fruit/h (+3.5 to +33.9) best vs best, but the lead is probably smaller than under full knowledge; the camera costs fruit to fruit 21% (2026-11-19)

**Setting.** **V3** (the eight fruit-to-fruit order rules under the camera) · 6-R88 · **[camera]** (partial knowledge: fixed global D435i model at the `rig.yaml` mount, severity contact rule) · **[direct]** · order: 8 rules (nearest, quickest, easiest, lam0.5, lam1.0, keystone, random, tsp) · pose choice: `lowlevel_v4d_ft` (fine-tuned, trained under full knowledge) · carry-down ON · leaving: until done (headline) · 30 validation trees · τ 30 s. **Comparisons:** (a) cycle comparison under the camera = V3 vs **V4** ([basket] [camera], `lowlevel_v4`, R97), same knowledge level; (b) the camera's cost = V3 vs the **V2 re-run** ([direct] [full knowledge], R98), a cross-knowledge contrast reported here as its own paired difference, never pooled; (c) whether the lead changes with the knowledge level = (V3 − V4) − (V2 re-run − V1).

**Status: VALID** (validation). **The first env-v6 camera result for fruit to fruit.**

**Run.** `rules_v6dpt` = `run_hier_eval_only.py --direct --perception --low-level env6-R88/lowlevel_v4d_ft_lambda0.0_seed0_selected` (`chain_n6_r88.sh`, step 1, after the settings guard: R98 values installed and committed, b598b18), 2026-11-18 15:17 → 20:58, attempt 1, exit 0, 0 tracebacks, 0 GazeboLinkLost. Folder `env6-R88/eval_v6_perception_touch_direct_llv4d_ft/`. Scripts `analysis/pair_runs.py` (→ `pair_v3_vs_v4.txt`, `pair_v3_vs_v2ft.txt`), `analysis/lead_camera_and_pooled.py` (→ `lead_camera_and_pooled.txt`).

| rule | fruit/h (95% CI) | − nearest | picks (of 182 reachable) | time/tree | plan fails | contacts | dropped |
|---|---|---|---|---|---|---|---|
| quickest | **160.2** (143.0–175.3) | +8.9 (−3.6 to +22.2) | 111 | 53.1 s | 23 | 1 | 2 |
| lam0.5 | 154.9 (138.4–171.1) | +3.6 (−7.5 to +14.2) | 109 | 54.5 s | 23 | 3 | 1 |
| keystone | 154.0 (138.3–168.7) | +2.7 (−11.4 to +16.4) | 108 | 54.2 s | 22 | 2 | 0 |
| lam1.0 | 153.1 (133.6–171.6) | +1.8 (−8.7 to +13.1) | 110 | 56.2 s | 31 | 5 | 0 |
| easiest | 151.7 (132.9–169.9) | +0.4 (−13.5 to +14.0) | 108 | 55.4 s | 18 | 5 | 0 |
| nearest | 151.3 (135.0–166.8) | — | 107 | 54.9 s | 22 | 5 | 0 |
| tsp | 147.8 (130.6–164.1) | −3.5 (−12.9 to +6.8) | 111 | 60.1 s | 27 | 4 | 1 |
| random | 142.8 (127.5–158.5) | −8.5 (−19.5 to +3.6) | 109 | 61.6 s | 29 | 4 | 1 |

**(a) Cycle comparison under the camera (V3 − V4, paired by tree):**

| rule | lead [camera] | lead [full knowledge] (R98) | change (95% CI) |
|---|---|---|---|
| nearest | +10.5 (−3.0 to +22.3) | +35.6 | **−25.1 (−39.7 to −10.5)** |
| quickest | **+30.6 (+12.3 to +48.5)** | +32.5 | −1.9 (−23.7 to +19.9) |
| easiest | +18.9 (−1.0 to +40.2) | +34.2 | −15.3 (−33.3 to +3.7) |
| lam0.5 | +13.6 (+0.4 to +26.4) | +35.1 | **−21.5 (−37.7 to −4.3)** |
| lam1.0 | +19.6 (+8.0 to +32.1) | +32.2 | −12.6 (−24.8 to +0.9) |
| keystone | +19.6 (+7.1 to +32.4) | +36.6 | **−17.0 (−33.4 to −0.3)** |
| random | +3.3 (−7.6 to +15.7) | +20.2 | −16.8 (−34.9 to +6.1) |
| **best vs best** | **+18.9 (+3.5 to +33.9)**, +13% (quickest 160.2 vs lam0.5 141.3) | +33.2 (tsp vs lam1.0), +19.5% | −14.3 (−31.8 to +3.1) |

**(b) The camera's cost** (best vs best, same cycle): fruit to fruit 160.2 vs 203.2, **−43.0 (−63.2 to −24.2), −21%**; basket 141.3 vs 170.0, −28.7 (−40.9 to −18.3), −17%. Picks: fruit to fruit 60% of the reachable fruit (six deterministic rules 653 of 1,092) vs 85% under full knowledge (966 of 1,140); basket 53% (V4) vs 81%.

**Where the time goes** (six deterministic rules, tree time per pick): fruit to fruit 15.08 s [camera] vs 12.45 s [full knowledge] (+2.63 s): the final look from park (≈ 1 per tree, 1.59 s per pick) replaces the end stow (1.09 s); escapes 0.20 vs 0.09 per pick (1.29 vs 0.49 s); the rest 12.20 vs 10.87 s (plan failures 0.21 vs 0.11 per pick); fewer picks per tree (3.6 vs 5.4) spread the fixed per-tree moves over fewer fruit. Basket 17.17 vs 15.97 s (+1.20 s), with no park or look moves: the deposit trip already takes the arm out of the camera's view (inference: so the basket's re-looks cost no extra arm moves).

**Health:** start rejections 0 (V2 re-run 168), retries given up 0 (48), escapes failed 5 (9), stuck-arm tree runs 1 of 240 (lam1.0), carry-downs failed 54, contacts 29, drops 5; census-deadlocked fruit 112; 75 alerts (48 census deadlocks).

**Settings printed (camera, fruit to fruit; for a camera learner, not applied):** ρ 160.2 (quickest), cap 205 s, leave never (nearest no_fresh − until done −4.7, −10.8 to −0.2).

**Reading.**
1. **Under the camera, fruit to fruit still beats basket:** +18.9 fruit/h (+3.5 to +33.9), +13%, best vs best; every rule's lead is positive, and four of the seven CIs exclude 0.
2. **The lead is probably smaller than under full knowledge** (+18.9 vs +33.2; change −14.3, −31.8 to +3.1, n.s. best vs best, but significantly smaller for nearest, lam0.5 and keystone). The likely mechanism (inference from the time split): fruit to fruit pays arm moves to let the camera look (final look, more escapes) that the basket gets for free on its deposit trips, and the camera's fewer known fruit per tree weigh those fixed moves more.
3. **No fruit-to-fruit rule beats nearest-first measurably under the camera** (quickest +8.9, n.s.); random −8.5 (n.s.; −15.8 and significant under full knowledge). The order effect weakens under the camera, as the reachable set the robot knows shrinks.
4. **The camera costs fruit to fruit more than basket** (−21% vs −17%), almost all through fewer picks (60% vs 85% of reachable).
5. For the thesis's headline (which cycle gives the greater throughput): fruit to fruit under both knowledge levels; report the camera lead (+19, +13%) next to the full-knowledge lead (+33, +19.5%) with both CIs.

## R98. [direct] [full knowledge] ρ-check fine-tune and V2 re-run: the fine-tuned selector changes nothing measurable, the ρ check now passes, and fruit to fruit still beats basket by about a fifth (+19.5%) (2026-11-18)

**Setting.** ◆ 6-R88 ρ-check fine-tune + **V2 re-run** (fruit-to-fruit order rules re-evaluated with the fine-tuned pose selector) · 6-R88 · **[full knowledge]** · **[direct]** (fruit to fruit) · order: 8 rules (nearest, quickest, easiest, lam0.5, lam1.0, keystone, random, tsp) · pose choice: `lowlevel_v4d_ft` (fine-tuned, ρ fixed 207.3) vs V2's `lowlevel_v4d` · carry-down ON · leaving: until done (headline) · 30 validation trees · τ 30 s. Also re-pairs the cycle comparison against V1 ([basket], `lowlevel_v4`). Only the pose selector differs from V2.

**Status: VALID** on the validation trees (the pre-set R95 rule carried out; method choice). One training seed.

**Runs** (`env6-R88/supervise/chain_n5_r88.sh`, on the user's go "Fine-tune + V2 + S1"): patch `ft_ll4d.patch` applied, `check_ll_finetune.py` + `check_no_carry_down.py` ALL PASS, committed f66bc0b, rebuilt, src == install. `train_ll4d_ft_s0` = `run_fulltree_diagnostic.py --direct --seeds 0 --finetune-from env6-R88/lowlevel_v4d_lambda0.0_seed0_selected.zip --rho-fixed 207.3`, 2026-11-18 01:35 → 04:20; `rules_v6d_llft` = `run_hier_eval_only.py --direct --low-level env6-R88/lowlevel_v4d_ft_lambda0.0_seed0_selected`, 04:22 → 09:55. Both attempt 1, exit 0, 0 tracebacks, 0 GazeboLinkLost. Files: `lowlevel_v4d_ft_lambda0.0_seed0{,_final,_selected}.zip` + `_meta.json`, `results_lowlevel_v4d_ft.{csv,json}`, `eval_v6_direct_llv4d_ft/`. Statistics as R91 / R92; scripts `env6-R88/analysis/pair_runs.py` (→ `pair_v2ft_vs_v2.txt`), `cycle_compare_ft.py` (→ `cycle_compare_ft.txt`), `n2p_pose_baselines.py`.

**Fine-tune.** 1,000 primitives (69 min) from the R90 selector, ρ fixed at 207.3 fruit/h, exploration 0.05, fresh replay buffer (learning from 200). Selection (R58): best save 174.8 vs final 178.2 → **final kept**. Pose level, same 30 trees: **178.3 fruit/h vs the R90 selector's 180.8: −2.6 (−10.4 to +4.3)**; picks 177 vs 178; against random +2.4 (−9.1 to +11.7), against shortest joint move −3.9 (−14.5 to +5.2) (R93).

**V2 re-run with the fine-tuned selector vs V2 (R91), paired by tree:**

| rule | re-run | V2 | difference | − nearest in the re-run |
|---|---|---|---|---|
| tsp | **203.2** | 203.6 | −0.4 (−6.7 to +5.9) | +1.1 (−8.1 to +9.9) |
| nearest | 202.2 | 203.9 | −1.7 (−10.2 to +7.4) | — |
| lam1.0 | 202.2 | 201.8 | +0.4 (−10.1 to +10.9) | +0.0 (−10.0 to +10.1) |
| lam0.5 | 200.9 | 202.1 | −1.3 (−9.2 to +7.0) | −1.3 (−9.9 to +7.2) |
| quickest | 199.3 | **206.6** | −7.3 (−17.4 to +3.4) | −2.9 (−10.5 to +4.5) |
| keystone | 199.3 | 199.2 | +0.1 (−10.5 to +14.2) | −2.8 (−11.0 to +4.3) |
| easiest | 193.8 | 189.8 | +4.0 (−9.7 to +22.5) | −8.4 (−17.7 to +0.1) |
| random | 186.4 | 187.8 | −1.4 (−15.2 to +11.8) | **−15.8 (−29.3 to −4.3)** |

Best vs best (tsp 203.2 vs quickest 206.6): −3.4 (−12.5 to +5.3). Health re-run (V2): escapes failed 9 (14), start rejections 168 (187), retries given up 48 (47), carry-downs failed 87 (71), retreats failed 54 (31); stuck-arm trees 2 (tsp 9008, random 9012) vs 2.

**ρ check again (R95 rule).** Best rule tsp 203.2 (cap_nominal, τ 30 s) vs the selector's ρ 207.3 → **gap −2.0%: PASS**. Settings printed by the re-run (fruit to fruit): budget 73 s (80% point; V2 72), ρ 203.2, cap 232 s, leave never (no_fresh − until_done −3.5, CI −7.3 to −0.5). **Not written into the trainer yet** (hold point; goes with the user's choice of fruit-to-fruit selector).

**Cycle comparison re-paired (as R92, basket V1 unchanged):** best vs best **tsp 203.2 vs lam1.0 170.0: +33.2 (+24.0 to +41.6), +19.5%** (R92 with the R90 selector: +36.6, +21.5%); nearest vs nearest +35.6 (+25.0 to +47.2), +21.4%; every rule's lead above 0 (smallest random +20.2, +6.7 to +31.6). Change of the lead from 6-R61: best −8.1 (−21.8 to +5.3), nearest +1.9 (−12.1 to +16.1), both n.s. Without the four stuck-arm trees (9008, 9012, 9017, 9025): +33.1 / +32.9.

**Reading.**
1. **The fine-tune did what the rule wanted (ρ aligned with the rules, gap −2%) and nothing else measurable:** every rule within ±7.3 fruit/h of V2, all CIs containing 0; the order effect (random clearly worse) replicates; the top rules stay a statistical tie (best rule tsp here, quickest in V2: a point-estimate label only).
2. **The thesis comparison is unchanged with either fruit-to-fruit selector:** fruit to fruit beats basket by +33 to +37 fruit/h (+19.5 to +21.5%), intervals far from 0.
3. **Open for the user (hold point):** which fruit-to-fruit selector goes forward (into V3 and the trainer settings): the fine-tuned one (passes the pre-set check; measured no worse) or the R90 one (fails it by 0.6 points). Neither beats the pose heuristics (R93).

## R97. [basket] [camera] V4: the basket rules under the camera; nearest-first and lam0.5 lead, three rules are worse than nearest, and no observable first-look feature is worth a switching policy (2026-11-18)

**Setting.** **V4** (basket order rules under the camera) · 6-R88 · **[camera]** (partial knowledge, severity contact rule) · **[basket]** · order: 7 rules (nearest, quickest, easiest, lam0.5, lam1.0, keystone, random) · pose choice: `lowlevel_v4` (trained under full knowledge) · carry-down: n/a (basket) · leaving: until done (headline; switching analysis over 6 leaving rules) · 30 validation trees · τ 30 s. Pairs with V3 ([direct] [camera]); not comparable with V1 (different knowledge level).

**Status: VALID** on the validation trees. **The first env-v6 camera result.** Not comparable with, and never pooled with, the [full knowledge] runs.

**Run.** `rules_v6pt` = `run_hier_eval_only.py --perception`, chained by `env6-R88/supervise/chain_n4_r88.sh` after the basket settings (R95: budget 106 s, ρ 170.2, cap 399 s; commit 439f7dc, rebuilt, src == install), 2026-11-17 20:40 → 2026-11-18 01:31, attempt 1, exit 0, 0 tracebacks, 0 GazeboLinkLost. Low level `lowlevel_v4_lambda0.0_seed0_selected` (R90; trained under full knowledge, as the plan's V4 command; camera-trained selectors are L1p), contact rule severity, 7 rules × 30 validation trees. Folder `env6-R88/eval_v6_perception_touch/`, log `supervise/rules_v6pt/`. Statistics as R92 (until done, τ 30 s, paired by tree).

| rule | fruit/h (95% CI) | − nearest | picks (of 182 reachable) | time/tree | plan fails | contacts | dropped |
|---|---|---|---|---|---|---|---|
| lam0.5 | **141.3** (129.4–152.2) | +0.5 (−7.9 to +9.7) | 103 | 57.5 s | 24 | 5 | 1 |
| nearest | 140.8 (129.2–151.6) | — | 108 | 62.0 s | 27 | 3 | 2 |
| random | 139.5 (126.5–151.0) | −1.3 (−10.7 to +7.1) | 105 | 60.3 s | 30 | 3 | 3 |
| keystone | 134.4 (120.1–148.1) | −6.4 (−13.0 to −0.0) | 95 | 54.8 s | 32 | 2 | 3 |
| lam1.0 | 133.5 (116.3–147.8) | **−7.3 (−17.1 to −0.3)** | 92 | 52.7 s | 32 | 3 | 2 |
| easiest | 132.8 (119.6–145.4) | −8.0 (−20.2 to +4.2) | 93 | 54.0 s | 24 | 3 | 3 |
| quickest | 129.6 (111.9–145.1) | **−11.2 (−23.3 to −0.9)** | 85 | 48.7 s | 36 | 4 | 4 |

**Settings printed (camera, basket; for the camera learner, not applied):** ρ 141.3 (lam0.5), cap 265 s, leave never (nearest no_fresh − until_done −2.9, CI −7.6 to +0.1).

**Switching analysis (pre-set rule, ROBUSTNESS_PLAN ◆ adaptive policy, camera only):** `python3 -m orange_rl.switching_analysis` on V4's records (→ `env6-R88/analysis/switching_v4.txt`, `eval_v6_perception_touch/switching_analysis.json`). Best single policy nearest + slower 141.8; cross-validated gains of the observable first-look features: detected count −1.6 (−5.4 to +2.1), leaves +2.3 (−1.1 to +6.9), leaves per detected fruit −2.0 (−4.9 to +0.5); perfect hidden-share bound −2.5 (−6.3 to +0.3). **Rule: NOT WORTH BUILDING** (no observable feature's interval above 0). V3 analysed the same way: R100 (same answer).

**Health:** start rejections 13, retries given up 3, deposit failures 1, retreats failed 17; census-deadlocked fruit 98; 81 alerts (45 census deadlocks).

**Reading.**
1. Under the camera, order matters in the basket cycle in the downward direction: the rules that go for the quickest or most-uncovering targets (quickest, lam1.0, keystone) pick 13–23 fewer fruit and lose 6–11 fruit/h against nearest-first; random ties with nearest. Under full knowledge every basket rule tied (R92).
2. The camera limits picks (59% of reachable fruit with nearest-first); the trees end sooner (49–62 s) because fewer fruit are known.
3. Nearest-first (or lam0.5, a tie) is the basket camera baseline for V3's comparison; no switching policy.

## R96. [direct] [full knowledge] S1 measured: taking the carry-down out gains nothing on normal trees and adds stuck-arm trees; the R94 estimate (+6 to +7 fruit/h) does not hold (2026-11-18)

**Setting.** **S1** (fruit to fruit without the carry-down; drop-rule sensitivity, not for training) · 6-R88 · **[full knowledge]** · **[direct]** · order: nearest, quickest · pose choice: `lowlevel_v4d` (paired with V2) and `lowlevel_v4d_ft` (paired with the V2 re-run) · carry-down **OFF** vs ON · leaving: until done · 30 validation trees · τ 30 s. Only the carry-down differs within each pair.

**Status: VALID** (sensitivity run; NOT FOR TRAINING). **Supersedes R94.** **Completed by R102 (2026-11-19):** the other six rules show no change either; reading 2's stuck-arm excess is not significant with all eight rules under one selector (6 vs 2 of 240, p 0.14).

**Runs.** `rules_v6d_nocarrydown` = `run_hier_eval_only.py --direct --no-carry-down --arms nearest,quickest` (R90 selector; `chain_n3_r88.sh`, 2026-11-17 19:12 → 20:35, code e2ff225) and `rules_v6d_nocarrydown_llft` (same with `--low-level` the R98 fine-tuned selector; `chain_n5_r88.sh`, 2026-11-18 09:57 → 11:19, code f66bc0b). Both attempt 1, exit 0, 0 tracebacks; META `carry_down` False. Paired by tree with V2 (R91) and the V2 re-run (R98) respectively. Folders `eval_v6_direct[_llv4d_ft]_nocarrydown_armsnearest-quickest/`. Scripts `env6-R88/analysis/pair_runs.py` (→ `pair_s1_vs_v2.txt`, `pair_s1ft_vs_v2ft.txt`, `pair_s1ft_vs_s1.txt`).

| selector | rule | without carry-down | with (V2 / re-run) | gain (95% CI) | gain without stuck-arm trees |
|---|---|---|---|---|---|
| R90 | nearest | 190.3 | 203.9 | **−13.6 (−36.7 to +5.1)** | +0.7 (−8.4 to +10.3), n 28 |
| R90 | quickest | 205.7 | 206.6 | −0.9 (−9.7 to +7.7) | −0.9 (−9.8 to +7.9), n 30 |
| fine-tuned | nearest | 198.3 | 202.2 | −3.8 (−14.7 to +6.4) | −0.3 (−8.7 to +8.7), n 29 |
| fine-tuned | quickest | 194.3 | 199.3 | −5.0 (−20.0 to +8.2) | +3.1 (−6.7 to +12.2), n 28 |

quickest − nearest: R90 selector +15.4 (−2.4 to +36.1) without vs +2.7 (−6.3 to +11.7) with; fine-tuned −4.0 (−18.1 to +8.4) vs −2.9 (−10.5 to +4.5). No sign change with a CI excluding 0.

**Stuck-arm trees** (escape failed ≥ 3, retries given up ≥ 3 or deposits failed ≥ 3): **without the carry-down 5 of 120 tree runs** (R90 nearest 9017, 9025; fine-tuned nearest 9008, quickest 9008, 9017; 45–116 start rejections each); **with it 4 of 480** (all eight rules of V2 + re-run; 0 of the 120 nearest/quickest runs). Fisher exact p = 0.019 (0.060 against nearest/quickest only). Start rejections 172 vs 5 (R90 pair), 115 vs 16 (fine-tuned pair); escapes failed 16 vs 0, 9 vs 1.

**Where the time goes** (option logs, successful picks, trees stuck in either run removed): the release side falls as estimated (1.06–1.10 → 0.57–0.59 s per pick), but the next approach's planning (R90 pair 2.43 → 2.66 s nearest, 2.40 → 2.60 s quickest) and escapes (+0.1 to +0.25 s per pick) take most of it back. Total option time per pick 11.92 → 12.10 (nearest), 11.77 → 11.93 (quickest), 12.46 → 12.18 and 12.37 → 12.05 (fine-tuned); mean change ≈ −0.07 s, against the −0.55 s R94 assumed. **Drops above 30 cm:** 237 of 309 in-place releases (77%) vs 72 of 316 (23%).

**Pre-set escalation rule (ROBUSTNESS_PLAN S1): TRIGGERED** — nearest's gain −13.6 (R90 selector), and −3.8 / −5.0 (fine-tuned), are below −3. The rule says run the other six rules without the carry-down (`--arms easiest,keystone,lam0.5,lam1.0,random,tsp`, ≈ 4 h) on the user's go. Note: on the trees where nothing got stuck every gain is within ±3.1, so the trigger comes from the stuck-arm trees, not from changed times on normal trees.

**Reading.**
1. **The strict 30 cm carry-down costs nothing measurable at the system level.** R94's +6 to +7 fruit/h assumed the saved release time stays saved; in the simulator the next approach gives most of it back (an inference from the time split: after an in-place release the arm starts the next approach higher, inside the canopy).
2. **Without it the arm gets stuck more often** (5 of 120 vs 4 of 480 tree runs), which is what makes nearest's measured gain negative.
3. **For the thesis:** the basket-vs-fruit-to-fruit conclusion does not depend on the drop rule (best fruit-to-fruit rule 205.7 without vs 206.6 with). R92's remark that the strict rule makes the lead "the conservative figure, by about 7 fruit/h" is withdrawn: the strict rule is free, and it is also the export-quality choice (without it 77% of in-place releases drop from above 30 cm, against 23% with it).

## R93. [basket] + [direct] [full knowledge] N2p: pose selectors vs random and shortest joint move in 6-R88; the basket selector's lead over a random pose is gone, so V1h is due by the pre-set rule (2026-11-18)

**Setting.** **N2p** (pose-level baselines re-measured in 6-R88: the learned pose selector vs a random legal pose and vs the shortest-joint-move rule) · 6-R88 · **[full knowledge]** · **[basket]** and **[direct]** (each cycle on its own) · order: nearest-first (pose-level runs) · pose choice: `lowlevel_v4` / `lowlevel_v4d` (and `lowlevel_v4d_ft`) vs random vs shortest · carry-down ON in [direct] · leaving: until done · 30 validation trees · τ 30 s. Only the pose choice differs.

**Status: VALID** on the validation trees (method choice). One training seed per condition.

**Runs** (`env6-R88/supervise/chain_n3_r88.sh`, code e2ff225, env revision 6-R88, each attempt 1, exit 0, 0 tracebacks, 0 GazeboLinkLost; 2026-11-17): `ll_random` 15:53 → 16:42, `ll_random_d` 16:44 → 17:31, `ll_shortest` 17:33 → 18:21, `ll_shortest_d` 18:23 → 19:10 (= `run_fulltree_diagnostic.py [--direct] --baseline random / shortest`, as R64 / R66 / R67). Rows `random_legal_pose[_direct]_v4env`, `shortest_pose[_direct]_v4env` in `env6-R88/results_lowlevel_baselines.{csv,json}`. Paired by tree with R90's selectors (and the R98 fine-tuned one), same trees checked (spawned and reachable per tree identical). Script `env6-R88/analysis/n2p_pose_baselines.py` (→ `n2p_pose_baselines.txt`); fruit/h computed from the per-tree picks and times (reproduces R90's stored values).

| | [basket] fruit/h | picks (of 190) | time/tree | [direct] fruit/h | picks | time/tree |
|---|---|---|---|---|---|---|
| learned selector (R90) | **162.1** | 173 | 98.1 s | **180.8** | 178 | 88.1 s |
| shortest joint move | 161.9 | 170 | 96.0 s | **182.1** | 180 | 88.6 s |
| random legal pose | 160.2 | 176 | 101.9 s | 175.8 | 176 | 90.1 s |
| fine-tuned selector (R98) | — | | | 178.3 | 177 | 89.2 s |

**Paired differences** (95% CI, 20,000 resamples; picks per tree W/T/L):

| | [basket] | class (6-R61) | [direct] | class (6-R61) |
|---|---|---|---|---|
| selector − random | +1.9 (−4.1 to +7.4), P 0.74; 5/20/5 | **CI contains 0 (was above 0)** | +5.0 (−2.7 to +12.2), P 0.91; 6/19/5 | contains 0 (contains 0) |
| selector − shortest | +0.2 (−7.1 to +8.3), P 0.50; 5/18/7 | contains 0 (contains 0) | −1.3 (−7.6 to +5.7), P 0.35; 2/23/5 | contains 0 (contains 0) |
| shortest − random | +1.7 (−7.5 to +9.9) | | +6.3 (−2.4 to +14.4) | |
| fine-tuned − random / − shortest | | | +2.4 (−9.1 to +11.7) / −3.9 (−14.5 to +5.2) | contains 0 / contains 0 |

**Pre-set rule (ROBUSTNESS_PLAN N2p): basket — a class CHANGED** (selector − random: above 0 in 6-R61, +10.9 in R64; now CI contains 0) → **V1h** (`rules_v6_poseshortest`, `--pose-rule shortest`, as R77, ≈ 6 h) for the basket cycle **on the user's go**. **Fruit to fruit — no change** (both contain 0, with the R90 and the fine-tuned selector) → cite R78 (V2h, 6-R61) with this 6-R88 pose-level confirmation; no V2h.

**Reading.**
1. **In 6-R88 no pose choice beats another measurably, in either cycle.** The basket selector's +10.9 over random in 6-R61 (R64) has shrunk to +1.9, and shortest − random from +8.8 to +1.7: the selector and the shortest rule lost about 6–8 fruit/h each, random almost nothing (159.3 → 160.2 at fewer reachable fruit). Most likely the gripper-aware checks (R88) remove the poses a bad choice used to pick, so a random legal pose is now nearly as good (an inference; legal-pose counts not compared here).
2. **Fruit to fruit is as in 6-R61:** the selector ≈ shortest joint move ≈ random within noise; shortest is the best point estimate.
3. **For the thesis:** under full knowledge the learned pose selector equals a one-line heuristic in both cycles (as R67), and now also does not beat a random legal pose in the basket cycle. Its remaining roles are the per-fruit forecast the sequencer reads (R53) and the open question under the camera (L1p).

## R95. [basket] + [direct] [full knowledge] ρ check and trainer settings in 6-R88: basket passes, fruit to fruit fails by 0.6 points (2026-11-17)

**Setting.** ◆ **ρ check** (offline: the best rule's fruit/h from V1 / V2 vs each pose selector's learned ρ; trainer settings) · 6-R88 · **[full knowledge]** · **[basket]** (V1, `lowlevel_v4`) and **[direct]** (V2, `lowlevel_v4d`, carry-down ON) · τ 30 s.

**Status: VALID** (the pre-set check of ROBUSTNESS_PLAN ◆ "ρ check + trainer settings", applied as in R69 / R70).

**Rule (pre-set, 2026-11-10).** Gap = (best rule's fruit/h at τ 30 s, cap_nominal − the pose selector's learned ρ) / ρ. Gap > 25% → 1,000-primitive fine-tune of the selector with ρ fixed at the rules' value, then a re-run of V1 / V2 (ROBUSTNESS_PLAN low-level paragraph; the ◆ row's "#7/#8" are V1 / V2; an earlier version of this entry wrongly said the pose evaluation); otherwise the rules' settings go into `run_hier_experiments.py`.

| cycle | best rule (run) | selector ρ (`*_selected_meta.json`, R90) | gap | outcome |
|---|---|---|---|---|
| basket | 170.2 (lam1.0, V1, R92) | 157.4 | **8.1%** | PASS (6-R61 14.9%) |
| fruit to fruit | 207.3 (quickest, V2, R91) | 165.0 | **25.6%** | **FAIL by 0.6 points** (6-R61 20.4%) |

**Settings printed by the rules runs (6-R88):** basket: budget 106 s (best heuristic's 80% point; 6-R61 108), ρ 170.2 (181.5), cap 399 s (307), demo leaving rule never (no_fresh − until_done +0.0, CI +0.0 to +0.1). Fruit to fruit: budget 72 s (79), ρ 207.3 (223.9), cap 213 s (252), never (no_fresh −5.2, CI −10.1 to −1.4).

**Action.** The basket values go into the trainer as `supervise/n4_basket_settings.patch`, applied, checked and committed by `chain_n4_r88.sh` after the N2p / S1 chain (no edit while that chain runs: its stale-install guard). The fruit-to-fruit values are NOT written: the rule asks for the fine-tune first. Mitigating note: ρ under the pose-level accounting runs ≈ 4% low (R69), which would put the gap near 21%; but the rule was set on the raw gap, so the decision is the user's (fine-tune, or accept with that reason on record). **User's decision (2026-11-17, in the other session, passed on quoted): "agree with option 1, lets fine-tune"**; queued after V4 once confirmed here. Gap definition: relative to ρ, as R69 / R70 (relative to the best rule it would be 20.4%). Until then V3 (fruit-to-fruit rules under the camera, with this selector) is held; V4 (basket) runs.

## R92. [basket] vs [direct] [full knowledge] V1 in 6-R88 and the cycle comparison: fruit to fruit still beats basket by about a fifth (+21.5%), unchanged from 6-R61 (2026-11-17)

**Setting.** **V1** (basket order rules) + the **cycle comparison** (V1 vs V2, same trees) · 6-R88 · **[full knowledge]** · **[basket]** (V1) vs **[direct]** (V2, R91) · order: 7 rules (basket) / 8 rules (fruit to fruit) · pose choice: each cycle's own selector (`lowlevel_v4` / `lowlevel_v4d`) · carry-down ON in [direct] · leaving: until done · 30 validation trees · τ 30 s. Cycle comparison: the cycle and its own pose selector differ; everything else matches.

**Status: VALID** on the validation trees (method choice and trainer settings; final numbers on the test trees later, queue #21).

**Run.** `rules_v6` = `run_hier_eval_only.py` under `scripts/supervise.sh`, chained by `env6-R88/supervise/chain_n2b_r88.sh` after V2, 2026-11-17 10:36 → 15:48, attempt 1 of 1, 0 tracebacks, supervise exit code 0. Env revision 6-R88, package code 4d0f958 (the R88 commit; no package change until the S1 switch e2ff225, applied after this run). Low level `lowlevel_v4_lambda0.0_seed0_selected` (R90), full knowledge, 30 validation trees 9000–9029, 7 rules × 30 trees. Folder `experiment_results/env6-R88/eval_v6/`, log `env6-R88/supervise/rules_v6/`.

**Statistics.** As R91: fruit/h = picks × 3600 / (tree time + 30 s), ratio of sums, until done; 95% percentile bootstrap over trees, 20,000 resamples, paired by tree. Scripts `env6-R88/analysis/v2_compare.py basket` (→ `v1_compare_basket.txt`), `carry_time.py basket` (→ `carry_time_basket.txt`), `cycle_compare.py` (→ `cycle_compare.txt`).

**V1, the basket rules (6-R88 vs 6-R61, same trees):**

| rule | 6-R88 | 6-R61 | difference | − nearest 6-R88 (6-R61) | picks |
|---|---|---|---|---|---|
| nearest | 166.6 | 177.8 | −11.3 (−21.6 to −1.0) | — | 157 vs 185 |
| quickest | 166.8 | 181.4 | −14.6 (−21.0 to −8.3) | +0.3 (−5.5 to +6.1) (+3.6) | 157 vs 190 |
| lam1.0 | **170.0** | 177.0 | −7.0 (−16.7 to +5.6) | +3.5 (−2.0 to +9.6) (−0.8) | 158 vs 184 |
| lam0.5 | 165.8 | 179.7 | −13.9 (−22.4 to −5.4) | −0.8 (−7.0 to +6.0) (+1.8) | 151 vs 187 |
| keystone | 162.8 | 161.0 | +1.8 (−16.4 to +21.9) | −3.8 (−9.3 to +1.7) (−16.9) | 157 vs 174 |
| easiest | 159.6 | 179.3 | −19.7 (−30.3 to −10.3) | −7.0 (−18.5 to +3.4) (+1.5) | 148 vs 183 |
| random | 166.2 | 178.3 | −12.1 (−18.6 to −4.9) | −0.3 (−5.9 to +5.4) (+0.4) | 159 vs 184 |

Best vs best (lam1.0 170.0 vs quickest 181.4): −11.4 (−17.7 to −5.1). Without the two stuck-arm trees (9017, 9025) every rule − nearest stays within ±4 fruit/h (easiest −0.0).

**Fruit to fruit vs basket, same 30 trees** (the thesis comparison, as R70: each cycle with its own pose selector; fruit to fruit under the default 30 cm carry-down):

| rule | [direct] (R91) | [basket] | difference | time per tree | picks |
|---|---|---|---|---|---|
| nearest-first | 203.9 | 166.6 | **+37.4 (+24.3 to +51.9)**, +22.4% | 64.7 vs 83.1 s | 161 vs 157 |
| quickest | 206.6 | 166.8 | +39.8 (+30.6 to +48.5) | 62.3 vs 82.9 s | 159 vs 157 |
| lam1.0 | 201.8 | 170.0 | +31.8 (+21.2 to +42.3) | 66.3 vs 81.5 s | 162 vs 158 |
| lam0.5 | 202.1 | 165.8 | +36.4 (+28.4 to +44.3) | 66.2 vs 79.3 s | 162 vs 151 |
| keystone | 199.2 | 162.8 | +36.5 (+21.8 to +50.2) | 66.4 vs 85.7 s | 160 vs 157 |
| easiest | 189.8 | 159.6 | +30.2 (+15.7 to +45.2) | 71.8 vs 81.3 s | 161 vs 148 |
| random | 187.8 | 166.2 | +21.6 (+14.5 to +28.3) | 70.3 vs 84.8 s | 157 vs 159 |
| **best rule of each (quickest vs lam1.0)** | 206.6 | 170.0 | **+36.6 (+27.8 to +44.8), +21.5%** | 62.3 vs 81.5 s | 159 vs 158 |

Change of the lead from 6-R61 (paired by tree): nearest vs nearest +37.4 vs +33.7, change +3.6 (−13.3 to +20.8); best vs best +36.6 vs +41.3, change −4.7 (−20.0 to +9.7). Without the stuck trees: +37.2 (nearest), +36.7 (best).

**Reading.**
1. **The thesis comparison survives the new revision.** Fruit to fruit beats basket by about a fifth (+21.5%, best vs best; +22.4% nearest vs nearest), with intervals far from 0, and the lead did not move measurably from 6-R61. This holds with the strict 30 cm carry-down, which costs fruit to fruit about 7 fruit/h (R94), so the lead under the strict drop rule is if anything the conservative figure. *(Corrected by R96, 2026-11-18: measured, the carry-down costs nothing measurable; the lead does not depend on the drop rule. Re-paired with the fine-tuned selector, R98: +33.2, +19.5%.)* The lead comes from time per tree (62–66 s vs 80–86 s) at the same picks.
2. **Basket throughput fell about 11 fruit/h (−6%)**, more than the selector's −8 in N1 (R90): fewer reachable fruit (157 vs 185 picks, as in every 6-R88 run) partly offset by shorter trees, and a carry to the basket that is 0.37 s slower per pick (plan + carry 5.12 vs 4.75 s; approach also ≈ 0.2 s slower). Both are consistent with the gripper-aware state checks (R88) refusing more postures; not separated here.
3. **Order does not matter in the basket cycle** (every rule within −7 to +4 of nearest, all n.s.; random −0.3), as in 6-R61 (R69): each pick starts from the deposit pose, so the order changes little. In fruit to fruit, random stays clearly worse (R91). The best basket rule is lam1.0 by point estimate only.
4. **Trainer settings from this run (for the basket learner, set before any basket training; not applied yet, code untouched while the N2p / S1 chain runs):** RHO_FRUIT_PER_H = 170.2 (best rule lam1.0, cap_nominal; 6-R61 181.5), TIME_CAP_S = 399 (6-R61 307), DEMO_LEAVE_RULE = 'never' (no_fresh − until_done +0.0, rule not met).
5. **Health:** start rejections 136 (6-R61 540), retries given up 31 (152), deposit failures 4 (11), census-deadlock fruit 77 (28, the same 11 per rule as in V2: the gripper-aware census). 48 alerts: 26 census deadlocks, the rest trees with many failed options under keystone / lam0.5 and 2 unresolved start rejections (lam1.0).

## R94. [direct] [full knowledge] S1 offline estimate: without the carry-down every fruit-to-fruit rule would gain about the same, so the ranking holds (2026-11-17)

**Setting.** S1 **offline estimate** (superseded by R96) · 6-R88 · **[full knowledge]** · **[direct]** · from V2's records (8 rules, `lowlevel_v4d`, carry-down ON), the carry-down's time removed by calculation · τ 30 s.

**Status: SUPERSEDED by R96 (2026-11-18): the measured S1 shows no gain (the next approach gives the saved release time back) and more stuck-arm trees; do not quote this estimate.** Was PRELIMINARY (an offline estimate from V2's records; the S1 simulator run replaces it). Asked because the user chose the reduced S1 (nearest-first + quickest only) but worried "the two best rules wont be the best rules under the new changes".

**Method.** V2 (`rules_v6d`, R91) per-tree records and option logs. For each successful pick, the extra release-side time (`ll_retreat_s` + `ll_dep_plan_s`, which include the R85 descent) over the same rule's 6-R61 mean retreat (no carry-down then; 0.48–0.52 s) is taken off that tree's time; fruit/h at τ 30 s, ratio of sums; rule − nearest by a paired bootstrap over the 30 trees (20,000 resamples). Script `env6-R88/analysis/s1_offline_estimate.py`, output `s1_offline_estimate.txt`.

| rule | V2 measured | estimate without carry-down | gain | s per pick removed | − nearest (95% CI) |
|---|---|---|---|---|---|
| quickest | 206.6 | 213.8 | +7.2 | 0.58 | +2.9 (−6.7 to +12.4) |
| nearest | 203.9 | 210.9 | +6.9 | 0.58 | — |
| tsp | 203.6 | 210.7 | +7.0 | 0.59 | −0.2 (−10.2 to +10.0) |
| lam0.5 | 202.1 | 208.9 | +6.8 | 0.58 | −1.9 (−12.9 to +9.1) |
| lam1.0 | 201.8 | 208.5 | +6.7 | 0.57 | −2.3 (−11.8 to +7.1) |
| keystone | 199.2 | 205.8 | +6.6 | 0.58 | −5.0 (−18.4 to +7.3) |
| easiest | 189.8 | 195.5 | +5.7 | 0.55 | −15.4 (−40.5 to +4.4) |
| random | 187.8 | 193.5 | +5.7 | 0.57 | −17.3 (−31.3 to −4.7) |

**Reading.**
1. The carry-down costs the same per pick under every rule (0.55–0.59 s), because how far a fruit is dropped depends on where the fruit hangs, not on the order it is picked in. So removing it lifts every rule by about +6 to +7 fruit/h, and the ranking is identical to V2's.
2. What this cannot see: after a carry-down the arm starts the next approach lower, so approach times may shift, and that could differ by rule. The S1 run measures this for nearest-first and quickest. **Pre-set rule (ROBUSTNESS_PLAN S1):** if either rule's measured gain is below −3 or above +17 fruit/h (estimate ± the ±10 re-run noise), or quickest − nearest changes sign with a CI excluding 0, the other six rules are run too.
3. The ranking among the top rules was already a statistical tie in V2 (quickest +2.7, tsp −0.3, lam0.5 −1.8, lam1.0 −2.1 vs nearest, all n.s.); "best rule" means best point estimate within that tie.

## R91. [direct] [full knowledge] V2 in 6-R88: nearest-first holds within noise, lam1.0's lead is gone, random stays worse; the carry-down costs 0.57 s per pick (2026-11-17)

**Setting.** **V2** (fruit-to-fruit order rules) · 6-R88 · **[full knowledge]** · **[direct]** · order: 8 rules (nearest, quickest, easiest, lam0.5, lam1.0, keystone, random, tsp) · pose choice: `lowlevel_v4d` (R90) · carry-down ON · leaving: until done (headline) · 30 validation trees · τ 30 s. Paired with 6-R61's V2 (R70: same trees, no carry-down, older selector).

**Status: VALID** on the validation trees (method choice and trainer settings; test trees later). Run `rules_v6d` = `run_hier_eval_only.py --direct` under `scripts/supervise.sh`, chained by `env6-R88/supervise/chain_n2d_r88.sh` after N1 (user: "can you automatically start fruit-to-fruit on your own"), 2026-11-17 05:02 → 10:34, attempt 1, exit 0, 0 tracebacks, commit 2c9b75f (env revision 6-R88, same code as tag env6-R88). Same command and flags as R70. Low level `lowlevel_v4d_lambda0.0_seed0_selected` (R90). Folder `env6-R88/eval_v6_direct/` (`eval_curves_v6_direct.json`, `eval_baselines_partial_v6_direct.json`, `health_per_tree.csv`, `health_alerts.txt` (48 alerts), `health_moveit_per_arm.csv`, `pose_usage_v6_direct.csv`), option logs `env6-R88/option_logs/v6/direct/rules_v6d/`. Comparison with R70 paired by tree (same 30 trees; the 6-R61 random arm is the attempt-2 run kept in its curves file).

**Statistics.** Fruit/h = picks × 3600 / (tree time + 30 s), ratio of sums over trees, until done (the evaluator's matched-tuning `cap_nominal` differs from it by ≤ 6 fruit/h, easiest only; its sweep table is in the job log). 95% percentile bootstrap over trees, 20,000 resamples (scripts `env6-R88/analysis/v2_compare.py direct`, `carry_time.py direct`, outputs `*_direct.txt` beside them).

| rule | fruit/h 6-R88 | 6-R61 (R70) | 6-R88 − 6-R61 | − nearest, 6-R88 | − nearest, 6-R61 | picks (6-R61) | time per tree |
|---|---|---|---|---|---|---|---|
| quickest | **206.6** | 213.8 | −7.2 (−23.7 to +9.7) | +2.7 (−6.3 to +11.7) | +2.2 | 159 (189) | 62.3 (76.1) s |
| nearest-first | 203.9 | 211.6 | −7.7 (−25.2 to +9.5) | — | — | 161 (191) | 64.7 (78.3) s |
| tsp | 203.6 | 218.8 | −15.1 (−26.9 to −3.7) | −0.3 (−9.7 to +9.3) | +7.2 | 161 (192) | 64.9 (75.3) s |
| lam0.5 | 202.1 | 216.9 | −14.8 (−30.0 to +1.5) | −1.8 (−12.1 to +8.7) | +5.4 | 162 (188) | 66.2 (74.0) s |
| lam1.0 | 201.8 | 222.7 | **−20.9 (−34.5 to −8.2)** | −2.1 (−10.9 to +6.9) | +11.1 | 162 (187) | 66.3 (70.8) s |
| keystone | 199.2 | 210.8 | −11.6 (−32.2 to +5.8) | −4.7 (−17.1 to +6.9) | −0.8 | 160 (191) | 66.4 (78.7) s |
| easiest | 189.8 | 188.1 | +1.7 (−31.1 to +35.1) | −14.2 (−37.7 to +4.5) | −23.5 | 161 (182) | 71.8 (86.1) s |
| random | 187.8 | 193.4 | −5.6 (−20.7 to +9.5) | **−16.1 (−29.3 to −4.0)** | −18.2 | 157 (190) | 70.3 (87.9) s |

Reachable fruit (census, all rules): 190 vs 221 on the 30 trees (−14%, as R90). Share of reachable fruit picked 83–85% (6-R61 81–87%). Best rule vs best rule (quickest vs lam1.0): −16.1 (−30.0 to −2.8). Evaluator sweep τ 0–180 s (matched tuning): only random is significantly below nearest-first, at every τ; no rule is significantly above it at any τ. Leaving rules: "slower" (m = 1) changes nothing for the best rules (+0.0) and rescues easiest (+5.2) and keystone (+3.6), as R75; no_fresh − until done for nearest −5.2 (−10.1 to −1.4) → demo leave rule 'never'. Trainer settings printed: ρ_direct 207.3 fruit/h (quickest), time cap 213 s.

**Stuck-arm sensitivity.** Trees with ≥ 3 failed escapes, gave-up retries or failed deliveries under any rule: 9017 and 9025 (both under easiest / keystone). Without them (n = 28), rule − nearest: quickest +3.6, keystone +2.5, tsp −0.9, lam0.5 −3.2, lam1.0 −4.6, easiest −6.0 (all n.s.), **random −13.3 (−25.2 to −2.6)**.

**Carry-down cost (R85; the measurement promised in R89 / R90).** Per successful pick, from the option logs (`ll_retreat_s` = post-grasp retreat + validated descent in 6-R88, retreat alone in 6-R61):

| | 6-R88 | 6-R61 |
|---|---|---|
| retreat (+ descent), mean / median | 1.01 / 1.05 s | 0.50 / 0.49 s |
| 10th / 90th percentile | 0.42 / 1.53 s | 0.29 / 0.73 s |
| carry to the basket (nothing below: plan + motion), mean per pick | 0.07 s | 0 |
| release-side time per pick | **1.08 s** | 0.51 s |

**+0.57 s per pick**, 2.5 times below the 1.4 s estimate (R85: 12 cm/s from V2's retreats); on 5.4 picks per tree that is ≈ 3 s of a 65 s tree, **≈ −3% fruit/h (≈ −6 fruit/h at τ 30 s)**, not the −7.7% estimated. Same in every rule (0.98–1.04 s).

**Releases.** 1,283 releases: 1,268 in place (net, apron, basket footprint) and 15 carried to the basket (0 failed); carry-down attempted on 907 (71%), both descents blocked on 71; **307 in-place releases (24%) from above 30 cm** (R89 31%, R90 23%).

**Health (6-R88 vs 6-R61, all 8 rules).** Failed escapes to park 14 vs 59 (all 14 under easiest and keystone, on trees 9017 and 9025); MoveIt start rejections 187 vs 524 (per-rule rate 0.4–4.7% except easiest 17.1% and keystone 18.9%); retries given up 47 vs 142; **end-stow failures 4 of 240 trees = 1.7%** (6-R61 11 = 4.6%; R61 rule < 5%: PASS). Census-deadlocked fruit 88 vs 32 (the gripper-aware census, R88).

**Reading.**
1. **Fruit-to-fruit throughput is about where it was, despite one fruit fewer per tree.** nearest-first −7.7 (n.s.): 16% fewer picks, but trees take 17% less time. The fruit lost are the hard ones (per pick under nearest: approach planning 2.5 vs 2.8 s, approach motion 2.2 vs 2.6 s), and the cleaner runs waste less time.
2. **lam1.0's lead does not survive** (−2.1 vs nearest; 6-R61 +11.1, n.s. even then). It failed to replicate in V2h (R78) too. So under full knowledge **no order rule beats nearest-first in either cycle**; the order effect is only that a bad order (random) costs ≈ 13–16 fruit/h, which replicates for the third time (R70, R78, R91). The "best rule vs best rule" figure therefore drops 16 fruit/h, mostly lam1.0 losing a lead that was noise or an artefact of the gripper-blind checks; which one cannot be told apart from these runs.
3. **The carry-down is cheap:** +0.57 s per pick, ≈ −3% fruit/h. The strict 30 cm rule costs less than estimated; S1 (run without the carry-down) is still the clean measurement of it, and would now be expected to show ≈ +6 fruit/h.
4. **24% of releases still exceed 30 cm**: the open export-quality issue (R89; RW, other descent paths).
5. The cycle comparison (fruit to fruit vs basket) waits for V1 (`rules_v6`, running).


## R90. [basket] + [direct] [full knowledge] N1 in 6-R88: both pose selectors retrained; about 5% fewer fruit per hour than in 6-R61, through fewer reachable fruit, not slower picks (2026-11-17)

**Setting.** **N1** (= L1 in 6-R88: training the pose selectors, 5,000 primitives, seed 0) · 6-R88 · **[full knowledge]** · **[basket]** (`lowlevel_v4`) and **[direct]** (`lowlevel_v4d`, carry-down ON) · order: nearest-first · leaving: until done · evaluated on the 30 validation trees · τ 30 s. Paired with 6-R61's R63 / R65.

**Status: VALID** (validation trees 9000–9029). Chain `env6-R88/supervise/chain_n1_r88.sh` (gated on the N0s PASS, R89): `train_ll4_s0` = `run_fulltree_diagnostic.py --seeds 0` (2026-11-16 14:40 → 21:44) and `train_ll4d_s0` = `--direct --seeds 0` (21:46 → 2026-11-17 05:00), both under `scripts/supervise.sh`, attempt 1, exit 0, 0 tracebacks; commits 3dc02f5 / 2c9b75f (plan-only commits after tag env6-R88; no code change). 5,000 primitives each, then the R58 selection (best save vs end of training, higher validation fruit/h kept as `_selected`). Same recipe and flags as R63 / R65. Files: `env6-R88/results_lowlevel_v4[d].{json,csv}`, `lowlevel_v4[d]_lambda0.0_seed0_selected{.zip,_meta.json}`, `tb_lowlevel_v4[d]/`.

**Statistics.** Fruit/h = mean picks × 3600 / (mean time per tree + 30 s), greedy policy, ρ frozen at the training value. Differences are paired by tree against R63 / R65 (same 30 trees, identical layouts checked), 95% percentile bootstrap over trees (20,000 resamples).

| | [basket] 6-R88 | [basket] 6-R61 (R63) | [direct] 6-R88 | [direct] 6-R61 (R65) |
|---|---|---|---|---|
| fruit/h (95% CI) | **162.1** (152.5–171.0) | 170.2 | **180.9** (169.3–191.9) | 189.6 |
| 6-R88 − 6-R61, paired | **−8.1 (−12.5 to −4.0)** | | **−8.7 (−16.5 to −0.8)** | |
| picks (30 trees) | 173 | 185 | 178 | 194 |
| reachable fruit per tree | 6.33 | 7.37 | 6.33 | 7.37 |
| share of reachable picked | 82.6% | 83.3% | 84.2% | 87.3% |
| time per tree (paired diff) | 98.1 s (−2.3, −9.6 to +4.4) | 100.4 s | 88.1 s (−4.7, −11.2 to +1.6) | 92.8 s |
| pose success / plan success | 71.5% / 99.4% | 75.2% / 95.9% | 76.4% / 99.4% | 77.0% / 96.0% |
| selected model | early save (162.1; final 161.8) | final | final (180.9; early 178.5) | early save |
| ρ learned (fruit/h) | 157.4 | 158.0 | 165.0 | 185.9 |

**Session counters (training + evaluation, ≈ 290–300 trees each).** Basket: MoveIt start rejections 85 (6-R61 277), retry gave up 21 (77), failed deliveries 11 (14). Fruit to fruit: escapes to park failed 65 of 1,065 = 6.1% (6-R61 120 of 1,154 = 10.4%), end stow failed 7 (7), start rejections 378 (431). Census-deadlocked fruit 91 / 95 (6-R61 47 / 42). Releases (fruit to fruit, R85): 1,634 = 1,293 on the net, 249 on the apron, 61 over the basket, 31 carried to the basket (1 failed); carry-down attempted 1,109 times (68%), both descents blocked 113; **374 in-place releases (23%) dropped from above 30 cm** (smoke R89: 31%).

**Reading.**
1. **The loss is in what can be reached, not in how fast it is picked.** Each tree has one fruit fewer that the census accepts (−14%); the share of reachable fruit picked and the time per pick barely move, and time per tree falls slightly with fewer fruit. R86 measured ≈ 3% for the stepped net within 6-R88, so most of the rest is most likely the census now seeing the gripper (R88: goals where it hits the arm or a neighbouring fruit are refused); this split is an inference, not measured.
2. **The carry-down's cost is not visible at this level:** fruit to fruit's time per tree fell (−4.7 s, n.s.) despite descents on 68% of releases. The per-pick cost is measured in V2 from the option logs.
3. **Cleaner runs:** plan success 99% in both cycles (refused goals no longer reach the planner), basket start rejections down by two thirds, fruit-to-fruit escape failures down from 10.4% to 6.1% (not 0 as in the smoke, R89: the stuck-arm pattern is reduced, not gone).
4. **Training adds little, as in 6-R61:** basket's early save ties the final model; under fruit to fruit the final model is slightly better this time (+2.4) where in 6-R61 the early one was (+13.7, R65). Whether the selector beats a heuristic or random is answered at the system level (V1 / V2 against R77 / R78's shortest-move rule).
5. **For the export aim:** 23% of fruit-to-fruit releases still exceed 30 cm (open issue from R89; S1 and RW in ROBUSTNESS_PLAN).


## R89. [basket] + [direct] [full knowledge] N0s in 6-R88: the gripper-aware checks end the stuck-arm pattern; a third of fruit-to-fruit releases still exceed 30 cm (2026-11-16)

**Setting.** **N0s** (smoke tests of revision 6-R88: 300 training primitives + 3 trees each) · 6-R88 · **[full knowledge]** · **[basket]** and **[direct]** (carry-down ON) · order: nearest-first · pose choice: the selector being trained · judged by the pre-set N0 rule (escapes, stows, tracebacks), not by fruit/h.

**Status: VALID** (smoke; environment test). Chain `env6-R88/supervise/chain_n0s.sh` on the user's go ("go ahead"): `net_envnet` (R86), then `smoke_ll4_r88` (`--smoke`, 13:38 → 14:06) and `smoke_ll4d_r88` (`--direct --smoke`, 14:07 → 14:37), both attempt 1, exit 0, 0 tracebacks; code 4d0f958 (tag env6-R88). Pre-set N0 rule (`check_n0.py`): **PASS**. The gated N1 chain (`chain_n1_r88.sh`) passed G1–G4 and started `train_ll4_s0` at 14:40.

| | basket 6-R88 | fruit to fruit 6-R88 | fruit to fruit 6-R85 (R87) | 6-R79 (R83) | 6-R61 (R61) |
|---|---|---|---|---|---|
| escapes ok / failed | — | **71 / 0** | 60 / 38 (38.8%) | 66 / 12 (15.4%) | 75 / 6 (7.4%) |
| end stow failed | 0 / 24 | **0 / 25** | 4 / 23 | 0 / 24 | 0 / 23 |
| arm vs its own gripper at rejected starts (MoveIt) | 0 | **0** | ≈ 340 | ≈ 20 | ≈ 16 |
| census-deadlocked fruit | 17 | 19 | — | 6 / 8 | — |
| START STATE rejected (logged) | 4 | 3 | 10 | — | — |

**Releases (fruit to fruit, R85):** 111 releases: 82 on the net, 24 on the apron, 2 over the basket, 3 carried to the basket (nothing below). The carry-down was attempted on 91: 85 descended (full or half), 6 found both descents blocked. **34 of 108 in-place releases (31%) still dropped more than 30 cm** (half descent or none). The remaining MoveIt contacts at rejected starts are fruit / branches against the forearm or gripper (≈ 10 per smoke).

**Reading.**
1. **R87's diagnosis is confirmed in a real run:** once the checks see the gripper, the folding descents are refused and the arm no longer ends against its own gripper; escapes and stows no longer fail.
2. **The strict 30 cm rule is met for about two thirds of fruit-to-fruit releases**, not all of them: in a third the full descent was refused (the gripper would hit fruit, wood or the arm on the way down). The user's export-quality aim makes this the open issue for the release design ("release on the way", RW, or a different descent path could raise it).
3. **The census is stricter:** more fruit are deadlocked by neighbours (the gripper envelope now counts), in line with R86's −3% reachable fruit.
4. **The carry-down's time cost is not measured here** (the low-level smoke records no per-pick timing); it comes from the 6-R88 V2 rules run, whose option logs record the retreat + descent time per pick (estimate: ≈ 1.4 s per pick, −17 fruit/h, R85).


## R86. [basket] + [direct] [full knowledge] The stepped net in 6-R88: 3% of reachable fruit, no plan cost, no conflict with the shoulder (2026-11-16)

**Setting.** Stepped-net check (offline simulator: census + plan-only, no harvesting) · 6-R88 · **[full knowledge]** · **[basket]** + **[direct]** (shared census) · evaluates reachable fruit and plan success with the stepped net vs a bare desk.

**Status: VALID** (measurement in the current revision 6-R88). Run `net_envnet` = `measure_net_floor.py --env-net` under `scripts/supervise.sh` (chain N0s, launched by agri-ws-17 on the user's go), 2026-11-16 13:04 → 13:37, attempt 1, 0 tracebacks, commit 4d0f958, `env6-R88/net_floor_study_envnet.json`, log `supervise/net_envnet/`. It follows R76 (single net, 6-R61) for the design actually adopted: the main net (real top 0.20 m, MoveIt 0.25) plus the low apron (real top 0.05 m, MoveIt 0.10; R85). And it is the first net measurement whose census sees the gripper (R88).

**User decision (2026-11-16): keep the 6-R88 net as it is** ("lets go with 1 if its just 3%"); the 3% of reachable fruit is recorded as the cost of a catching surface in front of the robot.

**Method** (as R76): the same 30 validation trees; for each tree, a bare desk vs the environment's own stepped net; fresh census; plan-only of every reachable fruit's first feasible pose; lowest arm centre-line point over the net area and over the apron strip (y 0.10–0.25).

| | bare desk | stepped net | paired |
|---|---|---|---|
| reachable fruit | 197 | 191 | **−6 = −3.0%** (7 lost, 1 gained; per tree −2 to +1) |
| plan-only success | 88 / 197 = 44.7% | 84 / 191 = 44.0% | −0.7 points (95% −9.2 to +7.2) |
| home pose valid | 30 / 30 trees | 30 / 30 trees | — |
| lowest arm point over the net area (successful plans) | 0.089 m (5th percentile 0.163) | 0.313 m (0.351) | the arm stays above the net |
| lowest arm point over the apron strip | 0.133 m | 0.163 m (= the shoulder knuckle) | — |
| MoveIt contacts with `catch_net*` (all logs) | — | 0 | — |

(Absolute reachability is lower than R76's 221 because 6-R88's census sees the gripper and rejects gripper-in-arm and gripper-in-fruit goals. The paired difference is what counts.)

**Where the 7 lost fruit are:** all over the MAIN net (y 0.40–0.81 m, z 0.41–0.64 m); none over the apron. At those heights the gripper is well above the net. The cause is the elbow. With the gripper in the census, these fruit keep only elbow-down IK solutions, which fold the elbow to 0.09–0.13 m over the net area, and the net box removes them. Sign test, 7 lost vs 1 gained: p ≈ 0.07, so it is probably mostly real. The census tries two IK seeds, so an elbow-up solution may exist for some of them: 3% is an upper bound for the real robot.

**Pre-set rules.**
- **R85's apron-notch fallback:** NOT triggered (home and park valid on every tree, no MoveIt contact with the apron; the shoulder knuckle's centre-line over the apron stays at 0.163 m).
- **R76's height rule** (the highest net costing < 2% of reachable fruit and < 2 points of plan success): **3.0% fails it as written.** No practical height meets it, though: the conflicting elbow points are at 0.09–0.13 m, so only a net almost on the desk would recover these fruit. That would break the user's 30 cm drop rule (R85) by far more, and a smaller planning margin does not help (the elbow is 10+ cm below the box top). R76's zero cost was an artefact of the gripper-blind census (R87/R88).

**Reading.** The stepped net costs about 3% of reachable fruit (0.2 per tree), all through elbow-down approaches over the main net; it costs nothing in planning, and the apron is free. Recommendation: keep the net as defined in 6-R88, and report the 3% as the price of a catching surface in front of the robot. The rule's 2% bar cannot be met by any net that satisfies the 30 cm drop rule. **Confirmed by the user, 2026-11-16** (decision recorded in the other session, plan commits 9a0980f / 52f5b93): the net stays as defined in 6-R88, and the 3% is reported.

---
---

# PART A1. INTERMEDIATE REVISIONS 6-R79 and 6-R85 (2026-11-15 → 2026-11-16): offline geometry and smokes

**Each entry names its revision.** 6-R79 added the catch net, 6-R85 the release rule and the stepped net. Neither produced a training or evaluation result; their smokes (R83, R87) found the problems fixed in 6-R85 and 6-R88. The geometry entries (R80 camera, R82 release, R84 apron) stand unchanged in 6-R88: none of them uses the state-validity check that R88 fixed (R80 and R84 are pure geometry; R82 uses the workspace and corridor tests). The smokes are superseded by the 6-R88 smokes. Newest first.

## R87. [basket] + [direct] [full knowledge] N0r in 6-R85: the carry-down folds the arm onto its own gripper; the fruit-to-fruit smoke fails; the state-validity check most likely ignores the gripper (2026-11-15)

**Status: VALID** (smoke; environment test, not a result to quote). **Environment 6-R85** (R85 release rule + stepped net). Chain `env6-R85/supervise/chain_n0r.sh` on the user's go ("yes go ahead"): `net_envnet` (R86 stepped-net check) **failed** on a script bug (16:28 → 16:35, exit 1: `measure_net_floor.py` builds its env with a pose selector that 6-R85 does not have yet; the other session fixes it, R86 runs later); `smoke_ll4_r85` (`--smoke`, 16:36 → 17:04) and `smoke_ll4d_r85` (`--direct --smoke`, 17:05 → 17:32), both attempt 1, exit 0, 0 tracebacks, 23 trees each; code 77cbbc8 (tag env6-R85). N1 (`chain_n1c_r85.sh`, gated) stopped at gate G2 and launched nothing.

| | basket `smoke_ll4_r85` | fruit to fruit `smoke_ll4d_r85` | fruit to fruit 6-R79 (R83) / 6-R61 (R61) |
|---|---|---|---|
| pre-set N0 rule | PASS | **FAIL** | FAIL / PASS |
| escapes ok / failed | — | 60 / **38 = 38.8%** (many trees) | 15.4% (one tree) / 7.4% |
| end stow failed | 0 | **4 of 23 = 17.4%** | 0 / 0 |
| releases (R85) | — | 90: on the net 71, on the apron 19, carried to the basket 1; **carried down 67**, descent blocked 5, **still above 30 cm 21** | — |
| plan failures | −10: 4 | −2: 25, −10: 3, instant 30 | |
| MoveIt contacts at rejected starts | gripper vs upper arm ×12 | **upper arm vs gripper ×191, forearm vs gripper ×153**; net / apron **0** | arm–gripper ×22 / ×16 |

Logged start state (new diagnostic): joints [0.256, −1.319, 2.523, −3.906, 1.339, −0.108], i.e. the elbow folded (2.52 rad) and wrist 1 at −3.91 rad, the gripper pressed back against the arm.

**Reading.**
1. **The carry-down causes it.** Three quarters of fruit-to-fruit releases now end with a straight tool0 descent (up to ~25 cm); with the orientation held, the wrist folds and the gripper ends against the forearm / upper arm. From there MoveIt finds the start state in collision, so escapes to park and end-of-tree stows fail, tree after tree.
2. **Why the descent's check let it through (most likely; not yet verified live).** Every descent waypoint passed `_goal_config_valid`, which calls `/check_state_validity` with a RobotState holding only the joint names and positions (no attached objects, is_diff false). The gripper is an `AttachedCollisionObject` on tool0 (`cluster_orange_approach_env.py`), so the check is most likely blind to it, while the planner (which uses the current scene with the gripper attached) is not. The same function validates the census's IK goals and the retreat back-out in both cycles, so this blind spot probably also explains the long-standing arm-vs-gripper stuck pattern (R83: present in 6-R61 and V2). The catch net and its apron are not involved (0 contacts).
**Code check (the other session, 2026-11-16; confirmed against MoveIt's source).** `_goal_config_valid` fills only `req.robot_state.joint_state`; with is_diff false, `/check_state_validity` first clears the scene's attached bodies and adds only those in the message, so the attached gripper box is dropped. Every caller is blind to the gripper, both **arm vs gripper** (self-collision) and **gripper vs world** (fruit, wood, net, apron, basket): the census IK-goal check, the deposit IK, the retrace / back-out waypoints, the stand-off, `pose_rules.goal_distance` and the planner benchmark. Planned motions are not affected (MoveGroup uses the full scene), which is why a "validated" descent or retrace can end in a start the planner rejects. The minimal fix is `req.robot_state.is_diff = True` (keep the scene's attached gripper, override the joints), to be confirmed live first (`/check_state_validity` on the logged −10 joints, is_diff false vs true). It applies to all earlier environments too: R76's census-based gripper-vs-net cost is unmeasured (its plan-only part stands), and the env-v6 6-R61 results (V1, V2, …) were measured with these permissive masks (failed goals then show up as plan failures).

3. **What it means.** The R85 carry-down as built is not usable. Fixing the check (include the attached gripper, e.g. is_diff true) changes which poses the census accepts and how the retreat behaves in both cycles: an environment change and the user's decision. N1 and the stepped-net check (R86) wait.


## R84. [basket] + [direct] [full knowledge] Closing the net's near gap: only a LOW apron near the robot is feasible (offline posture check, 2026-11-15)

**Status: VALID** (offline geometry on logged postures; nothing re-run). It follows R82, which found that 23–26% of fruit-to-fruit releases land outside the catch net (R79), all at y < 0.25 m, between the robot and the net's near edge. That is an oversight in R76/R79: the footprint was sized from where the elbow dips (R73), not from where fruit fall.

**Method.** The UR5e centre-line skeleton (`vision_model.ur5e_skeleton`, base to tool0), sampled along every link, with a 6 cm tube radius, for 9,377 logged postures at the start of attempts (6-R61 option logs: V1, V2, V2c, both cycles; planned WITHOUT a net). For each candidate box, the share of postures with any arm point inside.

| candidate net region (x −0.75 to 0.75 m) | MoveIt top | postures intersecting |
|---|---|---|
| current net, y 0.25–1.25 m (R79) | 0.25 m | 15.2% (R76: the planner finds alternatives at no measurable cost) |
| near strip y 0.10–0.25 m | 0.25 / 0.15 / 0.10 / 0.05 m | 91.2% / 82.3% / **3.2%** / 1.2% |
| near strip y 0.15–0.25 m | 0.25 / 0.15 / 0.10 / 0.05 m | 80.2% / 74.0% / 3.0% / 1.2% |
| near strip y 0.20–0.25 m | 0.25 / 0.15 / 0.10 / 0.05 m | 21.2% / 12.1% / 2.9% / 1.2% |

**Reading.**
1. **The near gap cannot be closed at the main net's height.** At 0.15–0.25 m, 74–91% of postures intersect it: the robot's own shoulder knuckle (z 0.163 m) and the root of the upper arm sweep through it in almost every posture.
2. **A low apron is feasible.** With its MoveIt top at 0.10 m (real top about 0.05 m, same 5 cm margin), it touches only 3% of postures, fewer than the main net (15%), which R76 found costs nothing. The feasible design is **stepped**: the main net as now (y ≥ 0.25, real top 0.20 m), plus an apron from y 0.10 to 0.25 m. Per R82, y 0.10 leaves about 2.6% of releases off the net. Fruit released over the apron fall about 15 cm further.
3. **Not adopted.** It must be designed together with the user's new request to lower fruit before release (R82; the gripper then works close to the net, in this region), and checked in the simulator first (R76 method: census + plan-only, about 1.5 h; `measure_net_floor.py` to be extended to stepped boxes and release points). Any change lands in 6-R79 before N1. The N0 smokes, which use the current net, are plumbing only.

## R83. [basket] + [direct] [full knowledge] N0: the smokes with the catch net; the fruit-to-fruit smoke fails its pre-set rule through one stuck-arm tree (2026-11-15)

**Status: VALID** (smoke; tests whether the environment runs, not a result to quote). Runs `smoke_ll4_r79` (`run_fulltree_diagnostic.py --smoke`, 14:46 → 15:13) and `smoke_ll4d_r79` (`--direct --smoke`, 15:14 → 15:42), launched by `env6-R79/supervise/chain_n0_smokes.sh` on the user's go ("yes to the smoke run"), same flags as the 6-R59 / 6-R61 smokes; code 3917821 (6-R79 + R81), both attempt 1, exit 0, 0 tracebacks, 24 trees each (300 primitives + 3 evaluation trees). Pre-set N0 rule (`check_n0.py`, as R61's acceptance): both finished, no traceback; fruit to fruit escape failures < 10% of escapes and end-stow failures < 5% of trees.

| | basket `smoke_ll4_r79` | fruit to fruit `smoke_ll4d_r79` | fruit to fruit 6-R61 smoke (R61, for comparison) |
|---|---|---|---|
| finished / tracebacks | yes / 0 | yes / 0 | yes / 0 |
| escapes ok / failed | — | 66 / **12 = 15.4%** (rule < 10%: **FAIL**) | 75 / 6 = 7.4% |
| end stow failed | — | 0 of 24 | 0 of 23 |
| retreat failed / skipped | 5 / 6 | 8 / 6 | 5 / 7 |
| carries ok / failed | 97 / 1 (recovery failed 1) | — (106 released) | — |
| MoveIt 'start state in collision' (code −10) | **8** | 0 | 0 (none in either 6-R59 / 6-R61 smoke) |

**The two problems are each one tree.**
- **Fruit to fruit:** all 12 failed escapes are one consecutive burst (job.log lines 269–426, about 30 s): the arm stayed 0.6–0.7 rad away from where its recorded approach path ended, so every retrace was rejected at once (MoveIt −4) and the move to park failed too; the other 23 trees had no failed escape. Without that tree: 0 / 66.
- **Basket:** one carry to the basket failed and the arm stopped 1.7 rad from its approach path ("too far from the approach path -> no retrace"), stayed at the pick pose, and the next 15 plans failed instantly, 8 of them because MoveIt found the START state in collision (code −10).

**Cause: the known stuck-arm pattern, not the net** (checked 2026-11-15 by the other session and confirmed here). MoveIt's logs (`moveit_1.log`) name the two bodies of every start state found in collision; `catch_net` appears 0 times in either smoke. Basket: forearm_link vs the arm's own gripper ×37, upper_arm_link vs gripper ×4, a feeder branch ×1, i.e. the arm folded onto its gripper after the failed carry. Fruit to fruit: a fruit (col_orange_4) vs upper_arm_link ×57, upper arm vs gripper ×21, i.e. the arm resting against a fruit in the canopy. The same contacts occur before the net: 6-R61's fruit-to-fruit smoke col_orange_4 vs upper_arm_link ×35, upper arm vs gripper ×16; the other session counts 190 such starts in 6-R61's train_ll4d_s0 and 277 in V2. So these stuck starts are not new in 6-R79; only the −10 label in the counters is new here, presumably from where the retry / recovery path classified them this time (to be checked before calling it new). The fruit-to-fruit failures match V2's stuck trees (R70: 56 of 59 escape failures on 3 trees); with 24 smoke trees one stuck tree decides the rule.

**Consequence.** By the pre-set rule N0 FAILS, and N1 stays paused (it was already paused for the release design, R82). Next (proposal to the user): log the joint state and the colliding objects whenever a start state is rejected, then re-run the smokes together with the release-design change, which needs new smokes anyway.


## R82. [basket] + [direct] [full knowledge] Releasing the fruit: fall path, net misses, drop height, and whether stems need geometry (2026-11-15)

**Status: VALID** (geometry only, no simulator; 6-R79 net geometry; tree generator as in the env; leaves not counted as obstacles to a falling fruit). User questions (2026-11-15): "my understanding is that it already needs to [back out] to drop the fruit on the net"; basket: "the arm should lower close to the basket before dropping so as to avoid bruising"; stems: "their peduncles technically arent modelled, should we model them?". Script `offline_checks/drop_and_stem_check.py` (pre-set rules in its docstring, agreed with the user before running), 60 s, `experiment_results/env6-R79/drop_and_stem_check.json`.

**What the simulator does now.** Fruit to fruit: after the 6 cm validated retreat the gripper opens inside the canopy (`_after_pick`, release_in_place) and the fruit counts as landed in the net; nothing checks its fall. Basket: the fruit is released at the fixed deposit pose (tool0 at z 0.45 m). Fruit are static spheres in Gazebo and spheres in MoveIt; the stem (pedicel, 1–5 cm) is only a number (hang distance; brush threshold), with no geometry.

**Method.** Every usable (fruit, pose) pair (workspace + clear corridor, the env's own tests), weighted by how often nearest-first used each pose index (V1 / V2 pose usage). Fall: release point = fruit centre − 6 cm along the approach; the fruit (radius 3.25 cm) falls straight down to the net's real top (0.20 m). Blocked = it meets wood or a fruit still on the tree (random pick order; bounds: wood only / all fruit present) or the release point is outside the net footprint (x −0.75..0.75, y 0.25..1.25 m). Stems: a 2 mm-radius vertical segment from each fruit's top to its branch; a pose cuts it if the gripper envelope (the env's boxes) including the straight approach from the 15 cm stand-off comes within 2 mm.

| | validation trees 9000–9029 (163 fruit, 674 releases) | trees 0–149 (759 fruit, 3,157 releases) |
|---|---|---|
| fall blocked by wood / by a fruit still on the tree | 0.0% / 0.0% | 0.1% / 0.2% (all fruit present: 0.2%) |
| **release outside the net** | **23.3%** | **26.4%** (all at y < 0.25 m, between the robot and the net) |
| drop height, fruit bottom → net top | median 37 cm (10–90%: 19–54 cm) | median 36 cm (21–53 cm) |
| stems cut, basket / fruit to fruit (pose-use weighted) | 0.8% / 0.9% | 0.8% / 0.6% |
| … of which the target's own stem | 0.0% | 0.0% |

Net misses vs the net's near edge (trees 0–149): edge at y 0.25 m (now) 26.4%, 0.20 m 13.3%, 0.15 m 6.0%, **0.10 m 2.6%**, 0.05 m 0.8%, 0.00 m 0.1%. The missing releases are 0.15–0.6 m from the base (median 0.28 m): fruit on the robot-facing side, released 6 cm further toward the robot.

**Basket.** Deposit tool0 at z 0.45 m, gripper pointing down; the env grasps with the fruit centre GRIPPER_LEN + radius + GRASP_INSET = 0.197 m beyond the flange (`_get_candidate_pose`), so the held fruit's bottom is ≈ 22 cm above the desk, ≈ 2 cm above the rim (rim 0.20 m): a ≈ 22 cm drop onto the empty basket floor, less as it fills. **Correction (2026-11-15):** this paragraph first said 29 cm / 9 cm, from a sign error in the script's basket line (centre = flange − length − inset + radius instead of − radius); the fall and stem numbers are unaffected.

**Pre-set rules and readings.**
1. **Fall rule (≥ 10% blocked or missing) → TRIGGERED, by net misses alone.** The fall path itself is clear (fruit hang on the outer canopy shell, so the column below them is open; leaves not counted). The fix is the user's choice: (a) extend the net toward the robot (edge at y 0.10 m → 2.6%), which must first be checked against the arm's low postures near the base (R73, R76: the net was kept 25 cm clear of the base); (b) a drop step: move to a point above the net before releasing; (c) a different release (lower the fruit close to the net). Any of them is an environment change for fruit to fruit.
2. **Drop height.** Fruit to fruit drops median 36–37 cm (up to 54 cm) onto the net; the basket ≈ 22 cm onto an empty floor (released ≈ 2 cm above the rim). Both are around or above the ~30 cm guideline found for mandarins onto packing lines (UF/IFAS PHNL 181, R76) and above the user's intent to lower the fruit close before dropping. The bruising risk depends on the catching surface; no threshold is in the model yet.
3. **Stem rule (≥ 5%) → not triggered: stems stay a number.** 0.6–0.9% of the poses used would touch a neighbour's stem; none touch the target's own stem.


## R80. [basket] + [direct] [camera set-up, geometry] V2b: camera mount and park pose re-checked with the corrected arm and the catch net; the camera moves to (−0.985, +0.174, 0.15), +9.9 points of first-look detection (2026-11-15)

**Status: PROVISIONAL** (geometry only, no simulator; arm as capsules on the URDF centre-line; foliage model and detection curve PROVISIONAL as in R16/R18). **Mount ADOPTED in 6-R79: (−0.985, +0.174, 0.15), 30° / −65° (extension below; R81).** **Offline geometry with the 6-R79 net, computed on 6-R61 code** (vision_model unchanged by R79; the net is an extra opaque box in this script only, real top 0.20 m, footprint x −0.75..0.75, y 0.25..1.25). Queue N3 / plan V2b. User request (2026-11-15): "go ahead with this re-check the camera mount and park pose first". Script `offline_checks/camera_park_recheck.py` (commit ff25385; pre-set rule in its docstring, written before any number), run 2026-11-15, 247 s, log + json `experiment_results/env6-R61/v2b_camera_park_recheck.{log,json}` (the env6-R79 folder did not exist yet).

**Method.** Same model as the perception env's look (`_observe`): 9-ray visible share per fruit through leaves, wood, other fruit, the arm (`ur5e_skeleton`, radius ARM_VIEW_RADIUS 0.07 m; real tube 0.054 m as a check) and the net; detection probability from the visible share; usable fruit = some pose in the workspace with a wood-clear corridor (as R32). Env-v6 trees (65 mm fruit), tilt / pan tuned on trees 1000–1039 (253 usable fruit), scored on 0–149 (947 usable). Arm at park (= deposit pose), i.e. the first look in both cycles and every basket look. Candidates: the current mount + 48 positions, radius 0.45 / 0.60 / 0.75 / 0.90 m from the base on bearings 20° in front of, on, 20° and 35° behind the −x axis, at heights 0.07 / 0.25 / 0.45 m; tilt 15–65°, pan −75…+15° in 5° steps. Paired 95% bootstrap over trees (2,000), ratio of sums.

**Pre-set rule.** Adopt a candidate only if (a) ≥ +3.0 points over the current mount with the CI above 0, (b) ≥ 0.20 m from the arm's centre-line at park, home and 4,122 working postures (post-pick postures of the env-v5 direct demonstrations, their approach starts, straight paths to park) and outside the net footprint, (c) median camera–fruit distance ≤ 1.25 × the current mount's (D435i depth error grows ~ d²). A tilt / pan re-tune alone on the same 3-point rule. Park variants report only.

| mount | detected, first look (arm at park) | vs current (95%) | arm clearance | median distance | passes |
|---|---|---|---|---|---|
| **current (−0.57, −0.19, 0.07), 35° / −30°** | 53.6% | — | **0.18 m** | 1.02 m | (clearance fails) |
| **(−0.90, 0.00, 0.07), 30° / −55°** | **60.5%** | **+6.9 (+4.2 to +9.7)** | 0.29 m | 1.11 m | **all → ADOPT under the rule** |
| (−0.75, 0.00, 0.07), 35° / −40° | 59.6% | +6.0 (+3.4 to +8.7) | 0.21 m | 1.01 m | all |
| (−0.90, 0.00, 0.25), 25° / −50° | 58.6% | +5.0 (+2.2 to +7.6) | 0.23 m | 1.03 m | all |
| (−0.60, 0.00, 0.07), 40° / −35° | 57.5% | +3.8 (+1.0 to +6.4) | 0.16 m | 0.93 m | clearance fails |
| (−0.85, −0.31, 0.07), 20° behind | 55.8% | +2.1 (+0.5 to +3.7) | 0.47 m | 1.24 m | gain fails |

Re-tuning tilt / pan at the current position: the tune trees choose the configured 35° / −30° again (+0.0). Higher mounts lose: at 0.45 m the camera looks across the canopy edge and the arm's reach (clearance < 0.2 m for most). Positions 20° in front of the −x axis fail: the arm reaches them, or the tree leaves the field of view. **The winner is at the grid's edge (r 0.90 m); larger radii were not tested.**

**What the arm and the net cost (detected share of usable fruit, test trees):**

| | no arm, no net | no arm, net | arm at park, r 0.054 (real) | arm at park, r 0.07 (sim) | arm at home, r 0.07 |
|---|---|---|---|---|---|
| current mount | 72.1% | 72.1% | 57.1% | 53.6% | 56.5% |
| (−0.90, 0.00, 0.07) | 68.9% | 66.3% | 62.5% | 60.5% | 61.7% |

**Park variants (report only; turning park / deposit changes every full-knowledge result):** park with the shoulder pan turned −30° / −15° / +15° / +30°: current mount 60.3 (+6.6, +5.2 to +8.0) / 57.0 (+3.3) / 50.4 (−3.2) / 49.7% (−3.9); at the new mount +2.2 / +1.0 / +0.1 / −2.2.

**Fruit to fruit, looks after a pick (arm in the canopy, 120 post-pick postures × 25 test trees):** current 71.2% without the arm → 51.4% with it (10th pct 35.7%); new mount 65.0% → 51.0% (35.3%). The in-canopy looks are equally blocked from both mounts.

**Reading.**
1. **The parked arm is the largest single loss at the current mount:** 72.1% → 53.6% (−18.5 points with the simulator's arm radius; −15.0 with the real tube). R49 measured the hidden share of visible fruit (11–16%); in detection terms the cost is larger, because partly hidden fruit are also detected less often.
2. **Moving the camera 33 cm further left, level with the base, recovers +6.9 points** for the first look and every basket look, by leaving the upper arm's shadow. It sees the canopy at a flatter angle (−3.2 points without any arm, −2.6 more from the net), so it is not a better view of the tree, only a less blocked one.
3. **The current mount is too close to the arm** (0.18 m from the centre-line in some working postures; the camera is a MoveIt obstacle in the perception env, so the planner would route around it at a cost). The new mount is 0.29 m away.
4. **Under fruit to fruit the mount does not matter for the looks after each pick** (51.4 vs 51.0%): the arm inside the canopy blocks both views alike. The first look and the final look from park (R45) gain as in basket.
5. **Decision for the user:** the pre-set rule says MOVE. It needs room for the camera 0.90 m to the left of the base centre, level with it (y = 0), 7 cm above the desk top, which may be off the desk edge (tripod). Check on the real rig with the arm at the deposit pose and the live image. If adopted: `config/rig.yaml` + `docs/RIG_SETUP.md` changed before the first 6-R79 perception run (N4 / N5), no extra revision bump (agreed with the other session).

**Extension: the widest view (user, 2026-11-15: "i need the position that is going to give me the most encompassing view").** The first grid's best (r 0.90 m) sat on its edge, so the search was widened (`offline_checks/camera_park_extend.py`, log + json `env6-R61/v2b_camera_park_extend.*`): radius 0.80–1.50 m, bearings 10° in front of to 20° behind the −x axis, heights 0.07 / 0.15 / 0.25 m, 84 positions, same trees, model and tests; the net is an occluder at its REAL top, 0.20 m (not the 0.25 m MoveIt box). **Pre-set rule (before its numbers):** "most encompassing" = the most usable fruit detected at the first look AND ≥ 95% of the usable canopy in frame; same clearance, net and distance tests; the first grid's winner stays unless beaten by ≥ 1.0 point.

| mount | detected, arm at park | vs old mount (95%) | in frame | arm clearance | median distance |
|---|---|---|---|---|---|
| old (−0.57, −0.19, 0.07), 35° / −30° | 53.6% | — | 97% | 0.18 m | 1.02 m |
| first grid's best (−0.90, 0.00, 0.07), 30° / −55° | 60.5% | +6.9 (+4.2 to +9.7) | 97% | 0.29 m | 1.11 m |
| **(−0.985, +0.174, 0.15), 30° / −65°** (r 1.00 m, 10° in front of −x) | **63.5%** | **+9.9 (+6.8 to +12.9)**; vs the first grid's best +3.0 (+1.0 to +4.9) | 98% | 0.30 m | 1.10 m |
| (−1.08, +0.19, 0.15), r 1.10 m | 63.4% | +9.8 | 99% | 0.40 m | 1.17 m |
| (−1.10, 0.00, 0.07), r 1.10 m | 63.4% | +9.7 | 100% | 0.46 m | 1.27 m |
| (−1.00, 0.00, 0.07), r 1.00 m | 63.2% | +9.6 | 99% | 0.37 m | 1.19 m |

Seven positions 0.9–1.2 m out at 7–15 cm height lie within 1 point of the best (a plateau: a few cm of placement error do not matter). Beyond 1.2 m the distance test fails and detection falls. **Pre-set decision: (−0.985, +0.174, 0.15), tilt 30°, pan −65°.**

**The adopted mount in every arm posture** (test trees, old → new, paired): arm at park 53.6 → 63.5% (+9.9, +6.8 to +12.9); arm at home (the first look of each tree, `_hard_reset_to_home`) 56.5 → 63.7% (+7.2, +4.2 to +10.3); arm in the canopy after a fruit-to-fruit pick (120 postures × 25 trees) 51.4 → 56.4% (+5.0, +3.3 to +6.8). With no arm at all the old mount would see more (72.1 vs 65.7%, −6.4): the new spot views the canopy from further round the side, a less complete view of the tree but one the arm blocks much less, and the arm is always somewhere in view. **Adopted in 6-R79 (R81, user approval 2026-11-15).** Note: the first look of each tree is taken with the arm at HOME (not park, as R49 said); both postures are reported here.

---
---

# PART A2. PREVIOUS REVISION: env-v6, revision 6-R61 (2026-11-07 → 2026-11-15)

**Every entry in this part was measured at revision 6-R61, the environment until 2026-11-15.** It differs from the current 6-R79 only by the catch net (R79); R76 measured that the net costs no reachable fruit and no plan success, so these results are the best current evidence, but the final thesis numbers are re-measured in 6-R79. Quote them with their revision. Revision 6-R61: 65 mm fruit, fruit clusters and the gripper envelope, real arm speed, escape back-out, every R57–R61 correction). Results folder `~/agri_ws/experiment_results/env6-R61/`, code tag `env6-R61`. Newest first.

## R78. [direct] [full knowledge] V2h: the fruit-to-fruit rules with the shortest-joint-move pose rule; throughput unchanged vs the learned selector (V2), the order effect replicates, lam1.0's lead does not (2026-11-14)

**Status: VALID** (validation trees, one run). **What is new and what is old:** V2h is a NEW run; **V2 (R70, `eval_v6_direct/`) is untouched and stays the reference for the learned selector.** The ONLY change from V2 is the pose choice: learned `lowlevel_v4d` → shortest joint move (`pose_rules.py`, `--pose-rule shortest`). Same 30 validation trees (9000–9029), same eight rules, same environment revision 6-R61; the code adds only reporting since V2 (per-tree SDs R72, slower rule R75). Run `rules_v6d_poseshortest` = `run_hier_eval_only.py --direct --pose-rule shortest` under `scripts/supervise.sh`, launched by `supervise/chain_v1h_v2h.sh`, 2026-11-13 22:21 → 2026-11-14 04:17, attempt 1, 0 restarts, 0 tracebacks, 0 health alerts, commit 31035e4 (install = source checked at launch), `env6-R61/eval_v6_direct_poseshortest/` (META pose_rule shortest). The trainer settings it prints are flagged NOT FOR TRAINING; those of R70 stay in force. Paired analysis: `TP.paired_bootstrap` (throughput.py, the evaluator's own code), 1,000 resamples over trees, τ 30 s, park-move model fitted per run as the evaluator does. **Noise floor:** the same rule run twice differs by about ± 10 fruit/h on 30 trees (R71/R74); under fruit to fruit, single stuck-arm trees move a rule by 15–20 fruit/h.

**Shortest − learned, the same rule on the same trees (fruit/h, τ 30 s, cap_nominal; until-done in brackets where it differs by more than 3):**

| rule | V2 learned | V2h shortest | shortest − learned (95%) | picks V2 / V2h | time per tree V2 / V2h (s) |
|---|---|---|---|---|---|
| tsp | 218.8 | 222.6 | +3.8 (−9.8 to +16.4) | 192 / 192 | 75.3 / 73.5 |
| lam0.5 | 217.9 | 217.9 | +0.1 (−15.5 to +14.6) | 188 / 191 | 74.0 / 75.2 |
| nearest | 212.4 | 218.9 | +6.6 (−8.2 to +21.6) | 191 / 188 | 78.3 / 73.7 |
| keystone | 210.9 | 215.5 | +4.6 (−13.9 to +18.9) [until done −5.2] | 191 / 184 | 78.7 / 77.4 |
| lam1.0 | 223.9 | 212.8 | −11.2 (−27.2 to +5.9) | 187 / 189 | 70.8 / 77.6 |
| easiest | 194.3 | 208.5 | +14.2 (−14.1 to +40.0) [until done +20.5] | 182 / 181 | 86.1 / 74.1 |
| quickest | 214.2 | 207.3 | −6.9 (−33.6 to +17.8) [until done −15.5] | 189 / 181 | 76.1 / 79.6 |
| random | 193.7 | 195.2 | +1.5 (−16.8 to +19.1) | 190 / 185 | 87.9 / 86.3 |
| **best vs best** | lam1.0 223.9 | tsp 222.6 | **−1.4 (−16.3 to +11.4)** | | |

Mean over the eight rules (until done): −0.5 fruit/h. No interval excludes 0 at any τ 0–180 s.

**Rules within V2h (vs nearest-first 218.9, T* 110 s):** tsp +3.6 (−8.3 to +15.7), lam0.5 −1.0, keystone −3.4, lam1.0 −6.2 (−16.6 to +4.2), easiest −10.4, quickest −11.7, **random −23.8 (−42.2 to −3.7), below 0 at every τ 0–180 s**. Without the four stuck-arm trees of this run (9017, 9025, 9018, 9008): random −18.0 (−32.9 to −1.2).

**Direct − basket under the shortest rule (V2h − V1h, same trees):** nearest +39.1 (+25.4 to +53.9); best vs best (tsp vs lam1.0) +39.4 (+26.6 to +51.4). R70 with the learned selectors: +33.7 / +41.3.

**Health.** Over the 240 tree runs: exec_start_rejected **1,265 (V2: 524)**, retry gave up 354 (142); plan_fail_slow 425 (190), code −4 358 (159), code −2 232 (151); escape ok / failed 149 / **99 = 40%** (133 / 59 = 31%); retreat failed 100 (75); **end-stow failures on 14 of 240 trees = 5.8%** (V2: 11 = 4.6%). The start rejections concentrate on 9017 (397) and 9025 (390), then 9018 (163): 75% on three trees (V2: 9018, 9007, 9002, 77%). MoveIt start-rejection rate per rule: quickest 54%, random 53%, lam1.0 32%, keystone 31% vs 4–21% for those rules in V2. The R61 stow rule (< 5%) was the acceptance test of the escape back-out with the learned selector and passed in V2 (R70); this 5.8% is reported as a property of the shortest rule under fruit to fruit, not a new gate.

**Reading.**
1. **The low level's choice does not change fruit-to-fruit throughput.** Best vs best −1.4 (CI ± 15); no rule moves outside the noise. Together with R67 (pose level) and R77 (basket): under full knowledge, the shortest-joint-move rule is as good as the learned pose selector at the whole-system level, in both cycles.
2. **Why it ties despite worse health:** shortest moves pick the closest joint configuration, which under fruit to fruit (arm already inside the canopy) more often starts in or near contact; start rejections more than double and escapes fail more, but on a few trees (9017, 9025). On the other trees it saves time per move. The two cancel (R67 saw the same at the pose level: shorter moves, more failed plans).
3. **The order effect replicates; the identity of the best rule does not.** Random is worse than nearest in both V2 and V2h (−18.7, −23.8), robust to removing stuck trees. lam1.0 led in V2 (+11.6, n.s.) but trails nearest in V2h (−6.2); tsp leads here (+3.6, n.s.). With swings of 10–15 fruit/h between the two runs, the near-tie among nearest, tsp, lam0.5 and lam1.0 cannot be ranked on 30 trees; the 90 test trees (queue #21) are needed for that.
4. **Fruit to fruit beats basket by about 39 fruit/h (+22%) with either low level** (R70: +34 / +41): the cycle design is still the largest effect measured.
5. **For the thesis:** keep the learned selectors in the hierarchy (they supply the sequencer's per-fruit forecast, R53; L1p tests them under the camera, #13b), and state that under full knowledge a shortest-joint-move heuristic gives the same system throughput.

## R77. [basket] [full knowledge] V1h: the basket rules with the shortest-joint-move pose rule; throughput unchanged vs the learned selector (V1), still no rule beats nearest-first (2026-11-13)

**Status: VALID** (validation trees, one run). **What is new and what is old:** V1h is a NEW run; **V1 (R69, `eval_v6/`) is untouched and stays the reference for the learned selector.** The ONLY change from V1 is the pose choice: learned `lowlevel_v4` → shortest joint move (`--pose-rule shortest`). Same 30 validation trees, same seven rules, same revision 6-R61; reporting-only code changes since V1 (R72, R75). Run `rules_v6_poseshortest` = `run_hier_eval_only.py --pose-rule shortest` under `scripts/supervise.sh`, launched by `supervise/chain_v1h_v2h.sh`, 2026-11-13 16:39 → 22:18, attempt 1, 0 restarts, 0 tracebacks, 0 health alerts, commit 31035e4, `env6-R61/eval_v6_poseshortest/` (META pose_rule shortest). Trainer settings printed NOT FOR TRAINING; R69's stay in force. Analysis as in R78. Noise floor ± 10 fruit/h (R71/R74).

**Shortest − learned, the same rule on the same trees (fruit/h, τ 30 s, cap_nominal):**

| rule | V1 learned | V1h shortest | shortest − learned (95%) | picks V1 / V1h | time per tree V1 / V1h (s) |
|---|---|---|---|---|---|
| lam1.0 | 178.8 | 183.2 | +4.3 (−2.6 to +10.5) | 184 / 185 | 94.7 / 92.5 |
| keystone | 161.9 | 182.8 | **+21.0 (+4.5 to +35.0)** | 174 / 192 | 99.7 / 96.5 |
| nearest | 177.9 | 179.8 | +1.9 (−5.4 to +10.1) | 185 / 190 | 94.8 / 97.1 |
| quickest | 181.5 | 179.2 | −2.3 (−8.7 to +3.2) | 190 / 188 | 95.7 / 96.5 |
| random | 178.3 | 178.5 | +0.3 (−5.0 to +6.0) | 184 / 191 | 93.8 / 98.4 |
| lam0.5 | 180.3 | 178.4 | −1.9 (−10.6 to +7.3) | 187 / 188 | 94.9 / 97.5 |
| easiest | 179.8 | 177.5 | −2.4 (−8.6 to +3.8) | 183 / 186 | 92.5 / 95.9 |
| **best vs best** | quickest 181.5 | lam1.0 183.2 | **+1.7 (−4.1 to +7.1)** | | |

Mean over the seven rules (until done): +2.8 fruit/h (−3.0 to +21.1); without keystone about −0.3. **Keystone:** its V1 deficit came from four stuck-arm trees (9008, 9012, 9014, 9017; R69). Without them, shortest − learned = +4.8 (−0.5 to +9.4), and nearest on the same 26 trees +1.7 (−6.9 to +10.4). So the keystone gain is the stuck-arm trees not recurring, not a better low level for keystone. R75's slower leaving rule rescued +7.8 of the same deficit.

**Rules within V1h (vs nearest-first 179.8, T* 140 s):** lam1.0 +3.4 (−1.4 to +8.6; above 0 only at τ 0–20 s), keystone +3.0, random −1.3, lam0.5 −1.4, quickest −0.6, easiest −2.3, all n.s. at τ 30 s. Same conclusion as R69: under basket, fruit order does not change throughput.

**Health.** 210 tree runs: exec_start_rejected **212 (V1: 540)**, retry gave up 57 (152); plan_fail_slow 68 (187), code −4 52 (152), code −2 35 (156); retreat failed 62 (37). Picks 1,320 vs 1,287. Under basket the arm starts each move from park outside the canopy, so the shortest joint move rarely starts in contact. It makes MoveIt's job easier here, the opposite of fruit to fruit (R78).

**Reading.**
1. **The low level's choice does not change basket throughput** (best vs best +1.7, CI ± 6). This agrees with R67 at the pose level (selector vs shortest +2.2, n.s.).
2. **The R69 conclusion holds with a different low level:** no rule beats nearest-first under basket.
3. Shortest moves make basket runs healthier (start rejections −61%) without a throughput gain: V1h spends a few seconds more per tree on most rules and picks a few more fruit, so fruit/h is unchanged.

## R76. [basket] + [direct] [full knowledge] Catch net: a net up to 25 cm above the desk costs no reachable fruit, and MoveIt keeps the arm above it (2026-11-13)

**Status: VALID** (measurement in simulation; the net itself is not adopted, so there is no environment change and no revision bump). Run `net_floor` = `measure_net_floor.py` under `scripts/supervise.sh`, 2026-11-13 15:5x → 16:35, attempt 1, 0 tracebacks, commit 31035e4, env revision 6-R61, `env6-R61/net_floor_study.json`, log `supervise/net_floor/`. User request (R73 follow-up): "there must be a height where the arm doesn't go below, we need to figure it out."

**Method.** Same 30 validation trees, each built once. For each net height h (0 = no net, 10, 15, 20, 25 cm above the desk top), a solid box from the desk top up to h was added to MoveIt's scene under the canopy (x −0.75 to 0.75 m, y 0.25 to 1.25 m: in front of the robot, clear of its base). Then the reachability census was re-run (fresh, no cache), and every reachable fruit's first feasible pose was planned plan-only (nothing moves), recording success and the lowest point of the arm's centre-line over the net area. The net box was removed after every tree.

| net top | reachable fruit | lost | plan-only success (vs no net, paired over trees, 95%) | lowest arm centre-line over the net (successful plans) | 5th percentile |
|---|---|---|---|---|---|
| none (desk top only) | 221 / 221 | — | 82 / 221 = 37% | 0.103 m | 0.193 m |
| 10 cm | 220 | 1 | 40% (+2.4, −4.4 to +9.4) | 0.202 m (10.2 cm above the net) | 0.240 m |
| 15 cm | 221 | 0 | 38% (+0.9, −5.5 to +7.9) | 0.233 m (8.3 cm above) | 0.297 m |
| 20 cm | 221 | 0 | 36% (−1.4, −9.0 to +6.9) | 0.288 m (8.8 cm above) | 0.356 m |
| 25 cm | 220 | 1 | 35% (−2.6, −8.4 to +3.1) | 0.283 m (3.3 cm above) | 0.382 m |

The two "lost" fruit (9005 at 10 cm, 9013 at 25 cm) are each lost at that one height only and reachable at every higher one: census IK randomness (R8: ± 1 fruit on 2 of 30 trees), not the net.

**Caveat on plan success.** The study plans from the start posture to the first feasible pose's IK goal, without the environment's goal selection (nearest-posture IK, retries). Its absolute success (35–40%, OMPL "no solution" timeouts) is therefore not comparable with real runs (≈ 96%, R63). It is the same procedure at every height, so the paired differences are fair: all are within noise. The lowest-point column describes successful plans only.

**Reading.**
1. **Up to 25 cm, a net costs nothing measurable:** no reachable fruit lost beyond census noise, no change in plan success. The lowest reachable fruit is at 0.38 m, and approaches from below keep the gripper about 8 cm under the fruit (R73), so the gripper only gets close to a net above about 0.30 m (untested).
2. **With the net in its scene, MoveIt keeps the arm above it.** Every planned path's lowest centre-line point was above the net top, by 3.3 cm at 25 cm. The UR5e wrist tubes are about 3.5–4.5 cm in radius, so the arm surface can come down to the net. **Model the net in MoveIt about 5 cm above its real top surface** (sag, mounting tolerance).
3. **Choice (proposed pre-set rule: the highest h that costs < 2% of reachable fruit and < 2 points of plan success): 20 cm** (25 cm's −2.6 points is noise, CI −8.4 to +3.1, but fails the point rule as written). Drop heights with the net top at 20 cm: 0.18–0.80 m, median 0.43 m (fruit 0.38–1.00 m, census); at 25 cm: 0.13–0.75 m, median 0.38 m. The only guideline found is about 30 cm for mandarins onto packing lines (UF/IFAS PHNL 181), so most drops are above it; a drop test on the real net is needed.
4. **Adopting a net is an environment change:** a collision object in MoveIt at net height + 5 cm margin over its footprint, plus a revision bump. Not done; the user decides. 30–35 cm (shorter drops) is untested and would start to cost the lowest fruit.

## R75. [basket] + [direct] [full knowledge] "Leave when slower than the orchard rate": a safety net, not a throughput gain (2026-11-13)

**Status: VALID** (offline re-score of V1/V2 records, R69/R70, and the two online V2c arms, R71; nothing re-run). User: "go ahead, analysing from all angles is good for the study."

**Rule (`throughput.py`, `slower`).** The marginal value theorem as a giving-up time: leave the tree at the first decision (with something still selectable) at which no fruit has been picked for G = m × 3600/ρ seconds. ρ = the same rule's own until-done fruit/h at the same τ, so nothing is tuned. m = 1 is the rule; m = 0.5 (strict), 1.5, 2 and 3 (tolerant) are the sensitivity. At τ 30 s, G ≈ 20 s under basket and 16–19 s under fruit to fruit. Early leaves pay the measured move to park (R52). Script: `python3 -m orange_rl.rescore_leaving <eval_curves>`, output `env6-R61/eval_v6[_direct]/leaving_rescore.json`. From now on, every evaluator report prints it (with the sensitivity and paired against until done); online arm opt-in: `--leave-arms --leave-slower`.

**Results at τ 30 s** (fruit/h; paired vs until done, 95% bootstrap over the 30 trees; "left" = trees left early):

| rule | until done | slower (m = 1) | m = 0.5 (strict) | m = 3 (tolerant) | no_fresh | cap_nominal | oracle bound |
|---|---|---|---|---|---|---|---|
| [basket] nearest-first | 177.8 | 179.1, +1.3 (+0.0 to +3.9), 1 left | +2.2 (+0.0 to +6.7) | +0.0 | +0.7 (−0.4 to +2.6) | +0.0 | +2.8 |
| [basket] quickest (best rule) | 181.4 | 180.9, −0.5 (−1.7 to +0.0), 1 left | +0.1 | +0.0 | +0.0 | +0.1 | +0.1 |
| [basket] lam1.0 | 177.0 | 180.9, +3.9 (+0.0 to +11.8), 1 left | +4.5 | +1.7 | +1.7 | +1.8 | +5.2 |
| [basket] keystone | 161.0 | **168.7, +7.8 (+0.2 to +16.4)**, 4 left | **+10.0 (+0.7 to +20.5)** | +2.1 | **+2.3 (+0.1 to +4.6)** | +0.9 | +10.3 |
| [direct] nearest-first | 211.6 | 214.5, +2.9 (+0.0 to +8.5), 1 left | −1.3 (−8.9 to +7.7), clearance 82% | +0.7 | −1.5 | +0.8 | +4.4 |
| [direct] lam1.0 (best rule) | 222.7 | 222.7, +0.0, 0 left | +0.0 | +0.0 | −0.6 | +1.2 | +1.0 |
| [direct] easiest | 188.1 | 201.9, +13.8 (+0.0 to +30.2), 2 left | +15.7 (−1.4 to +34.3) | +8.7 | +1.8 | +6.3 | +17.0 |
| [direct] tsp | 218.8 | +0.0, 0 left | **−7.0 (−14.6 to −1.2)**, clearance 79% | +0.0 | −1.8 | +0.0 | +0.1 |
| [direct] keystone | 210.8 | +0.0 | −6.1 (−14.7 to +0.0) | +0.0 | −0.5 | +0.1 | +0.5 |
| [direct] V2c online nearest+no_fresh | 211.7 | 218.0, +6.4 (+0.0 to +18.4), 1 left | +5.7 | +3.2 | +0.1 | +3.4 | +8.3 |

(Every rule of both runs is in the JSON files; the rows omitted here behave like their neighbours: +0.0 to +2.5 at m = 1.) Over τ 0–180 s, slower − until done is not significant at any τ for nearest-first or the best rule in either cycle.

**Reading.**
1. **At m = 1 the rule never significantly hurts.** Its worst point is −0.5 (basket quickest), and −2.5 on the online cap107 arm, which already leaves at its cap. Clearance is unchanged in every row: it only leaves after the last pick would have come anyway, or on a stuck tree.
2. **It rescues the rules that get stuck.** Basket keystone +7.8 (the only interval above 0), direct easiest +13.8: it cuts the long tails of failed attempts on the stuck-arm trees (R69, R70). As a safety net on the real robot, it costs nothing in the good cases.
3. **It does not raise the best rule's throughput** (basket quickest −0.5, direct lam1.0 +0.0) at any τ: on these trees the best rules have no slow tail left to cut (oracle bounds +0.1 / +1.0). Under full knowledge, leaving early is not where throughput comes from, matching R69/R70.
4. **Strict is worse than principled.** m = 0.5 (G ≈ 8–10 s) leaves trees with fruit still coming (direct tsp −7.0, clearance 79–82%). m ≥ 1 never does. The theory's threshold (m = 1) is the right side of the trade-off; m = 3 is too lax to catch the stuck tails.
5. **Not used for the demonstrations.** The pre-set DEMO_LEAVE_RULE rule (no_fresh only if above 0) is unchanged and still gives 'never'. A switch to `slower` would need the user's decision and would only matter where rules get stuck.
6. **Camera knowledge is untested.** Unknown fruit and contacts make slow tails likelier there; the camera runs (V3/V4) report this rule automatically, and the switching analysis (camera only) includes it as a candidate leaving rule.

## R74. [basket] + [direct] [full knowledge] Simulator noise floor, and what switching rules per tree could gain (2026-11-13)

**Status: VALID** (offline, from the V1/V2 records; nothing re-run). User questions: "is our std within acceptable bounds?" and whether an adaptive policy that switches by tree difficulty is worth building.

**Noise floor (same rule, same trees, run twice).** V2's restart (R70) ran the random rule twice on trees 9000–9025 (attempt 1, discarded, vs attempt 2, kept: `eval_v6_direct/health_per_tree.csv`, the first 26 'random' rows vs the next 30). As R70 reports: 20 of 26 trees gave identical picks, 166 vs 168 picks in total. The other 6 differed by 1–4 picks (attempt 2 − attempt 1: 9002 +3, 9004 +3, 9007 −4, 9017 +1, 9018 −2, 9021 +1), mostly on trees where the arm got stuck in the canopy. SD of the per-tree difference 1.3 picks (RMS 1.2). On a tree of about 90 s + 30 s travel, one pick is about 30 fruit/h, so a single tree's fruit/h repeats only to about ± 35 fruit/h. Much of the per-tree paired SD between rules (19–51, R72) is therefore simulator noise from stuck-arm events, not rule effects.

**Detectable differences.** For a paired comparison (two-sided 5%, 80% power), the minimum detectable difference ≈ 2.8 × paired SD / √n. With the typical paired SDs of 25–35 fruit/h: 13–18 fruit/h on the 30 validation trees, 7–10 fruit/h on the 90 test trees, and about 5 fruit/h would need about 250–400 trees. The cycle effect (+34 to +41) is detectable now. Rule differences of 4–12 fruit/h are marginal even on the test trees. The single biggest lever on the noise is fewer stuck-arm trees, not more trees.

**Switching rules per tree (full knowledge, τ 30 s; random excluded).**

| | [basket] | [direct] |
|---|---|---|
| best single rule | quickest 181.4 | lam1.0 222.7 |
| hindsight: the best rule on every tree (an upper bound, inflated by the noise above) | 192.1 (+10.7) | 241.1 (+18.4) |
| switch by reachable fruit count at the first look, chosen on 15 trees, scored on the other 15 (2,000 splits) | +1.4 (middle 95% −8.3 to +10.8) | −0.6 (−14.3 to +12.0) |
| switch by how many fruit block others | +0.1 (−16.2 to +8.3) | −1.0 (−15.2 to +13.0) |

**Reading.** Under full knowledge, no tree feature tested predicts which rule wins: a realistic switch gains about 0, and the hindsight bound is mostly noise. The idea is untested under the camera, where tree difficulty (occlusion at the first look) varies most. Test proposed for after V3/V4, from their records: stratify trees by the share of fruit hidden at the first look and check, on held-out trees, whether the best rule or leaving threshold differs by stratum. Pre-set rule: build a switching or conditioned policy only if the cross-validated gain's interval is above 0.

## R73. [direct] [full knowledge] How low the arm goes: the height a catch net must stay below (2026-11-13)

**Status: VALID** for the logged postures; **PROVISIONAL** as a net height (the planned trajectories between postures are not logged). User request: "there must be a height where the arm doesn't go below, we need to figure it out."

**Method.** UR5e forward kinematics through the real link tubes (`vision_model.ur5e_skeleton`, checked against the URDF in R49), sampled along every link, for every logged posture of V2 and V2c (fruit to fruit): 3,058 postures at the start of an attempt, i.e. where the previous fruit was released. Plus 1,710 decision postures and 397 postures where the arm stowed or escaped to park, from the records. z is measured from the robot base = the desk top (RIG_SETUP.md).

**Results** (centre-line of the arm; the tubes add about 4.5–6 cm of radius):
- **The gripper stays high:** tip lowest 0.26 m, 5% below 0.35 m; tool0 (wrist 3) lowest 0.17 m.
- **The elbow sets the limit.** More than 0.3 m from the base axis (over the tree side), 11.4% of postures have some arm point below 0.20 m, 6.7% below 0.15 m and 3.6% below 0.10 m. The lowest is 0.036 m: the upper arm and elbow, 0.4–0.65 m in front of the robot, folded down to reach low fruit from below.
- **The planner allows this:** MoveIt's only floor is the desk top (a ground box at z = 0, `cluster_foliage_env._add_ground_to_scene`), and the tree stands on the desk (RIG_SETUP). With the arm as it plans today, no net height above the desk is guaranteed clear.
- Approximate paths (linear in joint space between consecutive decision postures) give the same lowest point (0.036 m; 1% below 0.12 m).

**Fruit heights** (census, 30 validation trees): reachable fruit 0.38–1.00 m above the desk top (5% below 0.44 m, median 0.63 m).

**Consequence.** A net under the canopy needs a raised virtual floor in MoveIt, at the net height plus a margin, so the elbow is kept above it. That changes the environment (revision bump) and costs some reachability. Proposed measurement, as for the wood margin (R23, `measure_wood_margin.py`): census and plan success with the floor at 0.10, 0.15, 0.20 and 0.25 m, then choose the net height by a pre-set rule (for example the highest floor that costs < 2% of reachable fruit). Drop heights then: with the net at 0.20 m, 0.18–0.80 m (median about 0.43 m). The only drop guideline found is about 30 cm for mandarins onto packing lines, with soft padding (UF/IFAS PHNL 181); padded, raised catch canvases reduce citrus damage. A drop test on the chosen net is needed.

## R72. [basket] + [direct] [full knowledge] Per-tree spread (standard deviations) of the env-v6 results (2026-11-13)

**Status: VALID** (descriptive statistics of R63–R70; same records, nothing re-run). User request: "do we have data on standard deviation of our results? if not, is it not best to add them?"

**What the uncertainties so far meant.** Every interval in R63–R70 is a 95% bootstrap interval over the 30 validation trees: the uncertainty of the headline (fruit/h as the ratio of sums Σ picks / Σ (tree time + 30 s), or a paired difference). The spread of single trees was not reported. Added below: per-tree fruit/h = 3600 · picks_i / (time_i + 30 s), its mean ± SD (ddof 1), the reachable clearance per tree ± SD, and the SD of the per-tree paired difference against nearest-first (this sets the width of the paired intervals: SE ≈ SD / √30). **Spread across training seeds is still unknown:** every learned model so far is one seed (queue #18 gives the second).

**Rules (V1, V2), until done, τ 30 s, 30 validation trees.**

| rule | [basket] fruit/h (ratio) | per tree mean ± SD | clearance ± SD | paired SD vs nearest | [direct] fruit/h (ratio) | per tree mean ± SD | clearance ± SD | paired SD vs nearest |
|---|---|---|---|---|---|---|---|---|
| nearest-first | 177.8 | 175.7 ± 28.3 | 83.9% ± 15.2 | — | 211.6 | 211.9 ± 38.8 | 87.1% ± 13.9 | — |
| quickest | 181.4 | 180.7 ± 22.4 | 86.9% ± 12.7 | 24.3 | 213.8 | 210.8 ± 44.3 | 86.5% ± 18.5 | 21.2 |
| easiest | 179.3 | 178.2 ± 27.4 | 82.7% ± 15.7 | 25.3 | 188.1 | 194.8 ± 56.8 | 82.5% ± 21.9 | 50.9 |
| lam0.5 | 179.7 | 177.8 ± 25.7 | 84.4% ± 15.9 | 23.0 | 216.9 | 215.3 ± 38.9 | 85.3% ± 16.3 | 18.6 |
| lam1.0 | 177.0 | 176.4 ± 32.3 | 83.4% ± 16.4 | 27.9 | 222.7 | 218.2 ± 43.7 | 84.1% ± 16.9 | 36.2 |
| keystone | 161.0 | 163.7 ± 40.9 | 79.2% ± 19.8 | 42.8 | 210.8 | 209.4 ± 33.8 | 86.5% ± 15.2 | 32.7 |
| random | 178.3 | 174.6 ± 28.1 | 82.5% ± 17.0 | 26.4 | 193.4 | 195.4 ± 28.3 | 87.1% ± 13.5 | 46.2 |
| tsp | — | — | — | — | 218.8 | 216.3 ± 30.3 | 87.0% ± 13.9 | 33.4 |

Fruit to fruit − basket, per-tree paired SD: nearest − nearest 32.6; best rule vs best rule (lam1.0 vs quickest) 39.8.

**Pose level (R63–R68), nearest-first unless stated, τ 30 s.**

| arm | [basket] fruit/h | per tree ± SD | reachable clearance ± SD | [direct] fruit/h | per tree ± SD | reachable clearance ± SD |
|---|---|---|---|---|---|---|
| learned selector | 170.2 | 167.8 ± 26.0 | 83% ± 15 | 189.6 | 187.8 ± 31.5 | 88% ± 15 |
| shortest joint move | 168.0 | 165.5 ± 28.2 | 85% ± 16 | 185.4 | 184.8 ± 43.4 | 87% ± 15 |
| fixed preference | 168.0 | 166.2 ± 23.7 | 86% ± 15 | 183.0 | 181.2 ± 31.1 | 85% ± 15 |
| random legal pose | 159.3 | 157.5 ± 25.3 | 84% ± 16 | 183.9 | 181.3 ± 33.9 | 85% ± 17 |
| lam1.0 order: selector / shortest / random | 171.6 / 171.7 / 163.5 | 168.6 ± 27.6 / 169.4 ± 29.8 / 161.3 ± 20.9 | 83% / 86% / 86% (± 14–16) | | | |

(Pose-level fruit/h is about 4% low in absolute terms, R69; compare within the table.)

**Reading.**
1. **Single trees vary a lot:** ± 22–57 fruit/h (SD) around means of 160–220, i.e. 13–29% of the mean. Trees differ in fruit count, reachability and how often the arm gets stuck, so only paired comparisons on the same trees are informative. That is how every comparison here is made.
2. **Paired SDs of 19–51 fruit/h give 30-tree paired intervals of about ± 7–18 fruit/h.** This is why differences of about 5–10 fruit/h (e.g. the best rule vs nearest-first in either cycle) are not significant on the validation trees, and why the test trees (90, queue #21) matter. With 90 trees, the half-width shrinks by √3 to about ± 4–10.
3. **The cycle effect is large against this noise:** +34 to +41 fruit/h with paired SDs of 33–40 (≈ 1 SD per tree), so it shows on most single trees.
4. **Both metrics are needed.** Under fruit to fruit, the highest-throughput rule (lam1.0, 222.7 fruit/h) has a lower reachable clearance than nearest-first (84.1% vs 87.1%): it is faster per fruit but leaves slightly more fruit on the tree.

**Code (same day).** `throughput.py` gains `Arm.at`, `spread`, `paired_sd`; the evaluator report prints per-tree mean ± SD of fruit/h and clearance for every arm and the paired SD next to every interval (saved in the curves file under `throughput.spread` and `sweeps.*.paired_sd_at_nominal`); the pose-level results CSV gains `fruit_per_hour` and `sd_tree_fruit_per_hour` beside the clearance columns. New `offline_checks/check_spread.py`. Applied after V2c finishes (it runs from the installed copy).

## R71. [direct] [full knowledge] V2c: the leaving rules run online agree with the offline reading; the offline leave columns stand for every rule (2026-11-13)

**Status: VALID** (validation trees; pre-set check passed). Final numbers on the test trees later (queue #21).

**Run.** `rules_v6d_leave` = `run_hier_eval_only.py --direct --leave-arms` under `scripts/supervise.sh`, 2026-11-13 14:11 → 15:37. Attempt 1, 0 tracebacks, 0 GazeboLinkLost, 0 restarts. Commit 75811d8 (code as R70's 17d67cb; install identical to the source during the run). Env revision 6-R61, low level `lowlevel_v4d_lambda0.0_seed0_selected`, 30 validation trees 9000–9029. The run loaded V2's eight rule records from disk (R70, same folder `env6-R61/eval_v6_direct/`) and ran only two new arms:
- `nearest+no_fresh`: nearest-first that leaves once every selectable fruit has failed.
- `nearest+cap107`: nearest-first that leaves at the first decision after T* = 107 s, nearest-first's cap_nominal from R70.

The leave arms' rows are in the same folder: `eval_baselines_partial_v6_direct.json`, `health_per_tree.csv`, `eval_curves_v6_direct.json`. Option logs are in `option_logs/v6/direct/rules_v6d_leave/`; the supervisor log is in `supervise/rules_v6d_leave/`.

**Pre-set check (ROBUSTNESS_PLAN V2c):** if each online arm's fruit/h at τ 30 s is within 5% of its offline reading, the offline reading is accepted for every rule.

| online arm | online fruit/h τ 30 s | offline reading (R70) | online − offline | trees left early | picks (V2 nearest: 191) | time per tree (V2 nearest: 78.3 s) | − V2 nearest, paired |
|---|---|---|---|---|---|---|---|
| nearest + no_fresh | 211.7 | no_fresh 210.1 | **+0.7% → ACCEPTED** | 6 of 30 | 184 | 74.3 s | −0.7 (−25.6 to +19.3) |
| nearest + cap 107 s | 221.9 | cap_nominal 212.4 | **+4.5% → ACCEPTED** | 2 of 30 | 192 | 73.8 s | +9.5 (−5.8 to +23.3) |

The evaluator printed both checks ("offline reading ACCEPTED"). Neither online arm differs from nearest-first significantly at any τ from 0 to 180 s. **Consequence:** the offline leave columns of R69/R70 (cap_nominal, no_fresh, oracle) stand without online re-runs. "Leaving early barely pays" (R70) holds online too.

**Why cap 107 s comes close to the tolerance: re-run noise, not the leaving rule.** It left only 2 trees early, and offline cap_nominal − until done is only +0.8 for nearest. So nearly all of its +9.5 over V2's nearest-first comes from re-running almost the same policy.
- On the 18 trees where V2 and V2c made identical decisions and picks (from the option logs), V2c was 1.3 s per tree faster (median 2.5 s). That splits into executed trajectories −0.4 s, escapes −0.8 s, and planning time −0.2 s.
- The rest comes from trees whose decisions diverged after a start-state rejection or retry: MoveIt start rejections were 5.2% here vs 14.3% in V2's nearest.

So the spread comes from planner randomness (RRTConnect paths, which rejections happen), not from machine load: the planning-time difference is negligible. It adds to R74's noise floor. Re-running a nearest-first-like policy on the same 30 trees moved fruit/h by +9.5 (CI −5.8 to +23.3), about as much as lam1.0's lead in R70 (+11.6). So rule differences of about 10 fruit/h are not separable from simulator noise on 30 trees (R74: 7–10 fruit/h detectable on the 90 test trees).

**Health:**
- End stow: no_fresh 23 ok / 0 failed; cap 107 23 ok / 2 failed (trees 9004, 9016). R61's stow rule over V2 + V2c: 13 of 300 trees = 4.3% < 5%.
- Escapes failed: no_fresh 6 of 17, cap 107 3 of 17.
- MoveIt start rejections: no_fresh 15.2%, cap 107 5.2%.
- Census deadlocks: 9020 and 9026, 2 fruit each, as in V1/V2.

**Reading.**
1. The offline leaving analysis is validated online for fruit to fruit: within 1% for no_fresh and 4.5% for the cap. The thesis can quote R69/R70's leave columns, and the learner's LEAVE action is judged against them.
2. Leaving early does not raise fruit/h under fruit to fruit with full knowledge: both online arms tie nearest-first. The demonstrator keeps DEMO_LEAVE_RULE_DIRECT = 'never'.
3. Re-run noise of about ± 10 fruit/h on 30 trees is now measured directly. Lean on the 90 test trees for any rule or learner difference below about 10 fruit/h. The cycle effect (+34 to +41, R70) is well clear of it.

## R70. [direct] [full knowledge] V2: the eight fruit-to-fruit rules in env-v6; fruit order matters here (random clearly worse), lam1.0 leads but not significantly at τ 30 s; fruit to fruit beats basket by about 20% on the same trees (2026-11-13)

**Status: VALID** on the validation trees (method choice and trainer settings). Final numbers on the test trees later (queue #21).

**Run.** `rules_v6d` = `run_hier_eval_only.py --direct` under `scripts/supervise.sh`, 2026-11-12 13:24 → 20:07. Commit f1ce13e, env revision 6-R61. Low level `lowlevel_v4d_lambda0.0_seed0_selected` (R65), full knowledge, 30 validation trees 9000–9029, 8 rules × 30 trees. **One restart:** at 18:36, during the random rule (tree 27 of 30), Gazebo's spawn service stopped answering 3 times in a row; the GazeboLinkLost guard stopped the job before that tree was saved (the run's only traceback). The supervisor restarted the simulator; attempt 2 (18:37) loaded the six finished rules from disk, re-ran random from its first tree, then tsp, and finished cleanly. Folder `experiment_results/env6-R61/eval_v6_direct/`: `eval_curves_v6_direct.json`, `eval_baselines_partial_v6_direct.json`, `health_per_tree.csv` (random appears twice: the 26 discarded trees of attempt 1, then the 30 kept), `health_alerts.txt`, `health_moveit_per_arm.csv`, `pose_usage_v6_direct.csv`; log `env6-R61/supervise/rules_v6d/`. **Repeatability, from the restart:** on the 26 trees run twice under random, 20 have the same number of picks; 166 vs 168 picks in total.

**Throughput** (primary metric, fruit/h; `cap_nominal` = dwell cap chosen once at τ 30 s; paired vs nearest-first, 95% bootstrap over trees, as printed by the evaluator):

| rule | fruit/h τ 30 s (cap_nominal) | until done | reachable clearance | picks/min | − nearest at τ 30 s | over τ 0–180 s |
|---|---|---|---|---|---|---|
| lam1.0 | **223.9** (T* 90 s) | 222.7 | 83% | 5.30 | +11.6 (−0.8 to +24.6) | above nearest for τ 0–25 s only |
| tsp | 218.8 (no cap) | 218.8 | 87% | 5.21 | +6.4 (−5.8 to +19.1) | never significant |
| lam0.5 | 217.9 (T* 103 s) | 216.9 | 85% | 5.24 | +5.5 (−1.5 to +12.4) | never significant |
| quickest | 214.2 (T* 96 s) | 213.8 | 86% | 5.01 | +1.8 (−5.4 to +8.0) | never significant |
| nearest-first | 212.4 (T* 107 s) | 211.6 | 87% | 5.03 | — | — |
| keystone | 210.9 (T* 131 s) | 210.8 | 87% | 5.00 | −1.5 (−13.1 to +8.8) | never significant |
| easiest | 194.3 (T* 97 s) | 188.1 | 81% | 4.58 | **−18.0 (−36.7 to −0.9)** | below nearest for τ 8–180 s |
| random | 193.7 (T* 118 s) | 193.4 | 86% | 4.56 | **−18.7 (−34.6 to −0.0)** | below nearest for τ 0–30 s |

Clearance within the calibrated budget (secondary; budget 79 s = the best heuristic's 80% point): quickest 80.2%, lam1.0 80.2%, lam0.5 79.5%, tsp 79.1%, nearest 78.0%, keystone 76.8%, random 74.7%, easiest 74.4%.

**lam1.0 vs nearest-first (env-v5 replication question).** Picks 187 vs 191, time per tree 70.8 vs 78.3 s: the gain is time, not picks. Faster on 21 of 30 trees and slower on 8 (median −4.8 s); per-tree fruit/h higher on 19, lower on 11. Without its three largest-gain trees (9017, 9018, 9016): +4.2. Direction as in env-v5 (R40: lam1.0 +8.3 clearance points within budget, Holm-significant), smaller and not significant at the headline τ.

**Stuck-arm sensitivity** (until done, τ 30 s, my bootstrap, 20,000 resamples). 56 of the 59 failed escapes are on trees 9018 (34), 9002 (13) and 9007 (9). Without these three trees (n = 27), each rule − nearest: random −19.4 (−31.5 to −7.5); easiest −5.6 (−15.9 to +5.1); keystone −4.0 (−13.8 to +5.5); quickest +1.0 (−5.6 to +7.9); tsp +2.7 (−6.1 to +11.9); lam0.5 +3.7 (−2.6 to +9.5); lam1.0 +7.2 (−1.9 to +16.0). So **random's deficit is a property of the order** (it survives without the stuck trees). Easiest's comes from tree 9002 (1 of 6 fruit picked in 139 s; every other rule picks 6). The same cut under basket (V1, R69): random −3.5 (−10.0 to +2.5), lam1.0 −5.1 (−16.4 to +4.0).

**Fruit to fruit vs basket, same 30 trees** (the thesis comparison, system vs system: each condition with its own pose selector, v4d / v4, R54; until done, τ 30 s, paired over trees, my bootstrap):

| rule | direct | basket (R69) | difference | time per tree | picks |
|---|---|---|---|---|---|
| nearest-first | 211.6 | 177.8 | **+33.7 (+21.8 to +46.0)** | 78.3 vs 94.8 s | 191 vs 185 |
| quickest | 213.8 | 181.4 | +32.4 (+15.6 to +47.4) | 76.1 vs 95.7 s | 189 vs 190 |
| lam1.0 | 222.7 | 177.0 | +45.7 (+29.3 to +65.0) | 70.8 vs 94.7 s | 187 vs 184 |
| random | 193.4 | 178.3 | +15.1 (+1.8 to +28.9) | 87.9 vs 93.8 s | 190 vs 184 |
| best rule of each (lam1.0 vs quickest) | 222.7 | 181.4 | **+41.3 (+28.0 to +55.2)**, +22.8% | 70.8 vs 95.7 s | 187 vs 190 |

Only τ 30 s was checked across the two conditions.

**Health.**
- **R61 stow rule (pre-set: end-stow failures < 5% of direct trees in V2): PASS, 11 of 240 trees = 4.6%** (with the 26 discarded random trees: 13 of 266 = 4.9%). The failures, by rule:
  - nearest: 9018
  - quickest: 9018
  - easiest: 9002, 9008, 9018
  - lam0.5: 9005, 9016, 9018
  - lam1.0: 9016
  - random: 9007, 9018
  - keystone, tsp: none
- **Escapes:** 133 ok and 59 failed = **30.7% failed** (L1 training, R65: 10.4%). 56 of the 59 are on the three stuck trees; keystone and tsp have 0. There is no V2 gate on escapes (R65: reported as a property of the condition).
- **MoveIt start rejections per rule:** easiest 45%, random 29%, lam0.5 21%, nearest 14%, lam1.0 7%, keystone 5%, tsp 4%, quickest 2%.
- **Census deadlocks:** trees 9020 and 9026, 2 fruit each, every rule (as in V1).
- **Kept session** (attempt 2): release_in_place 382, retreat_failed 21, exec_start_rejected 157 (retry gave up 49).

**Leaving.** It barely pays under fruit to fruit either. cap_nominal − until done is +0.8 for nearest and at most +6.2 (easiest). The oracle leave (right after the last pick) bounds nearest at 216.0, +3.6 over cap_nominal. The env-v5 tail of failed attempts after the last pick (R47: 14–19% of direct time) has mostly gone, through the escape back-out and the end stow (R52, R61).

**Trainer settings printed (R51, from the rules):**
- RHO_FRUIT_PER_H_DIRECT = 223.9 (lam1.0, cap_nominal, τ 30 s)
- TIME_CAP_S_DIRECT = 252 (2 × nearest's longest tree)
- DEMO_LEAVE_RULE_DIRECT = 'never' (nearest no_fresh − until done −1.5 /h, CI −5.4 to +0.5; pre-set: no_fresh only if above 0)
- nearest-first T* = 107 s (for `--leave-arms`, V2c)
- TIME_BUDGET_S_DIRECT = 79 for the `--discounted` ablation

No V1 or V2 rule episode would have hit the caps (longest 195 s basket, 201 s direct). The evaluator applies TIME_CAP_S only to learned sequencers.

**ρ check (pre-set, ROBUSTNESS_PLAN ◆ after #8), fruit-to-fruit half:** pose-selector ρ 185.9 vs the best rule's 223.9 → gap 20.4% < 25% → **no fine-tune**. Both halves pass (basket 14.9%, R69), so the trainer settings go into `run_hier_experiments.py`. ρ was learned under the pose-level accounting, which is ≈ 4% low (R69); this inflates the gap and does not change the outcome.

**Reading.**
1. **Under fruit to fruit the order matters; under basket it does not.** Random is ≈ 19 fruit/h below nearest-first here, robust to the stuck-arm trees, while under basket it ties (R69). This confirms R69's reading: the order effect belongs to the fruit-to-fruit cycle, where each move starts from the previous fruit, so the travel between fruit depends on the order. Under basket every move starts from the deposit pose.
2. **No rule beats nearest-first significantly at the headline τ.** lam1.0 is best (+11.6, CI −0.8 to +24.6; significant only for τ ≤ 25 s), then tsp and lam0.5. The env-v5 lam1.0 edge (R40) repeats in direction but not significantly on 30 trees. Headroom over nearest-first for the learned direct sequencer (V6d/V7) is therefore ≈ 0–25 fruit/h. A learned policy must beat lam1.0 (223.9), not only nearest-first.
3. **Cycle design is the largest effect so far.** Fruit to fruit gives +34 fruit/h (+19%) for nearest-first and +41 (+23%) best rule vs best rule, on the same trees. The source is time per tree (−17 to −25 s), not picks (within ±6). This is the thesis's primary comparison (cycle throughput), measured system vs system with each condition's own low level, under full knowledge.
4. **Escape failures (31%) are concentrated on three trees where the arm gets stuck in the canopy.** They are a cost of the fruit-to-fruit condition; the stow rule passes narrowly.

## R69. [basket] [full knowledge] V1: the seven sequencing rules in env-v6; no rule beats nearest-first, random included (2026-11-12)

**Status: VALID** on the validation trees (method choice and trainer settings). Final numbers on the test trees later (queue #21).

**Run.** `rules_v6` = `run_hier_eval_only.py` under `scripts/supervise.sh`, 2026-11-11 13:45 → 19:22, attempt 1, 0 tracebacks, 0 GazeboLinkLost, 0 restarts. Commit d030457 (after the L1p merge ed67636), env revision 6-R61. Low level `lowlevel_v4_lambda0.0_seed0_selected` (R63), full knowledge, 30 validation trees 9000–9029, 7 rules × 30 trees. Folder `experiment_results/env6-R61/eval_v6/`: `eval_curves_v6.json`, `eval_baselines_partial_v6.json`, `health_per_tree.csv`, `health_alerts.txt`, `health_moveit_per_arm.csv`, `pose_usage_v6.csv`; log `supervise/rules_v6/`.

**Throughput** (primary metric, fruit/h; `cap_nominal` = dwell cap chosen once at τ 30 s; paired vs nearest-first, 95% bootstrap over trees, as printed by the evaluator):

| rule | fruit/h τ 30 s (cap_nominal) | until done | reachable clearance | picks/min | − nearest at τ 30 s | over τ 0–180 s |
|---|---|---|---|---|---|---|
| quickest | **181.5** (T* 119 s) | 181.4 | 87% | 4.05 | +3.6 (−3.9 to +11.8) | never significant |
| lam0.5 | 180.3 (T* 116 s) | 179.7 | 84% | 4.04 | +2.4 (−5.2 to +11.1) | never significant |
| easiest | 179.8 (T* 111 s) | 179.3 | 83% | 4.08 | +2.0 (−7.1 to +11.0) | never significant |
| lam1.0 | 178.8 (T* 107 s) | 177.0 | 83% | 4.00 | +0.9 (−8.1 to +10.1) | never significant |
| random | 178.3 (no cap) | 178.3 | 83% | 3.95 | +0.4 (−8.4 to +8.3) | never significant |
| nearest-first | 177.9 (T* 133 s) | 177.8 | 84% | 3.94 | — | — |
| keystone | 161.9 (T* 88 s) | 161.0 | 79% | 3.69 | −16.0 (−32.0 to +2.0) | never significant |

Clearance within the calibrated budget (secondary; budget 108 s = the best heuristic's 80% point): nearest 78.8%, quickest 80.3%, lam1.0 78.8%, lam0.5 77.8%, easiest 76.4%, random 75.3%, keystone 71.8%.

**Keystone sensitivity.** 194 of its 195 failed plans and 249 of its 252 start rejections are on four trees (9008, 9012, 9014, 9017; on 9017 79 failed plans, 2 of 10 fruit picked; MoveIt: 35% of its executions rejected at start, 147 start states in collision, vs ≤ 39 for any other rule). Without those four trees: keystone 178.4 vs nearest 177.7, +0.7 (−7.4 to +12.3). Its deficit is the stuck-arm pattern (deep fruit first → arm in contact with the canopy, R21), a cost of the rule, reported as such.

**Health** (session, 211 trees incl. census): deposit_ok 1,276, deposit_failed 11 (0.9%), recovery_failed 11, retreat_failed 37, exec_start_rejected 540 (retry ok 15, gave up 152), census_deadlock_fruit 30 (trees 9020 and 9026, 2 fruit each, every rule), 36 alerts (per-tree failure bursts listed above; census deadlocks; MoveIt start-rejection rates nearest 11.9%, quickest 10.2%, lam1.0 22.3%, keystone 35.2%, others < 4%).

**Trainer settings printed (R51, from the rules):** RHO_FRUIT_PER_H = 181.5 (quickest, cap_nominal, τ 30 s); TIME_CAP_S = 307 (2 × nearest's longest tree); DEMO_LEAVE_RULE = 'never' (nearest no_fresh − until_done +0.7 /h, CI −0.4 to +2.6, pre-set: no_fresh only if above 0); nearest-first T* = 133 s; TIME_BUDGET_S = 108 for the `--discounted` ablation.

**ρ check (pre-set, ROBUSTNESS_PLAN ◆ after #8), basket half:** pose-selector ρ 158.0 vs the best rule's 181.5 → gap 14.9% < 25% → **no fine-tune**. The direct half is checked after V2.

**Evaluator time accounting (checked 2026-11-12, code reading).** The same selector under nearest-first scores 177.8 fruit/h here but 170.2 in the pose-level evaluator (R63), with the same picks (185 vs 184 reachable). Both use the same time model (`_primitive_dt`: 0.5 s per low-level decision + planning + motion), but the pose-level evaluator's own target loop re-offers fruit that have NO legal pose, and each forced drop costs a 0.5 s decision: 524 drops there vs 18 here (≈ 8 s per tree; measured gap median 6 s on the 25 trees with equal picks). The sequencer never offers an inaccessible fruit. Consequence: R63–R68 fruit/h are about 4% low in absolute terms; their paired differences are unaffected in direction (forced drops depend on the mask, which is the same for every pose rule), so their readings stand. **Quote system fruit/h only from the hierarchical evaluator.** ρ (158 / 186) was learned under the pose-level accounting, which slightly inflates the ρ gap above; it does not change the check's outcome.

**Reading.** (1) Under the basket cycle with full knowledge, fruit order does not change throughput: every rule, random included, is within 4 fruit/h of nearest-first at every τ, and only keystone is lower, through stuck-arm trees. This repeats env-v5 (R40: no rule beat nearest under basket) and basket + perception (R34: all tied, random included). The order effect is a property of the fruit-to-fruit cycle (R40: lam1.0 +8.3 points), not of the knowledge level; fruit to fruit + camera is still untested (V3). (2) For the learned sequencer under basket (V6/V7) this leaves no measurable headroom over the rules on 30 trees; a tie is the expected result, and the comparison that can show learning is fruit to fruit (V2 → V6d). (3) Leaving early does not pay under basket (cap_nominal ≈ until done for every rule; no_fresh not above 0).

## R68. [basket] [full knowledge] L1-RQ1o: the pose result under the lam1.0 fruit order (2026-11-11)

**Status: VALID** on the validation trees (method choice). One training seed; test trees later (queue #21).

**Runs** (queue #6, chain of 2026-11-10, commit d9d1417, env revision 6-R61, each attempt 1, 0 tracebacks, 0 GazeboLinkLost): `ll_sel_lam` (R63 selector `lowlevel_v4_lambda0.0_seed0_selected`, `--occlusion-lambda 1.0`) 19:11 → 19:59; `ll_random_lam` 19:59 → 20:51; `ll_shortest_lam` 20:51 → 21:40. Rows `*_lam1` in `experiment_results/env6-R61/results_lowlevel_baselines.{csv,json}`; logs `supervise/ll_*_lam/`. Same 30 validation trees 9000–9029, full knowledge, fruit order lam1.0 instead of nearest-first.

**Paired result** (bootstrap over trees, 20,000 resamples; fruit/h = Σ picks / Σ (tree time + 30 s)):

| lam1.0 order | fruit/h | picks (of 221) | time per tree | plan success |
|---|---|---|---|---|
| selector | **171.6** | 186 | 100.0 s | 96% |
| shortest joint move | **171.7** | 192 | 104.2 s | 99% |
| random legal pose | 163.5 | 192 | 111.0 s | 93% |

| comparison | difference (95% CI) | P(> 0) | per tree W/T/L (picks) |
|---|---|---|---|
| selector − random | **+8.2 (+1.4 to +15.2)**; +5.0% (+0.9 to +9.5%) | 0.990 | 2 / 22 / 6 |
| selector − shortest | **−0.1 (−6.0 to +5.7)**; −0.1% (−3.4 to +3.4%) | 0.484 | 1 / 24 / 5 |
| shortest − random | +8.3 (+1.2 to +15.9) | 0.990 | 3 / 24 / 3 |
| order effect, lam1.0 − nearest-first: selector / shortest / random | +1.4 (−2.8 to +5.2) / +3.7 (−1.1 to +8.4) / +4.2 (−1.1 to +10.3) | | |

**Pre-set rules (L1-RQ1o = the L1-RQ1 and L1-RQ1h rules):** vs random, CI above 0 → **met** (the selector's gain over random holds under another fruit order, at the same size as R64's +10.9). Vs the heuristic, CI contains 0 → **"a simple heuristic captures the low level's gain"**, as under nearest-first (R67).

**Reading.** The pose result does not depend on the fruit order: the selector, trained only under nearest-first, keeps its time gain over random under lam1.0 and is matched by shortest joint move. The order effect itself is not significant for any pose rule here; the sequencer-level order question is V1, not this run.

## R67. [basket] [direct] [full knowledge] L1-RQ1h: the pose selectors against two pose heuristics (2026-11-11)

**Status: VALID** on the validation trees (method choice). One training seed per condition; test trees later (queue #21).

**Runs** (queue #2–#5, commit d9d1417, env revision 6-R61, each attempt 1, 0 tracebacks, 0 GazeboLinkLost): `ll_shortest` 15:55 → 16:45, `ll_fixed` 16:45 → 17:35, `ll_shortest_d` 17:35 → 18:23, `ll_fixed_d` 18:23 → 19:11 (2026-11-10). Code `orange_rl/pose_rules.py` (2e9f87d): **shortest** = the legal pose whose IK goal is the smallest joint move from the current posture; **fixed** = legal poses in a preference order fitted on the same condition's random-pose run (smoothed (picked+1)/(tried+2); basket order p8, p4, p2, p1, p9, …; direct p7, p2, p8, p9, p0, …). Same 30 validation trees, nearest-first, full knowledge, paired with R64 / R65 / R66. Rows `shortest_pose[_direct]_v4env`, `fixed_pose[_direct]_v4env` in `results_lowlevel_baselines.{csv,json}`.

**Table** (fruit/h as in R64):

| | [basket] fruit/h | picks | time/tree | plan success | median joint distance | [direct] fruit/h | picks | time/tree | plan success | median joint distance |
|---|---|---|---|---|---|---|---|---|---|---|
| learned selector | **170.2** | 185 | 100.4 s | 96% | 5.55 rad | **189.6** | 194 | 92.8 s | 96% | 5.14 rad |
| shortest joint move | 168.0 | 190 | 105.7 s | 98% | 4.92 | **185.4** | 193 | 94.9 s | 89% | 4.10 |
| fixed preference | 168.0 | 192 | 107.1 s | 97% | 5.97 | 183.0 | 189 | 93.9 s | 86% | 4.92 |
| random legal pose | 159.3 | 188 | 111.6 s | 92% | 5.84 | 183.9 | 191 | 94.6 s | 92% | 4.91 |

**Paired differences** (95% CI, 20,000 resamples):

| | [basket] | [direct] |
|---|---|---|
| selector − shortest | +2.2 (−2.2 to +6.6), P(> 0) 0.83; time −5.3 s (−12.0 to +0.9) | **+4.2 (−5.3 to +14.6)**, P 0.80 |
| selector − fixed | +2.2 (−2.8 to +7.0), P 0.81; time −6.7 s (−12.7 to −1.2) | +6.6 (+1.0 to +12.6), P 0.99 |
| shortest − random | **+8.8 (+2.8 to +15.9)** | +1.5 (−8.6 to +10.7) |
| fixed − random | **+8.8 (+2.8 to +15.2)** | −0.9 |

**Pre-set rule (L1-RQ1h):** compare with the BETTER heuristic, chosen on the same trees. Basket: fixed 168.04 and shortest 168.03 tie (either gives CI containing 0). Direct: shortest. **Both conditions: CI contains 0 → "a simple heuristic captures the low level's gain."** Not below 0, so the rule does not ask the user to replace the learned selector.

**Reading.** (1) Basket: a one-line rule recovers about 80% of the selector's gain over random (+8.8 of +10.9 fruit/h); the remaining +2.2 is not distinguishable from 0. The selector is still the fastest (5–7 s less per tree) but picks slightly fewer fruit (185 vs 190–192; 2/21/7 and 1/23/6 per-tree W/T/L in picks), so it trades a few picks for time. (2) Direct: no pose rule separates from random except that fixed preference is worst; the arm starts inside the canopy next to the next fruit, joint moves are short whichever legal pose is taken (random's median 4.91 rad vs 5.84 under basket), so there is little time to win. Shortest joint move cuts the distance to 4.10 rad but plans fail more often (89% vs 92%), which cancels the gain. (3) For the thesis: under full knowledge the learned pose selector ≈ shortest joint move in both cycles. Its remaining value to the hierarchy is the per-fruit forecast the sequencer reads (R53), which a heuristic does not provide, and the open question whether pose learning pays under the camera (L1p, queue #13b). (4) The ◆ L1-RQ1h gate sends V1h / V2h (queue #10, the whole system with the shortest-move rule) into the queue.

## R66. [direct] [full knowledge] L1-RQ1: the v4d pose selector against a random legal pose (2026-11-11)

**Status: VALID** on the validation trees. One training seed.

**Runs.** Selector: R65 (`lowlevel_v4d_lambda0.0_seed0_selected` = the step-500 model, greedy, ρ frozen at 185.9). Random: `ll_random_d` = `run_fulltree_diagnostic.py --direct --baseline random`, 2026-11-10 15:07 → 15:54, attempt 1, 0 tracebacks, commit 253ce6c, env revision 6-R61, row `random_legal_pose_direct_v4env`, log `supervise/ll_random_d/`. Same 30 validation trees, full knowledge, nearest-first.

**Paired result** (as R64):

| | selector | random | difference (95% CI) |
|---|---|---|---|
| fruit per hour | **189.6** | **183.9** | **+5.7 (−1.4 to +13.4)**; +3.1% (−0.8 to +7.4%); P(> 0) = 0.939 |
| picks (of 221 reachable) | 194 | 191 | per tree 5 wins, 22 ties, 3 losses |
| time per tree | 92.8 s | 94.6 s | −1.9 s (−7.3 to +3.5) |
| plan success / pose success | 96% / 77% | 92% / 73% | |

**Pre-set rule (L1-RQ1):** paired CI above 0 → "the pose selector adds throughput". **Not met.** Under fruit to fruit the reading is "the mask does the work; learning adds nothing measurable" (R65's pre-set wording), and it is not better than the heuristics either (R67).

**Consequence for R65.** The proposed ◆ gate (why did 4,500 more primitives lose 13.7 fruit/h?) said: if the early model does not beat random and the heuristics, the question is moot. It does not → **closed, no retraining run**. Reported as: under fruit to fruit the pose selector did not improve with training, and its best (barely trained) model is not distinguishable from a random legal pose.

## R65. [direct] [full knowledge] L1: the v4d pose selector trained in env-v6; the early model beats the final one (2026-11-10)

**Status: VALID** for the model and its validation numbers. **Reading settled by R66 / R67 (2026-11-11):** the selected model does not beat a random legal pose (+5.7, CI −1.4 to +13.4) or shortest joint move (+4.2, CI −5.3 to +14.6); the training-degrades gate is closed as moot.

**Run.** `train_ll4d_s0` = `run_fulltree_diagnostic.py --direct --seeds 0` under `scripts/supervise.sh`, 2026-11-10 07:59 → 15:01, attempt 1, 0 tracebacks, 0 GazeboLinkLost, 0 restarts. Environment revision 6-R61, commit 88e61a7. Training 5,000 primitives (325.5 min), same settings as the basket selector (R63). Folder `experiment_results/env6-R61/`: `lowlevel_v4d_lambda0.0_seed0{,_final,_selected}.zip` + `_meta.json`, `results_lowlevel_v4d.{csv,json}` (selected model only; the final model's per-tree results are in the log), `tb_lowlevel_v4d/`, log `supervise/train_ll4d_s0/`.

**Learned orchard rate.** ρ = **185.9 fruit/h** (basket 158.0), stored in `_selected_meta.json`.

**Selection (R58, best vs final on the 30 validation trees, greedy, ρ frozen).**

| | best (saved at step 500, ε 0.70, 08:33) | final (step 5,000) | paired best − final (95% CI, 20,000 resamples) |
|---|---|---|---|
| fruit per hour (τ 30 s) | **189.6** (179.0–200.1) | 175.9 | **+13.7 (+2.6 to +28.5)**, P(> 0) = 0.996 |
| picks (of 221 reachable) | 194 (193 reachable) | 187 (186) | per tree: 5 wins, 22 ties, 3 losses |
| time per tree | 92.8 s | 97.6 s | |

(Per-tree numbers parsed from the log lines "eval tree k/30: picked … in T s", whole seconds; the best model's figure matches the results JSON.) The save-best check runs every 500 steps on the TRAINING reward; no later check beat the step-500 value, so the "best" model saw only ≈ 500 primitives, 70% of them random. Selected: **the early model**. Note the selection is made on the same 30 trees as the comparison (a mild winner's-curse bias); the test trees (`--test`) give the unbiased number.

**Selected model on the validation trees** (0 flat-cluster fallbacks): reachable fruit picked 193/221 (88% ± 15 per tree), 14 of 30 trees fully cleared, 92.8 s per tree, 4.18 picks/min; pose attempts 252, pose success 77% (202 planned, 96% plan success, 19 with no IK goal; every successful plan became a pick, as under basket, R63); approach motion median 1.84 s, goal joint distance median 5.14 rad (basket selector 5.55); collisions 0. Pose use: p3 91 (85% success), p11 57 (63%), p8 46 (87%), p10 27, p9 15; p1, p4, p5 never.

**Escape and stow health** (session counters, training + evaluation, 300 trees): escape_ok 1,034, **escape_failed 120 = 10.4%** of escapes (back-out rescued 31); end stow: ok 1 + back-out ok 1, **failed 7 = 2.3% of trees**; exec_start_rejected 431 (retry gave up 108; basket 277 / 77), census_deadlock_fruit 42, retreat_failed 113. The R61 acceptance smoke had 7.4% escape failures (rule < 10%); the long run is just above that line. Not a new gate (the R61 rule was the acceptance test, passed); reported as a property of the condition, and the stow rule (< 5% of trees) is checked as planned in V2.

**Reading (provisional).** (1) Under fruit to fruit, more training of the pose selector did not help and probably hurt: 4,500 further primitives lost 13.7 fruit/h. Candidate reasons, NOT tested: ρ drifting upwards during training (160 → 186 fruit/h, so the time cost the selector learns against keeps changing), and in-canopy starts making the value of a pose depend on where the previous pick left the arm. Under basket (R63) the early and final models tied. (2) The selected model is barely trained; whether it beats a random legal pose (as under basket, R64) or a heuristic is the next run. If it does not, the reading is "the mask does the work, learning adds nothing measurable" under fruit to fruit (pre-set rule, L1-RQ1). (3) Not a basket–direct comparison: both selectors use nearest-first targets on the same trees, but the cycle comparison is V1 vs V2 with the rules.

## R64. [basket] [full knowledge] L1-RQ1: the v4 pose selector against a random legal pose (2026-11-10)

**Status: VALID** on the validation trees (method choice). The thesis number is re-measured on the 90 test trees (`--test`) once the low level is frozen. One training seed. **Qualified by R67:** a shortest-joint-move rule gets +8.8 of this +10.9; selector − shortest +2.2 (CI −2.2 to +6.6).

**Runs.** Selector: R63 (`lowlevel_v4_lambda0.0_seed0_selected`, greedy, ρ frozen). Random: `ll_random` = `run_fulltree_diagnostic.py --baseline random` (uniform over the LEGAL poses of the same mask; drop only when no pose is legal), 2026-11-10 07:02 → 07:53, attempt 1, 0 tracebacks, commit 554a3b9, env revision 6-R61, `experiment_results/env6-R61/results_lowlevel_baselines.{csv,json}`, log `supervise/ll_random/`. Same 30 validation trees 9000–9029 (fruit spawned and reachable identical per tree). Both full knowledge.

**Paired result** (bootstrap over trees, 20,000 resamples; fruit/h = Σ picks / Σ (tree time + 30 s)):

| | selector | random | difference (95% CI) |
|---|---|---|---|
| fruit per hour | **170.2** | **159.3** | **+10.9** (+4.4 to +17.9); **+6.9%** (+2.7 to +11.5%); P(> 0) = 1.000 |
| picks (of 221 reachable) | 185 | 188 | per tree: 3 wins, 22 ties, 5 losses |
| time per tree | 100.4 s | 111.6 s | −11.2 s (−17.7 to −4.7) |
| time per pick | 16.3 s | 17.8 s | −1.5 s |
| pose attempts / planned | 246 / 193 | 254 / 204 | |
| plan success | 96% | 92% | |
| pose success | 75% | 74% | |
| median joint distance to the goal | 5.55 rad | 5.84 rad | |
| summed planning time / approach motion (raw sim s) | 495 / 444 | 613 / 532 | −118 / −88 of the −336 s total; the rest is retreat and carry |

**Pose use.** Random also uses p11 (68) and p8 (37) most: those are the poses most often legal. The selector moves weight to p8 (63; 92% success) and keeps p11 (74).

**Pre-set rule (ROBUSTNESS_PLAN L1-RQ1, 2026-11-10):** paired CI above 0 → "the pose selector adds throughput". **Met.**

**Reading.** Under full knowledge, the pose selector does not pick more fruit than a random legal pose; the mask decides WHICH fruit can be picked (R63: every successful plan became a pick). The selector learned to pick the same fruit FASTER: shorter joint moves, so less planning, shorter approaches and fewer failed plans, about 7% more fruit per hour. This answers the examiner question "does the low level learn anything beyond the mask?": yes, time, and only time, in this condition. That R63's early model (≈ step 700) scores the same as the final one says this is learned early. Caveats: one seed; validation trees (also used to choose best vs final, which scored the same, so the selection bias is negligible); the simulator has no pose-dependent grasp outcome (R63), so a real-robot gain in picks is not tested here.

## R63. [basket] [full knowledge] L1: the v4 pose selector trained in env-v6 (2026-11-09)

**Status: VALID** (the model and its validation numbers). Absolute fruit/h from this (pose-level) evaluator is ≈ 4% below the hierarchical evaluator's for the same policy (forced drops charged 0.5 s each, R69); quote system fruit/h from the hierarchical evaluator. Its value against random pose choice: **R64** (+6.9% fruit/h, through time, not picks). The "weak evidence of learning" reading below is superseded by R64.

**Run.** `train_ll4_s0` = `run_fulltree_diagnostic.py --seeds 0` under `scripts/supervise.sh`, 2026-11-09 13:47 → 21:01, attempt 1, 0 tracebacks, 0 GazeboLinkLost, 0 restarts. Environment revision 6-R61, code commit 949b144 (HEAD at the time). Training 5,000 primitives (20,205 s wall), ε 1.0 → 0.05 by step 1,500, average-reward currency 10·(pick − ρ·dt), free drop (R54). Folder `experiment_results/env6-R61/`: `lowlevel_v4_lambda0.0_seed0{,_final,_selected}.zip` + `_meta.json`, `results_lowlevel_v4.{csv,json}`, `tb_lowlevel_v4/`, log `supervise/train_ll4_s0/`.

**Learned orchard rate.** ρ = **158.0 fruit/h** (rolling, last 30 training trees, τ 30 s; start 160) → frozen in `_selected_meta.json`.

**Selection (R58: best vs final on the 30 validation trees, greedy, ρ frozen).** best (saved at the best training reward, 14:24, ≈ step 700, ε ≈ 0.6) **170.1** vs final **170.2** fruit/h → the final model is `lowlevel_v4_lambda0.0_seed0_selected`.

**Validation result of the selected model** (30 trees 9000–9029, 0 flat-cluster fallbacks):

| measure | value |
|---|---|
| fruit per hour (Σ picks / Σ (tree time + 30 s)) | **170.2** (95% bootstrap CI 161.5–179.0, 5,000 resamples over trees) |
| reachable fruit picked | 185 / 221 = 84% (per tree 83% ± 15); 9 of 30 trees fully cleared |
| all fruit picked (overall clearance) | 40% (6.2 of 15.5 per tree; 7.4 reachable) |
| modelled time per tree | 100.4 s; picks/min 3.68 |
| pose attempts | 246; pose success 75% (185/246): 24 found no IK goal, 29 were rejected before planning (start state, deadlock), 193 were planned, 8 plans failed, **all 185 successful plans became picks** |
| legal poses per fruit (1,007 mask computations, final-model evaluation) | 0 legal: 240 (24%); of the rest median 5, mean 5.3; only 1 legal: 4%; ≥ 4 legal: 72% |
| approach motion (successful plans) | median 1.85 s (IQR 1.69–3.06), plan time median 2.0 s, against 16.3 s of tree time per pick |
| drops (skip action) | 524 (17.5 per tree, mostly forced: no legal pose; fruit can be offered more than once) |
| pose use | two poses take 55% of attempts: p11 74 (68% success), p8 63 (92%); next p7 23, p10 20, p3 18, p2 17, p0 16; p1, p5 never; p6, p9 once |
| collisions | 0 |

**Training curves** (TensorBoard, mean per 500 steps): picks/min 3.50, 3.35, 3.43, 3.34, then 3.57 (steps 2,000–2,700); reward per tree 14.2 → 13.1; pose success 0.74–0.88 with no trend. Flat, as expected from R42/R44 (pose and planner choice had little headroom in earlier environments).

**Self-consistency.** Greedy 170.2 vs the training ρ 158.0 (with exploration): +7.7%. The pre-set ρ check (> 25% → 1,000-primitive fine-tune + rerun V1/V2) is applied to the HIGH-LEVEL rate after V1/V2 and is not triggered by this gap.

**Environment health (train + eval session, 292 trees).** deposit_ok 1,624, deposit_failed 14 (0.9%), recovery_retrace 14 / recovery_failed 14, retreat_failed 94, exec_start_rejected 277 (retry ok 19, gave up 77), census_deadlock_fruit 47, reject_fruit_deadlock 40, reject_no_reach 83. The start-state rejections rise as seen in the direct smoke (R61); none stopped the run.

**Why pose choice has little headroom here (2026-11-10, user question).** (1) Reaching is picking: no attempt failed after a successful plan (185/185); the simulator has no pose-dependent grasp or detachment outcome. (2) Occlusion is already settled by the mask (IK, workspace, clear corridor), and leaves are visual only, so the legal poses do not differ in what they hit. (3) Choice is not scarce (median 5 legal poses), so more poses would mostly add near-duplicates; finer resolution could only change the 24% of masks with no legal pose, which is a reach question (measurable offline, geometry + IK), not a learning one. (4) The approach motion is ≈ 2 s of a 16 s cycle, so pose-dependent time differences are a few percent at most. Pose choice can matter under partial knowledge (the severity contact rule: a firm contact with a hidden fruit fails the attempt and depends on the path), which the full-knowledge training never sees.

**Reading.** A working basket pose selector for V1 and the high level. The evidence that it LEARNED something (as opposed to inheriting what the mask already gives) is weak: the early model scores the same as the final one and the training curves are flat. The examiner question "does the low level learn anything?" is answered by L1-RQ1 (random legal pose + drop rule, same 30 trees, paired); if the difference is within noise, the thesis claim for the low level is "the mask does the work", stated as such.

## R61. [direct] [full knowledge] Escape back-out: leave the canopy the way the arm came in (2026-11-07)

**Evidence.** `smoke_ll4d` (env6-R59, `run_fulltree_diagnostic.py --direct --smoke`, 16:58–17:26, attempt 1, 0 tracebacks): env counters over 24 trees: escape_ok 65, **escape_failed 23** (26%), **end_stow_failed 3** (12.5% of trees), exec_start_rejected 17 (retry gave up 4), census_deadlock_fruit 4. After each failed escape the arm stayed where it was; the IK masks of the next fruit were mostly 0/12 feasible, so failures cascaded (runs of escapes failing within seconds). Same property as env-v5 R40 (86/172 escapes failed), then reported as a property of the condition.

**Decision (user, 2026-11-07, "go ahead" after the explanation).** The straight re-plan from a folded in-canopy posture is a planner limitation, not the harvesting strategy: a real arm retracts along its approach. The direct move to park (`_escape_to_park`: escape, end stow, final look) now falls back, when it fails, to (1) retracing the approach paths EXECUTED since the arm last left park (`_park_trail`, at most 8, newest first, `_retrace_once` from the nearest waypoint, park tried after each), then (2) the validated straight back-out along the last approach line (`RECOVERY_DISTS`), then gives up (the arm stays, counted `<stat>_failed`). Counters `<stat>_backout_ok`; `park_moves` records the number of back-outs. All motion (at the approach speed) and planning time is charged. Basket unchanged (it never escapes; its carry has had the same retrace recovery since env-v5). Switch `ESCAPE_BACKOUT`.

**Revision.** ENV_REVISION 6-R59 → **6-R61** (`env_revision.py`); results folder `experiment_results/env6-R61/`. The two smoke runs of 2026-11-07 stay in `env6-R59/`. The basket smoke need not be repeated (basket behaviour is unchanged).

**Pre-set acceptance rule:** re-run the direct smoke under 6-R61; accepted if escape failures < 10% and end-stow failures < 5% of trees; otherwise stop and report before L1.

**Acceptance run (2026-11-09, `smoke_ll4d` under 6-R61, 13:11–13:39, attempt 1, 0 tracebacks, 0 GazeboLinkLost):** escape_ok 75, escape_failed 6 → **7.4% (< 10%: PASS)**; escape_backout_ok 2 (the back-out rescued 2 of 8 failed direct plans; most of the drop from 26% is fewer direct-plan failures in this run, so the back-out's own effect is small on this sample). **End stow: 0 recorded in 23 trees** although release_in_place = 114 (trees often end right after a pick with the arm in the canopy); in the first smoke only end_stow_failed (3) was ever recorded. An offline probe of `AlignedLowLevel` (stub env: final pick, arm in the canopy) records end_stow_ok and charges the time, so the wrapper logic is right; the live tree ending bypasses it. **Explanation (2026-11-09):** in pose-selector training the auto-sequencer reaches the hard leftover fruit last, so a tree normally ends on a FAILED attempt, whose escape already parks the arm (75 escapes in 23 trees); the end stow then has nothing to do (`_escape_to_park` returns 0 silently at park). In the first smoke the 3 recorded stows were exactly the stuck-arm cases. So the stow part of the rule is not testable here; it is checked in V2 instead (trees there can end on the last legal pick or a LEAVE): **pre-set, end-stow failures < 5% of direct trees in V2**. L1 may proceed for both conditions. Also rising: exec_start_rejected 32 (retry gave up 10) vs 17 / 4 in the first smoke — Gazebo start-state settling at 60% arm speed; watch in L1.

**Checks.** New `check_escape_backout.py` (11 checks: direct success; back-out newest path first; older path; straight back-out; total failure keeps the trail and charges time; basket and already-parked untouched; step hook and reset). `check_direct_topology.py`'s plain failed-escape test pins `ESCAPE_BACKOUT = False`. Whole suite passes.


---
---

# PART B. METHOD DECISIONS AND THE ENVIRONMENT DEFINITION IN FORCE

**Not measurements in the current environment.** These entries fix how the current environment is defined (R46, R56) and how results are measured and learned (metric, objective, fairness, feedback, low level, training recipe, audits, provenance, results layout). They apply to Part A. Any numbers they contain to illustrate a decision come from older environments (env-v5 or earlier env-v6 revisions) and are labelled so in the entry. Newest first.

## R104. [camera] Pose-selector design before N5: N9p gates the training, the camera selectors get the joint-travel input, reward and learner unchanged (decision, 2026-11-19)

**Setting.** Decision, no run · 6-R88 (no revision change) · **[camera]** pose selectors of N5 (L1p arms A, B, C), both cycles (**[basket]**, **[direct]**) · order nearest-first, leaving until done, pose choice learned vs shortest vs random, carry-down on (30 cm), 60 validation trees 9000–9059 (camera block, ROBUSTNESS_PLAN N5).

**Status: DECISION, in force for N5.** User, 2026-11-19 ("yes go ahead on all 3"), after a review of what could make the pose learner weak.

**Why.** Under full knowledge the learned pose selectors tie the shortest-joint-move rule (R93, R101; R77 / R78 in 6-R61). Two causes were checked in the code: (a) **little to learn**: N9's oracle beats shortest by ≈ 1–1.5 fruit/h (R103); (b) **an information gap**: the selector's 28 inputs (`ClusterFullTreeEnv._get_observation`: target, joints, 12 legality flags, two neighbours, fruit left) do not include how far the joints must travel for each pose, which the shortest rule computes from IK (`pose_rules.goal_distance`); to match it the network would have to learn the arm's inverse kinematics from 5,000 attempts. Not changed, with reasons: the **reward** (the pose choice differs by a mean 0.2 s per decision, R103: a small signal, not a broken one; shaping toward short moves would make the comparison with the shortest rule circular; a brush penalty changes the objective of every condition and waits for the rig's contact thresholds, Q21d); the **learner** (each attempt is already its own episode, return per attempt, so the masked Double DQN is close to a per-pose attempt-value regression).

**Decisions.** (1) **N9p is a gate before N5's training**: the camera `shortest` (+ `random`) arms and N9p run first on the same 60 trees; N9p's pre-set rule (headroom CI entirely below +5 → closed, shortest goes forward on simplicity, training optional; entirely above +5 → train; else the user decides). (2) **Joint-travel input** for every camera-trained arm: 12 values, `goal_distance` / π (same IK call, validity check and full-turn normalisation as the shortest rule), capped at 3, the cap for illegal or IK-less poses; observation 28 + travel + hidden share (52 for C, 40 for A and B); `LL_TRAVEL_INPUT` in the hierarchical env, set from the selector's meta `travel_input` (the loader refuses a meta whose obs_dim disagrees); off by default, so every existing selector runs unchanged and no environment revision is needed; `--no-travel-input` (`_notrav`) an optional ablation. Wall time only: one IK + validity check per legal pose per observation (no robot time is charged, as for the shortest rule). (3) **Unchanged**: reward, learner, full-knowledge selectors; brushes reported per policy as a secondary result.

**Implementation.** Patch `env6-R88/supervise/ll_travel_input.patch` (cluster_full_tree_hier_env.py, train_pose_selector_camera.py, run_hier_experiments.py's make_env; `offline_checks/check_travel_input.py` new, `check_camera_pose_selector.py` updated to the new sizes), written against f94a73f while chain_n8 runs, applied after it (stale-install guard). Offline: applied 2026-11-25 by `post_n9_r88.sh` with selection_trees.patch, full offline suite PASS, **commit 9d62510**, rebuilt (src == install).

## R88. env-v6 revision 6-R88: the state-validity check sees the attached gripper (definition, 2026-11-16)

**Status: DEFINITION, in force from revision 6-R88** (commit: the git log entry "6-R88"; tag env6-R88). User decision, 2026-11-16 ("go ahead on 1 and 2"), after R87's diagnosis.

**The bug (R87).** `_goal_config_valid` and `_home_state_valid` asked `/check_state_validity` with a RobotState holding only the joint names and positions, is_diff false. For a non-diff state MoveIt clears the scene's attached bodies and adds only those in the message, so the gripper box (an `AttachedCollisionObject` on tool0, `cluster_orange_approach_env.py`) was dropped. Every check before a motion was therefore blind to the gripper, arm vs gripper and gripper vs world: the census's IK goals (the reachability masks), the deposit pose check, the retreat back-out, the escape retraces, the stand-off and the R85 carry-down. Planned motions were never affected (MoveGroup uses the full scene), which is why a "validated" posture could end in a start the planner then rejected (the arm-vs-gripper stuck pattern, R83, R87).

**Live test** (2026-11-16, `env6-R85/supervise/validity_live_test.py` under `supervise.sh`, 12:49 → 12:50, attempt 1): the env's own planning scene (robot, attached gripper, camera, net, apron, basket; no tree), each posture checked with the request as built until now and with is_diff true. Home and park: valid both ways. The 9 start states logged at rejections in the 6-R85 smokes: **all 9 valid as built until now; 2 invalid with is_diff true (gripper vs upper_arm_link)**. The other 7 stay valid in a scene without the tree (they were rejected against fruit or wood in the smokes). Diagnosis confirmed.

**The fix.** `req.robot_state.is_diff = True` in both request builders (joints overridden, the scene's attached gripper kept); they are the only places that build a validity request. Check `offline_checks/check_validity_gripper.py`; offline suite 62 / 62 (61 checks + check_supervise.sh).

**What changes.** The reachability masks no longer admit goal poses whose gripper hits the arm, a fruit, wood, the net or the basket; back-outs, retraces and the carry-down are refused where the gripper would collide. Expect fewer stuck-arm trees and fewer instant plan failures, and somewhat fewer usable poses per fruit. **Earlier readings** (6-R61 V1 / V2, the pose chain, …) were measured with the permissive checks, the same for every rule; the bug added stuck-arm noise rather than favouring one rule, so their direction is unlikely to change; all of them are re-measured in 6-R88 for the final numbers. **R76's census-based gripper-vs-net cost is unmeasured** (its plan-only part stands); the stepped-net check (R86) runs in 6-R88.

**Revision.** 6-R85 → **6-R88** (6-R85 artefacts: its two smokes, R87, kept as the record). The R85 carry-down is unchanged; the user decides after the next fruit-to-fruit smoke whether to keep the 30 cm limit with the carry-down or relax it for the fabric net.


## R85. env-v6 revision 6-R85: releasing the fruit (padded surface, drop ≤ 30 cm, carry-down, stepped net) (definition, 2026-11-15)

**Status: DEFINITION, in force from revision 6-R85** (implemented 2026-11-15; ENV_REVISION 6-R85; commit: the git log entry "6-R85"). User decisions, 2026-11-15, after R82 (a quarter of fruit-to-fruit releases miss the net; drops of 22–54 cm) and the user's points that the arm "should lower close to the basket before dropping so as to avoid bruising" and that dropping on the net "already needs" the arm to leave the canopy: "yes" to a single drop rule for both cycles, "yes" to releasing just above the basket rim ("it will save us time"), "yes" to the stepped padded net plus carrying the fruit down when the drop would exceed 30 cm, and "please include in our documentation the justification for the decided drop height".

**User decision (2026-11-16): the carry-down at 30 cm stays the default** for every 6-R88 run (pose selectors, sequencer). Its estimated cost: about 1.4 s per fruit-to-fruit pick (73% of releases need a descent, median 18 cm, at the 12 cm/s measured for the 6 cm retreat in V2), +8.6 s per tree, about −17 fruit/h (−7.7%) at V2's nearest-first operating point; to be compared with the 6-R88 smoke.

### The rule: a padded catching surface, and a drop of at most 30 cm (fruit bottom → catching surface)

**Why 30 cm (literature, searched 2026-11-15).** No study gives a single drop limit for oranges; damage depends on the surface struck and grows with height:
- **Hard surface, tangerines** ('Montenegrina', 'Rainha'; dropped twice from 40, 60, 80 or 100 cm onto rigid ceramic): no visible oleocellosis, rot or rind colour change at any height, but internal quality fell linearly with height from the lowest height tested (titratable acidity up to −24%, vitamin C −35% / −24% at 1 m; regressions significant at 1%). There is no threshold below which nothing happens; lower is better. (Montero et al. 2009, *Pesq. agropec. bras.* 44(12): 1636–1640.)
- **Abrasive surface:** visible damage in every variety tested above 0.3 m (study of citrus injuries on packing lines; R76 cited the same order of magnitude, ~30 cm for mandarins onto packing lines, UF/IFAS PHNL 181).
- **Cushioned canvas:** mandarin 'Orogrande' dropped from 0.5 m and 1 m onto shock-absorbing canvas showed no damage after two weeks of storage ("Shock absorbing surfaces for collecting fruit during the mechanical harvesting of citrus", *Biosystems Engineering*, 2011).
- **General (not citrus):** extensive bruising above 15 cm onto hard surfaces; cushioning allows much larger drops (review of harvest and postharvest bruise factors).

**Choice.** 30 cm is the lowest height at which any of these sources reports visible damage (abrasive surface); onto a padded surface it is well inside the range found harmless (0.5–1 m on canvas). Combined with a padded surface it keeps visible damage away with a margin, and keeps the internal-quality loss (which grows with height on hard surfaces) small. It is a design rule for the rig, not a measured threshold for these fruit; the real-rig contact / drop test (queue Q21) can tighten it.

**Padding is an assumption, not simulated.** The simulator does not model the fruit's fall or its impact (the fruit disappears at release and counts as collected), so a padded surface changes no motion and needs no physics model; it is a requirement on the rig: the catch net is fabric (padded by nature), the basket gets a foam liner. A liner a few cm thick raises the basket floor and shortens the drop, so ignoring its thickness is conservative.

### What it means for each cycle
- **Basket: already compliant, no change.** At the fixed deposit pose (tool0 at z 0.45 m, gripper down) the held fruit's centre is 0.197 m below the flange (GRIPPER_LEN + radius + GRASP_INSET, as `_get_candidate_pose`), so its bottom is ≈ 2 cm above the 20 cm rim: ≈ 22 cm onto the empty floor, less as the basket fills. "Release just above the rim" is the current pose.
- **Fruit to fruit: carry down before release.** After the validated retreat, the fruit's bottom height above the catching surface below it (`catch_surface(x, y)`: main net real top 0.20 m, apron 0.05 m, basket floor 0.0 m, R84) is computed; if it exceeds 30 cm, the gripper moves straight down (tool0 Cartesian, MoveIt-validated, time charged) until the drop is ≤ 30 cm, then opens. Releases with no catching surface below them (off the net, the apron and the basket; ≈ 0.4–2.6% of reachable fruit) are **carried to the basket** instead (deposit pose, as the basket cycle, time charged the same way); if that carry fails, it is handled as the basket cycle's failed delivery (counted `release_to_basket_failed`, fruit still counted as picked, reported). Implementation (`ClusterFullTreeEnv._release_direct`, `_validated_descent`, `_held_fruit_centre`): the held fruit's centre = tool0 + tool z × (GRIPPER_LEN + radius + GRASP_INSET); drop = its bottom − the surface's real top; if drop > 0.30 m the tool0 moves straight down by drop − 0.30 + 0.01 m, planned without collision checking and executed only if MoveIt finds the WHOLE ARM valid at every waypoint (as the retreat's back-out); if not valid, half that descent; if neither, it releases from where it is (counted `release_high_drop`). Descent time goes into the retreat time (`retreat_s`), planning into `plan_s`. Counters: release_on_net / _apron / _basket, release_carry_down / _carry_down_failed, release_high_drop, release_to_basket / _failed; the drops of a session in `env.release_drops`. Check `offline_checks/check_release_direct.py` (14 cases, MoveIt stubbed).
- **The stepped net (R84, the other session):** main net as before (x −0.75..0.75, y 0.25..1.25 m, real top 0.20 m, MoveIt 0.25 m) plus a low apron from y 0.10 to 0.25 m (real top 0.05 m, MoveIt 0.10 m), cut out around the basket's footprint; in both cycles (one rig).
- **Diagnostics:** the arm's joint state is logged ("START STATE rejected: … joints […]") whenever MoveIt rejects an execution at its start (code −4 within the start window) or a plan for a start state in collision (code −10) (R83: the colliding bodies are already in MoveIt's own log).
- **Pre-set fallback for the apron (proposed by the other session, adopted here):** the arm's shoulder knuckle at home / park sits only ≈ 2 cm above the apron's MoveIt box + tube. If the stepped-net simulator check (R86) shows home / park or start states in collision with `catch_net_apron_*`, the apron is notched to start at y 0.22 m within |x| ≤ 0.25 m of the base (y 0.10 m elsewhere), and re-checked.

### Revision
6-R79 → **6-R85** (one bump for the net change and the release change together). The 6-R79 artefacts are the N0 smokes only (R83), kept as the record; everything in the re-measure queue runs in 6-R85.


## R81. 6-R79 completed on the camera side: new camera mount (R80) and contacts with detected fruit (Q20) (definition, 2026-11-15)

**Status: DEFINITION, in force.** **6-R79's definition was completed by these two changes BEFORE any 6-R79 perception artefact existed** (no camera run, model or record in `env6-R79/`), so the revision stays 6-R79 (agreed with the other session). Both act only in the perception env: the full-knowledge env has no camera in its MoveIt scene (CAMERA_IN_SCENE False) and no camera contacts, so every full-knowledge run of 6-R79 is unaffected. Commit: the git log entry "R81".

**1. Camera mount (R80; user, 2026-11-15: "yes there is [room], i need the position that is going to give me the most encompassing view").** `config/rig.yaml` and `vision_model._FALLBACK_MOUNT`: (−0.57, −0.19, 0.07), 35° / −30° → **(−0.985, +0.174, 0.15), tilt 30°, pan −65°**. The MoveIt camera box (perception env) now reaches from the desk top to the mount height + 4.5 cm (0.195 m); the old fixed 9 cm box would leave a raised camera uncovered. `docs/RIG_SETUP.md` §2 rewritten for the real rig (position, the reason, the live-image check with the arm at the deposit pose). Checks updated: check_rig_config, check_vision_model, check_camera_mount (arm 0.91–0.93 m from the box at home / deposit, trees ≥ 0.53 m).

**2. Q20: contacts with detected fruit (user, 2026-11-15: "i agree i need to penalize contact with fruit surface"; open since review item (c), 2026-11-04).** Before, only UNDETECTED fruit could be touched; a detected fruit (camera error 4–12 mm, MoveIt margin 0.5 cm) could be brushed or pushed at its true position without consequence. Now the Q17 severity rule also applies to detected fruit (`DETECTED_CONTACTS`, `_classify_detected`, `_classify_envelope_detected` in `cluster_full_tree_perception_env.py`), on the approach path, in the grasp envelope (neighbours of the target) and on the way out after a pick:
- depth = max(0, C − d_true) − max(0, C − d_reported), C = CONTACT_CLEARANCE (envelope: the fruit radius), d = the arm centre-line's closest distance along the path. Only the part of the contact that the position error causes counts: a perfectly detected fruit never counts (the planner kept the arm clear of it), and where the reported position was clear by the proxy, depth is the same as for a hidden fruit.
- depth > stem → FIRM: the attempt fails, motion time charged (as for hidden fruit); the fruit keeps its camera estimate (the touch error, 1.5 cm per axis, is larger than the camera's). depth ≤ stem → BRUSH: counted (bruising), the attempt goes on. The target itself and picked fruit never count.
- Counted in the totals (contacts, brushes, carry_contacts) and separately (contacts_detected, brushes_detected, carry_contacts_detected) in the episode info and option logs, so hidden-fruit and detected-fruit contacts are reported apart.
- Brushes are counted, not penalised in the reward (as for hidden fruit, Q17). Firm contacts cost time, so they lower fruit/h.
- Check `offline_checks/check_q20_detected_contacts.py` (13 cases; real env code, MoveIt stubbed); check_touch_discovery, check_perception_env, check_perception_no_truth, check_final_look and check_clusters unchanged and passing. Full offline suite (59 checks + check_supervise.sh) passing.

## R79. env-v6 revision 6-R79: the catch net becomes part of the environment (definition, 2026-11-15)

**Status: DEFINITION, in force.** User decision after R76: "yes add the catch net, need a fully realistic system."

**What changes (`cluster_full_tree_env.py`, `env_revision.py`).**
- **One static MoveIt obstacle, `catch_net`:** a box from the desk top (z 0) up to `CATCH_NET_TOP + CATCH_NET_MARGIN` = 0.20 + 0.05 = 0.25 m, over x −0.75 to 0.75 m and y 0.25 to 1.25 m (in front of the robot base, through the trunk).
- **It is added with the rest of the planning scene** at every reset and scene refresh, in both cycles: the same rig serves basket and fruit to fruit.
- **Nothing else changes:** the tree generator, observation, actions, reward and time model are untouched. `ENV_REVISION` is 6-R61 → **6-R79**, so outputs go to `experiment_results/env6-R79/`, and every 6-R61 artefact (pose selectors, census cache, demos, evaluation records) is refused without `--cross-version` (R59).

**Why.**
- R73: with only the desk as MoveIt's floor, the elbow folds down to 4 cm above the desk in front of the robot. A real net there would be hit.
- R76: as an obstacle, a net up to 25 cm costs no reachable fruit and no plan success, and the planner keeps the arm above it.
- **Real top at 20 cm**, the proposed rule's choice; drops of 0.18–0.80 m, median 0.43 m. It is modelled 5 cm higher for sag and mounting tolerance, which R76 measured at 25 cm as free (−2.6 points of plan success, within noise).

**Checked.**
- `offline_checks/check_catch_net.py`: geometry; it is in the scene builder for both cycles; the deposit pose is outside it; home and park postures clear it; no validation-tree fruit hangs inside it (lowest 0.38 m).
- Basket overlap: the basket box (y 0.02–0.28 m) overlaps the net's front edge (y 0.25), which is harmless; both are static.
- Camera: the camera model does not treat the net as an occluder. An opaque net at 20 cm would be in the line of sight of 1.3% of all fruit and 0% of reachable fruit (ray check from the camera at (−0.57, −0.19, 0.07)). The camera re-check V2b (other session) measures this properly; any camera change from V2b goes into 6-R79 before the first perception run.
- `measure_net_floor.py` switches the built-in net off, so it keeps measuring from a bare desk.

**Consequence.** Every 6-R61 result (R61–R78, Part A2) is re-measured in 6-R79 for the final numbers. The re-measure queue (ROBUSTNESS_PLAN.md) is proposed to the user; nothing has been launched. The low-level choice (learned selector vs shortest joint move) waits for partial knowledge (user, 2026-11-15: "test it under partial knowledge first"), i.e. L1p / L1-RQ1p.

## R62. Code whose results are obsolete moved to orange_rl/legacy/ (2026-11-07)

**Status: VALID (verified implementation; offline checks).** User decision on the R60 question "move the old scripts into a legacy folder?": "yes if they yielded obsolete results".

**What moved (35 modules, `git mv`, history kept).** The list with reasons is in `orange_rl/legacy/README.md`:
- the first-environment and obstacle studies;
- the NILES paper runners and environments;
- the first full-tree and hierarchical drafts (`cluster_sequencing_env`, `cluster_full_tree_vis_env`, the flat full-tree λ ablation);
- the env-v4/v5 analysis scripts;
- the old fixed-pose OMPL harness, replaced by `planner_benchmark`;
- `test_moveit_motion` and `backup_results` (both paper era).

Their imports of one another now read `orange_rl.legacy.*`.

**What stayed.**
- **The 23 modules of the current pipeline.** This includes the three paper-era base classes of the current environment: `cluster_orange_approach_env`, `cluster_foliage_env` and `cluster_full_tree_seqbias_env`. The three "legacy" environments the current ones mention are named only in docstrings, never imported (checked on the import tree).
- **Six standalone tools that run on the current environment:** `planner_benchmark`, `plot_planner_benchmark`, `view_perception_scene`, `measure_wood_margin`, `measure_tau`, `diag_trees`.

**Guard (why not just move).** Several legacy runners use today's environment classes but write into the flat `experiment_results/`, the old record. Run by accident, they would mix current-environment data into the old results. Every legacy file therefore imports `orange_rl.legacy` first, and it refuses to run unless `ORANGE_RL_ALLOW_LEGACY=1` is set. `setup.py` installs the subpackage, so the record can still be reproduced on purpose.

**Same rule applied to the kept tools.** `planner_benchmark.py` wrote to the flat folder by default. Its default is now the current revision's folder, and it logs to `RUNS.log`. `plot_planner_benchmark.py` reads from there by default; older CSVs are read by giving their path.

**Checks:** new `offline_checks/check_legacy.py` checks:
- 35 modules moved, 30 left;
- no current module or check imports `orange_rl.legacy`;
- all imports resolve;
- every legacy file carries the guard;
- running or importing a legacy file is refused, and allowed with the variable set;
- `setup.py` installs the subpackage;
- the planner benchmark's default folder.

The 35 stale copies were removed from `install/` after the rebuild.

## R60. One results folder per environment definition; which code belongs to the pipeline (2026-11-07)

**Status: VALID (verified implementation; commit 2ba1745; git tag `env6-R59`).** User request: "make sure that we don't combine different versions of the environment as there have been separate iterations, I need to keep both new scripts and results in a clean folder or at least we should be aware of where the new results start".

**Results.**
- **`orange_rl/paths.py`:** `OUT_DIR = experiment_results/env<ENV_REVISION>/`, now `env6-R59/`, for `run_hier_experiments.py`, `run_hier_eval_only.py`, `run_fulltree_diagnostic.py` (not `--legacy`), the option logs, `extend_check.py` and `scripts/supervise.sh` (via `python3 -m orange_rl.paths`).
  - It holds models, checkpoints, evaluations, the census cache, demonstrations, option logs, supervisor logs and TensorBoard.
  - The folder is created when a run starts, not on import. `MANIFEST.md` records the revision, when the folder was started and the code commit. `RUNS.log` gets one line per run.
- **A revision bump starts a new, empty folder by itself.** Together with the provenance stamp (R59), nothing of another definition can be picked up by path or by content.
- **`ENV_REVISION` now lives in `orange_rl/env_revision.py`,** a small module, so the shell can read it.
- **Old results:** everything before stays in the flat `experiment_results/`, untouched; `README_FOLDERS.md` there says what is where. 16 EMPTY `tb_hier_v9*` / `tb_lowlevel_v4*` folders that earlier imports had created there were removed; no file was deleted.

**Code.**
- **Git tag `env6-R59`** marks the commit the new results start from.
- **`docs/PIPELINE.md`** lists the 23 modules of the current pipeline (the import closure of its runners, computed, not guessed) and the 41 that are not part of it (standalone tools, and paper-era runners and envs kept as the record). Moving the legacy files into a subfolder was not done; it is offered to the user (the six environment classes the pipeline inherits from must stay).

**Checks:** new `offline_checks/check_results_folder.py` covers the paths of all runners, no folders created on import, `--legacy`, option logs, MANIFEST/RUNS.log and supervise.sh. `check_option_logger` honours an explicit root. Suite 49/49 (run with `ORANGE_RL_RESULTS` pointing to a temp dir, so the real folder stays empty until the first run).

## R59. Not loading old environments; what a dropped fruit costs (2026-11-07)

**Status: VALID (verified implementation; commit cc62e40).**

**Question 1 (user): "dropped should have a different penalty than a failure, correct?"**
- **In the one-currency objective (R51/R54) there are no fixed penalties at either level:** every outcome costs its own seconds at rate ρ.
  - A **drop** costs one decision (T_DECISION 0.5 s).
  - A **plan failure** costs the decision plus its planning time (seconds), and any executed motion.
  - A **contact** costs the motion actually executed.
  - Under fruit to fruit, both a plan failure and a contact are followed by the escape to park (several seconds).
- **The costs therefore already differ,** by the time each one really takes. A separate fixed penalty would be reward shaping, a second, hand-set exchange rate. It would also distort the pose selector's own drop decision, which weighs exactly these times against the expected pick.
- **The one real difference was missing:** under fruit to fruit a drop triggered the same escape to park as a failure, although the arm had not moved. It now does not, both in the hierarchical step and in the v4 trainer's wrapper. The exception is when the attempt moved the arm before the drop (e.g. after a contact); then it escapes as before. The primitive step reports `info["dropped"]` and `info["moved"]`.
- **The retry rules stay those of a plan failure** (revive when the arm moved or the scene changed; cap 3, R58). The forecast (R53) tells the sequencer how unattractive the fruit is.

**Question 2 (user): "make sure we're not loading old environments with our updated scripts".**
- **On disk today:** no env-v6 artefact except empty TensorBoard folders and the renamed invalid V1 run (R50). So nothing old could be loaded now.
- **The gaps were in the guards.** env-v6 was redefined four times before its first valid result (R50 spacing, R56 clusters, R58 observation, R59 drop). A file from an earlier definition can have the right names and shapes and still be wrong.
- **`ClusterFullTreeEnv.ENV_REVISION` (`orange_rl/provenance.py`, now "6-R59")** is the exact definition. Rule: bump it with ANY change to trees, geometry, blocking rules, time model, observation/action layout or reward meaning, before any run. It is stamped and checked on:

  | artefact | how a mismatch is handled |
  |---|---|
  | census cache | the key carries `|rev…` → recomputed |
  | partial evaluation records | `META["env_revision"]` → not reused |
  | `eval_curves` (for `--select-from`) | meta stored; refused |
  | HL "already trained" rows | the seed is not counted as done (warning) |
  | HL checkpoint | resume refused |
  | HL models / snapshots | sidecar `<prefix>_seed<N>_env.json` (written when the seed started); evaluation refused |
  | demonstrations | sidecar; appending and training refused |
  | pose selector | its `_meta.json`; the HL env refuses it before ROS / Gazebo are set up (e.g. v3) |
  | LL results rows, checkpoint, `--eval-model` | not done / refused |
  | option logs | `env_revision` field |

  `--cross-version` overrides any of these on purpose.
- **Existing guards kept:** EVAL_VERSION == ENV_VERSION, model generation → env version, contact-rule names, topology. Changed: an UNKNOWN model generation (e.g. `hier_v6r`, env-v4 era) is now refused as well.
- **`run_fulltree_diagnostic.py` gets the stale-install guard it lacked,** so the low-level trainer can no longer run old installed code after a source edit.

**Checks:** new `offline_checks/check_provenance.py` covers stamp/refuse/missing/override; HL done-rows, checkpoint and demo checks; the pose-selector meta check before env construction; evaluator META, model sidecars, unknown generations and `--select-from`; LL trainer; option logs; and the drop escape rule. `check_eval_snapshots` passes `--cross-version` for its env-v4 model; `check_direct_topology` uses the new escape rule. Suite 48/48; install rebuilt and identical to src.

## R58. Audit follow-ups (2026-11-07)

**Status: VALID (verified implementation; commit fb8eebe).** The user agreed to all five open items of R57.

1. **`HL_MAX_STEPS` 30 → 60:** a pure safety cap (env-v5 max 19 decisions per tree; cluster trees carry more fruit).
2. **IK-aware census deadlock counter** (`ClusterFullTreeEnv._census_deadlock_count`, run right after the census). Among the reachable fruit, it repeatedly removes one with an IK-feasible, workspace-valid, wood-clear approach not blocked by the remaining fruit (gripper envelope). Whatever is left can never be freed given IK.
   - These fruit are flagged (`o["census_deadlocked"]`) and counted (`spawn_stats["census_deadlock_fruit"]`), and the evaluator's health log raises an alert per tree.
   - Measurement only: nothing is removed or masked. If V1 shows a material number, the reachable denominator and the guard will be revisited by a pre-set rule.
3. **Test-tree switch** (review item e):
   - `--test` selects seeds 9100–9189 (90 trees), its own folder (`eval_v6_test…`) and META `trees: test`, so validation records stay valid.
   - The evaluator refuses `--test` without `--select-from <validation eval_curves json>`. The rules' dwell caps T* (cap_nominal / best_cap) and the online leave arm's T* are then chosen on the validation records, so test scores are out of sample.
   - `run_fulltree_diagnostic.py --test` evaluates on the test trees (RQ1 final).
4. **v4 kept by fruit per hour.** ρ moves during training, so "best by training reward" compares rewards at different exchange rates. The trainer now evaluates the best AND the end-of-training selector on the validation trees and keeps the one with the higher fruit per hour (tie → final) as `<stem>_selected` with its meta. The high level loads `lowlevel_v4[d]_lambda0.0_seed0_selected`.
5. **'dropped' outcome.** When a v4 pose selector skips while a pose is available, the attempt is recorded as `dropped`, not `plan_fail`: the fruit was judged not worth its time at ρ.
   - It is the sequencer's third last-failure flag, at slot 14. Slots 0–13 keep their positions and alive moves to 15 (`HL_FEATURES` 16, observation 329).
   - It is revived like a plan failure (arm moved / scene changed) and capped like one (3), so no new free parameter.
   - Evaluation records count dropped options.
   - With v3 (restricted skip) nothing changes.

**Checks:** new `offline_checks/check_audit_r58.py` (16 checks); expectations updated in `check_ll_forecast`, `check_hier_baselines` and `check_lowlevel_v4`. Suite 47/47, `check_supervise.sh` passes; install rebuilt and identical to src (nothing running).

## R57. Audit before the first env-v6 run: time discount, lower → upper feedback, update schedule, class hierarchy (2026-11-07)

**Status: VALID (code review + offline checks; commit b5e0676).** User request: "do we have the timing discount set correctly? is there a feedback loop from the lower to the higher level? is the gradient descent update aligned with our timesteps? are the dependencies between parent and child classes correct? what else do we need to double check". Nothing had run since R56.

**1. Time discount and time cost (average reward, R51/R54): correct.**
- **High level:** reward per decision = 10·(picks − ρ·dt) with discount 1, where dt = the sum of the option's primitive seconds. That includes the carry and deposit (basket), the escape to park after a failed option and the end-of-tree stow (direct), the final look from park (perception), and LEAVE's decision time plus stow. The time is added before the reward is computed, or subtracted afterwards for the final look and stow (checked).
- **Every high-level transition carries `info["discount"]`,** so the 0.95 fallback is never used. A time-out bootstraps (SB3 DummyVecEnv sets `TimeLimit.truncated`, and the buffer uses dones·(1 − timeouts)). τ is not in the reward (constant per tree).
- **Low level (v4):** reward per primitive = 10·(pick − ρ·dt), discount 1 within an attempt and 0 at its end. The escape after a failed attempt and the end stow are charged to the primitive that caused them, as at the high level.
- **Demonstrations:** rewards recomputed from the stored dt / picks, discount 1.
- **The `--discounted` ablation** keeps γ^(dt/T0), with LEAVE paying 0.

**2. Lower → upper feedback: present.**
- **Before a choice:** the pose selector's forecast per fruit (R53), in the shared units (R54).
- **After an option:** outcome (picked / plan_fail / contact), its seconds (reward), failure type and retries left per fruit, arm posture, and the revive rules.
- **Top-down:** the target, and the same currency ρ. A dropped fruit (v4 skip while poses remain) is recorded as `plan_fail`; see open item 5.
- **FIXED:** the forecast rebuilt the selector's mask with the OLD skip rule (skip only when no pose is left). Under v4 dropping is always legal, so the forecast is now max(best pose, drop), as the selector sees it. The rule is in the forecast cache key. Check: `check_ll_forecast` (+1).

**3. Updates vs timesteps (SB3 2.3.0 source read): aligned.**
- **High level:** 4 gradient steps after EVERY decision (train_freq 1, gradient_steps 4). Target sync every 100 decisions (`_n_calls` counts env steps), i.e. about 400 gradient steps per sync. ε 0.2 → 0.05 over the first 1,500 of 5,000 decisions, from overall progress.
  - On `--extend` to 10,000, progress resumes at 0.5, so ε stays at its floor and no second exploration phase starts.
  - Imitation runs learn from the first decision (learning_starts 0); about 1,000 demonstrations are in the buffer.
- **Each update is one SMDP transition** with its own dt in its reward, so variable option lengths are priced correctly.
- **Low level:** 1 gradient step per primitive, target every 500, ε 1.0 → 0.05 over 1,500 of 5,000, learning starts at 200 (as v3).

**4. Class hierarchy: intact.**
- MRO: Perception → Hier → SeqBias → FullTree → Foliage → OrangeApproach.
- No base-class code calls `self.action_masks()`, which inside the hierarchical env is the high-level mask (the 2026-10-02 bug class).
- The hierarchical env builds the pose selector's observation explicitly (`ClusterFullTreeEnv._get_observation`).
- The seqbias target selector keeps the temporal-skip filter (the earlier shadowing bug is fixed).
- **Cost note:** the base primitive step returns `self._get_observation()`, which inside the hierarchical env builds the full high-level observation, forecast included, after every primitive. It is discarded, at about 64 ms per primitive. That is an efficiency cost only.
- **FIXED:** `run_fulltree_diagnostic.AlignedLowLevel` (direct topology). After an attempt without a pick it moved the arm to park but returned the observation and next pose mask computed BEFORE the move. The next pose decision and its masked TD target therefore used a stale posture. Both are now recomputed at park. Check: `check_lowlevel_v4` (+1).
- **Also verified:** Gazebo fruit are static (touching clusters cannot jostle). The old "reward ≥ 9 = pick" test remains only in paper-era scripts that env-v6 does not use.

**5. Open items (for the user).**
1. **High-level decision cap `HL_MAX_STEPS` = 30.** Never reached so far (env-v5 max 19 decisions per tree), but cluster trees carry more fruit (14.2 vs 12.2). A cut-off rule episode would understate the rules. Raise it to 60 (a pure safety cap).
2. **Census-level deadlocks:** the R56 guard uses wood-clear approaches without IK. Two fruit whose only IK-feasible approaches block each other are still possible. Add a health counter after the census (reachable fruit that can never be freed, given IK).
3. **Test-tree switch** (review item e, seeds 9100+) is still not coded. It is needed for the final tables (T* and ρ chosen on validation trees, scored on test trees).
4. **v4 best-model selection:** `SaveBestModel` keeps the highest training reward, but ρ changes during training, so rewards from different points are scored at different exchange rates. Evaluate both the best and the end-of-training selector on the validation trees and keep the higher fruit per hour.
5. **The high level cannot tell "the pose selector dropped it (not worth its time)" from "planning failed".** Both are recorded as `plan_fail` and count toward the same cap. The forecast carries the difference; a separate outcome would change the observation, so decide before demos.

## R56. Fruit clusters and the gripper envelope (env-v6 definition, offline geometry; 2026-11-05)

**Status: VALID as an env-v6 definition with a verified implementation (commit d33be3b).** The numbers below come from offline geometry on sampled trees: no simulator, no IK. The cluster share and the finger dimensions are PROVISIONAL until measured on the lab tree and the real 2FG7. env-v6 had no valid result yet (R50), so this goes into env-v6; the census key carries `|clusters`.

**Why (user, 2026-11-05):** "there have to be at least some clusters for two reasons: first of all this is what is botanically correct and second this is exactly where sequencing matters in the partial knowledge environment." This followed the user's photo of a small sweet-orange tree, with fruit in touching clusters of 2–4 on the outer canopy. The user suspects the missing clusters are why sequencing has mattered little so far (R38–R43).

**The cause.**
- Fruit-fruit blocking used a 5 cm tube from the stand-off point to the target's CENTRE. A neighbour within 8.25 cm of that line blocked the approach. Two touching fruit (6.5 cm apart) therefore blocked each other from every direction (R50), so the generator kept fruit at least 8.25 cm apart.
- MoveIt itself sees only a 9 × 7.1 cm box ending 2 cm in front of the fruit. So the corridor was far more conservative than the planner, and neither modelled the fingers.

**The workaround (`orange_rl/gripper_model.py`).** Fruit-fruit blocking now uses a gripper ENVELOPE:
- **Body:** MoveIt's box, swept along the straight-in move.
- **Fingers:** two thin slabs beside the target along the closing axis (horizontal, `fingers_horizontal`). The inner face sits 5 mm outside the fruit surface, and the slabs run from the gripper tip to 1.5 cm past the centre, just past the equator. They are swept along the move.
- **What the fingers stand for:** the final enveloping motion, which the simulator abstracts (the pick removes the fruit). MoveIt therefore keeps the body box only.
- **Wood:** unchanged. The tube rule covers the fingers (4.6 cm < 5 cm).

A touching neighbour now blocks only from the front or along the closing axis (a finger would have to pass between them), not from behind or from above / below. The same rule drives:
- the pose selector's mask (`_corridor_clear`);
- the sequencer's blockers and keystone features (`_approach_blockers` → `n_blockers`, `n_unlocks`, the fruit mask);
- under perception, the GRASP against undetected fruit (`_classify_envelope`, Q17 brush/firm by the fruit's stem; counter `grasp_contacts`). The hidden half of a cluster can be touched and so discovered.

**The generator.**
- A hang point with at least 2 fruit still to place bears a cluster with probability 0.5 (PROVISIONAL), of size 2 (70%) or 3 (30%).
- Neighbours hang beside or below the first fruit (0–50° below horizontal), with 2–10 mm between surfaces. The minimum centre spacing is 2r + 2 mm.
- The same wood, workspace and robot-column gates apply.
- **DEADLOCK GUARD** (`_creates_deadlock`): a placement is rejected if, among the fruit within 25 cm, some fruit with a wood-clear approach could never be freed. The check repeatedly removes any fruit that has an approach unblocked by the remaining fruit. Every tree can thus be cleared of its reachable fruit in some order. This replaces R50's spacing invariant (`check_env_v6`).
- `GRIPPER_ENVELOPE = False` reproduces the pre-R56 generator exactly (same random draws).

**Offline geometry (60 sampled trees, workspace and wood-clear approaches; no IK).**

| | tube rule, 8.25 cm spacing (before) | envelope + clusters (env-v6) |
|---|---|---|
| fruit per tree | 12.2 (max 17) | 14.2 (max 20) |
| fruit in clusters | 0% | 39% |
| touching pairs per tree | 0 | 4.4 |
| wood-clear approaches blocked by other fruit | 30.5% | 49.1% |
| **fruit whose EVERY wood-clear approach is blocked by other fruit** (they need another fruit picked first) | **0.23 per tree** | **1.25 per tree** |
| trees with deadlocked fruit | 0 | 0 (12 placements rejected by the guard) |

**Camera** (global camera with the botanical leaves, same 60 trees): cluster fruit are mostly hidden (≤ 50% visible) in 39% of cases vs 43% for single fruit; fully hidden 18% vs 22%. Without leaves it is 17% vs 16%.
- **What this means:** from this camera position the leaves dominate occlusion, and fruit hiding fruit adds little. Under partial knowledge, clusters add order dependence (above) and grasp contacts with hidden neighbours, not extra hiding.
- **Whether real clusters hide their inner fruit more** depends on the real camera view and leaf density (Q16, real-rig detection calibration).

**Also (user decision, PINNED):** imitation runs start learning at once (`IMITATION_LEARNING_STARTS = 0`; was 200 fully random decisions; runs from scratch keep 200). It may be reverted if it causes trouble.

**Checks.**
- `offline_checks/check_clusters.py` covers the envelope geometry (front / closing axis block; behind / above do not), the old vs new rule, the generator (clusters, no interpenetration, no deadlock, the old generator when switched off), the census key, the shared rule at both levels, the perception grasp contact (firm / brush / none) and learning_starts.
- `check_env_v6` uses the deadlock invariant. `check_fruit_margin` pins the tube rule for its margin geometry.
- The suite passes (46 files).

**Consequences.**
- Every env-v6 run (L1, V1/V2, demos, training) uses cluster trees. Nothing had started.
- To measure on the lab tree: how many fruit are in clusters, and the cluster sizes (the generator's 0.5 / 70–30% are PROVISIONAL). On the real 2FG7: the finger thickness, width, opening and grasp depth (the slabs are PROVISIONAL).

## R55. High-level training recipe: more learning per decision, longer runs, a pre-set extend rule (method decision, 2026-11-05)

**Status: VALID as a decision and a verified implementation (commit 561bffd).** It applies to every env-v6 high-level training run. The env-v5 runs (v8*) used the old recipe and stay as they were reported.

**Question (user):** "what are our timesteps now and when do we switch from exploration to exploitation, I want to make sure our DRL network has sufficient time to actually learn."

**The recipe before.**
- 2,500–3,000 decisions per seed, about 150 trees.
- ε fell 0.2 → 0.05 over the first 30% (imitation runs; 1.0 → 0.05 from scratch).
- 1 gradient step per decision (train_freq 4 × 4 steps), batch 32.
- Target sync every 500 decisions, so about 5 syncs per run (review item h).
- Replay memory of 5,000.
- In env-v5 the learned sequencer tied nearest-first with flat Q values (R39, R41). That is consistent both with "no headroom" (R38, R42) and with "not trained enough".

**Decisions (user).**
1. **Replay ratio 4:** 4 gradient steps after every decision (`train_freq` 1, `gradient_steps` 4). This gives four times the learning per simulated second.
2. **Target network synced every 100 decisions:** 50 syncs in 5,000 decisions.
3. **5,000 decisions per seed** (about 22 h per seed at ~11 h per 2,500): the user has overnight hours. The replay memory is raised to 20,000 so the demonstrations (~1,000) stay in it for a run of up to 10,000 decisions.
4. **Pre-set extend rule** (`orange_rl/extend_check.py`): fruit per hour (τ = 30 s, ratio of sums) over the training episodes ending in the last 1,000 decisions vs the 1,000 before. EXTEND to 10,000 (`--extend --steps 10000`, resuming from the kept end checkpoint) if a bootstrap over episodes puts the last window above the previous one with probability ≥ 0.8; otherwise STOP. Exploration is at its floor in both windows, and episodes replayed after a Gazebo-wedge resume are counted once.
   - The user agreed to "resume if still rising"; the threshold is mine, fixed before any env-v6 training.
   - Finished seeds now keep their end checkpoint, buffer and best-reward sidecar so they can be extended. Every run writes `episodes_<prefix>_seed<N>.csv`.
5. The low level keeps v3's recipe (5,000 primitives, 1 gradient step per decision); v3 reached 97% of reachable fruit with it (R2).

**Initialisation (answered, unchanged).**
- Both networks start from PyTorch's default initialisation: uniform weights and biases scaled by 1/√fan-in. SB3's DQN policy applies no orthogonal init.
- The sequencer is then pretrained on nearest-first demonstrations: 6,000 steps of TD + large-margin loss, plus augmented ranking examples. It starts nearest-first, with values calibrated to the demonstrations' returns. Fine-tuning is free (no margin loss), with the target net copied after pretraining.
- The LEAVE head starts below the demonstrated choices, because the demonstrations do not leave unless the pre-set rule picks `no_fresh`. Its terminal value is learned in fine-tuning.
- The v4 low level trains from scratch.

**Found, open:** during the first `learning_starts` = 200 decisions every action is uniformly random (`SequencerDDQN._sample_action`), also in imitation runs whose documented exploration starts at 0.2. Whether imitation runs should start at 0 is for the user to decide; the justification was given 2026-11-05.

**Tree realism notes (user, 2026-11-05; pinned, nothing changed).**
- **E8 (denser trees) PINNED:** the main condition stays matched to the lab tree, and E8 is a later density sweep.
- **Lab tree:** at most 20 fruit (= `MAX_TOTAL_FRUIT`). The arm reaches every fruit on the near half of the canopy and some at the back. The simulated trees carry 12.9 fruit on average (R50), of which about 49% are reachable from the base (R7, env-v4 census). The lab tree is probably fuller and more reachable than the simulated average; to calibrate the generator, the lab tree's numbers are needed.
- **Photo of a small sweet-orange tree** (user, 2026-11-05):
  - The foliage is dense, with small leaves.
  - The fruit hang mostly on the outer shell of the canopy, often in touching clusters of 2–4.
- **Two consequences.**
  1. **Foliage density:** `FoliageParams` (35 leaves per fruit, 10 × 5 cm leaves) is PROVISIONAL. Its calibration belongs to the real-rig detection calibration (Q16, which includes leaf density), measured on the lab tree from the camera mount.
  2. **Touching clusters are impossible in the simulator.** The spacing rule FRUIT_MIN_SEP = 8.25 cm follows from the conservative approach corridor, a 5 cm tube to the fruit centre (R50's open modelling point). Real clusters are where picking order matters most, since the outer fruit must go first. Allowing them needs a finer gripper-end model (the 2FG7 fingers closing around the fruit, the neighbour touched or brushed). This is proposed as a realism item, to be decided after the lab tree is measured.

## R54. Low level v4: one currency at both levels, one pose selector per cycle design (method decision, 2026-11-05)

**Status: VALID as a decision and a verified implementation (commit dc1b682); v4 is not trained yet.** User, 2026-11-05: "i'd rather just retrain to align everything", replacing the earlier rule (keep v3 unless nearest-first's failed options rise by more than 5 points).

**Why.**
- v3 was trained on 80 mm fruit with its own scoring: +10 per pick, −0.1/−1/−10 for failures, −0.5 per skip, a terminal penalty, and the γ^(dt/T0) discount. It gave no price to time at the orchard rate, while since R51 the sequencer values fruit against seconds at rate ρ. The two levels therefore judged time differently.
- With one currency:
  - The selector's choice of pose trades success against seconds exactly as the sequencer does.
  - Its forecast (R53) is in the sequencer's own units.
  - Its "drop this fruit" decision is the top-down signal the user asked for: it drops a fruit when the expected pick is not worth its time at the orchard rate.

**Design.**
- **Reward:** per primitive, 10·(pick − ρ·dt), with no contact or terminal penalty. Time is the only cost, and contacts and bruising stay reported metrics. The sequencer has no contact penalty either, so the currency is the same.
- **Return per attempt (the selector's option):** the TD target does not bootstrap past the primitive that ends the attempt (picked, dropped, deferred, abandoned; `info["attempt_end"]`, with a defer counter so a fruit re-selected at once still ends its attempt). So Q(s, pose) = expected 10·(pick − ρ·seconds until the attempt ends).
- **Free skip** (`LL_FREE_SKIP`): skip is always legal. The old restriction (skip only when no pose is feasible) was there to stop cheap skips flooding the buffer; under this reward a skip earns nothing and costs its decision time. Exploration still draws poses 90% of the time.
- **ρ is learned, which answers the circularity.** The selector's reward needs ρ, but the rule runs that measure ρ need the selector. So the trainer sets ρ to the selector's own rolling fruit per hour: the last 30 training trees, τ = 30 s, from RHO0 = 160 /h until 10 trees have finished. RHO0 is the invalid env-v6 basket run's nearest-first rate (164 /h), a starting point only.
  - The replay buffer stores picks and seconds and re-scores every sampled transition at the current ρ (`RhoReward`), so old data is not scored at an out-of-date rate.
  - ρ is frozen for evaluation and saved in `<model>_meta.json`.
- **One selector per cycle design.** `lowlevel_v4` is trained from basket starts (every attempt from park). `lowlevel_v4d` is trained from fruit-to-fruit starts: after a pick the next attempt starts in the canopy, and after a failed attempt the arm escapes to park, as in the hierarchical env; trees end with the arm stowed (R52). This covers ROBUSTNESS_PLAN E7: the direct selector is trained on in-canopy starts.
  - The high level loads `lowlevel_v4[d]` per condition and runs it as trained (free skip from its meta). It refuses the other condition's selector unless `--cross-topology`; `--low-level PATH` overrides.
- **Training recipe** as v3: from scratch (PyTorch default init), 5,000 primitives, ε 1.0 → 0.05 over the first 1,500, learning starts at 200, buffer 5,000, target sync every 500, about 7.4 h per selector (v3: 26,717 s).
- **Pre-set rule for ρ:** after V1/V2 (rules with v4), if the best rule's fruit per hour at τ = 30 s (cap_nominal) differs from the selector's learned ρ by more than 25%, fine-tune the selector for 1,000 primitives with ρ fixed at the rules' value, then re-run V1/V2. This is decided before any env-v6 result.

**Bugs fixed on the way (would have affected any env-v6 low-level evaluation).**
1. `run_fulltree_diagnostic.evaluate` read and wrote `census_cache_eval_v5.json` (hard-coded), so an env-v6 evaluation would have used and polluted the 80 mm census. It now uses `census_cache_eval_v{ENV_VERSION}.json`.
2. Picks were counted as `reward ≥ 9`. Under the v4 reward a pick earns 10·(1 − ρ·dt), about 5–9, so most picks would have been missed. Picks and contacts are now counted from the env's flags.
3. Under the free skip, the RQ1 random baseline would have drawn skip like a pose. It now draws a random legal pose, with skip only when none is legal.

**Checks.**
- `offline_checks/check_lowlevel_v4.py` (25 checks) covers the free skip, attempt-end flags, the wrapper's reward and discount, direct escapes and the end stow, ρ learning and freezing, buffer re-scoring and pickling, resume linking, the random baseline, names, meta and high-level loading, and the evaluation fixes.
- `offline_checks/check_lowlevel_v4_learning.py` uses a toy with easy fruit (+4.9 per attempt analytically) and hard fruit (−12). The same MaskedDQN, buffer and per-attempt discount learn to attempt easy fruit with the good pose (Q 5.5) and DROP hard fruit (Q skip −0.2 vs −13.4 to −13.9 for every pose).
- The suite passes (44 files).

**Consequences for the run queue.**
- V1/V2 (rules) run AFTER `lowlevel_v4` / `lowlevel_v4d` are trained, since every rule run executes through the selector.
- RQ1 in env-v6 = each v4 selector vs a random feasible pose (`--baseline random [--direct]`) on the validation trees; R1 is env-v1.

## R53. Lower → upper feedback: the pose selector's forecast per fruit is a sequencer input (method decision + indicative measurement, 2026-11-05)

**Status: VALID as a decision and a verified implementation (commit f41e8a9).** The measurement is INDICATIVE: it comes from the option logs of the invalid env-v6 basket run (R50). Picking is not valid there, but the low level's attempt-by-attempt behaviour on the fruit it did attempt is.

**Decision (user, 2026-11-05):** "communication needs to be two-way". The sequencer is given, per fruit, what the level below expects to achieve on it from where the arm is now. Before this, it learned the pose selector's competence only from the outcomes of fruit it happened to try (option returns, failure type, retries left).

This was ROBUSTNESS_PLAN O13/E11's feature, and it is now part of the MAIN env-v6 learner, decided before any env-v6 demonstrations. E11 becomes the ablation: the same recipe with `LL_FORECAST = False`, where the feature is 0 and the network shape is the same.

**Implementation.**
- **What the sequencer sees:** slot feature 13 (`HL_FEATURES` 14 → 15; alive stays last; observation 289 → 309) = the frozen pose selector's best Q over its legal actions for that fruit from the current posture, / PICK_REWARD.
- **The pose mask behind it:**
  - IK answers come from the reachability census, since a live 12-pose IK sweep per fruit would cost seconds per decision.
  - The workspace and corridor tests are live.
  - The failed-pose memory is applied read-only, as the pose selector itself would see it.
- **The 28-dim input** is identical to `ClusterFullTreeEnv._get_observation` for that fruit (checked).
- **Cost:** one batched forward pass per decision, cached per decision state, about 64 ms for a whole tree (8 sampled trees, real v3 model).
- **Side effects:** none on the env. Rule runs are unchanged, since only the learner reads the feature.
- **Checks:** `offline_checks/check_ll_forecast.py` (15 checks); obs-size expectations updated in `check_failure_handling` and `check_perception_env`; suite passes (42 files).

**Measurement: how much time does the low level waste inside an option?** (invalid env-v6 basket run, 60% speed)

| arm | trees | options (picked) | failed low-level attempts inside options that picked | options without a pick | failed-option share |
|---|---|---|---|---|---|
| nearest | 30 | 147 (136) | 8 s = **0.4%** of tree time (12% of picks had ≥ 1 failed attempt first) | 7 s = 0.3% (median 0.5 s) | 7.5% |
| lam1.0 | 57 | 280 (258) | 14 s = 0.4% | 15 s = 0.4% | 7.9% |
| random | 30 | 148 (135) | 5 s = 0.2% | 8 s = 0.4% | 8.8% |

- **Within-option failures are cheap.** They are planning failures without motion, about 0.5 s each. The user's concern was that the low level might keep trying a fruit the high level would drop; inside an option that costs under 1% of tree time under basket.
- **The costly persistence is ACROSS options.** It is the sequencer re-selecting failed fruit: 14–19% of [direct] time after the last pick (R47). That decision belongs to the sequencer, which since R51 prices it in seconds and can leave.
- **Proposed pre-set rule (user to confirm):** add top-down INTERRUPTION only if the valid V1/V2 runs show failed low-level attempts plus options without a pick above 5% of tree time for nearest-first, in either condition. Interruption means the sequencer re-checks at each failed low-level attempt whether the current fruit is still its best choice; the forecast makes the fruit's value fall as its poses fail.
- **Low-level retraining:** the low-level failed-option share here is 7.5% (env-v5 basket 8.8%). That indicates v3 stays under the agreed 5-point rule; it will be confirmed on the valid V1. Whether the low level is retrained regardless, under the shared reward 10·(pick − ρ·dt), is open for the user.

## R52. Fair comparison over the travel time τ: leaving rules, end-of-tree stow, matched tuning (method decisions + env-v5 illustration, 2026-11-05)

**Status: VALID as decisions and a verified implementation (commit d638b35).** The env-v5 numbers below are ILLUSTRATIVE only: arm at 10% speed, T* chosen in-sample, and no decision log, so the cap leaves exactly at T and no stow is charged.

**Decisions (user, 2026-11-05).**
1. **Platform assumption:** the thesis states it explicitly. A stop-and-go platform with ONE arm decides itself when to leave a tree, so the leaving decision is the per-tree budget. On a platform that moves on a fixed schedule (several arms sharing one platform, or continuous motion), clearance within the budget would be the right metric instead.
2. **Rules over τ:** swept continuously over τ = 0–180 s (1 s grid), paired by tree, with a 95% bootstrap. The report states the τ ranges where a difference is significant and any τ where the mean difference changes sign, e.g. "fruit to fruit beats basket for every τ 0–180 s". That holds whatever platform a reader has in mind.
3. **Learner:** trained at τ = 30 s (ρ from 30 s) and evaluated across the whole sweep. A ρ-conditioned network (ρ as an input) that covers every τ is a later step.
4. **Leaving rules are real decision rules.** They are applied at decision points only, so an option is never cut short, exactly like the learner's LEAVE (`run_hier_experiments.with_leave`):
   - `cap`: leave at the first decision at or after a dwell T;
   - `no_fresh`: leave once every selectable fruit has already failed.

   The offline reading (`throughput.py`) uses the same decision points.
5. **Fairness fix 1, the stow move.**
   - Before: a [direct] tree that ran out of choices ended with the arm wherever it was, and rule variants that leave early were read off the records without the move to park. The learner's LEAVE paid that move. Both favoured the rules.
   - Now every [direct] tree in the simulator ends with the arm moved to park (`END_STOW`), for rules and learner alike. Under perception this happens after the final look.
   - An offline early leave is charged the move to park from the arm's posture at that decision. The charge comes from a fit (`fit_stow`) of seconds vs largest joint displacement to the successful moves to park measured in the same run: escapes, end-of-tree stows, leaves and final looks.
   - Under basket the arm is parked at every decision, so the charge is 0.
6. **Fairness fix 2, tuning.**
   - Before: the learner was tuned to one τ, while the rules' best dwell cap was re-chosen at every τ, which favoured the rules away from 30 s.
   - Now the HEADLINE is matched tuning: `cap_nominal`, with the rules' T* chosen ONCE at τ = 30 s and kept at every τ, as for the learner.
   - `best_cap` (re-tuned per τ) is shown only as a reference: what a rule could do if re-tuned to each platform.
7. **Validation of the offline reading.** V2c, `--leave-arms`, runs nearest+no_fresh and nearest+cap<T*> online. Pre-set rule: if each is within 5% of its offline reading at τ = 30 s, the offline reading is accepted for every rule; otherwise the online arms are reported for those rules.

**Implementation (commit d638b35).**
- **`cluster_full_tree_env._escape_to_park`** logs every move to park (start posture, seconds, ok, stat).
- **Hier env:** `END_STOW` / `_stow_at_end`. The perception env stows after its look and final look.
- **`evaluate()`** adds per decision the arm posture (`dec_q`), plus `park_moves`, `park_q` and `topology`. Nothing was removed, META is unchanged, and old records stay readable.
- **`throughput.py`:**
  - Decision-point leaves and the stow model.
  - Rules `until_done` / `cap_nominal` / `best_cap` / `no_fresh` / `oracle`.
  - Vectorised sweeps, a paired bootstrap per τ, and `crossovers` / `describe`.
- **`run_hier_eval_only.py`:**
  - THROUGHPUT table at τ 0/15/30/60/120/180 s.
  - A sweep of every rule (matched) and every learned model against nearest-first, with significant ranges and sign changes.
  - Trainer settings (ρ from `cap_nominal`), and `--leave-arms` with the 5% check.
- **New `throughput_compare.py`:** two policies from two evaluation files (e.g. basket vs fruit to fruit), paired by seed, giving a CSV, a figure (fruit/h vs τ, and the difference with its 95% band) and one sentence.
- **Checks:**
  - `check_average_reward.py` gains the stow, decision-point caps, the stow fit, matched tuning, analytic sweeps, crossovers and online leaving rules.
  - `check_final_look.py`: with the final look switched off, the tree still ends with one end stow.
  - The suite passes: 41 files.

**env-v5 illustration (validation trees, nearest-first unless stated; illustrative).**

| comparison (matched tuning, `cap_nominal`) | at τ = 30 s, fruit/h | over the sweep τ 0–180 s |
|---|---|---|
| [direct] − [basket], nearest | **+37.1 (+28.1 to +48.4)**: 112.9 vs 75.9 | significant for every τ, no crossover (+49 at 0 s, +14 at 180 s) |
| [direct] lam1.0 − nearest | +10.1 (+0.4 to +20.7) | significant only for τ 0–49 s |
| [direct] quickest − nearest (nearest's replicate under direct) | +5.8 (−5.6 to +14.9) | n.s. at every τ |
| [direct] learned v8ifd (end of training) − nearest | −0.0 (−12.5 to +11.1) | n.s. at every τ |
| [direct] random − nearest | −14.2 (−27.7 to −0.5) | significant for τ 24–58 s |

**Reading.**
- The cycle-design result (fruit to fruit over basket) holds for any travel time, which is the robust headline.
- Rule-vs-rule differences under [direct] are platform-specific and within replicate noise: lam1.0's edge over nearest-first exists only at short τ and is about the size of the replicate's +5.8. This agrees with R43.
- To be re-measured in env-v6 (V1/V2/V2c), with T* chosen on the validation trees and scored on the test trees (review item e).

## R51. Primary metric = fruit per hour; learner objective = average reward with a LEAVE action (method decision, 2026-11-05)

**Status: VALID as a decision and a verified implementation (commit 6ce2256; offline checks only, no harvesting result yet).** Decided by the user on 2026-11-05 after R47/R48 and the review of the time discount. Applies to every condition from env-v6 on: [basket], [direct], with and without perception. Nothing measured before is changed; env-v5 results stay as they were reported.

**Decision.**
1. **Primary metric:** orchard throughput in fruit per hour at each policy's best leaving rule, reported over τ = 0, 15, 30, 60, 120, 180 s (headline τ = 30 s). **Clearance per reachable fruit at the same operating point** is reported beside it. Clearance within a fixed budget (R28/R40 style) becomes secondary: kept for comparison with env-v5 and for the ablation.
2. **Learner objective:** average reward (undiscounted). Per decision the reward is 10·(picks − ρ·dt), with dt the decision's modelled seconds and ρ the best achievable rate in fruit per second. There is no discount, and the robot gets a **LEAVE** action.
3. **Time budget:** kept only as a safety cap, set to 2 × nearest-first's longest episode. It is a time-out that bootstraps, like the old budget, and should never bind a sensible policy.
4. **γ-discounted learner:** kept as an optional ablation, `--discounted`, with a 'g' in its model names.

**Why (the justification).**
- **The question is a rate.** The thesis asks which harvesting-cycle design gives the greatest throughput. Over an orchard of independent trees, the long-run rate is E[picks per tree] / E[time per tree + τ] (renewal-reward theorem). A grower's cost per fruit is the robot's cost per hour divided by this number, so it is the quantity that decides whether the system pays for itself.
- **The matching per-tree objective is average reward.** Maximising picks − ρ·(time + τ) on every tree, with ρ the optimal rate, maximises that long-run rate. This is Dinkelbach's method for ratio objectives, and in foraging terms the marginal value theorem (leave a patch when its intake rate drops below the habitat average; Charnov 1976, citation to verify). τ is paid once per tree whatever the policy does, so it enters only through ρ and is not in the reward.
- **The exponential discount answers a different question.**
  - It values a pick at 30 s more than one at 300 s even when the pick rate is the same.
  - Its half-life of 135 s (γ = 0.95, T0 = 10 s) is a free parameter.
  - With positive-only rewards, time after the last pick costs nothing. That is 14–19% of episode time under [direct] (R47), so the learner had no reason to stop failed retries or to leave.
  - The rule ranking did not depend on the half-life (R47). But the discount is not the thesis metric, and an examiner would ask why 135 s.
- **The fixed budget is a design assumption, not a measurement.**
  - The ranking depended on the budget chosen: lam1.0's +8.3 under [direct] exists at 161 s only (R43).
  - The 80%-point budgets leave trees earlier than is throughput-optimal: the best dwell picks about 94% of reachable fruit (R48).
  - A fixed per-tree time is the right model only when the platform moves on a schedule (several arms on one platform, or continuous motion). This thesis models a **stop-and-go platform with one arm, which decides itself when to leave**. That assumption is stated in the thesis, and the fixed-budget clearance remains the metric for the other case.
- **Clearance stays beside it:** fruit left on the tree is lost revenue or needs a human follow-up pass. R48: at the throughput-optimal dwell the two do not conflict on these trees.
- **τ is a modelling parameter** (the rig has no platform). One sim tree is one base station, since the UR5e reaches about 0.85 m, so one station covers about 1 m of canopy face.
  - Station to station on the same tree: about 10–20 s (autonomous; stopping and re-localising dominate).
  - Tree to tree: about 30 s.
  - Manual repositioning: a minute or more.

  These are assumptions, so results are given over the sweep, and any measured τ can be plugged in without re-running anything.

**Implementation (commit 6ce2256).**
- **`cluster_full_tree_hier_env.py`:**
  - OBJECTIVE `average_reward` (default) or `discounted`; RHO; LEAVE_ACTION.
  - Action index N_MAX_FRUIT = LEAVE. It is legal iff a fruit is, so "nothing legal" still ends the episode.
  - LEAVE costs T_DECISION plus, under [direct], the stow move to park (counters `leave_*`). It is terminal and makes the mask empty.
  - `fruit_mask()` is the fruit part of the mask.
  - With RHO None (rule evaluations) the time cost is 0.
- **Perception env:** LEAVE ends the tree without another look. The final look's seconds are charged in the reward.
- **`set_policy.py`:** Q(leave) comes from a head on the pooled set context, so the network stays permutation-equivariant. Models with N actions are unchanged.
- **`masked_dqn.py`:** an exploratory move leaves with probability 0.05, set before any result. Uniform sampling over the legal actions would end about 1 in 6 exploratory moves' trees.
- **`imitation.py`:**
  - Demonstrations store dt and picks. `recompute_rewards` rebuilds the rewards for any ρ, so one demo file serves every Dinkelbach step.
  - Augmented ranking examples rank fruit only.
- **`run_hier_experiments.py`:**
  - Rules choose among fruit only and never leave.
  - `evaluate()` logs every decision (time, selectable fruit, how many of them never failed) and whether the policy left.
  - New settings: NOMINAL_TAU_S 30, RHO_FRUIT_PER_H[_DIRECT], TIME_CAP_S[_DIRECT], DEMO_LEAVE_RULE[_DIRECT]. The trainer refuses to run until they are set.
  - `--discounted` keeps the old objective and the old budget rule.
- **`throughput.py`:** fruit per hour, a ratio of sums, under the leaving rules:
  - `until_done`: as run;
  - `best_cap`: T* chosen on a selection set;
  - `no_fresh`: leave once every selectable fruit has failed;
  - `oracle`: leave at the last pick; a bound, not a policy.

  Also clearance at the operating point and a paired bootstrap (T* re-chosen per resample).
- **`run_hier_eval_only.py`:**
  - Prints the throughput table and the paired difference of each learned model from nearest-first's best_cap.
  - Prints the trainer settings, read from the rules.
  - Runs learned average-reward models under the safety cap.
  - Refuses models with the wrong number of actions.
- **`training_callbacks.py`:** logs hl/fruit_per_hour and hl/left_tree.

**Pre-set rules (fixed before any env-v6 result).**
- ρ (Dinkelbach step 1) = the best rule's best_cap fruit per hour at τ = 30 s on the validation trees, with random excluded.
- Step 2: after training, set ρ to the learned policy's own fruit per hour and fine-tune once, under its own model name.
- The demonstrator's leaving rule is `no_fresh` only if nearest+no_fresh beats nearest until_done at τ = 30 s with a paired 95% interval above 0; otherwise `never`.
- The learner is trained at τ = 30 s and evaluated across the sweep.

**Verification.**
- `offline_checks/check_average_reward.py`: 36 checks covering the mask, LEAVE in basket/direct/perception, rewards and discounts under both objectives, the leave head's equivariance, exploration share, imitation, rules ignoring LEAVE, the throughput formulas against brute force, and the decision log.
- `offline_checks/check_average_reward_learning.py`: a toy tree where quick picks are worth +4.4 and slow ones −73 at ρ = 100 fruit/h, trained with the same DDQN, network and buffer for 12,000 decisions. The learner reaches **114.4 fruit/h (oracle 115.2, never leaving 21.6)** and picks every quick fruit before leaving on 95% of trees.
- The full offline suite (41 files) passes. Checks that test the discounted reward now set `OBJECTIVE = 'discounted'` on their stubs.

**Caveats.**
1. `best_cap` chosen and scored on the same trees is optimistic. For the final tables, T* is chosen on the validation trees and scored on the test trees, which needs review item (e), the 9100+ test switch.
2. The rules' leaving variants do not pay the few-second stow move under [direct]; the learned LEAVE does. That bias favours the rules, so it is conservative for the learner.
3. A learner is tuned to one ρ (τ = 30 s); at other τ the rules' T* is re-chosen per τ, which again favours the rules. A ρ-conditioned network would remove this (future work).
4. The expected gain is modest: in env-v5 the order headroom was a tie, and the leave headroom was about 7%, under [direct] only (R48). The point is that the learner now optimises the thesis metric, so a tie becomes a clean result rather than a mismatch.
5. With demonstrations that never leave, the DQfD-anchored recipe would hold "never leave" through its margin loss. The free-fine-tuning recipe (v8if/v8ifd) uses them only to initialise.

## R46. env-v6: 65 mm fruit (definition, offline, 2026-11-04)

**Why.** The user's species are small sweet oranges, 50–60 mm; 65 mm was chosen to be safe. The OnRobot 2FG7 (datasheet v2.0) grips 35–73 mm externally with the supplied fingers outwards (stroke 38 mm, force 20–140 N, finger length 8.5 mm; silicone fingertips add 1 mm in each direction). The 80 mm fruit of env-v1–v5 could not be gripped by the real gripper.

**What changes.** ORANGE_RADIUS 0.04 → 0.0325, and everything derived from it: fruit spacing (0.09 → 0.075), Gazebo and MoveIt fruit spheres, the perception contact clearance (0.09 → 0.0825), the corridor's fruit term, the grasp point. Unchanged: the gripper envelope (WRIST_RADIUS 0.05), the wood, the leaf count per fruit (35, so smaller fruit are relatively more hidden), the frozen low level v3 (trained at 80 mm; pre-set rule below).

**Offline tree statistics** (same generator, 200 layouts: 30 validation + 170 training seeds; "within reach" = within 0.85 m of the arm base, geometry only, not the IK census):

| fruit | fruit per tree | within 0.85 m of the base |
|---|---|---|
| 80 mm (env-v5) | 12.3 | 3.22 |
| 65 mm (env-v6) | 13.4 | 3.53 |

Smaller fruit pass the spacing and wood gates more often, so trees carry about 9% more fruit and about 10% more within reach. The census (reachable fruit) is recomputed in the V1 run.

**Pre-set rules (ROBUSTNESS_PLAN, env-v6 re-baseline):** budgets = nearest-first's 80% point from the env-v6 rules runs, both topologies, before any env-v6 training; keep low level v3 unless nearest-first's failed-option share exceeds env-v5's by more than 5 points (basket 8.8%, direct 12.7%); one learned recipe everywhere (`--imitation --free-finetune --seeds 0 --steps 2500`).

**Also part of env-v6** (other session, commit 54da3ef, user-approved, before any env-v6 run):
- **Arm speed 60%:** REAL_VEL_SCALE = 0.6 (velocity and acceleration scaling of the real picker; env-v5: 0.1). APPROACH_VEL = DEPOSIT_VEL = 0.6, so every move (approach, retreat, recoveries, carry, escape, final look) is planned and executed in sim at the real scaling. REAL_TRAJ_SCALE = 1: modelled motion time is MoveIt's own duration, no linear rescaling (env-v5: ×5 approach, ×10 carry). The approach goal's hard-coded 0.5 now reads APPROACH_VEL. Unchanged: T_GRASP_RELEASE 4 s, T_DECISION 0.5 s, measured planning time, so seconds per pick do not scale with speed. The real picker node (`oranges26/orange_picker_node.py`, still 0.1) must be set to 0.6 for RQ4.
- **Arm skeleton (review item b):** `vision_model.ur5e_skeleton` follows the real UR5e tubes (10 points, gripper tip last; matches URDF FK to 2e-10 m, `check_arm_skeleton.py`). Used for perception contacts and arm occlusion of the camera. Consequence: the PARKED arm hides 11–16% of visible fruit (R49, re-run after R50), where the old skeleton said 0%.

**Status of earlier results.** R1–R45 remain VALID as the 80 mm (env-v5 and earlier) record. They are not compared with env-v6 numbers; each thesis comparison is made within one version.


---
---
---

# PART C. OLD ENVIRONMENTS (env-v1 … env-v5, and env-v6 before revision 6-R61): RECORD ONLY

**Nothing below this line was measured in the current environment.** It is kept as the record of how the method developed: the first environments, the NILES paper era, env-v5 (80 mm fruit), and the invalid first env-v6 runs. Do not quote any number below as a current result; quote it only as a development step, with its environment version, or re-measure it in Part A. Result files are in the flat `~/agri_ws/experiment_results/` (see `README_FOLDERS.md`). The camera geometry R45/R49 is the latest arm-occlusion measurement and informs the V2b decision; re-measure it at 6-R61 before quoting. Newest first; plumbing-only smoke runs, the INVALID list and the old PENDING list at the end.

## R50. [full knowledge] First env-v6 basket rules run invalid: mutually blocking fruit pairs (2026-11-05)

**Symptom.** `rules_v6` (V1; 2026-11-04 18:53 → 11-05 00:26, one GazeboLinkLost restart at 22:21, resumed): nearest-first cleared **75.6%** of reachable fruit with NO time limit (env-v5 96.0%); every rule 73.7–75.6%. Per tree, e.g. 9000: 7 reachable, 3 picked in 3 options without a single failure, then the mask was empty. The option logs show every remaining reachable fruit with `free_frac` 0, exactly 1 blocker and `n_unlocks` 1: pairs that block each other.

**Cause (my env-v6 change, R46).** The approach corridor is a segment from the flange to the target's CENTRE; another fruit blocks it if it is closer than WRIST_RADIUS + ORANGE_RADIUS = 0.05 + 0.0325 = **8.25 cm** to that segment. The segment ends at the target centre, so a neighbour closer than 8.25 cm to the target blocks EVERY approach, and vice versa. I had set FRUIT_MIN_SEP = fruit + 1 cm = **7.5 cm**. Offline, 200 layouts: **27.2% of fruit on 89% of trees** had such a neighbour. env-v5 used 9 cm = 0.05 + 0.04, i.e. the same rule held implicitly, so env-v5 results are unaffected.

**Fix.** FRUIT_MIN_SEP = WRIST_RADIUS + ORANGE_RADIUS = 0.0825 m (stated as a rule in the code; `check_env_v6.py` asserts it and that no sampled pair is closer). With it: 0% such pairs, 12.9 fruit per tree (200 layouts; 13.4 with the bug, 12.3 at 80 mm). Outputs of the invalid run moved to `eval_v6_INVALID_minsep/`, `census_cache_eval_v6.json_INVALID_minsep`, `supervise/rules_v6_INVALID_minsep/`, `option_logs/v6/basket/rules_v6_INVALID_minsep/` so nothing resumes from them. R49 (other session) sampled trees with the 7.5 cm spacing; re-run 2026-11-05: park 11–16% (was 12–18%), conclusions unchanged.

**Indicative only (from the invalid run, the picks that did happen):** nearest-first took about 70 s for 4.5 picks per tree, roughly 15 s per pick at 60% arm speed (env-v5 at 10%: 42.9 s). The valid number comes from the re-run.

**Open modelling point (not changed).** The corridor treats the gripper as a 5 cm tube right up to the fruit centre, which forbids fruit closer than 8.25 cm centre-to-centre (1.75 cm gap at 65 mm). Touching clusters are therefore not represented. Changing that would need a gripper model near the fruit (fingers around the target) and is a separate decision.

## R49. [camera set-up, geometry] Arm occlusion with the CORRECTED arm model: the parked arm hides 11–16% of the camera's visible fruit (geometry, 2026-11-04; re-run 2026-11-05 after R50)

**Status: PROVISIONAL (geometry; arm modelled as capsules on the URDF centre-line).** Cause: review item (b), fixed today: `vision_model.ur5e_skeleton` now follows the real UR5e tubes (checked against the URDF forward kinematics, `offline_checks/check_arm_skeleton.py`, max error 2e-10 m). The old line through the DH origins put the upper arm 13.8 cm off, on the robot's centre line. Same method as R45 (`offline_checks/arm_view_occlusion_direct.py`; 40 sampled trees for the park breakdown, env-v6 fruit radius 0.0325 m).

| arm posture | hidden (old skeleton, R45) | corrected arm, 7.5 cm spacing (first run, 2026-11-04) | **corrected arm, R50 spacing 8.25 cm (re-run 2026-11-05, current)** |
|---|---|---|---|
| park = deposit pose, radius 0.054 m (real upper-arm radius, ur_description) | 0.0% | 12.4% | **10.9%** |
| park, radius 0.07 m (ARM_VIEW_RADIUS) | 0.0% | 18.3% (20.2% on R45's 25 trees) | **15.9%** (16.5% on the 25 trees) |
| after a direct pick, in the canopy | 18.9% | 25.1% (max 66%) | **23.9%** (max 67%) |
| retraced fully along the approach | 14.4% | 21.7% | **20.2%** |
| ½ / ¾ of the way to park | 5.7% / 1.9% | 18.4% / 18.4% | **16.1% / 15.4%** |
| home pose (arm straight up), radius 0.07 / 0.054 m | — | 13.4% / — | **12.1% / 8.7%** |

**Re-run (2026-11-05).** The first run sampled trees with R50's bug (fruit spacing 7.5 cm, deadlocked pairs); re-run after 1b08fdb with FRUIT_MIN_SEP 0.0825 (40 trees, 12.0 fruit per tree, 414 visible fruit; posture rows on 25 trees with `arm_view_occlusion_direct.py`; park/home rows with a scratch variant of it at both radii). All numbers drop 1–2.5 points (fewer, more spread-out fruit); the ordering and every conclusion below are unchanged. Current figures: park 11–16%, in canopy 24%, final look from park 24% → 16%.

At park, the blocking is the **upper-arm tube** alone (18.1% by itself; elbow knuckle 5.6%, forearm 0.7%, everything else 0): it stands vertically at y = +0.137 m, z 0.16–0.59 m, between the camera (−0.57, −0.19, 0.07) and the lower front canopy.

**Consequences.** (1) Every basket + perception look is taken with the arm at park, so all perception results so far (R33–R37, demos v8p, the camera-mount study R31/R32 with "arm occlusion 1–2 points") understated arm occlusion by roughly 11–16% of visible fruit. They are env-v5 results and are superseded by env-v6 anyway; the env-v6 perception runs will use the corrected arm. (2) The final look from park (R45, fix a) still helps under direct, but less than R45 said: 24% → 16% hidden (re-run; first run 25% → 20%), not 19% → 0%. (3) The camera mount (R32) was chosen with the wrong arm; it should be re-checked with the corrected arm at park before the env-v6 perception baselines, and on the real rig (arm at the deposit pose, look at the live image). Options if the re-check is bad: move the camera (it is movable), or change the park/deposit pose so the upper arm leaves the camera–canopy sight lines. Decision for the user.

## R48. [basket] + [direct] [full knowledge] Orchard throughput (fruit per hour) and the throughput-optimal dwell per tree (offline, 2026-11-04)

**Status: VALID as an analysis of env-v5 records; numbers use the env-v5 time model (arm at 10% speed), so they are illustrative for env-v6 (60%).** Question (user, 2026-11-04): what should the primary efficiency metric be for a throughput thesis? Metric: fruit per hour over an orchard = picks / (time on the tree + τ), τ = travel time to the next tree (a modelling parameter; the lab rig has no platform). Leaving rule: leave at a common dwell cap T or when nothing is selectable, T* = the cap that maximises fruit per hour; also "stay until nothing is selectable" and the oracle "leave at the last pick". Rules ran with no time limit, so this is exact from logged pick times (all fruit picked). Paired bootstrap over the 30 validation trees, 1,000 resamples (T* re-chosen per resample). Inline script, 2026-11-04 (to move into `offline_checks/` with the env-v6 analysis).

| τ | [basket] nearest | [direct] nearest | [direct] lam1.0 | direct − basket (nearest) | [direct] lam1.0 − pooled nearest |
|---|---|---|---|---|---|
| 15 s | 80.0 /h, T* 420 s, clr 94% | 122.0, T* 250 s, clr 94% | 134.0 | **+42.0 (+32.8 to +55.3)** | +8.6 (−1.7 to +18.0) |
| 30 s | 75.9, T* 420 s | 112.6, T* 250 s | 122.8 | **+36.7 (+27.8 to +47.9)** | +7.2 (−1.1 to +15.8) |
| 60 s | 68.8, T* 420 s | 97.6, T* 250 s | 105.4 | **+28.8 (+21.4 to +38.1)** | +5.2 (−1.8 to +11.6) |
| 120 s | 58.0, T* 535 s | 77.1, T* 290 s | 82.0 | **+19.1 (+13.1 to +25.6)** | +3.1 (−1.2 to +7.0) |

Leaving rule, [direct] nearest at τ = 30 s: best cap 112.6 /h; stay until nothing is selectable 105.3; leave at the last pick (oracle) 120.2. [basket]: all three within 0.4 /h.

**Reading.** (1) The throughput-optimal dwell is long: at T* about 94% of reachable fruit are picked in both conditions. The pick rate stays roughly constant until a tree is nearly cleared, so (marginal value theorem) leaving early does not pay; the 80%-point budgets (243 s / 161 s) model a robot that leaves trees earlier than throughput would. "Time first" and "high clearance" do not conflict on these trees. (2) The leaving decision only matters under direct, where failed retries after the last pick (R47) cost about 7% (oracle 120 vs 105 /h); under basket there is nothing to gain. (3) Fruit to fruit beats the basket at every τ, by 19–42 fruit per hour (the gap shrinks as travel between trees grows); this depends on the carry time, i.e. on the arm speed (env-v6 re-measures it). (4) lam1.0 vs nearest-first under direct: +3 to +9 /h, intervals include 0, consistent with R43. (5) T* is chosen on the same trees it is scored on (optimistic): for the final tables, choose T* (or the leaving rule) on the validation trees and score on the test trees.

## R47. [basket] + [direct] [full knowledge] + [camera] Time discount: rule ranking vs the discount strength, and time spent after the last pick (offline, 2026-11-04)

**Status: VALID (offline re-analysis of R28 / R34 / R40 records; rules only, which do not read the discount, so re-scoring is exact).** Question (user, 2026-11-04): is the framework handling time discounting correctly for the task? Script: scratchpad (inline, 2026-11-04); same pairing and 20,000 resamples as R43.

**(1) Rule ranking under different discount strengths** (sum over reachable picks of 10 · 0.5^(t / half-life); the training discount is half-life 135 s = 0.95 per 10 s). Rule − nearest-first (direct: − pooled nearest + quickest), discounted picks per tree:

| half-life | [direct] lam1.0 | [direct] random | [basket] lam1.0 | [basket] random | [basket] easiest |
|---|---|---|---|---|---|
| 30 s | +0.34 (−1.09 to +1.68) | −1.12 (−2.73 to +0.31) | −0.13 | −0.78 (−1.59 to −0.03) | −1.01 (−1.71 to −0.33) |
| 70 s | +0.84 | −2.90 (−5.62 to −0.63) | −0.61 | −2.06 | −1.92 |
| **135 s (used)** | +0.80 (−0.62 to +2.15) | −3.75 (−7.45 to −0.86) | −1.02 | −2.62 | −2.19 |
| 300 s | +0.43 | −3.92 (−8.73 to −0.34) | −1.35 | −2.42 | −2.08 |
| none (count) | −0.33 | −3.33 | −1.67 | −1.00 | −1.67 |

The ranking does not depend on the discount strength: lam1.0 ties nearest-first at every half-life in both conditions; random (and easiest under basket) are worse wherever time is valued. The choice of γ = 0.95 per 10 s does not drive any rule-level conclusion.

**(2) Time after the last pick** (episode end − last pick; time the discount treats as free, because there is nothing left to delay):

| | mean | median | 90th pct | max | share of all episode time |
|---|---|---|---|---|---|
| [basket] nearest / random | 0.1 / 0.3 s | 0 | 0.5 | 1.0 / 8.9 s | 0% |
| [basket] + perception nearest / random | 13.8 / 12.4 s | 0 | 12.4 / 50.2 | 183 / 148 s | 6% / 5% |
| [direct] nearest / random | 26.2 / 40.5 s | 0 | 31.8 / 29.5 | 349 / 858 s | **14% / 19%** |

**Reading.** On most trees nothing happens after the last pick, but under direct a minority of trees spend minutes on failed attempts after it (stuck in-canopy postures, retries up to the caps), 14–19% of all time. A time-discounted objective gives no incentive to cut this (no future pick to delay), and the within-budget metric does not see it either; a throughput (fruit per hour, orchard) objective would. Report it as a cost of the topology and as a limitation of the discounted objective; candidate remedy = average-reward formulation with a "move on" decision (not implemented).

## R45. [direct] [camera set-up, geometry] Arm occlusion of the global camera after a fruit-to-fruit pick, and how to clear it (geometry, 2026-11-04)

**SUPERSEDED in its numbers by R49 (same day): measured with the old arm skeleton (upper arm 13.8 cm off). With the corrected arm, park itself hides 11–16% (R49 re-run after R50), so the gain of the final look from park is 24% → 16%, not 19% → 0%. The ordering (in canopy > retrace > park) still holds.**

**Status: PROVISIONAL (geometry only; arm model approximate).** Question (user, 2026-11-04): before the episode ends under direct + perception, should the arm go to the park pose or only retrace a few steps of its approach to clear the camera's view? Script: `offline_checks/arm_view_occlusion_direct.py`. Postures: 824 post-pick arm states from `demos_nearest_v8d.npz` (direct, nearest-first, training seeds 50000–50149) and the start of each approach. Fruit: 25 offline-sampled trees. Hidden = > 50% visible without the arm, ≤ 50% with it. Paths are straight lines in joint space (an approximation). The arm skeleton puts the upper arm 13.8 cm off the real tube (review item b), so treat the numbers as approximate.

| arm posture | visible fruit hidden by the arm: mean (75th pct, max) |
|---|---|
| after a pick, in the canopy | **18.9%** (26.9%, 60.2%) |
| retraced ¼ / ½ / all the way back along the approach | 16.1% / 14.8% / **14.4%** (22.1%, 58.7%) |
| ¼ / ½ / ¾ of the way to park | 9.9% / 5.7% / 1.9% (3.5%, 11.4%) |
| at park | **0.0%** |

**Reading.** (1) Under direct, the arm in the canopy hides about a fifth of the fruit the camera could see (camera-study figure "1–2 points" was for the parked arm). (2) Retracing does not clear the view: 97% of direct approaches start at the previous fruit, inside the canopy, so even a full retrace leaves 14% hidden. (3) The view clears only on the way to park (≤ 2% from three quarters of the way). → Supports taking the final look before an episode ends from park, not from a retrace (decision pending with the user). (4) Looks taken during a direct + perception episode (after each pick) are partly blocked by the arm; that is a real cost of the topology and stays.

## R44. [full knowledge] Per-fruit planner choice and planner repeatability (offline, 2026-11-04)

Question (user, 2026-11-04): could the planner be chosen per fruit, e.g. RRTConnect for one orange and EST for another? Data: the 15-tree benchmark of 2026-10-05 (`planner_benchmark_20261005_1643_direct.csv`; 142 approach problems from the deposit pose, RRTConnect and EST, 2 repeats each, 4 s, env-v1 geometry), plus the two 22-problem runs with BKPIECE / EST / RRTConnect / RRT*.

| | 142 problems (RRTConnect, EST) | 22 problems, 4 planners (10-05) | 22 problems, 4 planners (10-04) |
|---|---|---|---|
| RRTConnect alone | 69% | 77% | 36% |
| best planner per problem (oracle) | 70% | 77% | 36% |
| problems solved by another planner but never by RRTConnect | 0 | 0 | 0 |
| unsolved by every planner / solved every time by all / mixed | 43 / 98 / 1 | 5 / 16 / 1 | 14 / 6 / 2 |

RRTConnect repeatability (142 problems): the two repeats agree on success in 141/142; on the 98 problems solved twice, motion time at real speed 18.9 s on average, difference between the two solutions median 0.1 s (1%), 90th percentile 4.4 s.

**Reading.** (1) The outcome is set by the problem, not the planner: a per-fruit planner portfolio could add at most about 1 point and is not worth building. (2) On a FIXED problem the planner is nearly deterministic in success and mostly in time, so the large execution noise between runs of the same rule (per-tree SD ≈ 18 points under fruit to fruit, R40) is not planner randomness on a given problem. Its likely sources are the problem itself changing between runs (IK goal choice, the arm's start posture after previous moves, Gazebo settling), small time differences moved across the budget threshold (R42, R43). Caveats: env-v1 geometry, starts from the deposit pose only (fruit-to-fruit starts inside the canopy are untested; ROBUSTNESS_PLAN E10), 2 repeats.

## R43. [direct] + [basket] [full knowledge] Budget sensitivity: the lam1.0 advantage is specific to the 161 s threshold (offline, 2026-11-04)

**Status: VALID (offline re-analysis of R28/R30/R39/R40/R41 records; no new runs).** It qualifies R40 finding 2 and the "−7.2 vs lam1.0" in R41; it does not change any number in them. Script: `offline_checks/budget_sensitivity.py`. Source: `eval_v5_direct/eval_baselines_partial_v5_direct.json`, `eval_v5/eval_baselines_partial_v5.json` (logged completion times of reachable picks). Paired by tree, 30 validation trees, 20,000 resamples. Code at commit 7085645 (analysis only).

**[direct] lam1.0 − nearest-first by budget** (quickest = replicate of nearest-first under direct):

| budget | vs nearest | vs quickest (replicate) |
|---|---|---|
| 120 s | +6.8 (+1.5 to +12.2) | +6.5 (+1.3 to +11.7) |
| 140 s | +6.6 (+1.2 to +12.2) | +2.4 (−2.6 to +7.5) |
| **161 s (set)** | **+8.3 (+2.8 to +14.1)** | **+3.3 (−1.5 to +8.4)** |
| 180 s | +5.2 (−0.1 to +11.5) | +0.9 (−3.8 to +5.8) |
| 200 s | +3.8 (−0.6 to +8.9) | +2.1 (−2.2 to +6.5) |
| 243 s | +1.5 (−2.0 to +5.0) | −1.3 (−3.9 to +0.7) |

**Threshold-free: area under the clearance-over-time curve** (mean clearance over T = 0, 5, …, 300 s), points:
- [direct] vs pooled nearest+quickest: lam1.0 +1.6 (−0.9 to +4.0); lam0.5 +0.1; easiest −0.6; tsp −0.4; keystone −3.1 (−8.4 to +0.7); **random −5.5 (−10.8 to −1.2)**; v8ifd best / 2,500 / end −1.6 / +0.4 / −0.7 (all intervals include 0). **lam1.0 − learned (mean of 3) +2.3 (−0.7 to +5.1).**
- [basket] vs nearest: every rule and learned model within (−2.0, +0.9) and tied, except **easiest −4.5 (−7.2 to −1.9)** and **random −5.3 (−8.7 to −2.0)**. Same picture as R28/R30/R39.

**Reading.** (1) The direct-condition lam1.0 effect peaks at the calibrated budget and is significant against nearest-first's replicate only at 120 s; without a threshold it is +1.6 and tied. With R42 (the same gap in training-objective units equals the replicate gap), the claim "lam1.0 beats nearest-first under direct" is NOT supported as a general result; at most "at budgets near 120–160 s, one run". (2) Likewise "learned is 7.2 points below lam1.0" holds at 161 s only; threshold-free it is a tie. (3) The robust findings are unchanged: random is worse than nearest-first in both conditions, and the basket ties hold with or without a threshold. (4) For the test trees: pre-register the AUC (or the full curve) as a co-primary metric next to clearance at the budget, and repeat nearest-first (two runs) so a replicate gap is available.

## R42. [full knowledge] Training objective vs evaluation metric: alignment and signal size (offline, 2026-11-04)

Question (user, 2026-11-04): is the break-even of learned and rule-based ordering a symptom of the reward or the approach? Check: score every evaluated arm with the TRAINING objective, the time-discounted pick count sum_k 10 * 0.95^(t_k / 10 s) over the logged completion times of reachable picks, and compare with the evaluation metric. Same 30 trees, paired, 20,000 resamples. Script: scratchpad `objective_check.py`.

| [direct], 161 s | clearance − nearest | discounted picks − nearest (nearest = 38.71 per tree) |
|---|---|---|
| quickest (= replicate of nearest-first) | +5.0 (−1.2 to +11.3) | +1.47 (−0.06 to +3.17) |
| lam1.0 | +8.3 (+2.7 to +14.2) | +1.54 (−0.07 to +3.14) |
| lam0.5 | +4.1 | +0.29 |
| tsp | +2.5 | +0.68 |
| random | −6.7 (−14.6 to +0.8) | −3.02 (−6.73 to +0.01) |
| v8ifd best / 2,500 / end | +0.1 / +2.6 / +0.4 | −0.94 / +0.34 / +0.33 |

[basket], 243 s (nearest = 30.33): every rule and learned model within ±1.0 discounted picks of nearest except easiest −2.19 and random −2.62. Rank correlation of the two measures across arms: 0.87 [direct], 0.95 [basket].

**Reading.** (1) The reward is aligned with the metric: arms the metric ranks higher, the objective ranks higher. (2) The headroom the learner would have to discover is about 1.5 discounted picks per tree (≈ 0.25 per decision, against a pick reward of 10), no larger than the difference between two runs of the same rule. A Q-network trained on ~3,000 decisions cannot resolve that, and its flat Q values (top-2 gap ≈ 1) are a correct description of the landscape, not a failure to learn. (3) The +8.3 clearance gap of lam1.0 comes from small time savings that move picks across the 161 s threshold; the metric amplifies what the objective sees as noise-sized. Not checked: Q calibration against realised returns (the trainer deletes its replay memory when a seed finishes).

## R41. [direct] [full knowledge] Learned sequencer v8ifd vs the fruit-to-fruit rules (D3 + D4)

**Training (D3), 2026-11-02 16:25 → 2026-11-03 15:25.** `--direct --imitation --free-finetune`, demos `demos_nearest_v8d.npz` (865). **Recipe deviation:** the command lacked `--seeds 0 --steps 2500` (v8if had both), so it trained the defaults: **3,000 decisions per seed** (v8if: 2,500; exploration therefore decays over 900 decisions instead of 750) and continued into seed 1. User decision: finish seed 1, skip seed 2 (stopped at 15:25 when seed 2 was announced; no seed-2 files).
- Seed 0: 39,433 s, attempt 1, no restarts; pretraining agreement 0.28 → 0.997; best-by-training-reward = snapshot 1,250 (same step as v8if); training reward 42–49 per tree throughout.
- Seed 1: 18,383 s of training after two GazeboLinkLost restarts (05:11, 10:16; resumed from checkpoints); best = snapshot 2,000.
- To match v8if's length, D4 also evaluates snapshot 2,500.

**Evaluation (D4) seed 0, 30 validation trees, 161 s, paired by tree, 20,000 bootstrap resamples.** Rules reused from R40 (same file, META topology = direct).

| v8ifd seed 0 model | within 161 s | no limit | vs nearest-first | vs pooled nearest + quickest | vs lam1.0 | failed options | s per pick |
|---|---|---|---|---|---|---|---|
| best = snapshot 1,250 | 80.5% | 92.8% | +0.1 (−6.5 to +6.3) | −2.5 (−8.3 to +2.8) | −8.2 (−15.3 to −1.5) | 11% | 28.5 |
| snapshot 2,500 (v8if's length) | 83.1% | 95.0% | +2.6 (−3.4 to +8.8) | +0.1 (−5.0 to +5.5) | −5.7 (−10.6 to −0.8) | 12% | 26.1 |
| end of training (3,000) | 80.9% | 96.3% | +0.4 (−7.1 to +7.7) | −2.1 (−9.1 to +4.7) | −7.8 (−14.9 to −0.9) | 10% | 27.1 |
| **mean of 3** | **81.5%** | | **+1.0 (−4.2 to +6.3), p = 0.69** | **−1.5 (−5.9 to +2.9)** | **−7.2 (−11.9 to −2.4), p = 0.003** | | |

Rules (R40, same file): nearest 80.4, quickest 85.5, easiest 79.6, lam0.5 84.6, **lam1.0 88.7**, keystone 79.6, random 73.8, tsp 83.0.

**H2 (fixed in advance):** learned gain over nearest-first, direct minus basket, per tree, mean of 3 models each: basket v8if −1.0 (−4.7 to +2.4) at 243 s; direct v8ifd +1.0 (−4.1 to +6.2) at 161 s; **contrast +2.1 (−4.5 to +8.9), p = 0.55 → not supported.** With the pooled direct baseline: −0.4 (−6.0 to +5.3).

**Same recipe, the two conditions (v8ifd − v8if, same trees):** each at its own budget +2.0 (−1.9 to +5.9); both at 243 s +14.1 (+8.4 to +20.0); no limit −1.4 (−5.8 to +2.6). The cycle, not the learner, makes the difference.

**Budget sensitivity:** mean of 3 − nearest at 120/140/161/180/200 s = −0.1/+0.8/+1.0/+1.5/+0.7; − lam1.0 = −6.8/−5.8/−7.2/−3.7/−3.1. The conclusion does not depend on the budget.

**Agreement with nearest-first on the 865 direct demo states (R38 method):** seed 0: 99.7% (step 0) → 97.7% (500) → 94.7% (1,250) → 91.3% (1,500) → 75.8% (2,000) → 76.4% (2,500) → 67.2% (3,000); median top-2 Q gap 25.6 → 1.0. Seed 1: 99.5 → 92.6 → 69.9 → 67.7%, gap 0.93. Same drift as v8if (70.9%, 0.75): free of the margin, the policy departs from nearest-first on a third of the decisions, with near-flat Q values, and does not score better.

**Health:** start rejections 0 (best), 20 (snapshot 2,500), 71 (end; 16.6% of 433 executions, a Gazebo settling artefact retried by the env; 2 unresolved on tree 9012). Alert trees across all arms of the direct file: 9000, 9004, 9005, 9007, 9008, 9013, 9016, 9018, 9022, 9024. Without them: mean of 3 vs nearest −1.2 (−6.3 to +4.3), vs lam1.0 −5.2 (−11.1 to +0.9).

**Reading:** under fruit to fruit the order matters (lam1.0 +8.3, R40), but the learned sequencer does not find that headroom: it ties nearest-first and stays 6–8 points below lam1.0 in every saved model. Caveats: one seed evaluated (seed 1 trained, not yet evaluated); 30 trees with execution noise about 2× basket; lam1.0 was chosen as the best rule after D1, which flatters it; the test trees (9100–9189) are needed before quoting the lam1.0 gap as a population effect.

## R40. [direct] [full knowledge] Fruit-to-fruit rules on the validation trees (D1) and the basket comparison

**Status: VALID, one run per rule. Condition: [direct]** (docs/FRUIT_TO_FRUIT_PLAN.md). Run `rules_v5d`, 2026-11-01 15:42 → 21:20 (one attempt, 0 tracebacks). Command: `run_hier_eval_only.py --direct`. Validation trees 9000–9029, env-v5, full knowledge, low level v3 frozen; META `topology: direct`. Same trees and the same reachable fruit as basket R28 (census shared; 195 reachable fruit; seeds and per-tree counts checked identical). Paired, 95% bootstrap over trees (20,000).

**Budget (rule fixed before the run):** nearest-first's 80% point = **161 s** (75%: 141 s, 85%: 175 s). Set as `TIME_BUDGET_S_DIRECT = 161.0`. For reference: best arm's 80% point 138 s (lam1.0); nearest-first's replicate (quickest, below) 146 s; the two pooled 149 s.

| rule [direct] | within 161 s | vs nearest (95%) | better / worse / equal | no limit | failed options | s per pick | MoveIt start rejections | escapes ok / failed |
|---|---|---|---|---|---|---|---|---|
| nearest-first | 80.4% | — | — | 96.0% | 12.7% | 29.3 | 179 (2 stuck trees) | 10 / 17 |
| quickest (= nearest-first replicate, see below) | 85.5% | +5.0 (−1.2 to +11.3) | 11 / 4 / 15 | 97.4% | 5.9% | 25.6 | 0 | 12 / 0 |
| easiest | 79.6% | −0.8 (−7.8 to +5.9) | 9 / 8 / 13 | 97.4% | 5.5% | 27.6 | 42 | 10 / 1 |
| lam0.5 | 84.6% | +4.1 (−1.3 to +9.7) | 7 / 2 / 21 | 94.4% | 9.0% | 26.2 | 25 | 10 / 8 |
| **lam1.0** | **88.7%** | **+8.3 (+2.7 to +14.0)** | 13 / 3 / 14 | 96.1% | 7.9% | 25.3 | 116 | 9 / 7 |
| keystone | 79.6% | −0.8 (−8.0 to +5.9) | 7 / 6 / 17 | 93.2% | 12.6% | 27.3 | 68 | 14 / 12 |
| random | 73.8% | −6.7 (−14.5 to +0.8) | 6 / 11 / 13 | 93.1% | 18.7% | 36.0 | 76 | 12 / 29 |
| tsp (exact open-path TSP, Cartesian) | 83.0% | +2.5 (−4.4 to +9.2) | 8 / 5 / 17 | 94.7% | 10.2% | 26.5 | 74 | 9 / 12 |

(Start rejections and escapes from `health_per_tree.csv`; MoveIt's own log counts in `health_moveit_per_arm.csv` are higher: nearest 211 = 37%, random 116 with 88 start states in collision.)

- **quickest is a replicate of nearest-first under direct.** With the arm's current position as the start, quickest's key is the same distance as nearest-first's (it differs only on exact ties), so the two make the same choices and differ only by execution randomness (planning times, Gazebo settling, stuck cascades). Their difference, +5.0 (−1.1 to +11.3), per-tree SD **17.7**, is therefore a direct measurement of the run-to-run noise under direct, about twice basket's (R28/R37: per-tree SD ≈ 8–10). The fair reference for the other rules is the **mean of the two** (pooled nearest-first).
- **lam1.0 is the first rule to beat nearest-first.** vs nearest-first alone +8.3 (+2.7 to +14.0), p = 0.003, below the Holm threshold for 7 rules (0.007); **vs pooled nearest-first +5.8 (+1.5 to +10.3)**; vs quickest alone +3.3 (−1.5 to +8.3). Across budgets vs nearest-first: 138 s +5.8, 150 s +5.7, 161 s +8.3, 175 s +5.2, 200 s +3.8; vs pooled at 146 s +4.8 (+0.8 to +8.8), 153 s +3.3 (−1.2 to +8.2). Excluding the 8 trees with a stuck cascade in any arm: +5.9 (0.0 to +11.9). **Reading:** a real but modest gain (about 4–6 points), at the edge of the noise; lam1.0 prefers fruit away from the wood, which fails less (7.9% vs 12.7%) and leaves the arm in fewer cramped in-canopy postures. Confirm on the test trees.
- **Routing does not help:** tsp vs pooled nearest-first 0.0 (−6.5 to +6.0). The shortest Cartesian tour is not the quickest harvest: pick time is dominated by planning, the 4 s grasp/release, the retreat and joint-space motion, not by straight-line travel between fruit 0.1–0.3 m apart (about 5–7 fruit per tree). This answers the plan's "routing headroom" question: nearly none on trees of this size.
- **Order spread (H1).** Range of the sensible rules: direct 79.6–88.7% (9.1 points) vs basket 76.9–81.0% (4.1 points). Per-tree contrasts (direct spread − basket spread, each at its own budget): **lam1.0 +10.2 (+3.4 to +17.3)**, quickest +5.7 (−1.3 to +12.8), lam0.5 +3.6 (−3.7 to +11.1), random +0.0 (−7.8 to +7.8). **H1 is supported for the occlusion-aware rule (lam1.0), not for the random floor**: a bad order costs about the same in both conditions (random −6.7 vs nearest in both; −9.2 vs pooled nearest under direct), but a good order gains only under direct. Caveat: lam1.0 was singled out after the run; the pre-registered contrast set (FRUIT_TO_FRUIT_PLAN §5) was random − nearest and best rule − nearest, and the best rule is chosen from the data in both conditions.
- **Direct vs basket, same rule, same trees:** seconds per pick, nearest-first 29.3 vs 42.9 (−32%); no limit −0.1 (−4.3 to +3.6) (the same fruit get picked); at each condition's own budget 0.0 by construction (both at the 80% point); **at a common 243 s, direct +13.5 (+7.5 to +19.6)** for nearest-first, +11.0 to +19.4 for every rule. Dropping the basket trip makes the robot about a third faster per fruit, with the catch net as the physical assumption.
- **Low-level decision rule (set in FRUIT_TO_FRUIT_PLAN §3):** nearest-first's failed options 12.7% under direct vs 8.8% under basket = +3.9 points (pooled with its replicate 9.3%, +0.5) < +5 → **keep low level v3 frozen**, no retraining.
- **Health: a cost of operating inside the canopy.** Without a return to park after each pick, the arm stays among the branches: MoveIt start-state rejections rise from 0.4–3% (basket) to 0–37% per rule, start states in collision appear (up to 88 for random), and the escape to park after a failed option fails in 86 of 172 cases (it is planned from the same cramped state). Stuck cascades (≥ 50% failed options or ≥ 20 rejections) hit 8 trees in some arm: 9000, 9004, 9005, 9008, 9013, 9016, 9018, 9024 (9024 under 4 rules, 9008 under 2). This is the main source of the doubled noise. Not fixed (avoid fix spirals): it is reported as a property of the condition, and the learner sees it too. Candidate mitigation if it blocks the learned comparison: a joint-space escape that ignores the start-state collision for its first few centimetres (a retreat), decided by a rule fixed in advance.
- **Implications for D2–D4.** (1) The learned direct sequencer must be compared with pooled nearest-first AND with lam1.0 (the new strongest rule). (2) With per-tree replicate SD 17.7, 30 trees resolve only differences of about 6–7 points; the final direct claims need the 90 test trees (and ideally a second nearest-first run on them). (3) Demonstrations stay nearest-first (plan §4, consistent with basket); free fine-tuning (R39 decision).
- Sources: `experiment_results/eval_v5_direct/` (eval_baselines_partial_v5_direct.json, eval_curves_v5_direct.json, health_*), `supervise/rules_v5d/`; basket from `eval_v5/` (R28). The analysis script logic: per-tree clearance from `reach_times` at T, paired bootstrap; two-sided bootstrap p with Holm over the 7 rules.

## R39. [full knowledge] Anchor test: v8if, imitation start without the margin in fine-tuning (training + offline)

**Status: VALID, one seed (training, offline diagnostic and validation-tree evaluation).** Run `train_v8if_s0`, 2026-10-31 18:29 → 2026-11-01 05:09 (302.7 min of training, 2 attempts: one GazeboLinkLost at 00:05, resumed from the 1,250 checkpoint as designed). Command: `run_hier_experiments.py --imitation --free-finetune --seeds 0 --steps 2500`. Same pretraining as v8i (841 nearest-first demos, 6,000 DQfD steps, agreement 0.25 → 0.99); then plain `SequencerDDQN` (Double DQN + SMDP, no margin term), demos kept in replay as ordinary transitions. Everything else as v8i (R30).

**Agreement with nearest-first** (R38 method: masked greedy choice on the 841 states of `demos_nearest_v8.npz`; "> 1" = the 87% of states with more than one legal target; gap = median Q(top-1) − Q(top-2) on those states):

| decisions | v8if agreement | v8if (> 1) | v8if gap | v8i agreement (with margin) | v8i gap |
|---|---|---|---|---|---|
| 0 (after pretraining) | 99.0% | 98.9% | 19.1 | 99.0% | 19.1 |
| 250 | 98.7% | 98.5% | 14.8 | 98.6% | 13.9 |
| 500 | 96.9% | 96.4% | 10.9 | 98.1% | 13.6 |
| 750 | 97.7% | 97.4% | 7.4 | 98.6% | 11.0 |
| 1,000 | 96.7% | 96.2% | 3.9 | 98.8% | 10.3 |
| 1,250 (= v8if "best") | 91.3% | 90.0% | 2.45 | 99.2% | 8.6 |
| 1,500 | 82.9% | 80.3% | 1.46 | 97.6% | 8.8 |
| 1,750 | 77.3% | 73.9% | 1.01 | 98.5% | 8.7 |
| 2,000 | 85.6% | 83.4% | 1.45 | 98.3% | 8.4 |
| 2,250 | 85.9% | 83.7% | 1.29 | 98.6% | 8.4 |
| 2,500 | 76.8% | 73.3% | 0.84 | 98.6% | 7.0 |
| end of training | 70.9% | 66.5% | 0.75 | 98.3% | 7.3 |
| (v7, from scratch, env-v4, R38) | 67–68% | 62–63% | 0.41–0.44 | | |

**Training metrics** (TensorBoard, mean of the logged 100-episode rolling values per bin; v8if / v8i):

| decisions | reward per tree | picks per tree | failed options | tree time (s) |
|---|---|---|---|---|
| 0–500 | 39.3 / 38.8 | 4.96 / 4.92 | 4.4% / 4.6% | 223 / 223 |
| 500–1,000 | 40.5 / 39.9 | 5.22 / 5.16 | 5.2% / 5.0% | 224 / 226 |
| 1,000–1,500 | 42.1 / 42.1 | 5.15 / 5.16 | 4.9% / 4.8% | 221 / 225 |
| 1,500–2,000 | 40.4 / 41.6 | 5.09 / 5.14 | 4.6% / 11.1% | 221 / 225 |
| 2,000–2,500 | 41.5 / 40.9 | 5.19 / 5.25 | 6.1% / 4.8% | 229 / 232 |

(The training trees are random draws and ε = 0.05 after 750 decisions, so these are noisy; they are not paired comparisons.)

- **Finding 1 — the margin was the anchor (R38 finding 1 confirmed).** Without the margin the policy leaves nearest-first steadily: agreement 99% → 71%, Q gap 19 → 0.75. With the margin (v8i) agreement stays at 98–99% with a gap of about 7–9 for the whole run. The departure starts once ε has reached its floor (about 750 decisions) and the gap has closed below about 4.
- **Finding 2 — the freed policy finds no better training score.** Reward, picks and failed options are the same as v8i throughout. The Q values become nearly flat between the top candidates (gap 0.75 reward units, under a tenth of a pick), i.e. the learner judges many targets as about equally good. This is what R38 finding 2 predicts for the basket (star) topology: the order hardly changes the outcome, so RL has no signal to prefer any rule.
- **Near-ties make the greedy choice unstable.** Snapshot 2,500 and the end-of-training model are a few gradient steps apart, yet agree with nearest-first on 76.8% vs 70.9% of states; 2,000/2,250 rise back to 86%. With gaps below one reward unit, small weight changes flip many choices.
- **Which models to evaluate.** "Best" (chosen by training reward) is snapshot 1,250 (identical weights; 91% agreement). The evaluation runs best + end of training (71%) automatically; add snapshot 1,750 (77%) as the third model (not 1,250, which would repeat "best").
- **Prediction, fixed before the evaluation:** a tie with nearest-first on the 30 validation trees (all differences inside the ±5-point noise floor, R37). If v8if is ≥ 5 points better than nearest at 243 s on the mean of its 3 models, that would contradict R38 finding 2 and is followed up; otherwise the result supports "the order has little headroom under the basket topology", and the fruit-to-fruit condition (docs/FRUIT_TO_FRUIT_PLAN.md) is the test of whether headroom appears with travel. Per the D3 rule in that plan, free fine-tuning is used for the direct condition if v8if is at least as good as v8i.
- **Evaluation (FINAL; run `eval_v8if_s0`, 2026-11-01, attempt 3 of the command after two power cuts at 12:16 and ~12:28 — the interrupted attempts saved nothing by design; this attempt 12:45 → 15:09, one supervisor attempt; rule and v8i records untouched).** Validation trees 9000–9029, env-v5, full knowledge, budget 243 s, paired vs the R28 rules (95% bootstrap over trees, 20,000):

| arm | same choice as nearest (demo states) | within 243 s | vs nearest (95%) | better / worse / equal | excl. 9007 + 9017 | no limit | failed options | MoveIt start rejections |
|---|---|---|---|---|---|---|---|---|
| nearest-first (R28) | 100% | 80.5% | — | — | — | 96.0% | 8.8% | 2.2% |
| v8i best (R30, with margin) | 99.2% | 81.1% | +0.6 (−4.1 to +4.9) | 9 / 5 / 16 | +1.5 (−3.2 to +5.7) | 97.3% | 6.9% | 7.8% |
| v8if best (= snapshot 1,250) | 91.3% | 79.3% | −1.2 (−6.7 to +3.6) | 6 / 5 / 19 | +0.5 (−4.0 to +4.7) | 95.7% | 14.0% | 25.2% (169 on tree 9007) |
| v8if snapshot 1,750 | 77.3% | 80.0% | −0.5 (−4.2 to +3.2) | 5 / 6 / 19 | +0.4 (−3.1 to +4.0) | 97.8% | 5.0% | 0.4% |
| v8if end of training | 70.9% | 79.0% | −1.4 (−5.7 to +2.3) | 5 / 6 / 19 | +0.8 (−2.1 to +3.7) | 94.8% | 9.8% | 17.5% (85 on tree 9017) |
| **mean of the 3 v8if models** | | **79.4%** | **−1.0 (−4.7 to +2.3)** | | | | | |
| mean of the 2 v8i models | | | −0.8 (−4.8 to +2.9) | | | | | |
| **v8if (mean of 3) − v8i (mean of 2)** | | | **−0.3 (−2.6 to +2.1)** | | | | | |

- **Reading: the prediction held, a tie.** Freed from the margin, the policy chooses differently on up to 29% of nearest-first's states and scores the same (every model within ±1.5 points; mean −1.0). Combined with Finding 2 (same training reward, near-flat Q values), this is direct evidence that **under the basket topology many orders are about equally good**, so the ties in R26/R30/R37 are not only an artefact of the anchor: removing the anchor changes the policy, not the outcome. R38 finding 2 is supported.
- **Health:** the higher failed-option and start-rejection numbers of two models are each one stuck tree (start-state rejection cascade after a folded in-canopy posture, as on 9008/9018 in R28): best on 9007 (169 rejections, 55 retries given up, 2/8 picked); end on 9017 (85 / 26, 3/5). Snapshot 1,750 had 2 rejections in total. Without these two trees all v8if models are +0.4 to +0.8. Not a new bug; the direct topology's escape-to-park (FRUIT_TO_FRUIT_PLAN §2) addresses the same failure mode.
- **D3 decision (rule set in FRUIT_TO_FRUIT_PLAN §4: free fine-tuning if at least as good as DQfD):** v8if − v8i = −0.3 (−2.6 to +2.1), equal within noise → **the direct sequencer is trained with `--imitation --free-finetune` (`hier_v8ifd`)**, the variant that can leave nearest-first when travel makes the order matter.
- Note: two power cuts left NUL bytes in `eval_v5/health_per_tree.csv` (health log only); read it with NULs stripped and the last row per (arm, tree). The score file `eval_baselines_partial_v5.json` is intact.
- Sources: `experiment_results/hier_v8if_*`, `tb_hier_v8if/`, `supervise/train_v8if_s0/`; offline script logic as R38 (`imitation.agreement` + top-2 gap).

## R38. [full knowledge] + [camera] Why the learned sequencers tie with nearest-first (offline diagnostic)

**Status: VALID (diagnostic, no simulator).** Saved models evaluated with their masked argmax on the states of the nearest-first demonstrations (`demos_nearest_v8.npz` 841 states for full knowledge; `demos_nearest_v8p.npz` 706 for perception; 80–87% of the states have more than one legal target).

| model | trained | agreement with nearest-first | when > 1 legal target | median gap top-1 − top-2 Q |
|---|---|---|---|---|
| v8ip snapshot 0 (after pretraining) | perception, imitation | 99.4% | 99.3% | 13.3 |
| v8ip snapshot 1,250 | perception, imitation | 98.3% | 97.9% | 8.7 |
| v8ip best (= 2,500) | perception, imitation | 97.5% | 96.8% | 7.3 |
| v8ip end of training | perception, imitation | 97.9% | 97.3% | 7.0 |
| v8i snapshot 0 | full knowledge, imitation | 99.0% | 98.9% | 19.1 |
| v8i best (= 1,250) | full knowledge, imitation | 99.2% | 99.0% | 8.6 |
| v8i end of training | full knowledge, imitation | 98.3% | 98.1% | 7.3 |
| v7 best (env-v4) | full knowledge, from scratch | 67.3% | 62.4% | 0.41 |
| v7 end of training (env-v4) | full knowledge, from scratch | 68.1% | 63.3% | 0.44 |

- **Finding 1 — the imitation start anchors the policy.** After 2,500 RL decisions the imitation-started sequencers still choose nearest-first's target on 97–99% of its states. The DQfD margin loss (demos kept in replay, demo fraction 0.23 at the end) holds a large Q gap (7–9 reward units, about one pick) that 2,500 decisions of RL do not overturn. **The ties in R26 (v7i), R30 (v8i) and R37 (v8ip) are therefore largely by construction**: these models are close copies of nearest-first. The from-scratch v7 learned a clearly different order (67% agreement, near-flat Q gaps) and did not beat nearest-first either (R26: −2.4 end, −3.9 best).
- **Finding 2 — the order has little room to matter.** Every attempt starts and ends at the basket (star topology), so a fruit's pick time hardly depends on when it is picked. The order only decides which picks fall inside the budget. Picking the quickest first is then optimal for independent fruit (shortest-processing-time rule for the most jobs by a common deadline). Nearest-first approximates this.
  - Interactions that could reward a smarter order are rare: fruit made reachable by removing another 0.07–0.10 per tree (R34/R37).
  - **Ceiling from the data:** no order can pick more within 243 s than it picks with unlimited time. Perception: nearest 51.0% within 243 s vs 58.7% with no limit (best arm 61.2%) → at most about +8–10 points, and only if no pick ever ran past the budget. Full knowledge: 80.5% vs 96.0%. The spread actually observed between orders: full knowledge, random −6.7, every sensible rule within ±1 (R28); perception, everything incl. random within noise (R34).
  - Under perception the robot runs out of KNOWN fruit before it runs out of time (only 7.7 points lost to the budget), so the order matters even less. The fixed camera's information does not depend on the order (every look is from the basket pose).
- **Consequence.** No architecture bug was found (masking, Double DQN and SMDP targets all behave; v7 shows RL can move away from the rule). The tie reflects (1) the imitation anchor and (2) a problem in which nearest-first is close to optimal. A learner can only gain where fruit interact or where actions change information (the wrist camera).

## R37. [camera] v8ip seed 0 under perception on the validation trees (RQ3)

**Status: VALID, one training seed.** Run `eval_v8ip_s0`, 2026-10-28 12:07 → 14:24 (2.3 h, one attempt). Validation trees 9000–9029, env-v5 + perception exactly as R34 (camera mount from `config/rig.yaml`, stored in META); budget 243 s; paired against the R34 rules (same trees, same records file). Command: `run_hier_eval_only.py --perception --models hier_v8ip --snapshots --snapshot-steps 1250`.

| arm | within 243 s | vs nearest (95%) | trees better / worse / equal | excl. alert trees (25) vs nearest | no limit | failed options (plan_fail / contact) | MoveIt start rejections |
|---|---|---|---|---|---|---|---|
| nearest-first (R34) | 51.0% | — | — | — | 58.7% | 26% (20 / 6) | 1.5% |
| keystone (R34, best rule) | 53.7% | +2.7 (−1.7 to +6.9) | — | +1.3 (−3.3 to +5.6) | 60.0% | 27% (19 / 8) | 6.9% |
| random (R34) | 52.3% | +1.3 (−4.6 to +7.6) | — | −1.6 (−7.1 to +4.0) | 59.2% | 25% (16 / 9) | 5.7% |
| v8ip best (= snapshot 2,500) | 46.3% | −4.7 (−11.3 to +1.3) | 5 / 8 / 17 | −6.0 (−13.6 to +0.6) | 61.2% | 28% (23 / 5) | 6.0% |
| v8ip end of training | 51.7% | +0.7 (−5.1 to +6.5) | 5 / 5 / 20 | −2.3 (−7.5 to +2.2) | 60.7% | 21% (17 / 4) | 0.0% |
| v8ip snapshot 1,250 | 49.5% | −1.4 (−5.5 to +2.5) | 4 / 6 / 20 | +0.7 (−3.3 to +4.7) | 56.7% | 30% (21 / 9) | 18.1% |
| mean of the 3 v8ip models | 49.2% | −1.8 (−5.1 to +1.5) | | −2.5 (−6.1 to +0.7) | | | |

(95% bootstrap over trees, 10,000 resamples. Alert trees = 9003, 9004, 9012, 9018, 9029: ≥ 50% failed options or unresolved start rejections in at least one v8ip arm.)

- **Reading.** No v8ip model differs from nearest-first; neither does any rule, random included (R34). Under perception with the fixed global camera, **the harvest order has no measurable effect** on 30 trees. The cost sits elsewhere: 23–24% of reachable fruit never detected, 21–30% of options failing (plan failures at detected positions, contacts with hidden fruit), 7–9% low-level skips.
- **Noise floor (important for every comparison in the thesis).** The best and end-of-training models are almost the same network (relative L2 weight difference 0.4%; best vs snapshot 1,250: 19%), yet they score 46.3% vs 51.7%: −5.4 (−13.6 to +2.3), per-tree SD 22, 13 of 30 trees different. Single-run arm differences of about 5 points on 30 trees are therefore execution noise (planner randomness, contacts), consistent with R28's run-to-run per-tree SD of about 10. Paired-difference SD ≈ 17 points per tree → about 90 trees are needed to detect a 5-point effect at 80% power, about 250 for 3 points.
- **Health:** snapshot 1,250 had 89 start rejections (18.1%) and 16 start states in collision, concentrated on tree 9012 (72 rejections, 24 unresolved, failed recovery; 25% vs 50–100% for the other arms) and 9029. Best: 28 (6.0%), tree 9029 with 8 unresolved. End of training: 0. In session: 3 failed recoveries, 2 rescued by partial retrace.
- **Pose usage:** pose 11 26–34%, skip 7–9%; level 44–51%, above 22–25%, below 20–22% (differs from full knowledge, where poses from below dominated, R30).
- **Conclusion for RQ3 (one seed):** the learned sequencer matches the hand-written rules under perception, as under full knowledge (R30), and so does random order. Together with R34, this points to visibility, not order, as the limiting factor with a fixed camera. This motivates the wrist camera.

## R36. [camera] v8ip seed 0 training under perception (diagnostics)

**Status: VALID as training diagnostics; one seed.** Run `train_v8ip_s0`, 2026-10-27 14:36 → 2026-10-28 02:45 (728 min, one attempt, no restarts, no GazeboLinkLost; the "Killed" lines at the end are the supervisor's own `kill_sim` clean-up after success). Imitation start on `demos_nearest_v8p.npz` (706 decisions, R35), then 2,500 decisions on training trees; perception env as R34/R35; budget 243 s; low level v3. TensorBoard `tb_hier_v8ip/`; snapshots every 250 decisions; pose totals `pose_usage_hier_v8ip_seed0.json`.

Pretraining: agreement with nearest-first 0.35 → 0.99 (TD 2.19, margin 0.54 at the end; v8i: 0.25 → 0.99).

Means per 500 training decisions (TensorBoard windows; reward = rolling mean over episodes, with exploration):

| decisions | 0–500 | 500–1000 | 1000–1500 | 1500–2000 | 2000–2500 |
|---|---|---|---|---|---|
| v8ip reward per tree | 23.2 | 25.2 | 25.3 | 24.7 | 23.8 |
| v8i reward per tree (R29, full knowledge) | 38.8 | 39.9 | 42.1 | 41.6 | 40.9 |
| v8ip picks per episode | 3.08 | 3.27 | 3.21 | 3.24 | 3.13 |
| v8ip failed-option fraction | 0.21 | 0.26 | 0.25 | 0.19 | 0.24 |
| v8ip low-level skip share (%) | 9.8 | 15.1 | 11.7 | 6.5 | 10.6 |

- **Reward:** the curve rises in the first half and drifts back to its starting level; it stays below the nearest-first demonstrations on the same trees (27.0, no exploration; exploration ends at 5%). The rolling reward ends on a late uptick to 26.2 (its highest value, from 23.5 at 2,380), so the "best" model is byte-identical to snapshot 2,500 and differs from the end-of-training model only by the last updates; the earlier plateau peaks at 26.0 around 1,250 (where v8i's best was). Validation-tree evaluation decides; evaluate best (= 2,500), end, and snapshot 1,250.
- **Failure rates (whole run):** failed options 22.7% (v8i 6.0%) — the perception cost seen in R34 (contacts with hidden fruit, low-level skips at detected positions). Skip 10.6% of options vs 0.7% for v8i; it was 12.6% at 433 decisions, no trend.
- **Carries:** 18 failed (about 3% of ~570 episodes; v8i 47 of ~460). Partial retrace rescued 10 (56%; v8i 60%); 6 retraces refused because the arm was more than 1 rad from the approach path; no back-out or full-retrace rescues. **8 failed recoveries = 1.4% of episodes** (v8i 19 = 4.2%), below the 2% decision rule. Consistent with the 0.5 cm fruit clearance helping (R35), but different condition and trees seen.
- **Retreat (per episode):** executed 2.9, skipped 0.15, failed 0.16 (fewer picks per episode than v8i).
- **Pose usage:** pose 11 30.5% of options (v8i 43.5%), p0/p2/p10 9–12%, p5 never; skip 10.6%.

## R35. [camera] Nearest-first demonstrations under perception (imitation data for v8ip)

**Status: VALID as demonstration data.** Run `demos_v8p`, 2026-10-27 08:12 → 11:26 (3.2 h, one attempt, no restarts). Same environment as R34: env-v5 + global camera from `config/rig.yaml` (printed at start), decisions from detected positions only, 0.5 cm fruit clearance. Training trees 50000–50149 (the same 150 as `demos_nearest_v8.npz`); budget 243 s; low level v3. Output `experiment_results/demos_nearest_v8p.npz`, log `supervise/demos_v8p/job.log`.

| | full knowledge (`demos_nearest_v8.npz`, 23 Oct) | perception (`demos_nearest_v8p.npz`) |
|---|---|---|
| decisions (150 trees) | 841 (5.6 per tree, 2–13) | 706 (4.7 per tree, 1–12) |
| reward per tree (time-discounted) | 42.8 | 27.0 (ratio 0.63) |
| reward per decision | 7.63 | 5.73 |
| legal targets per decision | 3.82 | 3.01 |
| trees with zero reward | — | 6 |

- **Paired by tree:** perception − full −15.8 reward (SD 14.8); lower on 129 trees, higher on 19, tied on 2; Wilcoxon p = 3e-20. The ratio 0.63 matches R34 on the validation trees (nearest-first 51.0% vs 80.5%), so the training and validation trees agree.
- **Per-decision outcomes (perception):** 520 successful picks (74%). Of these the 6 cm retreat was executed 467 times, skipped as not collision-free 23, failed 30. 42 options logged a MoveIt plan failure (codes −2: 16, −4: 11, 99999: 14, None: 1); the remaining failures are contacts and skips, as in R34 (failed options ~26%).
- **Carries:** 3 failed carries, all rescued by partial retrace; **0 failed recoveries**. R29 (v8i training, full knowledge, with exploration) had failed recoveries in 4.0% of episodes. This suggests the 0.5 cm fruit clearance helped, but the policy (no exploration) and the condition differ, so this is not a controlled comparison.
- **Data checks:** every action was legal under its mask; no non-finite observations; observation 289 and mask 20 as in v8.
- **Consequence for RQ3:** fewer legal targets per decision (3.0 vs 3.8) leaves less room for the order to matter. Any v8ip gain over nearest-first is expected to be small.

## R34. [camera] Rules under perception, no truth leak (RQ3 baselines)

**Status: VALID.** Run `rules_v5p`, 2026-10-26 17:03 → 22:24 (one attempt). env-v5 + global camera at the adopted mount (−0.57, −0.19, 0.07; tilt 35°, pan −30°, stored in META) + foliage + contact model A + 0.5 cm fruit clearance. **Decisions use only detected positions; scoring uses the truth census.** Budget 243 s; validation trees 9000–9029; low level v3. Files: `experiment_results/eval_v5_perception/`.

| rule | within 243 s | vs nearest (95%) | same rule with the leak (R33) | no leak − leak (95%) | full knowledge (R28) | perception − full (95%) | no limit | failed options (plan_fail / contact) | contacts per tree | s per pick |
|---|---|---|---|---|---|---|---|---|---|---|
| nearest-first | 51.0% | — | 50.7% | +0.3 (−4.8 to +5.7) | 80.5% | −29.5 (−38.0 to −21.8) | 58.7% | 26.0% (20.1 / 5.8) | 2.8 | 63.4 |
| quickest | 46.5% | −4.5 (−9.8 to +0.6) | 49.1% | −2.6 | 79.8% | −33.4 | 56.6% | 32.3% (23.2 / 9.1) | 3.5 | 70.6 |
| easiest | 49.1% | −1.9 (−7.5 to +3.6) | 52.3% | −3.2 | 76.9% | −27.8 | 59.0% | 22.4% (15.6 / 6.8) | 2.3 | 60.6 |
| lam0.5 | 48.3% | −2.7 (−8.6 to +2.7) | 52.8% | −4.6 | 81.0% | −32.7 | 59.6% | 24.2% (16.3 / 7.8) | 3.1 | 66.5 |
| lam1.0 | 51.8% | +0.8 (−4.0 to +5.8) | 52.8% | −1.0 | 78.5% | −26.8 | 60.4% | 25.9% (19.6 / 6.3) | 2.7 | 62.7 |
| keystone | 53.7% | +2.7 (−1.7 to +7.0) | 50.8% | +2.9 | 80.2% | −26.6 | 60.0% | 27.0% (19.5 / 7.5) | 3.0 | 63.9 |
| random | 52.3% | +1.3 (−4.5 to +7.5) | — | — | 73.8% | −21.5 | 59.2% | 25.0% (16.4 / 8.6) | 2.7 | 65.0 |

- **Detection** (nearest run): 65.8% of all fruit at the first look; 76.4% of reachable fruit detected at some point; 0 misses.
- **Findings.**
  1. **Perception costs 21–33 points** within 243 s, for every rule. The ceiling is set by detection: 24% of reachable fruit are never seen, and with no time limit only 57–60% are picked.
  2. **No rule beats nearest-first; even random ties it** (+1.3). Under perception the hand-written orders are indistinguishable. Keystone has the highest point value (53.7%, +2.7, n.s.). Quickest points lowest (−4.5, borderline).
  3. **Removing the truth leak changed nothing measurable:** nearest +0.3 (−4.8 to +5.7); the pose selector's skip share is 8.0–9.5% here against 7.5–10.0% with the leak. **My earlier explanation (the leak causes the extra "plan failures") was wrong.** The leak removal stands on realism grounds; it was cost-neutral.
  4. **The extra failures** (plan_fail 16–23% of options against about 6–9% with full knowledge; skips 8–9% against about 1%) are most likely the consequence of contacts with hidden fruit (2.3–3.5 contact attempts per tree): each contact masks that pose (failed-pose memory), and once all poses are masked the pose selector must skip.
  5. **Known minor inconsistency (not fixed, to keep the environment constant for RQ3):** the sequencer's fruit-blocker test (`_approach_blockers`) uses the corridor radius without the 0.5 cm fruit clearance, while the low level's corridor test includes it. Neighbours in that 5 mm band look free to the sequencer and blocked to the pose selector. Expected to be rare (fruit centres are at least 9 cm apart).
- **Pose usage under perception:** pose 11 25–30% (51% with full knowledge); from below 45–49%; robot side 37–45%; skip 8–9.5%.
- **Budget:** under perception nearest-first reaches 40 / 50 / 55% at 174 / 238 / 321 s, and never 60% (no-limit 58.7%). The 80%-point rule cannot be applied. **Keep 243 s** for both conditions, so full knowledge and perception are compared at the same budget.
- **For RQ3:** the bar is 51% within 243 s (nearest-first), with every rule within noise of it. A learned sequencer has information no rule uses (each fruit's contact / failure history, accessibility, blockers), and the failures are where the losses are.

## R33. [camera] Rules under perception, first version with a truth leak (diagnostic)

**Status: SUPERSEDED, kept as a diagnostic.** Run `rules_v5p`, 2026-10-26 11:25 → 16:52. Stopped after 6 of 7 rules: random was lost to a restart bug (a camera-META list vs tuple mismatch, fixed the same day). env-v5 + global camera at the adopted mount + foliage + contact model A + 0.5 cm fruit clearance; budget 243 s; validation trees. Files: `experiment_results/eval_v5_perception_truthleak/`.

- **The leak.** The sequencer's accessibility used the census at the TRUE fruit position: per-pose IK and the "reachable" flag. The low level checks live at the DETECTED position (error 4–12 mm per axis), so it often found no feasible pose for a fruit the sequencer had been told was accessible. Fixed 2026-10-26 (`_refresh_decision_census`): decisions now use only detected positions; scoring stays on the truth.

| rule | within 243 s | vs nearest (95%) | same rule, full knowledge (R28) | cost of perception (95%) | s per pick |
|---|---|---|---|---|---|
| nearest-first | 50.7% | — | 80.5% | −29.8 (−38.0 to −22.5) | 66.8 |
| quickest | 49.1% | −1.6 (−5.7 to +2.4) | 79.8% | −30.7 (−39.8 to −22.5) | 70.9 |
| easiest | 52.3% | +1.6 (−4.0 to +8.5) | 76.9% | −24.6 (−33.8 to −16.3) | 56.0 |
| lam0.5 | 52.8% | +2.2 (−4.1 to +9.3) | 81.0% | −28.2 (−37.2 to −20.0) | 57.7 |
| lam1.0, keystone | finished, not tabulated | | | | |

- **Where the loss comes from** (nearest-first):
  - Detected at the first look: 66% of all fruit (67% by the end). 77% of reachable fruit were detected at some point, so 23% are never seen.
  - With no time limit, 60% picked.
  - 24% of fruit attempts failed (contacts 7%, "plan failures" 17%) against about 9% with full knowledge. MoveIt itself almost never failed (about 1 failed plan per 10 trees). The pose selector skipped 8–10% of its decisions against about 1% with full knowledge: the leak's signature.
  - 3.0 contact attempts per tree; 0 misses.
- **Pose usage under perception:** pose 11 26–32% (51% with full knowledge); skip 8–10% (1%).

## R32. [camera set-up, geometry] Camera mount refinement for the desk-top tree (tilt and pan optimised)

**Status: PROVISIONAL, geometry only** (as R31). Positions on the left-behind diagonal at r = 0.45 / 0.60 / 0.75 m and 20 / 35 / 50° behind the −x axis, plus the adopted mount and the behind-the-robot tilt-only position. Tilt 15–60° and pan −60…0° optimised on 40 trees, scored on 150. Tree heights × 1.0 and × 0.85. Script `offline_checks/camera_mount_refine.py`, log `experiment_results/camera_mount_refine.log`.

| mount | heights × 1.0: best tilt / pan, detected | × 0.85 |
|---|---|---|
| **adopted (−0.57, −0.19, 0.07)** | **35° / −30°, 75.8%** | **30° / −30°, 72.4%** |
| r 0.60, 20° behind | 35° / −30°, 75.7% | 30° / −30°, 72.4% |
| r 0.75, 20° behind | 30° / −35°, 75.8% | 30° / −35°, 71.6% |
| r 0.45, 20° behind | 40° / −25°, 73.2% | 35° / −25°, 69.9% |
| 35° behind (r 0.45 / 0.60 / 0.75) | 66.2 / 68.9 / 70.5% | 62.6 / 65.7 / 66.2% |
| 50° behind (r 0.45 / 0.60 / 0.75) | 53.8 / 57.1 / 58.2% | 51.0 / 53.6 / 55.1% |
| behind (0, −0.70), tilt only | 30° / 0°, 71.2% | 25° / 0°, 67.1% |

- **Decision (user, 2026-10-25/26):** the adopted mount, pan −30°, tilt 35° (30° if the real canopy is lower; fine-tuned from the live image). Documented for the real rig in `docs/RIG_SETUP.md`.
- **Detection ceiling:** a single fixed camera sees about 75% of reachable fruit under the current foliage model, because leaves hide the rest. Re-looks after each pick reveal little: only about 7% of fruit hide behind other fruit (R12). Raising this is the wrist camera's job.

## R31. [camera set-up, geometry] Camera on the robot's y-axis, tilt only (user's question, 2026-10-25)

**Status: PROVISIONAL, geometry only.** It uses the R16/R18 model (botanical foliage, detection curve, arm at home for the first look and at the deposit pose afterwards) and the nominal 16:9 field of view (69.4 × 42.5°). Tilt (and portrait/landscape) chosen on 40 trees, scored on 150 (933 usable fruit). Script `offline_checks/camera_axis_study.py`, log `experiment_results/camera_axis_study.log`.

| camera (optical centre, z 0.07) | best tilt | in view | detected | per tree 10–90% |
|---|---|---|---|---|
| in front, (0, +0.25) | 75° | 48% | 42% | 16–81% |
| in front, (0, +0.35) | 80° | 41% | 36% | 0–65% |
| in front, (0, +0.45) | 80° | 25% | 21% | 0–48% |
| behind, (0, −0.30) | 35° | 93% | 61% | 32–88% |
| behind, (0, −0.50) | 30° | 99% | 69% | 45–93% |
| **behind, (0, −0.70)** | **30°** | **100%** | **71%** | 48–92% |
| behind, (0, −0.90) | 25° | 100% | 70% | 47–92% |
| side mount (−0.57, −0.19), pan −30° | 35° | 95% | 76% | 54–95% |

- **Reading.**
  - In front of the robot, between robot and tree, the reachable canopy is almost overhead. Even pointing 75–80° up, the camera has most fruit outside its frame, and on some trees it sees none.
  - On the same axis BEHIND the robot, tilt only, the camera sees the whole reachable canopy and detects 69–71%. That is 5–7 points below the panned side mount, and it needs only a tilt to be calibrated.
  - The robot arm (at home for the first look) costs about 1 point from behind.
  - Distance to the fruit is about 1.4–1.6 m from behind against about 1.0 m for the side mount. D435i depth error grows roughly with the square of distance; that is not in the model.
- **Shorter tree** (user's question; all tree heights scaled, `offline_checks/camera_shorttree_study.py`, log `experiment_results/camera_shorttree_study.log`). Detected:

  | camera | heights × 1.0 | × 0.7 | × 0.5 |
  |---|---|---|---|
  | in front (0, +0.15) | — | 23% | 12% |
  | in front (0, +0.25) | 42% | 13% | 6% |
  | in front (0, +0.35) | 36% | 15% | 3% |
  | behind (0, −0.70) | 71% | 63% | 56% |
  | side mount, pan −30° | 76% | 68% | 58% |

  A shorter tree makes the front camera WORSE, not better. The near fruit then spread across a wider horizontal angle (the frame is 69° wide) and are seen at grazing angles through the foliage. Every low camera loses visibility on a lower canopy. The front position's problem is closeness, not the tree's height.
- **Arm occlusion from behind:** the first look (arm at home, upright between camera and tree) detects 69.9% against 71.2% with the later looks (arm parked at the basket on the +x side). Cost about 1–2 points.

## R30. [full knowledge] v8i seed 0 on the validation trees (env-v5)

**Status: VALID, one training seed.** Run `eval_v8i_s0`, 2026-10-25 15:39 → 17:14 (one attempt). Validation trees 9000–9029, env-v5, budget 243 s; paired against the env-v5 rules (R28: same trees, same reachable sets). The "best" model (by training reward) is byte-identical to snapshot 1,250.

| arm | within 243 s | vs nearest (95%) | trees better / worse / equal | within 214 s | vs nearest (95%) | no limit | failed options | s per pick | mean t80 |
|---|---|---|---|---|---|---|---|---|---|
| nearest-first | 80.5% | — | — | 74.4% | — | 96.0% | 8.8% | 42.9 | 241 s |
| lam0.5 | 81.0% | +0.5 (−3.3 to +4.3) | 6 / 5 / 19 | 74.9% | +0.5 | 96.9% | 7.4% | 43.2 | 236 s |
| **v8i best (= snapshot 1,250)** | **81.1%** | **+0.6 (−4.0 to +4.8)** | 9 / 5 / 16 | 75.8% | +1.4 (−2.1 to +5.1) | 97.3% | 6.9% | 43.2 | 237 s |
| v8i end of training | 78.3% | −2.2 (−6.1 to +1.5) | 3 / 6 / 21 | 73.9% | −0.5 (−3.5 to +2.5) | 97.7% | 6.4% | 44.4 | 244 s |

- **Reading.**
  - The learned sequencer is tied with nearest-first in env-v5, exactly as v7i was in env-v4 (R26). The best model has the highest point value of all arms, but its interval includes 0.
  - Best − end of training: −2.7 (−5.9 to +0.4), again within run-to-run noise (R28: per-tree SD of about 10 points).
  - Failed options are slightly lower than nearest-first's (6.4–6.9% against 8.8%).
- **Health:**
  - v8i best: 46 start rejections (7.8% of 590 MoveIt requests), 1 start state in collision, tree 9029 with 7 failed plans;
  - v8i end of training: 16 start rejections (2.8%), 1 start state in collision.
- **Pose usage:** robot side 60–63%, far side 0%; from below 62%; pose 11 51–52%, the same as under the rules.
- **Conclusion for RQ2 (full knowledge), so far:** across two environments, a learned order matches but does not beat the best hand-written rule. Seeds 1–2 (env-v5) will firm this up.

## R29. [full knowledge] v8i seed 0 training in env-v5 (diagnostics) and the fruit-clearance decision rule

**Status: VALID as training diagnostics; one seed.** Run `train_v8i_s0`, 2026-10-24 13:51 → 2026-10-25 00:15 (10.4 h, one attempt). Imitation start (DQfD-style) on `demos_nearest_v8.npz` (841 decisions), then 2,500 decisions on training trees; budget 243 s; low level v3. TensorBoard `tb_hier_v8i/`; pose totals `pose_usage_hier_v8i_seed0.json`.

- **Pretraining:** agreement with nearest-first 0.25 → 0.99.
- **Training trees, by blocks of 500 decisions** (with exploration 0.2 → 0.05; not comparable to evaluation):

  | decisions | 0 | 500 | 1,000 | 1,500 | 2,000 |
  |---|---|---|---|---|---|
  | clearance within the budget | 0.87 | 0.86 | 0.89 | 0.83 | 0.85 |
  | picks per episode | 4.92 | 5.16 | 5.16 | 5.14 | 5.25 |
  | failed options | 4.6% | 5.0% | 4.8% | **11.1%** | 4.8% |
  | reward per episode | 38.8 | 39.9 | 42.1 | 41.6 | 40.9 |

- **Retreat (per episode):** executed 4.58, skipped as unsafe 0.21, no straight path 0.34.
- **Carry recovery:** 47 failed carries.
  - The partial retrace rescued 28 (60%) and the back-out 1.
  - The retrace was refused 11 times because the arm was more than 1 rad from its approach path (carry aborted part-way).
  - The full retrace never succeeded.
  - Failed recoveries: 0.040 per episode, i.e. about 4% of episodes.
- **Pose usage over training** (3,041 decisions): pose 11 42.5%; below 55.7%, above 21.9%, level 21.6%; far side 0.8%; skip 0.8%.
- **Decision rule (OPEN_ITEMS, agreed 2026-10-24).** Failed recoveries in about 4.0% of episodes is **above the 2% limit**; failed options 6.0% are within 9%. The rule is triggered: add a **0.5 cm fruit clearance** in MoveIt, bundled into one environment version. Implementation pending the user's decision on scope (perception only, or perception + full knowledge).
- **Pending:** validation-tree evaluation of v8i seed 0 (best and end of training, optionally snapshots).

## R28. [full knowledge] Rules in env-v5 (validated retreat) on the validation trees

**Status: VALID.** Run `rules_v5`, 2026-10-23 13:23 → 19:13 under `scripts/supervise.sh`. One Gazebo freeze at 14:32 was caught by the guard and restarted (attempt 2); quickest's 14 aborted trees were re-run. env-v5: 6 cm post-grasp retreat executed only if MoveIt validates the whole arm along it, plus carry recovery by validated back-out (the partial retrace came after this run). Low level v3. Census = the env-v4 cache, so the reachable fruit per tree are identical to R24/R26 (195). Files: `experiment_results/eval_v5/` (`analysis_r28.json` from `orange_rl/analyze_rules_v5.py`, `pose_usage_v5.csv`).

- **Budget re-calibrated:** nearest-first reaches 75 / 80 / 85% at **217 / 243 / 265 s** (env-v4: 196 / 217 / 235 s). `TIME_BUDGET_S = 243` for all env-v5 work (user agreed). Same rule, set from the rules only, before any env-v5 training.

| rule | within 214 s | vs nearest (95%) | within 243 s | vs nearest (95%) | no limit | failed options | s per pick |
|---|---|---|---|---|---|---|---|
| nearest-first | 74.4% | — | **80.5%** | — | 96.0% | 8.8% | 42.9 |
| quickest | 76.2% | +1.8 (−0.9 to +4.8) | 79.8% | −0.7 (−3.3 to +2.2) | 97.3% | 8.3% | 44.0 |
| easiest | 68.2% | **−6.2 (−11.5 to −1.2)** | 76.9% | −3.6 (−8.4 to +1.0) | 94.5% | 7.1% | 44.8 |
| lam0.5 | 74.9% | +0.5 (−2.4 to +3.6) | 81.0% | +0.5 (−3.3 to +4.3) | 96.9% | 7.4% | 43.2 |
| lam1.0 | 71.4% | −3.0 (−8.1 to +1.3) | 78.5% | −1.9 (−7.9 to +2.3) | 93.6% | 11.7% | 44.1 |
| keystone | 74.0% | −0.4 (−3.3 to +2.5) | 80.2% | −0.2 (−3.6 to +3.2) | 97.4% | 6.4% | 43.6 |
| random | 67.8% | **−6.6 (−11.5 to −1.7)** | 73.8% | **−6.7 (−13.3 to −0.6)** | 95.0% | 12.0% | 45.4 |

- **Ranking (at the new budget, 243 s):** nearest-first, lam0.5, keystone and quickest are tied (within ±0.7). lam1.0 and easiest point lower but are not significant at 243 s. Random is significantly worse. As in env-v4 (R24), nearest-first remains the reference rule.
- **Cost of the retreat** (each rule, env-v5 − env-v4 at 214 s, paired, identical reachable sets):
  - nearest −4.4 (−7.1 to −2.0); easiest −6.3; lam1.0 −7.2; random −5.4 (all significant);
  - lam0.5 −2.3, keystone −3.2, quickest −0.1 (not significant).
  - Fruit eventually picked (no time limit) changes by 0 to −7 per rule out of 195.
  - About +1–2 s of modelled real-robot time per pick.
- **Health (210 tree runs; last row per rule and tree):**
  - Retreat: executed 1,147 (88% of carries), skipped as unsafe 78 (6%), no straight path 76 (6%).
  - Carries: 1,294 ok, 7 failed. Recoveries: 6 ok, 7 failed.
  - Stuck-arm cascades: 4 tree runs (easiest 9008, lam1.0 9008, lam1.0 9018, random 9018), plus quickest 9008 in the aborted attempt. Recovery failures without a cascade: 9029 under nearest, lam0.5 and keystone.
- **Why arms get stuck (move_group log, every failed carry matched).** A SELF-collision: the gripper box against the robot's own forearm (9008) or upper arm (9018) in a folded reaching posture. The goal was valid, but Gazebo's settling error of about a millimetre tips it into collision. MoveIt's start-state fix then jumps about 0.9 rad and the controller refuses it. A back-out along the gripper axis cannot unfold the elbow and wrist. → Partial retrace of the approach path added after this run (CHANGELOG 2026-10-23).
- **Run-to-run noise** (14 trees run twice under quickest, same code, two sessions): per-tree clearance at 214 s differs by a mean of +0.8 and a mean absolute 4.9 points (SD 10.1). The same number of fruit was picked on 12 of 14 trees. With 30 trees, an SD of 10 per tree gives about ±3.6 points on a mean difference, which matches the ±3–4-point noise floor assumed so far.
- **Low-level pose usage (every rule):** robot side (−y) 58–66% of decisions, +x 19–25%, −x 13–18%, far side 0–2%. From below 59–67%, above 18–23%, level 13–22%. Pose 11 (robot side, from below, looking up 24°) is the most used under every rule (46–56%). The pose selector's preferences do not depend on the order rule. Physically, it comes from below the hanging fruit and from the robot's side, avoiding the lateral above and the trunk behind.

## R27. [full knowledge] First env-v5 attempt: the unchecked post-grasp retreat (diagnostic)

**Status: INVALID ENVIRONMENT, diagnostic only.** Run `rules_v5`, 2026-10-23 12:57 → 13:15, stopped by the user after a health check. Nearest-first, the first 13 validation trees. Files kept as a record: `experiment_results/eval_v5_discarded_2026-10-23/`, `supervise/rules_v5_discarded_2026-10-23/`.

- **Set-up.** env-v5 as first built: `RETREAT_DIST = 0.06`, the retreat executed WITHOUT collision checking, and the flange-to-fruit corridor extended by 6 cm (gripper axis, 5 cm radius).
- **Against env-v4 nearest-first on the same 12 trees (R24):**

  | | env-v4 | env-v5 attempt 1 |
  |---|---|---|
  | fruit picked | 72 | 56 |
  | failed plans | 0 | 38 |
  | failed carries | 0 | 3 |
  | start states in collision (move_group log) | 0 | 43 |

  - Trees 9002, 9005 and 9007 collapse: 2 / 1 / 2 picked, against 6 / 9 / 7 in env-v4. Reachable counts are unchanged (the corridor extension cost no reachability).
- **Mechanism, from the move_group log.**
  - Contacts after the retreat: `wrist_1_link`–lateral 84, `wrist_1_link`–basket 37, `wrist_2_link`–scaffold 20, `forearm_link`–gripper 10, `forearm_link`–basket 4.
  - The corridor protects only the gripper axis; the wrist links sit off it.
  - The carry then starts in collision and fails (codes −10 and −2), and every later plan on that tree fails too.
- **Fix (2026-10-23).**
  1. The retreat path is planned unchecked, but executed only if `/check_state_validity` accepts the whole arm at every waypoint after the first 2 cm. Otherwise it is skipped and the carry starts at the grasp pose (env-v4).
  2. A failed carry triggers a validated back-out (4 / 8 / 12 cm) and one retry.
  3. The corridor extension is removed. Masks and census are the env-v4 ones; the env-v4 census cache is reused as `census_cache_eval_v5.json`, so the reachable sets are identical to R24/R26.
- **Lesson for the thesis.** A motion executed without collision checking must be validated with the full robot geometry, not a proxy around the tool axis. This is also a safety point for the real arm.

## R26. [full knowledge] Learned sequencers in the final environment (v7i, v7) against nearest-first

**Status: VALID, one training seed per method.** Run `eval_v7`, 2026-10-22 12:00 → 21:58 under `scripts/supervise.sh`, one attempt, no restarts. env-v4; validation trees 9000–9029; low level v3 (frozen); paired against R24 (same trees, same 195 reachable fruit). Files: `experiment_results/eval_v4/` (`analysis_r26.json` from `orange_rl/analyze_eval_v4.py`); figure `docs/presentations/snapshot_curve.png`.

- **Severe simulator faults** (≥ 20 failed plans or ≥ 50% of options failed on one tree): v7i @1,000 tree 9015; v7 @1,000 tree 9022; v7 @1,500 tree 9009; v7 best tree 9007 (74 failed plans, 218 start rejections). The robustness column drops the trees where EITHER arm of the pair had one. No rule arm had one.

| arm | cleared within 214 s | vs nearest-first (paired, 95%) | trees better / worse / equal | without severe-fault trees | cleared, no time limit | failed options | mean time to 80% |
|---|---|---|---|---|---|---|---|
| nearest-first | 78.8% | — | — | — | 97.3% | 6.9% | 224 s |
| v7i snapshot 0 (imitation only) | 77.5% | −1.3 (−5.0 to +2.1) | 5 / 6 / 19 | same | 97.4% | 7.8% | 229 s |
| v7i 500 | 77.0% | −1.8 (−5.0 to +1.2) | 3 / 6 / 21 | same | 97.4% | 7.8% | 231 s |
| v7i 1,000 | 79.2% | +0.4 (−2.8 to +3.3) | 5 / 3 / 22 | +0.4 (−2.9 to +3.4), n = 29 | 96.0% | 11.0% | 224 s |
| v7i 1,500 | 76.7% | −2.1 (−5.7 to +1.0) | 3 / 5 / 22 | same | 97.3% | 7.4% | 222 s |
| v7i 2,000 | 78.3% | −0.5 (−2.9 to +1.9) | 3 / 4 / 23 | same | 96.8% | 9.6% | 223 s |
| v7i best (= 2,500) | 77.9% | −0.9 (−4.2 to +2.1) | 4 / 5 / 21 | same | 97.3% | 7.8% | 225 s |
| v7i end of training | 80.6% | +1.8 (−0.9 to +4.6) | 7 / 3 / 20 | same | 97.8% | 6.9% | 217 s |
| v7 500 | 76.1% | −2.6 (−5.5 to +0.2) | 2 / 7 / 21 | same | 96.8% | 8.3% | 233 s |
| v7 1,000 | 72.6% | **−6.2 (−12.9 to −0.7)** | 4 / 10 / 16 | −3.8 (−8.3 to +0.4), n = 29 | 94.4% | 14.2% | 241 s |
| v7 1,500 | 75.2% | −3.5 (−8.5 to +0.8) | 4 / 8 / 18 | −1.9 (−5.6 to +1.5), n = 29 | 95.1% | 7.4% | 237 s |
| v7 2,000 | 78.1% | −0.7 (−3.6 to +2.4) | 4 / 6 / 20 | same | 97.0% | 6.5% | 221 s |
| v7 best (= 2,500) | 74.8% | **−3.9 (−8.3 to −0.3)** | 2 / 8 / 20 | −2.4 (−5.1 to +0.4), n = 29 | 95.3% | 15.2% | 241 s |
| v7 end of training | 76.4% | −2.4 (−6.3 to +1.4) | 5 / 9 / 16 | same | 97.3% | 8.7% | 231 s |

For reference (R24, same table): quickest −2.4, lam0.5 −1.5, lam1.0 −0.2, keystone −1.6 (all tied); easiest −4.3 and random −5.6 (both significantly worse).

**Imitation start against from scratch** (v7i − v7, paired at matching snapshots):

| snapshot | all 30 trees | without severe-fault trees |
|---|---|---|
| 500 | +0.8 (−3.2 to +4.8) | same |
| 1,000 | **+6.6 (+1.3 to +12.7)** | +3.8 (−0.4 to +8.4), n = 28 |
| 1,500 | +1.4 (−3.3 to +6.4) | −0.3 (−4.1 to +3.4), n = 29 |
| 2,000 | +0.2 (−3.1 to +3.2) | same |
| best (2,500) | +3.0 (−0.5 to +6.7) | +2.3 (−1.1 to +5.8), n = 29 |
| end of training | **+4.3 (+1.6 to +7.2)** | **+4.3 (+1.5 to +7.2)** |

- **Findings.**
  1. **No learned sequencer beats nearest-first under full knowledge.** All 13 learned models' intervals include 0 or lie below it. The best single number (v7i end, 80.6%, +1.8) is within noise, and it is the largest of 13 values measured on the same trees (winner's curse). Only the test trees can confirm it.
  2. **v7i (imitation start) matches nearest-first at every snapshot,** from imitation only (snapshot 0) to the end of training (−2.1 to +1.8). Fine-tuning with RL did not measurably improve on the imitation start.
  3. **v7 (from scratch) starts below nearest-first and catches up.** It is −2.6 to −6.2 at snapshots 500–1,500, and −0.7 at 2,000. Its two significant deficits (1,000 and best) involve severe simulator faults; without those trees no v7 model is significantly worse, but all point below.
  4. **The imitation start helps, modestly and not at every snapshot.** v7i ≥ v7 at all 6 matched snapshots (5 of 6 without fault trees). The difference is significant and fault-robust only for the end-of-training models (+4.3). The snapshots come from one run each, so they are not independent evidence.
  5. **Order changes speed, not how much is eventually picked.** With no time limit every arm clears 94–98% of reachable fruit. The differences are in time to 80% (217–241 s) and in failed options.
- **Decision B (ROADMAP):** the row "v7i ≈ nearest-first and v7i ≥ v7". Carry v7i forward to env-v5 and perception (RQ3), with more seeds. Under full knowledge, report that learning matches but does not beat the best rule.
- **Caveats.** One training seed per method. 30 trees resolve about ±3–4 points. Snapshot selection on these trees biases the chosen model upward. Final claims on the test trees (9100–9189) in env-v5.

## R25. [full knowledge] Remaining start-state collisions in the final environment (env-v4)

**Status: VALID (diagnostic, in progress).** Source: the move_group log of the session that ran the demonstration top-up (07:30–08:32) and v7i training (from 08:33), read 2026-10-20 11:30.

- **Counts.** 1,949 executions; 107 start-deviation rejections; **90 start states in collision**. By hour:

  | hour | executions | start states in collision | rejections |
  |---|---|---|---|
  | 07:00 (demo top-up, nearest-first, training trees) | 208 | 22 | 1 |
  | 08:00 | 529 | 0 | 57 |
  | 09:00 | 481 | 55 | 49 |
  | 10:00 | 477 | 13 | 0 |
  | 11:00 | 255 | 0 | 0 |

  For comparison, in the R24 rules run on the validation trees, nearest-first had 0 and random 2.
- **What collides** (contacts logged at the start-in-collision events): **gripper vs a fruit 72**, gripper vs a scaffold 13, upper arm / forearm vs a fruit 5. MoveIt's start-state fix then jumps a median 0.34 rad (max 0.93) to a valid state, and execution rejects that trajectory.
- **Likely mechanism (not yet confirmed).**
  - Fruit have no clearance margin, so a goal pose may leave the gripper box touching a NEIGHBOURING fruit (fruit hang in clusters about 8 cm apart). A millimetre of tracking error then makes the rest pose overlap it.
  - The gripper-scaffold cases are the arm resting just inside the new 1 cm wood margin.
  - Either case would show up on the next motion, for example the carry after a pick.
- **Effect so far.** v7i training's failed-option share is about 6% (mean of the last 10 episodes), similar to the rules' failed options. Training clearance 0.82. The from-scratch v7 run will be trained in the same environment, so the v7i/v7 comparison is not biased by it.
- **Candidate fixes (decision pending).**
  - (a) A short straight retreat after each grasp before planning the carry, as real harvesters do.
  - (b) A small clearance margin around fruit as well.
  - (c) Accepting small start-state corrections (MoveIt jiggle fraction and start tolerance).

## R24. [full knowledge] Fruit-order rules in the final environment (env-v4: lateral fix + 1 cm wood margin)

**Status: VALID, one run per rule.** Measured 2026-10-19, 16:34–21:51, in one session; commit c09377f. Ground-truth scene; low level v3 seed 0. Validation trees 9000–9029; 195 reachable fruit (census cache `census_cache_eval_v4.json`, signature `|lat2|wood0.01`). Files: `experiment_results/eval_v4/`. **This is the rules baseline that every v7 model is compared against.**

- **Run validity.**
  - 211 trees, 0 fallbacks; carries 1,314 ok / 9 failed.
  - MoveIt start rejections per arm: nearest 0.5%, quickest 0.3%, easiest 1.3%, lam0.5 0.8%, lam1.0 0.0%, keystone 1.8%, random 13.0% (with 2 start states in collision). Against v3 (R22): 6.9% / 10.4% / 6.3% / 0.5% / 3.6% / 1.0% / 2.1%.
  - 7 alerts on 4 trees: 9004 random; 9007 random (12 failed plans); 9017 lam0.5 / keystone; 9029 keystone / random.
  - **The margin removed the contact artefact for every rule except random**, whose unusual orders still reach awkward poses.
- **Time budget.** Nearest-first reaches 75 / 80 / 85% at 193 / 217 / 235 s, so **214 s stays**.

| rule | all 30: cleared within 214 s | vs nearest (paired, 95%) | clean 26: vs nearest | change from v3 (R22) |
|---|---|---|---|---|
| nearest | 78.8% | — | — | −1.2 |
| lam1.0 | 78.6% | −0.2 (−3.6 to +3.2) | −0.8 (−4.4 to +3.0) | +1.3 |
| lam0.5 | 77.3% | −1.5 (−5.5 to +2.6) | −1.8 (−6.2 to +2.6) | −1.3 |
| keystone | 77.2% | −1.6 (−4.6 to +1.3) | −1.1 (−4.2 to +1.9) | −1.3 |
| quickest | 76.4% | −2.4 (−6.5 to +1.3) | −2.0 (−6.4 to +2.0) | −1.4 |
| easiest | 74.5% | −4.3 (−8.8 to −0.1) | −4.5 (−9.3 to −0.3) | −2.5 |
| random | 73.2% | −5.6 (−8.7 to −2.3) | −5.7 (−8.9 to −2.6) | −0.8 |

- **Reading.**
  - Nearest-first remains the best rule, statistically tied with lam1.0, lam0.5, keystone and quickest. Easiest-first and random are clearly worse.
  - The margin costs about 1 point of clearance for most rules, consistent with R23's 3% fewer approach poses.
  - The ordering result and the 214 s budget carry over to the final environment.

## R23. What a clearance margin around the wood costs in reachability

**Status: VALID (census, one run).** Measured 2026-10-19 with `orange_rl/measure_wood_margin.py` on the 30 validation trees. Each tree was built once; the census (IK in MoveIt's scene + wood-clear corridor) was then re-run on that same tree with the wood inflated in MoveIt by the margin (radius + m, length + 2m). Fruit and Gazebo unchanged. Code: commit 23ae68a. File: `experiment_results/wood_margin_study.json`.

| margin | reachable fruit | fruit lost | IK-feasible approach poses | trees with home pose in collision |
|---|---|---|---|---|
| 0 | 194 | — | 1,206 | 0 |
| 0.5 cm | 195 | 0 | 1,190 (98.7%) | 0 |
| 1.0 cm | 193 | 1 (tree 9007, fruit 13) | 1,167 (96.8%) | 0 |

- **Noise level.**
  - The census has run-to-run noise from MoveIt's random IK restarts (R8: ±1 fruit). Here it shows as one fruit GAINED at 0.5 cm (tree 9008) and pose counts that rise with the margin on two trees (9007: 39 → 43, 9008: 47 → 49), which inflating obstacles cannot cause.
  - So 0.5 cm has no measurable cost.
  - 1 cm costs about 1 fruit in 194 (within noise) and about 3% of approach poses: 17 of 30 trees lose some poses, at most 8 on one tree.
- **Reading.** A 1 cm clearance around rigid wood is cheap in reachability. The thesis can therefore require that plans keep at least 1 cm from wood, as one would for the physical robot, without materially changing the task.

## R22. [full knowledge] Re-measurement of rules, v5 and v6r in one fixed set-up (evaluation v3)

**Status: VALID, one training seed per learned method.** Ground-truth scene; low level v3 seed 0. Validation trees 9000–9029. Supersedes R14, R17 and R19.

- **Set-up.**
  - Laterals reach MoveIt at their true length (R20 fix); start-rejection retry on.
  - All 13 arms ran in ONE session, 2026-10-18 16:19 → 2026-10-19 02:07, with a fresh census cache (`census_cache_eval_v3.json`).
  - The v5 and v6r models were trained in the OLD environment, before the fix.
  - Files: `experiment_results/eval_v3/` (`eval_baselines_partial_v3.json`, `eval_curves_v3.json`, `run.log`, `health_*`, `tb/`).
- **Run validity.**
  - 391 trees, 0 fallbacks; carries 2,427 ok / 21 failed.
  - 0 start states in collision in MoveIt for 11 of 13 arms. The exceptions are v6r final (107, all on tree 9005) and v6r 2,500 (7). Both come from the Gazebo contact artefact R21.
  - 25 health alerts on 5 trees:

    | tree | arms flagged |
    |---|---|
    | 9005 | nearest, v5 best, v6r final |
    | 9007 | easiest, v6r 1,500 / 2,500 / final |
    | 9017 | lam1.0, random, v6r final |
    | 9025 | v5 best |
    | 9029 | nearest, quickest, lam1.0, random |

    Every comparison is therefore given on all 30 trees and on the 25 trees flagged in no arm ("clean").
- **Time budget.** Nearest-first reaches 75 / 80 / 85% at 195 / 216 / 235 s. **214 s stays.**

| arm | all 30: cleared within 214 s | vs nearest (paired, 95%) | clean 25: cleared | vs nearest (paired, 95%) |
|---|---|---|---|---|
| nearest | 80.0% | — | 81.1% | — |
| quickest | 77.8% | −2.2 (−7.1 to +2.1) | 80.5% | −0.5 (−5.3 to +3.8) |
| easiest | 77.0% | −2.9 (−6.1 to +0.2) | 79.2% | −1.8 (−5.3 to +1.6) |
| lam0.5 | 78.6% | −1.4 (−3.9 to +1.0) | 79.8% | −1.2 (−4.1 to +1.5) |
| lam1.0 | 77.3% | −2.7 (−6.4 to +1.1) | 79.0% | −2.0 (−6.2 to +2.2) |
| keystone | 78.4% | −1.5 (−4.5 to +1.5) | 79.9% | −1.1 (−4.1 to +1.8) |
| random | 74.1% | −5.9 (−10.2 to −2.0) | 76.2% | −4.9 (−9.6 to −0.8) |
| v5 best (from scratch) | 76.0% | −3.9 (−7.4 to −0.5) | 77.5% | −3.5 (−7.6 to +0.4) |
| v5 final | 73.8% | −6.1 (−10.2 to −2.3) | 75.1% | −5.9 (−10.5 to −1.6) |
| v6r snapshot 1,500 | 77.9% | −2.0 (−5.8 to +1.6) | 80.2% | −0.8 (−4.9 to +2.9) |
| **v6r best = 2,000 (prior)** | **80.5%** | **+0.5 (−2.4 to +3.6)** | **81.3%** | **+0.2 (−3.2 to +3.8)** |
| v6r snapshot 2,500 | 76.6% | −3.4 (−7.0 to +0.1) | 78.7% | −2.3 (−6.1 to +1.1) |
| v6r final = 3,000 | 75.3% | −4.6 (−9.7 to −0.1) | 77.5% | −3.5 (−8.1 to +0.8) |

- **Other paired comparisons** (all 30 / clean 25):

  | comparison | all 30 | clean 25 |
  |---|---|---|
  | **v6r best − v5 best** | **+4.5 (+1.4 to +7.6)** | **+3.8 (+0.4 to +7.3)** |
  | v6r final − v5 final | +1.5 (−4.7 to +7.4) | +2.4 (−3.9 to +8.7) |
  | v6r best − v6r final | +5.2 (+0.6 to +10.2) | +3.8 (−0.6 to +8.3) |
  | v5 best − v5 final | +2.2 (−3.0 to +7.2) | +2.4 (−3.2 to +8.0) |
  | nearest − random | +5.9 (+2.0 to +10.2) | +4.9 (+0.7 to +9.7) |
- **Reading.**
  1. **Rules.** Nearest-first is still the best rule. All other rules are within 1–3 points with intervals including zero, except random. Order matters less than R14 suggested: random is −5.9 here, against −10.5 before the fix.
  2. **The prior helps against learning from scratch.** v6r's best model ties nearest-first and beats v5's best by 4.5 points, an interval excluding zero on both tree sets. This REVERSES R19's "no gain over v5", which was a session artefact.
  3. **Neither learned model beats nearest-first.**
  4. **Training drift persists.** v6r went 77.9 / 80.5 / 76.6 / 75.3% at 1,500 / 2,000 / 2,500 / 3,000, from a start that is nearest-first by construction (80.0% in this session; the untrained model itself was not evaluated). Both methods peak around 2,000 decisions.
  5. **Robustness.** Excluding the 5 flagged trees changes no conclusion.
- **Caveat.** One seed per method, trained in the old environment. The v7 runs (fixed environment) will test whether these hold.

## R21. [full knowledge] Residual simulator artefact: physical arm-tree contact in Gazebo (after the R20 fix)

**Status: VALID (diagnostic).** Observed live during the v3 evaluation, 2026-10-18 17:43–17:54, with a monitor reading Gazebo's contact topic (`/gazebo/default/physics/contacts`) and the arm controller's state.

- **The lateral fix worked.** MoveIt logged 0 start states in collision in the v3 session.
- **Contact remains.** The arm still touches tree objects in Gazebo, on 5 of the ~8 trees watched.
  - Objects touched: laterals 38 events, scaffolds 5, fruit 3.
  - Robot links: forearm 23, upper arm 9, wrist_2 8, wrist_1 4, wrist_3 2.
- **When contact is sustained, the arm shakes.** On quickest-first tree 9029:
  - a MoveIt trajectory reported SUCCEEDED left the forearm pressed against lateral `feeder_1560` for about 50 s;
  - the joints oscillated at rest, wrist_1 by about 0.6 rad peak-to-peak;
  - all 44 following executions were rejected ("start point deviates"), because the arm was moving between planning and execution. That gave 14 failed plans and 13 unresolved retries on that tree.
- **Per-tree health so far:**

  | arm | trees | start rejections | flagged trees |
  |---|---|---|---|
  | nearest | 30 | 28 | 9005, 9029 |
  | quickest | 30 | 44 | 9029 |
  | easiest | 5 | 0 | — |

  Tree 9029 is flagged in two arms, so the problem is tree-specific geometry combined with the poses visited.
- **Likely mechanism, not yet confirmed.** MoveIt accepts paths that pass at zero clearance, and small tracking errors at the end of a motion leave the arm touching rigid static branches in Gazebo. The position controller then fights the contact. Real branches would flex.
- **Proposed fix (decision pending).** Make the tree visual-only in Gazebo for full-knowledge runs, so MoveIt is the only collision authority; the perception env's fruit are already visual-only. Optionally also add an explicit clearance (padding) around wood in MoveIt. That would change reachability, so it needs a separate decision.
- **Files.** Monitor log `osc_events.log` (scratchpad), `eval_v3/health_per_tree.csv`, `eval_v3/health_alerts.txt`.

## R20. [full knowledge] Simulator artefact: start-state deviation rejections, varying by session (explains R13)

**Status: VALID (diagnostic).** Source: MoveIt `move_group` logs in `~/.ros/log/`.

- **What happens.** Before executing, MoveIt's trajectory execution manager checks that the robot is within `allowed_start_tolerance` = 0.01 rad of the plan's first point. In Gazebo the arm sometimes has not settled from the previous motion. MoveIt then rejects the trajectory at once ("Invalid Trajectory: start point deviates from current robot state more than 0.01") with CONTROL_FAILED (−4). The env counts this as a failed attempt. These are the "instant rejections" of R13, and the −2 codes are related start-state problems.
- **Rate by session** (rejections / executions in the move_group log):

  | session | rejected / executions | rate |
  |---|---|---|
  | rules, Oct 12 | 145 / 4,944 | 2.9% |
  | rules, Oct 13 | 208 / 3,026 | 6.9% |
  | v5 training, Oct 13–14 | 560 / 10,279 | 5.4% |
  | v5 evaluation (R17), Oct 14 | 9 / 1,082 | 0.8% |
  | v6r training | 201 / 3,019 and 62 / 2,845 | 6.7% and 2.2% |
  | v6r evaluation (R19), Oct 17 | 178 / 1,663 | 10.7% |
  | v5 control re-run, Oct 18 | 90 / 453 | 19.9% |
- **Effect on the results.** The same model (v5 best) cleared 77.6% within 214 s in the 0.8% session and 75.9% in the 19.9% session. Its failed options were 7% and 13%, and the control re-run is −4.4 (−9.9 to −0.3) from nearest. Because R14 (rules), R17 and R19 come from different sessions, their differences mix policy and session. The artefact also adds policy-independent noise to training returns.
- **Not a real-robot effect.** It comes from the simulated controller's settling. The real UR settles within tolerance.
- **Fix proposed (2026-10-18).** Wait for the arm to settle before each new plan, and re-plan once if a trajectory is still rejected at the start. Count these as infrastructure retries, not policy failures. Then re-evaluate the rules and learned models in one set-up.
- **Update 2026-10-18 afternoon: the settle-and-retry fix is mostly ineffective, and the main cause is different.** In the v2 run (session from 12:19), 65 of 1,651 executions were rejected, in 11 streaks; the retry rescued only 2. MoveIt's log shows that in 10 of the rejections the arm's START STATE WAS IN COLLISION. Mostly the forearm was in contact with a lateral (`col_feeder_*`), and sometimes the attached gripper box with the forearm or a branch. MoveIt's "Fix Start State In Collision" adapter then plans from a nearby collision-free state, 0.02–0.54 rad away, and execution rejects that trajectory because it does not start where the arm is. Retrying cannot help while the arm stays put; streaks of up to 16 rejections followed. The remaining rejections show the same mismatch without a logged collision. Planned fix (needs approval): before each motion, check the current state with `/check_state_validity`; if it is invalid, move the arm by a direct controller command back to the last validated configuration, then plan.
- **ROOT CAUSE FOUND (2026-10-18 evening): a geometry bug in our code, not MoveIt.** Every lateral was added to MoveIt's planning scene at the class default length of 0.26 m (`ClusterFoliageEnv.BRANCH_LENGTH`), while Gazebo spawns each lateral at its own random length, 0.15–0.30 m (`FEEDER_LENGTH_RANGE`).
  - *Short laterals:* MoveIt had phantom wood beyond their ends, so an arm resting in that space is "in collision" for MoveIt. That gives the start-in-collision → jiggled start → rejection chain.
  - *Long laterals (about a quarter):* their real tips extended up to 2 cm beyond MoveIt's model, so planned paths could hit them in Gazebo.
  - *Live confirmation:* the arm controller's state showed the shoulder held 0.087 rad (5°) short of its reference at rest in 6% of at-rest samples, i.e. the arm was physically blocked.
  - *Fix:* laterals go to MoveIt at their own length and radius (`check_lateral_scene.py`: 396 laterals on 40 trees, identical to Gazebo). Census cache signature `|lat2`, evaluation v3.
  - *Scope:* every MoveIt-based result since the laterals got random lengths (early October) was measured with this mismatch. Comparisons WITHIN one run share it, but absolute numbers and cross-run comparisons must be re-measured with v3 before quoting. That covers R1–R6, R9, R11, R13, R14, R17 and R19. The geometry-only results (R7, R8, R10, R12, R15, R16, R18) are unaffected.
- **Run-to-run variation of the same rule (v2 against v1, both 30 trees):** nearest 77.1% against 80.3%, quickest 78.5% against 77.7%, easiest 74.2% against 72.6%. So the same rule moves by up to ±3 points between runs. The R14 ranking among the top rules is within this noise.
- **Files.** `eval_v5_control.log`; move_group logs listed by session in `~/.ros/log/`.

## R19. [full knowledge] Learned sequencer with the residual nearest-first prior (v6r), seed 0 (RQ2, full knowledge)

**Status: PROVISIONAL (2026-10-18): session confound, see R20.** Ground-truth scene; low level v3 seed 0 underneath. Validation trees 9000–9029, the same 195 reachable fruit as R14/R17 (census cache).

- **Setup.**
  - `hier_v6r` = v5 plus a fixed residual prior: Q = network − 6.0 × distance to gripper (m). The untrained sequencer is greedy nearest-first (offline check, 50/50 states).
  - Everything else as v5: 3,000 decisions, exploration 0.3, SMDP discount, 214 s budget.
  - Training: 2026-10-14 18:18 to 2026-10-15 16:38. Real training time is about 12 h: 6.2 h to the Gazebo wedge at decision 1,570, resumed from 1,500, then 5.8 h. `results_hier_v6r.csv` records only the 5.8 h after the resume.
  - Models evaluated: best by training reward (= snapshot 2,000, byte-identical), snapshots 1,500 and 2,500, and the end-of-training model (3,000). Rules (R14) and v5 (R17) are reused from their own runs.
- **Run validity.** 121 trees, 0 fallbacks; carries 737 ok / 11 failed. 253 failed plans (169 with code −4, 69 with −2; 248 rejected in under 1 s), far more than in the v5 evaluation session (11). Failed options per model in this session: best 15%, 1,500 17%, 2,500 8%, final 6% (v5: 7%). Because the rate differs by model within the same session, this looks like behaviour, not the session. A control re-run of v5 in a fresh session is recommended to confirm (see the Reading).

| model | cleared within 214 s | difference from nearest (paired, 95%) | better / worse / equal | unlimited time | failed options |
|---|---|---|---|---|---|
| nearest-first (= v6r before training, by construction) | 80.3% | — | — | 96.7% | 6% |
| v6r snapshot 1,500 | 76.7% | −3.6 (−9.0 to +0.5) | 3 / 8 / 19 | 94.2% | 17% |
| **v6r best = 2,000** | **78.3%** | **−2.1 (−5.4 to +1.2)** | 4 / 8 / 18 | 95.3% | 15% |
| v6r snapshot 2,500 | 75.0% | −5.3 (−9.1 to −1.7) | 2 / 11 / 17 | 98.2% | 8% |
| v6r final = 3,000 | 73.1% | −7.2 (−10.3 to −4.3) | 0 / 14 / 16 | 98.2% | 6% |
| v5 best (R17) | 77.6% | −2.8 (−5.5 to −0.3) | 1 / 6 / 23 | 96.9% | 7% |
| v5 final (R17) | 75.4% | −4.9 (−9.4 to −0.5) | 4 / 10 / 16 | 97.6% | 7% |

- **Other paired comparisons** (within 214 s, 95% bootstrap):

  | comparison | difference |
  |---|---|
  | v6r best − v5 best | +0.7 (−2.3 to +3.9) |
  | v6r final − v5 final | −2.3 (−6.8 to +2.3) |
  | v6r best − v6r final | +5.1 (+0.7 to +9.6) |
  | v6r best − snapshot 2,500 | +3.2 (−0.2 to +6.8) |
  | v6r best − lam0.5 | +0.7 (−3.2 to +4.7) |
  | v6r best − quickest | +0.5 (−2.4 to +3.5) |
  | v6r best − random | +8.5 (+4.8 to +12.4) |
- **Reading.**
  - The head start did not help. v6r's best model is indistinguishable from v5's best (+0.7) and from nearest-first (−2.1, interval includes 0). It is not better than nearest-first on any measure.
  - Training moved the policy AWAY from its nearest-first start: 80.3% at step 0 (by construction), then 76.7 / 78.3 / 75.0 / 73.1% at 1,500 / 2,000 / 2,500 / 3,000. The end-of-training model is clearly worse than the best (−5.1, +0.7 to +9.6) and than nearest-first (−7.2).
  - Both v5 and v6r peak around decision 2,000 and decline after.
  - Under full knowledge, the learned corrections to nearest-first are, on balance, harmful. This is consistent with the small headroom (best rule per tree +4.3 points, R14) and noisy returns.
  - The best model gives up on more fruit than nearest (unlimited time 95.3% vs 96.7%) and has more failed options (15% vs 6%).
- **Files.** `eval_v6r_seed0.log`, `eval_curves.json` (arms `learned0`, `final0`, `s0@1500`, `s0@2500`, `v5b0`, `v5f0`), `eval_baselines_partial.json`.

## R18. [camera set-up, geometry] Camera distance from the robot: base mount against the current mount (RQ3 set-up)

**Status: PROVISIONAL.** Geometry only. It uses the R16 model (botanical foliage at 35 leaves per fruit, detection curve), with the arm at home for the first look and at the deposit pose afterwards. The field of view is nominal.

- **Question.** The user asked whether to move the camera to the robot base (bracket height ~7 cm) instead of about 1 m away.
- **Method.**
  - 150 sampled trees (seeds 0–149, as R16), 933 reachable fruit by the geometric proxy.
  - For each position, the tilt, pan and landscape/portrait orientation were chosen on 40 separate trees (seeds 1000–1039).
  - Two fields of view: 55 × 42.6° (640 × 480, the 4:3 crop of the colour sensor) and 69.4 × 42.5° (16:9 colour stream, D435i nominal).
- **Results** (share of reachable fruit detected, %; 10th–90th percentile per tree):

| position (optical centre) | 55 × 43° | 69 × 42° (16:9) |
|---|---|---|
| at the base, r = 0.15 m (front, front-left, left, back-left, back) | 35 / 38 / 44 / 41 / 18 | — |
| at the base, r = 0.25 m (front, front-left, left, back-left, back) | 32 / 39 / 48 / 48 / 45 | — |
| 0.30 m from the base, left-behind, z 0.07 | 55.5 (32–91) | 67.8 (47–94) |
| 0.45 m, left-behind | 65.1 (39–93) | 72.3 (48–94) |
| 0.60 m, left-behind | 69.1 (43–93) | **75.9 (54–94)** |
| 0.75 m, left-behind | 73.7 (50–95) | 75.3 (54–95) |
| 0.95 m, left-behind | 75.1 (56–93) | 75.1 (56–93) |
| 0.45 / 0.60 / 0.75 m straight left | 56.2 / 62.4 / 70.8 | 66.4 / 71.8 / 74.8 |
| current mount (−0.90, −0.30, 0.10) | 74.2 (53–93) at tilt 30, pan −40 | 74.3 |

- **Reading.**
  - At the base the camera sees only 37–77% of the reachable fruit inside its field of view at all. The reachable canopy spans more angle than the frame from that close.
  - The limit is the field of view, not the distance: with the 16:9 colour stream the camera can come in to about 0.6 m and match the current mount.
  - Closer also means smaller real depth error (D435i depth error grows roughly with the square of distance). The sensor model does not yet include this, so the benefit of moving closer is understated here.
  - Re-tuning the current mount's aim (tilt 30, pan −40 instead of 25 / −50) gives 74% against R16's 70%.
- **Tilt only (no pan), 16:9, on the ground (z 0.07), camera facing +y** (for a bracket that can only tilt about x), share detected:

  | y \ x | −0.6 | −0.4 | −0.2 | 0.0 |
  |---|---|---|---|---|
  | −0.9 | 50.6 | 60.5 | 68.9 | 70.2 |
  | −0.7 | 53.5 | 52.4 | 66.8 | **71.2** |
  | −0.5 | 46.6 | 53.2 | 58.9 | 69.3 |
  | −0.3 | 38.1 | 52.0 | 46.5 | 60.9 |

  The best tilt-only spot is straight behind the robot, (0, −0.5 to −0.7): 69–71%, against 76% for the panned mount at 0.6 m left-behind.
- **Decision (user, 2026-10-15).** Adopt the fixed angled bracket: (−0.57, −0.19, 0.07), tilt 35°, pan −30°, 16:9 colour stream. The global camera stays fixed relative to the base during operation; only the wrist camera will move.
- **Real camera.** The detection node (`oranges26/orange_detection_node.py`) streams colour and depth at 640 × 480 (4:3) and aligns depth to colour. 848 × 480 is a 16:9 mode of the D435i.
- **Scripts.** `offline_checks/base_camera_study.py`, `offline_checks/camera_distance_study.py`, `offline_checks/camera_nopan_study.py`.

## R17. [full knowledge] Learned sequencer, seed 0, against the rules (RQ2, full knowledge)

**Status: PROVISIONAL (2026-10-18): session confound, see R20. The rules, this model and R19 were evaluated in sessions with different rates of a simulator artefact. Re-evaluate everything in one fixed set-up before quoting.** Ground-truth scene; low level v3 seed 0 (best model) underneath.

- **Setup.** High level `hier_v5`, seed 0: 3,000 decisions, SMDP time discount, 214 s budget. Two models were evaluated greedily over the masked actions:
  - **best:** best by training reward, `hier_v5_seed0.zip`, saved 2026-10-13 23:15;
  - **final:** end of training, `hier_v5_final_seed0.zip`.
- **Data.** The same 30 held-out trees and the same 195 reachable fruit as R14 (census cache). The rule results are R14's.
- **Run validity.**
  - 61 trees with 0 fallbacks; carries 375 ok / 3 failed; 11 failed plans.
  - Run on 2026-10-14 after the DDS loopback fix. The earlier attempt, cut off by the 15:12 stall, was discarded.
- **Code.** Commit 1d93685 (evaluation code from 9593180).

| | cleared within 214 s | difference from nearest (paired, 95% interval) | trees better / worse / equal | unlimited time | time to 80% |
|---|---|---|---|---|---|
| learned, best model | 77.6% | −2.8 (−5.5 to −0.3) | 1 / 6 / 23 | 96.9% | 228 s |
| learned, final model | 75.4% | −4.9 (−9.5 to −0.6) | 4 / 10 / 16 | 97.6% | 221 s |
| nearest (R14) | 80.3% | — | — | 96.7% | 218 s |

- **Learned best model against the other rules** (paired, 95% interval):

  | rule | difference |
  |---|---|
  | random | +7.8 (+3.8 to +11.9) |
  | easiest | +5.0 (+0.7 to +10.1) |
  | quickest | −0.2 (−3.5 to +3.1) |
  | lam0.5 | +0.0 (−3.6 to +3.5) |
  | keystone | +0.3 (−2.9 to +3.4) |
- **Learned final model against the same rules:** random +5.6 (−0.6 to +11.9); quickest −2.3 (−6.9 to +2.1).
- **Budget sensitivity** (best − nearest, points):

  | budget | 150 s | 180 s | 214 s | 242 s | 270 s | 300 s |
  |---|---|---|---|---|---|---|
  | difference | −3.8 | −3.6 | −2.8 | −1.2 | −0.3 | +0.7 |

  The learned order is slower early on and catches up by about 270 s.
- **Picks.** 188 / 195 for the best model, 190 for the final model, 188 for nearest. Mean time per tree: 262.7 s, 254.9 s and 251.2 s.
- **Reading.**
  - With full knowledge, seed 0 learned that order matters: it beats random and easiest.
  - It did not learn to beat nearest-first; it sits with the middle rules (quickest, lam0.5, keystone).
  - The best-by-training-reward model is better than the end-of-training model, so the final model is not an improvement here either (compare R2 for the low level).
  - Training-tree clearance in TensorBoard (82–85%) is on different trees and includes exploration, so it does not compare with these numbers.
- **Caveat on the 30 trees.** These trees have now informed a decision about the learned method. If the method is changed because of this result, they become validation trees, and the final RQ2 claim should be made on trees not used for any decision.
- **Files.** `eval_curves.json` (arms `learned0`, `final0`), `eval_baselines_partial.json`. The statistics were computed with the bootstrap of `docs/make_rule_comparison_figure.py`, extended to the learned arms.

## R16. [camera set-up, geometry] Visibility with the botanical foliage model (`orange_rl/vision_model.py`)

**Status: PROVISIONAL.** Geometry only. Leaf size and count are from published sweet-orange figures; shoot geometry, the detection curve and the field of view are placeholders until the user's tree, detector and camera are measured.

- **Model.** Leaves are 10 x 5 cm ellipses on short shoots, alternating along each shoot, on the laterals, the outer scaffolds and at every fruit; the whole-tree leaf count is leaves-per-fruit x fruit count. A fruit is "seen" if at least half of 9 rays reach it. Detection is decided once per view (option B) with a provisional curve: 97% of clear fruit, 70% at half visible, 5% at one-fifth visible.
- **Setup.** 150 sampled trees, 933 reachable fruit (geometric proxy), arm parked at the deposit pose.

Share of reachable fruit, in %: seen / partly visible / hidden / out of view; then detected.

| leaves per fruit (leaves per tree) | low, left side (−0.9, −0.3, 0.10), chosen | mid height, left-behind (−1.0, −0.3, 0.6) | tripod 1.2 m, left-behind |
|---|---|---|---|
| 0 (0) | 87 / 6 / 3 / 4; detected 86 | 84 / 9 / 3 / 4; detected 84 | 90 / 7 / 2 / 1; detected 88 |
| 20 (237) | 76 / 15 / 6 / 4; detected 75 | 59 / 27 / 11 / 4; detected 62 | 43 / 40 / 17 / 1; detected 47 |
| 35 (415) | 71 / 18 / 7 / 4; detected 70 | 52 / 29 / 15 / 4; detected 55 | 33 / 40 / 26 / 1; detected 38 |
| 60 (711) | 63 / 23 / 10 / 4; detected 65 | 41 / 34 / 21 / 4; detected 45 | 23 / 37 / 39 / 1; detected 28 |

- **Chosen mount at 35 leaves per fruit, per tree:** mean 71% of reachable fruit detected; 10th–90th percentile 40–100%; 21% of trees have every reachable fruit detected; none have zero.
- **Reading.** The low left-side mount loses far less to leaves than the higher ones (shoots and leaves grow outward and upward from the branches; the fruit hang below). At the default density about 30% of reachable fruit are not detected at the start.
- **Scripts.** `orange_rl/vision_model.py`, `offline_checks/check_vision_model.py` (30 checks), `offline_checks/camera_placement_study.py`.

## R15. [camera set-up, geometry] Global-camera placement study (no foliage)

**Status: PROVISIONAL.** Geometry only; no foliage; field of view assumed 55 x 42.6 deg (D435i colour at 640x480, fx ~ 615 px; read the real intrinsics); "reachable" is the geometric proxy.

- **Setup.** 150 sampled trees, 933 reachable fruit (centroid x −0.01, y 0.45, z 0.63 m; z from 0.31 to 0.98). A fruit is SEEN if it is inside the field of view, 0.2–3.0 m away, and at least half of 9 rays to it are clear of wood, other fruit and the arm parked at the deposit pose.
- **Current real mount** (0, 0.30, 0.055), tilted 37 deg up: **3% seen**; 97% of reachable fruit are outside the field of view. The reachable canopy is almost overhead of the camera (centroid 0.15 m ahead and 0.58 m above it).
- **Best per region** (80-tree follow-up sweep; tilt positive = up; pan negative = toward −x):

| region | position (x, y, z) | tilt / pan | seen | distance to canopy centre |
|---|---|---|---|---|
| high, behind the robot | (0, −0.8, 1.5) | −39 deg / 0 | 92% | 1.5 m |
| high, behind the robot | (0, −0.8, 1.8) | −46 deg / 0 | 93% | 1.7 m |
| low, left side | (−0.9, −0.3, 0.10) | +25 deg / −50 deg | 88% | 1.3 m |
| mid, left side | (−1.2, 0.0, 0.6) | +2 deg / −69 deg | 83% | 1.3 m |
| directly above | (0, 0.0, 1.8) | −71 deg / 0 | 84% | 1.3 m |
| low, centre line behind | (0, −0.6, 0.06) | +30 deg / 0 | 68% | 1.2 m |

- **Portrait orientation** never beat landscape.
- **Reading.** Without foliage, a high mount behind the robot looking down about 40–45 deg sees the most. This cannot decide the placement by itself: fruit hang BELOW the laterals and leaves, so a downward view will lose most to foliage and an upward or side view least. Re-run with the foliage model before fixing the mount.
- **With prototype foliage** (80 trees; leaf discs of 3 cm radius; uncalibrated). Share of reachable fruit seen / partly visible / fully hidden, in %:

| foliage | leaves per tree | low, left side (−0.9, −0.3, 0.10) | mid height, left-behind (−1.0, −0.3, 0.6) | tripod 1.2 m, left-behind (−0.6, −0.6, 1.2) |
|---|---|---|---|---|
| none | 0 | 88 / 6 / 3 | 86 / 8 / 3 | 88 / 7 / 3 |
| branch leaves, upper side only, 160 per metre | 426 | 87 / 6 / — | 84 / 9 / — | 82 / 10 / — |
| branch leaves all around, 150 per metre | 399 | 81 / 11 / 4 | 75 / 17 / 5 | 63 / 26 / 10 |
| + 8 twig leaves per fruit | 496 | 63 / 27 / 7 | 55 / 31 / 11 | 46 / 37 / 16 |
| branch 300 per metre + 16 twig leaves per fruit | 992 | 40 / 42 / 15 | 35 / 40 / 22 | 29 / 37 / 32 |

- **Reading of the foliage runs.**
  - Leaves only along the upper side of the branches hide almost nothing from a low or side camera; leaves around the fruit do.
  - The low left-side mount is best at every foliage level, and higher mounts lose more to leaves.
  - The user has ruled out an overhead mount.
- **Script.** `offline_checks/camera_placement_study.py`. Proposal: `docs/FOLIAGE_PROPOSAL.md`.

## R14. [full knowledge] Fruit-order rules with full knowledge (RQ2 baselines) and the time budget

**Status: VALID, one run per rule.** Ground-truth scene; low level v3 seed 0 (best model) under every rule.

- **Setup.** 30 held-out trees, the same 195 reachable fruit for every rule (census cache), no time limit during the runs; clearance within a budget is read from the recorded pick times.
- **Run validity.** 211 trees, 0 fallbacks; carries 1,289 ok / 17 failed (1.3%).
- **Time budget.** The best rule (nearest-first) reaches 75% / 80% / 85% of reachable fruit at 191 s / 214 s / 242 s. **Budget = 214 s.**

| rule | cleared within 214 s | difference from nearest (paired, 95% interval) | difference from random | unlimited time | time to 80% | failed options |
|---|---|---|---|---|---|---|
| nearest | 80.3% | — | +10.5 (+6.2 to +15.2) | 96.7% | 218 s | 6% |
| quickest | 77.7% | −2.6 (−5.2 to −0.0) | +7.9 (+3.4 to +12.6) | 94.6% | 224 s | 12% |
| lam0.5 | 77.6% | −2.8 (−6.2 to +0.7) | +7.8 (+3.3 to +12.2) | 97.8% | 224 s | 7% |
| keystone | 77.3% | −3.0 (−6.7 to +0.6) | +7.5 (+2.6 to +12.3) | 97.8% | 228 s | 9% |
| lam1.0 | 75.5% | −4.8 (−8.3 to −1.6) | +5.7 (−0.4 to +11.9) | 97.3% | 226 s | 7% |
| easiest | 72.6% | −7.7 (−12.8 to −3.3) | +2.8 (−1.8 to +7.5) | 94.2% | 228 s | 12% |
| random (floor) | 69.8% | −10.5 (−15.2 to −6.3) | — | 94.2% | 241 s | 17% |

- **Order matters for throughput.** Nearest-first clears 10.5 points more than a random order within the budget, and reaches 80% about 26 s sooner (+26.5 s for random, interval +17.5 to +35.9).
- **Nearest-first is the rule to beat.** No rule beats it. Lam0.5 and keystone are not distinguishable from it; lam1.0 and easiest are worse. The ranking is stable for budgets from 150 s to 242 s; at 270–300 s nearest, lam0.5, lam1.0 and keystone are within a point of one another.
- **Headroom for a learned sequencer:**
  - taking the best of the six rules on every tree gives 84.6% (+4.3 over nearest);
  - six picks at the median pick time (34 s) would give 86.4%;
  - observed time per pick: median 34.1 s, mean 41.4 s, 90th percentile 64 s (n = 1,306).
- **By tree size** (nearest / best rule per tree / random):

| reachable fruit on the tree | nearest | best rule per tree | random |
|---|---|---|---|
| 2–5 (9 trees) | 98% | 98% | 93% |
| 6–7 (12 trees) | 78% | 88% | 69% |
| 8–10 (9 trees) | 66% | 67% | 47% |

- **Unblocking is rare.** 0.37–0.40 picks per tree of a once-fruit-blocked fruit, for every rule (see R12).
- **Caveats.** One run per rule; planner and IK randomness are inside the paired intervals. Per-tree clearance has a standard deviation of 15–23 points, so 30 trees resolve differences of about ±4 points; a learned gain of that size would need more evaluation trees. The budget depends on the low level in use: recalibrate if the low level is replaced.
- **Sources.** `eval_baselines_partial.json` (all arms, per-tree pick times), `eval_curves.json`.
- **Figure.** `docs/fig_rule_comparison.pdf` (script `docs/make_rule_comparison_figure.py`).
- **Code.** Build of 2026-10-12 (commit a51a802 or later).

## R13. [full knowledge] Remaining plan failures are instant rejections, not timeouts

**Status: VALID as an observation; the cause is OPEN.**
- Across the three 30-tree low-level evaluations (605 planned approaches, 38 failed plans), 33 failures returned in under 1 s (median about 0.2 s) and 5 took 1–5 s.
- Goal distance of the instant failures: median 6.6–8.8 rad, i.e. not far goals.
- **Reading.** MoveIt refuses these requests before searching, so the 4 s planning limit is not the cause. Candidates: goal state rejected, or start state rejected just after a carry.
- **To identify.** Read MoveIt's own message in its terminal, or log the error code (pinned in OPEN_ITEMS.md).
- **Sources.** `planned_detail[].plan_s` in `results_lowlevel_v3.json` and `results_lowlevel_baselines.json`, rows 3–4.

**Layout rejection rate (adds to R7).** In the v3 run, 35% of generated layouts were rejected (187 of 533): 131 no fruit within 0.85 m, 39 home-pose collision, 17 deposit pose blocked. That is 0.54 rejected layouts per accepted tree. Eight rejections in a row (the flat-cluster fallback) has probability about 1 in 4,400 if independent; none occurred in 346 trees. The tree distribution is therefore a rejection-sampled one; state the three conditions in the thesis.

## R12. [full knowledge] How often fruit block fruit (the sequencing opportunity under full knowledge)

**Status: VALID (geometry only).** 300 sampled trees, 1,923 usable fruit (6.4 per tree), no IK.
- **Fully blocked by other fruit at the start** (every wood-clear approach has a fruit in it): 142 fruit, or 7.4%; 0.47 per tree; 63% of trees have none.
- **Partly blocked** (some approaches lost to fruit): 70% of usable fruit; on average 35% of a fruit's wood-clear approaches are lost to fruit.
- **Consistent with the high-level smoke run** (3 trees): 0.33 picks per tree of a fruit that had been fruit-blocked, identical for every rule.
- **Reading.** With full knowledge, picking order can only "unblock" about half a fruit per tree. Most of the effect of order is on which approaches are available, and R1 shows pose choice has little effect on time. Expect small differences between fruit-order rules. To be confirmed by the 30-tree rule comparison.

## R11. [full knowledge] Planner, collision resolution and gripper roll (planner benchmark)

**Status: PROVISIONAL.** 15 trees, plan-only benchmark, measured 2026-10-05/06 before the IK, deposit and planning-scene fixes. Use as methodology; rerun before quoting numbers.
- Gripper roll: world frame with fingers horizontal 77% plan success, against 69% for the minimal-rotation roll; trunk-side approaches 76% against 52%.
- Tree-relative approach frame 74% (rejected).
- Collision-check resolution 0.001: colliding paths on recheck fell from 12–25% to about 0–1%.
- **Source.** `CHANGELOG_2026-10-05.md`, addenda 4–6.

## R10. [full knowledge] Quickest-first and easiest-first are different rules

**Status: VALID (geometry only).** 289 sampled trees with at least 3 selectable fruit, no IK.
- Same first pick on 44% of trees; the first three picks overlap by 63%.
- Rank correlation between "near the basket" and "many free approaches": median +0.31 (interquartile range −0.14 to +0.60).
- First pick under quickest: 0.40 m from the basket, 6.3 free approaches. Under easiest: 0.52 m, 8.2 free approaches.

## R9. [full knowledge] Effect of stale collision objects in MoveIt (bug, diagnostic)

**Status: VALID as a diagnostic, not a performance claim.**
- First v3 start, before the purge: plan success 1.00, 0.97, 1.00, then 0.74 and 0.63 by step 300, with failures at near IK goals. MoveIt held 4 fruit objects absent from Gazebo.
- After the fix: mean 0.95–0.99 over 5,000 steps, scenes identical at every check.
- **Sources.** TensorBoard of the aborted run (removed); `CHANGELOG_2026-10-11.md`, Addendum 2.

## R8. Reachability census repeatability

**Status: VALID.**
- Between two runs on the same 30 trees, the reachable count differed by one fruit on 2 trees (+1 and −1; totals both 194).
- Cause: IK random restarts in the census.
- From 2026-10-12 the evaluations store and reuse the per-pose IK answers (`census_cache_eval.json`).

## R7. Tree generator and run-validity statistics

**Status: VALID.**

- **Live, v3 run (training plus evaluation):**
  - 346 trees, 0 flat-cluster fallbacks;
  - 187 rejected layouts (131 no fruit in reach, 39 home-pose collision, 17 deposit pose blocked);
  - carries 2,016 ok / 22 failed (1.1%);
  - 4,388 scene objects purged.
- **Evaluation trees:** 30 trees, 395 fruit (13.2 per tree), 194 reachable (49%), 2–10 reachable per tree (mean 6.5, sd 2.06).
- **Offline, 300 sampled trees (geometry only, no IK):** 12.2 fruit per tree; 53% with a workspace-valid, wood-clear pose. By distance from the shoulder:

| distance | share of fruit | usable | mean usable poses |
|---|---|---|---|
| under 0.60 m | 11% | 95% | 9.4 |
| 0.60–0.75 m | 18% | 96% | 8.8 |
| 0.75–0.90 m | 16% | 94% | 4.9 |
| 0.90–1.05 m | 14% | 75% | 2.3 |
| beyond 1.05 m | 41% | 0% | 0 |

- **Own-branch corridor rule (200 trees):** counting the fruit's own lateral and scaffold removes 7.6% of corridor-clear poses (20.1% of from-above poses cross the own lateral); 1.4% of fruit lose all poses.
- **Sources.** `results_lowlevel_v3.json` (`spawn_stats_session`); offline scripts in `offline_checks/`.

## R6. [full knowledge] Cycle-time breakdown

**Status: PROVISIONAL.** Estimated from row 1 of `results_lowlevel_baselines.json` (pre-fix, 15 trees).
- Per pick, about 29 s is carry, grasp and skips; the approach (planning plus motion at real speed) is about 13–18 s.
- Current total: 42–43 s per pick (R1).
- **To make VALID.** Log the per-phase time in the evaluation; then calibrate on the real robot (RQ4).

## R5. [full knowledge] Nearest-posture IK goal: before and after

**Status: PROVISIONAL.** Same 15 trees, random feasible pose.
- Both runs predate the planning-scene purge.
- Two changes went in together: the IK goal selection, and the corridor counting the fruit's own branches. The reachable count went from 93 to 91.

| | single IK call | nearest of up to 12, full-turn normalised |
|---|---|---|
| goals beyond 10 rad | 48% | 0% |
| plan success | 71% (128 planned) | 98% (93 planned) |
| pose success | 62% | 83% |
| fruit picked | 91 | 91 |
| time per pick | 54.4 s | 44.5 s |
| picks per minute | 1.10 | 1.35 |

- **Sources.** `results_lowlevel_baselines.json`, rows 1 and 2.
- **Code.** Builds of 278fdd4 and 55ba73a.
- **To make VALID.** Rerun the single-call condition on the current code (a flag to disable the sampling), 30 trees.

## R4. [full knowledge] IK goal distance against plan success (before the nearest-posture fix)

**Status: PROVISIONAL.** Measured before the planning-scene purge; 15 trees.

| goal distance (sum of joint changes) | approaches | plan success | median motion (sim) |
|---|---|---|---|
| under 6 rad | 44 | 95% | 2.0 s |
| 6–10 rad | 22 | 95% | 3.1 s |
| over 10 rad | 62 (48%) | 45% | 5.6 s |

- 34 of 37 failed plans had a goal beyond 10 rad; 98% of those goals had one joint moving more than π.
- **Setup.** Random feasible pose, nearest-first, single IK call per approach.
- **Source.** `results_lowlevel_baselines.json`, row 1.
- **Code.** Build of 278fdd4.

## R3. [full knowledge] Low-level training curve (v3 seed 0, 5,000 steps)

**Status: VALID, one seed.**

| 1,000-step block | exploration | picks/min | pose success | plan success |
|---|---|---|---|---|
| 0–1k | 0.68 | 1.41 | 0.84 | 0.99 |
| 1–2k | 0.13 | 1.39 | 0.85 | 0.91 |
| 2–3k | 0.05 | 1.38 | 0.85 | 0.99 |
| 3–4k | 0.05 | 1.37 | 0.79 | 0.86 |
| 4–5k | 0.05 | 1.43 | 0.79 | 0.92 |

- **Trends per 1,000 steps** (bootstrap over 78 log points):
  - picks/min +0.003 (−0.016 to +0.022);
  - pose success −0.016 (−0.030 to −0.002);
  - plan success −0.020 (−0.041 to −0.002).
- **Noise.** Point scatter is 0.13 for picks/min and 0.99 for picks per episode. Four random trees per point predict 0.11 and 1.03.
- **Conclusion.** Speed did not change as the policy went from 68% to 5% random actions. Plan success shows transient dips (4 of 35 points below 0.9 by step 2,200), cause not identified.
- **Source.** `tb_lowlevel_v3/lambda0.0_seed0_1`.

## R2. [full knowledge] Final low-level model against best model

**Status: VALID, one training seed.**

| | best (step 3,500) | final (step 5,000) |
|---|---|---|
| fruit picked | 191 | 185 |
| reachable fruit picked | 97.3% | 94.7% |
| time per pick | 42.10 s | 43.24 s |
| pose success | 81% | 75% |
| plan success | 95% | 92% |
| attempts with no IK goal | 20 | 29 |

- **Paired (final − best):**
  - picks per tree −0.20, interval −0.50 to +0.07;
  - time per pick +1.96 s, interval −0.87 to +5.26 s;
  - fewer picks on 5 trees, more on 1; one tree accounts for 3 of the 6.
- **Final − random:** picks per tree −0.20, interval −0.47 to +0.00.
- **Conclusion.** No improvement after step 3,500. Slight degradation cannot be separated from a worse draw on a few trees.
- **Sources.** `results_lowlevel_baselines.json`, row 4; `results_lowlevel_v3.json`.
- **Code.** Build of commit 08d8573.

## R1. [full knowledge] Pose selection: learned selector against random feasible pose (RQ1)

**Status: VALID, one training seed.** Ground-truth scene only.

- **Setup.** Fruit order nearest-first in both arms; only the pose choice differs. The learned arm is low-level v3 seed 0, best-by-rollout-reward model (step 3,500), greedy over masked poses. The random arm draws uniformly among mask-feasible poses.
- **Data.** 30 held-out trees, 395 fruit, 194 census-reachable.

| | learned v3 | random feasible pose |
|---|---|---|
| fruit picked | 191 | 191 |
| reachable fruit picked (mean over trees) | 97.3% | 97.8% |
| time per tree | 268.1 s | 275.7 s |
| time per pick | 42.10 s | 43.30 s |
| picks per minute | 1.425 | 1.386 |
| pose success | 81% | 79% |
| plan success | 95% (201 planned) | 95% (202 planned) |
| attempts with no IK goal | 20 | 23 |
| approaches needing one IK call | 51% | 41% |
| time-discounted picks per tree | 3.06 | 3.04 |

- **Paired per tree (learned − random):**
  - time per pick −0.84 s, sd 6.47, t(29) = −0.71, interval −3.13 to +1.42 s;
  - time per tree −7.6 s, sd 39.5, interval −21.7 to +6.2 s;
  - learned faster on 14 of 30 trees;
  - picks per tree +0.00, interval −0.17 to +0.13.
- **Conclusion.** No measurable difference. The learned selector prefers poses near the current posture, without a measurable time gain.
- **Sources.** `results_lowlevel_v3.json`; `results_lowlevel_baselines.json`, row 3 (30 trees, random).
- **Code.** Build of commit 08d8573 (2026-10-11).
- **Caveats.** One training seed. The two runs used their own census draws (see R8); totals are equal at 194.

## High-level smoke run (plumbing only, not a result)

2026-10-12, 3 trees per arm, low level v3.
- 25 trees, 0 fallbacks; carries 111 ok / 1 failed.
- All seven rules cleared 100% of reachable fruit with unlimited time.
- Clearance within the calibrated 158 s ranged 58–81% across rules; on 14 fruit this is not interpretable.

## Perception smoke run (plumbing only, not a result)

2026-10-14, 3 validation trees (9000–9002) per rule; global camera at the OLD mount (−0.90, −0.30, 0.10), 640×480 (replaced 2026-10-15, R18); foliage at 35 leaves per fruit (400 per tree); low level v3.

- **Validity.** 22 trees, 0 fallbacks; carries 81 ok / 1 failed. No crashes.
- **Detection.**
  - 59% of all fruit were detected at the start.
  - Of the 14 reachable fruit, 12 (86%) were detected by the end. The same 2 (tree 9000) were never detected under any rule.
- **Contacts with undetected fruit, per tree:**

  | rule | contacts during approaches | contacts on the carry |
  |---|---|---|
  | lam0.5 | 0.67 | 0 |
  | easiest | 1.0 | 0.33 |
  | random | 1.0 | 1.0 |
  | quickest | 1.33 | 0.33 |
  | nearest | 2.0 | 0.67 |
  | keystone | 2.33 | 0 |
  | lam1.0 | 4.0 | 0.33 |

  Most contacts happen partway through an option, and a different pose then succeeds.
- **Long trees.** lam1.0 took 526 s and keystone 406 s on tree 9000. This is consistent with repeated contacts against a hidden neighbour: no rule uses failure history. This is an inference from the per-pick times.
- **Misses: 0**, as expected. Detected fruit have position error ≤ 8 mm per axis, so P(error > 25 mm) ≤ 2%.
- **Pace.** Nearest-first managed 0.98 picks/min on these 3 trees, against 1.32 with full knowledge (R14 per-tree records).
- **Not interpretable.** Clearance within 214 s ranged 56–81% across rules on 14 fruit.

## INVALID (do not quote)

- Low-level baseline 65.5% ± 1.8% clearance (September).
- Hierarchical sequencer "null result" at about 67% for all arms (September).
- Low-level v2 seed 0 (October 6–7; trained on flat-cluster fallbacks).
- Every other full-tree learning result before 2026-10-11.

Reasons: stale fruit obstacles in MoveIt, the workspace box that excluded the left half of the canopy, the deposit configuration, random IK branches.

## PENDING

- **RQ2.** Learned sequencer, seeds 1 and 2 (seed 0 is R17), against the rules: clearance within the budget.
- **RQ1 completion.** Three low-level seeds at 3,000 steps; optional nearest-posture rule arm.
- **RQ3.** All comparisons under perception.
- **RQ4.** Real-robot cycle-time measurements against the model.
