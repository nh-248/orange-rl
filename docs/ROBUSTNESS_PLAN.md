# Robustness plan: closing the openings in the "learned ≈ rules" finding

Agreed 2026-11-04 (user: "My end goal is a robust analysis so I don't leave an obvious opening for an examiner"; "if I want a fully comprehensive empirical study I need to look at all possibilities"). The draft deadline does not constrain this plan.

**The finding being stress-tested.** In every condition run so far the learned sequencer ties nearest-first: basket (R38, R39), basket + perception (R37), and fruit to fruit (R41). Under fruit to fruit one rule, lam1.0, beats both (R40, R41). The reward is aligned with the metric (R42).

**Rules for every experiment below.**
- Each experiment states its decision rule BEFORE it runs, and the rule is applied as written ([[avoid fix spirals]]).
- Basket and fruit to fruit stay separate conditions with their own files and labels.
- Results go to RESULTS_LEDGER.md and THESIS_RESULTS.md in the same session as the analysis.
- **Comparison flags are copied from the run being compared with** (`--seeds`, `--steps`, …).

## The openings and the experiment that closes each

| # | Examiner's question | Experiment | Decision rule (fixed now) | Simulator time |
|---|---|---|---|---|
| O1 | "Your learner saw only 3,000 decisions. DQN needs far more." | **E1. Data-scaling run in Gazebo:** fruit to fruit, imitation start + free fine-tuning, ONE seed to **30,000 decisions (10×)**, snapshots every 1,000. Evaluate 3k / 10k / 30k on the validation trees, then the best on the test trees. **E2. Fast surrogate simulator** (offline, calibrated on logged options) for 100× to 1,000×, with the surrogate-trained policy re-tested in Gazebo. | E1: if learned − nearest-first at 30k ≥ +4 with the 95% interval above 0 (test trees), data WAS limiting; report the scaling curve. Otherwise, "no gain up to 10× data". E2 accepted as evidence only if the surrogate reproduces the Gazebo ranking of nearest / lam1.0 / random within its intervals. | E1 ≈ 4.6 days + evaluation; E2 ≈ 2–3 days to build, CPU only |
| O2 | "You imitated nearest-first, so of course it stays at nearest-first." | **E3. Imitation from lam1.0** (fruit to fruit; the best rule as demonstrator), both with the margin kept (v8i-style) and free fine-tuning. | If it reproduces lam1.0 within 3 points, the pipeline can carry a better policy (the gap is about discovery). If it falls back toward nearest-first, investigate why. | demos 3 h + train 11 h + eval 2 h per variant |
| O3 | "You trained for discounted throughput but scored clearance within a budget the agent cannot see." | **E4. Budget-aware learner:** remaining time added to the arm features; the budget becomes a true end of the episode in training; reward 10 per pick inside the budget with no time discount. Its objective is then exactly the evaluation metric. | Compared with v8ifd (same flags otherwise). A gain ≥ +4 over nearest-first (interval above 0) means the objective mismatch hid the gain. | code ≈ ½ day; train 11 h + eval 2 h |
| O4 | "lam1.0 was picked as the best of seven rules after the run; 30 trees are noisy." | **E5. Test trees 9100–9189** (90 trees, never used): nearest-first, lam1.0, learned (fruit to fruit), and nearest-first + learned (basket) for the paired basket comparison. | lam1.0's gain counts as real only if lam1.0 − nearest-first ≥ +4 with the interval above 0 on the test trees. | ≈ 2 h per arm per 90 trees; ≈ 10–12 h |
| O5 | "One seed." | **E6. More seeds:** v8ifd seed 1 (trained) evaluated now; seed 2 trained + evaluated; basket v8if seeds 1–2 for the pairing. | Report mean ± SD over seeds; the conclusion stands if every seed is inside the same interval. | 2 h (seed 1); 13 h per extra seed |
| O6 | "The pose selector was trained with the basket and is used off-distribution fruit to fruit." | **E7. Low level retrained under fruit to fruit** (starting postures inside the canopy), then nearest-first, lam1.0 and the learned sequencer re-evaluated. | If failed options drop ≥ 3 points or any arm moves ≥ 4 points, report both low levels; otherwise keep v3 and quote this as a robustness check. | LL training ≈ 1 day + evals ≈ 6 h |
| O7 | "Trees with 5–7 reachable fruit give no room for ordering. The literature uses 25–50 targets." | **E8. Denser trees:** more fruit per tree (more legal choices per decision), rules first, then the learned sequencer. Directly tests whether learning gains appear when the combinatorics grow. | Budget recalibrated on nearest-first as before. The learned gain is judged as in E1. | env change + rules 6 h + demos 3 h + train 11 h + eval 2 h |
| O8 | "Maybe DQN is the wrong algorithm." | **E9a. Learned cost model + greedy choice** (supervised: predict each fruit's success chance and duration from logged options, pick the best expected time per pick). **E9b. Masked PPO** (actor–critic, same set network, time-based discount in the advantage, behaviour-cloning start). E9c (optional) look-ahead planner on the surrogate. | Same rule as E1. | ≈ 1 day + runs |
| O10 | "Not enough exploration: ε falls from 0.2 to 0.05 by decision 900 (≈ 220 random choices in 3,000)." | **E1b. Exploration arm** inside E1: a second 10k run with ε 0.3 → 0.1 over the first 50%. | Same rule as E1; if the heavy-exploration arm gains ≥ +4 over the standard arm (interval above 0), exploration was limiting. | ≈ 1.5 days |
| O11 | "The noise comes from your motion-planner settings; the planner was benchmarked only from the basket pose." | **E10. Planner check under fruit to fruit:** re-run the planner benchmark with starts inside the canopy, and a planning-time sensitivity (4 s / 3 attempts vs 10 s / 5 attempts) for nearest-first and lam1.0. | If the longer setting cuts failed options by ≥ 3 points, re-run the key fruit-to-fruit comparisons with it and report both. | benchmark ≈ 3 h; two rule arms ≈ 2 h |
| O12 | "The low level never learns once the sequencer trains." | **(E7 and E7b both run; user 2026-11-04.) E7b. Off-policy low-level updates from logged experience:** every option the sequencer runs is a set of low-level decisions; log them (state, pose, outcome, next state) in every run and fine-tune the low level offline, then re-evaluate. **E7c (optional): alternating training**: train the sequencer for N decisions with the pose selector fixed, then the pose selector for M decisions with the sequencer fixed (on the states the sequencer now produces), and repeat; each level always learns against a partner that is standing still. | As E7. | logging ≈ ½ day (once); updates CPU only |
| O13 | "The two levels never inform each other: the sequencer cannot see how good the pose selector is at each fruit, and joint training is unstable." | **E11. Feedback from the low level to the high level:** give the sequencer, per fruit, the pose selector's own value estimate (its best Q over the legal poses for that fruit, from one forward pass). The sequencer then sees how well the level below expects to do, and the signal follows the pose selector if it is retrained (E7, E7b, E7c), which damps the instability of training both. Arms: sequencer with vs without the feedback feature, frozen low level first; then with E7c alternating training. | If the feedback arm gains ≥ +4 over the same recipe without it (interval above 0), the missing lower→upper information was limiting. | code ½ day; train 11 h + eval 2 h per arm |
| O9 | "Partial knowledge only under the basket, where order never mattered." | **D1p–D4p** (already planned): fruit to fruit + camera; rules first. | As in FRUIT_TO_FRUIT_PLAN. | rules 6 h; then demos, train, eval |

## Order (one simulator at a time unless parallel instances are added)

1. D1p, the fruit-to-fruit + perception rules (tonight; user request).
2. E6, seed-1 evaluation (2 h), and E5, test trees (≈ 12 h).
3. E1, 30k decisions (≈ 5 days), with E3 / E4 / E7 in the gaps or on a second instance. E2 (surrogate) is built offline in parallel.
4. E8, then E9 if still needed.

**Parallel instances.** One Gazebo + MoveIt + trainer uses about 1.2 GB; the PC has 7.4 GB and 12 cores, so **two** instances fit and three do not. Before a second instance can run, `supervise.sh` must stop killing every `gzserver` on the machine (it would kill the other run), and each instance needs its own ROS domain and Gazebo port. That work is a prerequisite and gets its own offline check.

## env-v6 re-baseline (user, 2026-11-04: 65 mm fruit; runs BEFORE everything below)

env-v6 = 65 mm fruit (ORANGE_RADIUS 0.0325; the OnRobot 2FG7 grips at most 73 mm externally with the supplied fingers). Everything at 80 mm is env-v5 (R1–R45, `eval_v5*/`, `hier_v8*`, `demos_nearest_v8*`); it stays as the record and is never mixed with env-v6 (`eval_v6*/`, `hier_v9*`, `demos_nearest_v9*`, `option_logs/v6/`, census `census_cache_eval_v6*.json`). The evaluator refuses a v5 model in env-v6 (`--cross-version` overrides). Every queue item below Q-numbers runs in env-v6.

**Pre-set rules for env-v6.**
- **Budgets:** basket and fruit to fruit each get nearest-first's 80% point from their env-v6 rules run (V1, V2), set in code before any env-v6 demos or training. The trainer refuses to collect demos or train until both are set.
- **Low level:** keep the frozen v3 (trained at 80 mm) unless nearest-first's failed-option share in env-v6 exceeds env-v5's by more than 5 points (basket 8.8% → limit 13.8%; fruit to fruit 12.7% → limit 17.7%). If exceeded, the low-level retrain (E7) comes first.
- **Recipe for learned models:** `--imitation --free-finetune --seeds 0 --steps 2500` in every condition (the same recipe everywhere; v8ifd's 3,000 was a mistake).

| # | run (supervise name) | what it evaluates | condition | exact command | ≈ time | status |
|---|---|---|---|---|---|---|
| V1 | `rules_v6` | 7 basket rules at 65 mm; calibrates the basket budget; LL rule | [basket] | `~/agri_ws/src/orange_rl/scripts/supervise.sh rules_v6 python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py` | 6 h | **next** |
| V2 | `rules_v6d` | 8 fruit-to-fruit rules (incl. tsp); calibrates the direct budget; LL rule | [direct] | `~/agri_ws/src/orange_rl/scripts/supervise.sh rules_v6d python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py --direct` | 6 h | after V1 |
| — | set budgets | `TIME_BUDGET_S`, `TIME_BUDGET_S_DIRECT` in `run_hier_experiments.py` from V1/V2 (nearest-first's 80% point), commit, rebuild | | edit | — | after V2 |
| V3 | `rules_v6dpt` (= D1p) | fruit-to-fruit rules under the camera, severity contact rule | [direct] + perception | `~/agri_ws/src/orange_rl/scripts/supervise.sh rules_v6dpt python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py --direct --perception` | 6 h | after budgets |
| V4 | `rules_v6pt` | basket rules under the camera, severity contact rule (pairs with V3) | [basket] + perception | `~/agri_ws/src/orange_rl/scripts/supervise.sh rules_v6pt python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py --perception` | 6 h | after budgets |
| V5 | `demos_v9`, `demos_v9d` | nearest-first demonstrations, 150 training trees each | [basket], [direct] | `~/agri_ws/src/orange_rl/scripts/supervise.sh demos_v9 python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_experiments.py --collect-demos 150`; `~/agri_ws/src/orange_rl/scripts/supervise.sh demos_v9d python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_experiments.py --direct --collect-demos 150` | 2 × 3 h | after budgets |
| V6 | `train_v9if_s0`, `train_v9ifd_s0` | learned sequencer, same recipe in both conditions | [basket], [direct] | `~/agri_ws/src/orange_rl/scripts/supervise.sh train_v9if_s0 python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_experiments.py --imitation --free-finetune --seeds 0 --steps 2500`; `~/agri_ws/src/orange_rl/scripts/supervise.sh train_v9ifd_s0 python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_experiments.py --direct --imitation --free-finetune --seeds 0 --steps 2500` | 2 × 11 h | after V5 |
| V7 | `eval_v9if_s0`, `eval_v9ifd_s0` | learned vs the rules (best, a mid snapshot, end) | [basket], [direct] | `~/agri_ws/src/orange_rl/scripts/supervise.sh eval_v9if_s0 python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py --models hier_v9if --seeds 0 --snapshots --snapshot-steps 1250`; `~/agri_ws/src/orange_rl/scripts/supervise.sh eval_v9ifd_s0 python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py --direct --models hier_v9ifd --seeds 0 --snapshots --snapshot-steps 1250` | 2 × 2 h | after V6 |

About 4 machine-days in total. The queue items below (Q1…) that name env-v5 files (`hier_v8*`, `eval_v5*`) are superseded by their env-v6 equivalents; they can still be reproduced at 80 mm from the git tag `ddqn-reference-2026-11-04`.

## Run queue (every simulator run, in order; update the status column as runs start and finish)

Rebuild before each run after a code change: `cd ~/agri_ws && colcon build --packages-select orange_rl`. Every run below writes the passive option log (`experiment_results/option_logs/`). "Needs code" means a command does not exist yet; it gets written, offline-checked and committed before the run.

| # | run (supervise name) | what it evaluates | condition | exact command | ≈ time | ledger | status |
|---|---|---|---|---|---|---|---|
| Q1 | `rules_v5dp` (D1p) | the 8 rules under fruit to fruit + camera, **new contact rule (Q17: a contact fails the attempt and discovers the touched fruit)**: does partial knowledge change whether order matters (O9)? | [direct] + perception (touch rule) | `~/agri_ws/src/orange_rl/scripts/supervise.sh rules_v5dp python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py --direct --perception` → `eval_v5_perception_touch_direct/` | 6 h | next free number | ready once Q17 is committed + rebuilt |
| Q2 | `eval_v8ifd_s1` (E6) | learned v8ifd seed 1 vs the rules: is seed 0's tie with nearest-first repeatable? | [direct] | `~/agri_ws/src/orange_rl/scripts/supervise.sh eval_v8ifd_s1 python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py --direct --models hier_v8ifd --seeds 1 --snapshots --snapshot-steps 2500` | 2 h | | ready |
| Q3 | E10 planner benchmark | planning success / time from IN-CANOPY starts (fruit to fruit), 4 s × 3 vs 10 s × 5 attempts (O11) | [direct] | needs code (`planner_benchmark.py` start-pose option) | 3 h | | pinned; needs code |
| Q4 | E10 rule arms | nearest-first + lam1.0 with the longer planning setting: fewer failed options (≥ 3 points)? | [direct] | needs code (planning-time flag, own result folder) | 2 h | | after Q3 |
| Q5 | E5 test trees | nearest-first, lam1.0, learned v8ifd on trees 9100–9189; basket nearest-first + v8if for the pairing: is lam1.0's gain real (O4)? | [direct] + [basket] | needs code (the 9100+ test-tree switch; peer review item e) | 10–12 h | | needs code |
| Q6 | E1 data scaling | v8ifd recipe to 30,000 decisions, snapshots every 1,000; then 3k / 10k / 30k evaluated (O1) | [direct] | `~/agri_ws/src/orange_rl/scripts/supervise.sh train_v8ifd30k_s0 python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_experiments.py --direct --imitation --free-finetune --seeds 0 --steps 30000` (own prefix needs code, so it cannot overwrite `hier_v8ifd`) | ≈ 4.6 days + evals | | needs code (prefix) |
| Q7 | E1b exploration arm | same as Q6 to 10,000 decisions with ε 0.3 → 0.1 over 50% (O10) | [direct] | needs code (exploration flags + prefix) | ≈ 1.5 days | | needs code |
| Q8 | E3 lam1.0 imitation | demos from lam1.0, then imitation with margin and free fine-tuning (O2) | [direct] | needs code (demo rule flag + prefix) | 3 h + 2 × 13 h | | needs code |
| Q9 | E4 budget-aware learner | clock input (E4a), then clock + budget end + undiscounted reward (E4b) (O3) | [direct] | needs code | 2 × 13 h | | needs code |
| Q10 | E7 low level under fruit to fruit | pose selector retrained from in-canopy starts; rules + learned re-evaluated (O6) | [direct] | needs code | ≈ 1 day + 6 h | | needs code |
| Q11 | E7b off-policy low level | pose selector fine-tuned offline from the option logs, then re-evaluated (O12) | [direct] | needs code (CPU training) + eval 6 h | | | after Q1 has produced logs |
| Q12 | E11 lower → upper feedback | sequencer with vs without the pose selector's value per fruit (O13) | [direct] | needs code | 2 × 13 h | | needs code |
| Q13 | E8 denser trees | more fruit per tree: rules, demos, learned (O7) | new [dense] condition | needs code | ≈ 2 days | | needs code |
| Q14 | E2 surrogate / E9 new learners | offline (CPU) first; Gazebo re-tests later | [direct] | needs code (`orange_rl/e9/`) | | | after logs exist |
| Q16 | real-rig detection calibration | tagged photos of the real tree from the mount: detection rate by visible share (replaces the PROVISIONAL detection curve), leaf density, real colour intrinsics (`rs-enumerate-devices -c`), measured mount pose → `config/rig.yaml` | real rig | manual + `camera_mount_refine.py` | ½ day | | pending (user deferred camera calibration) |
| Q17 | contact rule | **DECIDED 2026-11-04 (user), refined the same day after the UR5e F/T datasheet:** contact depth vs the fruit's stem length. Shallow (≤ stem) = BRUSH: no effect, counted with its depth as bruising risk. Deep (> stem) = FIRM: failed attempt + the fruit is discovered (true position + touch error σ 1.5 cm per axis, PROVISIONAL). Threshold PROVISIONAL until Q21. Old rule kept as `--old-contact-rule` | perception, both topologies | — | — | | **done** (CHANGELOG 2026-11-04) |
| Q18 | `rules_v5pt` | the 7 basket rules under basket + camera with the NEW contact rule, so basket and fruit to fruit are compared under the same rule (R34 used the old rule) | [basket] + perception (touch rule) | `~/agri_ws/src/orange_rl/scripts/supervise.sh rules_v5pt python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py --perception` → `eval_v5_perception_touch/` | 6 h | | ready after Q1 |
| Q19 | basket + camera learned, new rule | demos (`demos_nearest_v8pt.npz`), training `hier_v8ifpt` (copy v8if's flags: `--seeds 0 --steps 2500`; the same recipe as the fruit-to-fruit models), evaluation — replaces v8ip (R35–R37, old rule) for the comparison | [basket] + perception (touch rule) | demos: `... run_hier_experiments.py --perception --collect-demos 150`; train: `... run_hier_experiments.py --perception --imitation --free-finetune --seeds 0 --steps 2500` | 3 h + 11 h + 2 h | | after Q18 |
| Q20 | review item (c), open decision | perception contacts are checked only for UNDETECTED fruit; a DETECTED fruit (reported error 4–12 mm, planner margin 0.5 cm) can be brushed at its true position without any consequence. Decide whether detected fruit at their true positions should also produce contacts | perception | decision, then possibly code | — | | open (raised by the peer session, 2026-11-04) |
| Q21 | real-rig contact test (proposed 2026-11-04) | is a contact with a HANGING orange actually felt? UR5e F/T at the flange: range ±50 N, precision ±3.5 N, accuracy ±4 N (datasheet); a free-hanging ~150–200 g orange may swing away below that. On the artificial tree: drive the gripper and the forearm into hanging fruit at the approach speed, log F/T and protective stops, measure fruit displacement. Sets the contact rule's threshold (light brush = no stop, no discovery; firm = failed attempt + discovery) | real rig | manual + a logging script (needs code) | ½ day | | proposed |
| Q22 | gripper fit check (proposed 2026-11-04) | OnRobot 2FG7 datasheet: external grip 35–73 mm with the supplied fingers outwards (1–39 mm inwards), stroke 38 mm, force 20–140 N, finger length 8.5 mm; the simulated orange is 80 mm (ORANGE_RADIUS 0.04). Measure the real fruit and fingers; if the fruit is > 73 mm, custom fingers are needed and the simulated gripper geometry / grasp tolerance must follow | real rig + model | measurement, then possibly code | ½ day | | proposed |
| Q15 | D2p–D4p | demos, learned sequencer and its evaluation under fruit to fruit + camera | [direct] + perception | after Q1 | ≈ 2 nights | | after Q1 |

## Separation rules for new learners (user, 2026-11-04: "we cannot afford to lose the work already carried out with the DDQN")

- **Frozen reference:** git tag `ddqn-reference-2026-11-04` marks the code that produced R1–R44. It can always be checked out.
- **New learners (E9a cost model, E9b PPO) live in their own sub-package `orange_rl/e9/`** and import the env and the rule choosers read-only. They never edit `masked_dqn.py`, `set_policy.py`, `imitation.py`, `run_hier_experiments.py` or the DDQN models.
- **Own outputs:** `experiment_results/e9/` (models, results, logs, TensorBoard), own model prefixes (`e9ppo_*`, `e9cost_*`), own supervise run names (`e9_*`). Results get `[E9]` plus their condition label in the ledger.
- Every DDQN model and result file stays where it is. Nothing new writes into `eval_v5*/` or overwrites a `hier_v*` file.
- **Backups (open, user decision needed):** there is no git remote and no off-machine copy of `experiment_results/` (peer review item f).

## Status

| exp | status |
|---|---|
| option + low-level logging (feeds E2, E7b, E9a) | **done** 2026-11-04 (commit 31b3084); active in every run from the next rebuild |
| per-fruit planner choice (user question) | **answered offline, R44:** no gain (oracle 70% vs 69%) |
| D1p | now V3 in the env-v6 re-baseline |
| **E10 planner check from in-canopy starts** | **pinned (user, 2026-11-04): will run** |
| **E7 + E7b** | **both will run (user, 2026-11-04)** |
| E11 feedback lower → upper | proposed |
| E1–E9 | planned |
