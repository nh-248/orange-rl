# Roadmap from 2026-10-22 to the thesis draft (mid-November 2026)

Written 2026-10-21. The results this builds on are in `RESULTS_LEDGER.md`: R24 for the rules in env-v4, R25 for the remaining start-state collisions. The day-to-day state is in `../OPEN_ITEMS.md`.

## Where we are

| item | state |
|---|---|
| Environment | **env-v4**: laterals at true length, 1 cm wood clearance in MoveIt, start-rejection retry, health monitor. **env-v5** adds the post-grasp retreat; it is implemented and off by default |
| Rules (RQ2 baselines) | measured in env-v4 on the 30 validation trees (R24). Nearest-first 78.8% within 214 s, the best rule; easiest-first and random clearly worse. The 214 s budget still holds |
| v7i (imitation + DQfD) | seed 0 trained in env-v4: snapshots every 250 decisions, 0–2,500. Seed 1 stopped at its 750 checkpoint |
| v7 (from scratch) | seed 0 training in env-v4 under `scripts/supervise.sh`, due about midnight 2026-10-21 |
| Evaluated so far | the rules only. **No learned model has been evaluated in env-v4 yet** |

## Step 1: evaluate v7i and v7 on the validation trees (about one night)

Run under the supervisor and paired against R24 (same 30 trees).

**Decision A, which snapshots:**
- **Recommended:** v7i at 0 / 500 / 1,000 / 1,500 / 2,000 / 2,500 plus its best model, and v7 at 500 … 2,500 plus its best model. About 13 models, about 10 h.
- **Alternative:** all snapshots. About 24 models, about 18 h.

v7i's step 0 is the pure-imitation start, so its score shows what fine-tuning added.

Questions it answers:
1. Does the imitation start beat learning from scratch (v7i best against v7 best)?
2. Does either beat nearest-first?
3. Does training keep improving, or drift (score against snapshot step)?

## Step 2: Decision B, the RQ2 path

| if the evaluation shows | then |
|---|---|
| v7i beats nearest-first (interval excludes 0) | Positive RQ2. In env-v5: v7i with 3 seeds, v7 for the ablation, then the test trees |
| v7i ≈ nearest-first and v7i > v7 | RQ2: imitation helps; a learned sequencer matches the best rule. The weight moves to RQ3 |
| neither beats nearest-first, no difference between them | RQ2 negative; go to RQ3 |
| too close to call | Before choosing, finish seed 1 of both in env-v4 (v7i resumes from 750) |

Choose the stopping point of each method on the validation trees (early stopping). The final claims are made on the test trees only.

## Step 3: switch to the final environment, env-v5

- Set `RETREAT_DIST = 0.06` and `EVAL_VERSION = 5` (own result folders, fresh census).
- Re-run the 7 rules on the validation trees (about 5 h).
- Confirm in the MoveIt log that the R25 start-in-collision events are gone.
- Do not resume any env-v4 checkpoint (for example v7i seed 1) after this switch.

## Step 4: RQ3, perception

- Run the rules under perception in env-v5 (about 5 h). This uses the new camera mount and contact model A.
- Train the chosen method under perception (`--perception`), 1–3 seeds.
- This is where learning has the most to gain: nearest-first knows nothing of hidden fruit, position error or repeated contacts, while the learner sees each fruit's failure history.

## Step 5: final tables on the untouched test trees (9100–9189)

- Code the test-set switch in `run_hier_eval_only.py` (seed base 9100, own files). This is a small change.
- For full knowledge and for perception: the rules and the chosen models, with paired intervals.

## Step 6: RQ1, re-measured

The learned pose selector (low level v3) against a random feasible pose, in env-v5. R1 was measured in env-v1.

## Step 7: RQ4, real UR5e (not optional)

- One or two lab days.
- About 10 timed picks, carry times, planning and execution times, and protective-stop recovery.
- Compare them with the simulator's time model. The recovery time also feeds the contact penalties of the wrist-camera stage.

## In parallel (no simulator needed)

- **YOLO retraining on Colab:** see "Detector dataset" below.
- **Thesis writing:**
  - Methods: environment, semi-MDP time model, masking, Deep Sets network, DQfD and how ours differs (table in `LITERATURE_NOTES.md`).
  - Results skeleton: the rules from R22/R24.
- **Figures:** regenerate the rule-comparison figure from env-v4/v5 data; a health table for the simulation-validity appendix.

## Timeline (machine nights are the bottleneck; the supervisor runs them unattended)

| when | simulator | in parallel |
|---|---|---|
| 22 Oct (night) | snapshot evaluation v7i + v7 | ledger: v7i/v7 training; Methods writing |
| 23 Oct | Decision B; env-v5 switch; rules in env-v5 | YOLO dataset collection and annotation |
| 24–29 Oct | chosen method: seeds in env-v5 (about 10 h each); rules under perception | RQ4 lab day; Methods/Results writing |
| 30 Oct–5 Nov | perception training (1–3 seeds); test-set switch | YOLO training and evaluation on own trees |
| 6–10 Nov | test-tree runs (rules, about 15 h for 90 trees; models) | RQ1 re-measure; figures |
| 11–15 Nov | buffer | draft assembly |

**If time runs short:** fewer perception seeds before dropping anything else. RQ4 stays in (user decision).

## Detector dataset (YOLO retraining)

- Keep the labelled Roboflow dataset as the base: CC BY or more permissive licence; record name, author, URL, version and licence.
- **Add images of your own trees from your own cameras:** the artificial test tree and the real small tree, from the fixed global-camera mount, at 16:9 (848×480), in several lighting conditions and sessions.
- Split by session, not by frame. Consecutive frames are near-duplicates, and mixing them across train and test inflates the scores.
- Hold out a test set per tree type (artificial, real), unaugmented, never trained on. Report recall and precision per tree type.
- Tag test fruit as clear / partly hidden / mostly hidden. That gives recall by visibility, which calibrates the simulator's detection curve.
- One class: `orange`. Include some images with no fruit (leaves, background) as negatives.
- Later, for the wrist camera: polygon masks for `orange` and `branch` (trunk included).
