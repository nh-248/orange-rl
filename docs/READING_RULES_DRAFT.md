# Reading rules: camera order learner and γ sweep (DRAFT, 2026-12-09)

**Status: DRAFT for the user's review. NOT frozen.** Written by agri-ws-17 on 2026-12-09 (user: "go ahead on the draft"), before any order-learner or γ run exists.

Each rule is frozen in three steps, before its runs start:
1. the user confirms or changes every **OPEN** item below;
2. the rule becomes a script in `experiment_results/env<REV>/analysis/`, tested in `--dry-run` mode on existing records;
3. its sha256 is recorded here and in ROBUSTNESS_PLAN.md.

From then on only the frozen script decides. Anything else it prints is descriptive.

A reading rule fixes six things in advance: the question, the runs and trees, the metric, the comparison and statistics, the thresholds, and what each outcome triggers.

---

## 0. Common to both rules

- **Revision.** The rule reads runs from the revision the learner trains in.
  - The wrist + contact + W2 merge comes before this training. If it bumps the environment revision, every comparator (the order rules) is **re-run in the new revision**.
  - No comparator is ever taken from 6-R137 if the learner trains in a later revision.
- **Setting.** [camera], objective C1 (frozen weights firm 0.30 / wood 0.125 / brush 0.025), both cycles reported separately and never pooled.
  - The pose level and the forecast source are as decided after R149 (see §3).
- **Metrics** (as in `c1_win_rule.py`, fc73335f), pooled over trees, τ = 30 s per tree:
  - fruit/h = Σ picks · 3600 / Σ(T + 30);
  - marketable fruit/h = (Σ picks − Σ contact cost) · 3600 / Σ(T + 30);
  - harvest fraction = Σ picks / Σ reachable;
  - contact guard G = (firm events + primary-wood hits) per 100 picks.
- **Statistics.** Paired percentile bootstrap over trees: 20,000 resamples, seed 0, 95%, the same resampled tree set for every statistic.
- **Which learned model is read.** R111: the snapshot (every 1,000 decisions) with the best score on the selection trees 9200–9229 is "the learned order learner". It is then read on the validation trees 9000–9059. The END model is reported beside it.
  - **OPEN Q1:** R111 picks by fruit/h. **Recommended:** pick by **marketable** fruit/h, the currency of criterion 1 below.
- **Detectable difference** (from existing 60-tree runs, R146 / R147; 80% power, 2.8 × bootstrap SE):

  | cycle | marketable fruit/h | fruit/h | trees needed to detect 10 marketable |
  |---|---|---|---|
  | [basket] | ≈ 10 | ≈ 9 | ≈ 60 |
  | [direct] | ≈ 15–17 | ≈ 13–15 | ≈ 150–175 |

  Every tie is reported with this number, so a tie reads "no difference larger than ≈ X".
  - On the 60 validation trees, a fruit-to-fruit gain of +10 marketable fruit/h is detected only about half the time.
  - The test set (fruit to fruit 150 trees: 9100–9189 + 9300–9359) brings the fruit-to-fruit MDE to ≈ 11.

---

## 1. Rule A: the camera order learner vs the heuristics (per cycle)

**Question.** Does the learned order (which fruit next, when to leave) beat the best simple order rule under the camera, in marketable fruit/h, without paying for it in throughput, harvest or contacts?

**Arms** (all evaluated in the same revision, on the same 60 trees 9000–9059, with the same pose level):
- learned: the R111-selected order learner (count-fixed Deep Sets, `SetQNetworkCount`), seed 0;
- comparator: see OPEN Q2;
- descriptive only: every other order rule (nearest, quickest, easiest, lam0.5, lam1.0, keystone, random, + TSP in fruit to fruit), the END model, the oracle pose arm if run.

**OPEN Q2: which rule is the comparator?**
- **(a) Recommended: the best rule chosen IN ADVANCE = lam1.0 in both cycles.** It had the highest marketable fruit/h of the deterministic rules in R146 (basket 124.8) and R147 (fruit to fruit 156.6). This matches the plan's "best vs best, chosen in advance", and the choice is made before the learner exists.
  - Nearest-first is printed beside it.
  - If lam1.0 falls below nearest-first in the re-run revision, the comparator is still lam1.0. The table shows both.
- (b) The best rule on the measured run, as `c1_win_rule.py` does for poses. This is stricter: the maximum of 7–8 noisy rules is biased upward by a few fruit/h, which works against the learner.

**WIN, per cycle: ALL of** (the same four criteria and thresholds as the C1 pose rule):
1. marketable fruit/h: 95% CI lower bound > 0;
2. fruit/h: point difference ≥ −10;
3. harvest fraction: point difference ≥ −5 points;
4. contact guard G: point difference ≤ +5 per 100 picks.

The CI reading of 2–4 is printed but does not decide (as in fc73335f).

**OPEN Q3: keep X = 10, Y = 5 points, Z = 5?** **Recommended: yes.** It is the same rule the pose level was read by, so the two levels are judged alike.

**Gates** (no verdict if any fails):
- the revision stamp is the same in every arm;
- objective C1 with the frozen weights and motion log v2;
- seeds exactly 9000–9059;
- per-tree reachable counts identical across arms;
- per-tree contact cost equals the recomputed cost.

**What each outcome triggers:**
- **WIN in a cycle** → a test-tree confirmation run for that cycle on the user's go, read by the same frozen rule. The thesis claim rests on the test trees.
- **NO WIN** → reported as a tie or loss with the MDE. Claim: "the learned order does not beat the best rule by more than ≈ MDE". No retraining follows automatically.
- **Attention arm:** already **off in both cycles**. Fruit to fruit: gate (b) failed (R147: TSP − nearest −7.1). Basket: excluded by the 2026-12-07 decision. Rule A's outcome does not change that.
- **E11 (no forecast) and V6b (ρ step 2)** run after the main learner whatever Rule A says. They are ablations, read descriptively unless their own rule is frozen first.

---

## 2. Rule B: foresight (γ sweep in fruit to fruit + V8 in the basket)

**Question.** Does the training objective matter? That is, average reward with ρ (the main learner) versus a learner that discounts the future by γ per 10 s of robot time.

**Arms** (same recipe as the main learner otherwise: trees, decisions, replay ratio, R111 selection, pose level, forecast, revision):
- reference: the main average-reward learner of Rule A (seed 0), one per cycle;
- **[direct] sweep:** γ per 10 s = 0.8 / 0.95 / 0.99, seed 0 each (decided 2026-12-04 / 12-06);
- **[basket] V8:** one γ-discounted learner, seed 0. **OPEN Q4:** **recommended γ = 0.95** (the middle of the sweep and the old default `FIXED_GAMMA`). In fruit to fruit, V8 is the 0.95 sweep arm, so no extra run.

**OPEN Q5: the discounted reward under C1.**
- The existing `--discounted` ablation predates C1 and the camera: positive-only reward per pick · γ^(dt/T0), LEAVE pays 0, an old time budget.
- **Recommended:** reward per option = 10 · (picks − contact cost of the option), discounted by γ^(dt / 10 s); LEAVE ends the tree and pays 0; the same safety cap as the average-reward learner; no ρ.
- **Code needed** (after the chain, before the runs): γ as a flag (it is hard-coded at 0.95) and the C1 cost in the discounted reward. This is a new trainer variant ('g' in the names) and leaves the average-reward path untouched.

**Metric and statistic.** Each γ learner − the average-reward learner, per cycle:
- marketable fruit/h decides;
- fruit/h, harvest fraction, G, picks per tree, time per tree and the time of the LEAVE decision are printed beside it.

**"DIFFERS" on seed 0, per γ:** |point difference| ≥ 10 marketable fruit/h **and** the 95% CI excludes 0.
- **OPEN Q6:** **recommended threshold 10.** Note the fruit-to-fruit MDE ≈ 15–17 on 60 trees: smaller real effects will often read as "no difference".
  - Alternative: evaluate the γ arms on 120 trees (9000–9059 + 60 new seeds, never used) to bring the MDE to ≈ 11–12. Cost ≈ +1.5 h per arm.

**What each outcome triggers:**
- **DIFFERS** → seed 1 for that γ (and seed 1 of the reference if not already run), as decided 2026-12-04.
  - **CLAIM** "γ changes the result" only if seed 1 has the same sign and the two-seed mean difference has its 95% CI excluding 0.
  - This replication replaces a multiplicity correction over the three γ values.
- **NO γ DIFFERS** → "no effect of foresight larger than ≈ MDE", stated with the MDE. No further seeds.

**Descriptive** (never decides):
- the trend of marketable fruit/h over γ (0.8 → 0.95 → 0.99 → average reward);
- leaving behaviour;
- the offline "defer-and-return" count (postpone a blocked fruit, clear the blocker, return; the definition fixed before reading the logs, item (3) of 2026-12-04).

---

## 3. Depends on R149 (tonight) and on a decision after it

- **Pose level for both rules:**
  - the contact-aware pose selector in each cycle where it WINS its frozen rule (c1_win_rule.py, fc73335f);
  - otherwise SHORTEST (R142).
- **Forecast input of the order learner (R53):** if the pose level is shortest, the source is the user's choice:
  - (a) the C1 selector's value as an estimate only;
  - (b) a rule-based estimate (e.g. number of feasible poses, shortest-move length);
  - (c) none (then the main learner equals the E11 ablation).
- Both rules are frozen only after this is settled, because the arms must name their pose level and forecast.

## 4. Summary of OPEN items for the user

| # | item | recommendation |
|---|---|---|
| Q1 | headline model chosen on selection trees by | marketable fruit/h (R111 said fruit/h) |
| Q2 | Rule A comparator | lam1.0, chosen in advance; nearest beside it |
| Q3 | Rule A thresholds | keep X = 10, Y = 5 pts, Z = 5 (as the pose rule) |
| Q4 | γ of V8 in the basket | 0.95 |
| Q5 | discounted reward under C1 | 10 · (picks − cost) · γ^(dt/10 s), LEAVE 0, same cap, no ρ |
| Q6 | Rule B threshold / trees | 10 marketable fruit/h on 60 trees; or 120 trees for a smaller MDE |
| — | forecast source if the pose level is shortest | decided after R149 |
