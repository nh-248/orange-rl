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
  - **Q1: AGREED 2026-12-09 (user):** pick by **marketable** fruit/h on 9200–9229 (R111 picked by fruit/h), the currency of criterion 1 below.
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

**Q2: AGREED 2026-12-09 (user): option (a), lam1.0 chosen in advance, re-run beside the learner.** The options were:
- **(a) Recommended: the best rule chosen IN ADVANCE = lam1.0 in both cycles.** It had the highest marketable fruit/h of the deterministic rules in R146 (basket 124.8) and R147 (fruit to fruit 156.6). This matches the plan's "best vs best, chosen in advance", and the choice is made before the learner exists.
  - Nearest-first is printed beside it.
  - If lam1.0 falls below nearest-first in the re-run revision, the comparator is still lam1.0. The table shows both.
- (b) The best rule on the measured run, as `c1_win_rule.py` does for poses. This is stricter: the maximum of 7–8 noisy rules is biased upward by a few fruit/h, which works against the learner.
  - Size of that bias: if the rules were truly equal, the expected maximum of 8 noisy measurements is ≈ 1.4 SD above the truth. Per-rule noise is ≈ SE of a paired difference / √2 = 2.5 in the basket and 4.3 in fruit to fruit. So the bias is ≈ +3.6 and ≈ +6 marketable fruit/h.
- **Fresh measurement (added 2026-12-09):** lam1.0 was CHOSEN on the R146 / R147 runs, so those numbers carry that same upward bias.
  - Under (a), lam1.0 and nearest-first are RE-RUN beside the learner (same revision, trees and pose level; ≈ 1.5 h per rule per cycle), so the comparator is measured fresh.
  - This happens anyway if the revision changes.

**WIN, per cycle: ALL of** (the same four criteria and thresholds as the C1 pose rule):
1. marketable fruit/h: 95% CI lower bound > 0;
2. fruit/h: point difference ≥ −10;
3. harvest fraction: point difference ≥ −5 points;
4. contact guard G: point difference ≤ +5 per 100 picks.

The CI reading of 2–4 is printed but does not decide (as in fc73335f).

**Q3: AGREED 2026-12-09 (user): keep X = 10, Y = 5 points, Z = 5.** It is the same rule the pose level was read by, so the two levels are judged alike.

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
- **[basket] V8:** one γ-discounted learner, seed 0, **γ = 0.95: AGREED (user, 2026-12-09)**. In fruit to fruit, V8 is the 0.95 sweep arm, so no extra run.
  - Justification by half-life: the time after which a reward counts half = 10 s · ln 0.5 / ln γ. At ≈ 15–20 s per pick (training logs) that gives:

    | γ per 10 s | half-life | picks ahead at half weight |
    |---|---|---|
    | 0.8 | 31 s | ≈ 2 (myopic: the next fruit or two) |
    | 0.85 | 43 s | ≈ 2–3 (close to 0.8) |
    | 0.9 | 66 s | ≈ 3–4 |
    | **0.95** | **135 s** | **≈ 7–9: a whole tree (≈ 5 reachable fruit, 55–90 s per visit)** |
    | 0.99 | 690 s | ≈ 35–46: beyond the tree, nearly undiscounted |

  - The three sweep values span myopic → one tree → many trees, with the half-life growing ≈ 4–5× per step.
  - 0.95 is the "plan the whole tree" setting, and the old default (`FIXED_GAMMA`).
  - 0.85 would add little beside 0.8. If a finer sweep is wanted, 0.9 (≈ one tree visit in time) is the in-between value (+1 trained model, ≈ 11–22 h).

**Q5: the discounted reward under C1. AGREED 2026-12-09 (user): the clean version (below, "Recommended").** Known consequence: without ρ, leaving costs nothing, so the γ learner leaves only when the expected contact cost outweighs the picks, and probably stays longer per tree. Time per tree and the leaving time are printed beside the verdict.
- The existing `--discounted` ablation predates C1 and the camera: positive-only reward per pick · γ^(dt/T0), LEAVE pays 0, an old time budget.
- **Recommended:** reward per option = 10 · (picks − contact cost of the option), discounted by γ^(dt / 10 s); LEAVE ends the tree and pays 0; the same safety cap as the average-reward learner; no ρ.
- **Code needed** (after the chain, before the runs): γ as a flag (it is hard-coded at 0.95) and the C1 cost in the discounted reward. This is a new trainer variant ('g' in the names) and leaves the average-reward path untouched.

**Metric and statistic.** Each γ learner − the average-reward learner, per cycle:
- marketable fruit/h decides;
- fruit/h, harvest fraction, G, picks per tree, time per tree and the time of the LEAVE decision are printed beside it.

**"DIFFERS" on seed 0, per γ:** |point difference| ≥ 10 marketable fruit/h **and** the 95% CI excludes 0.
- **Q6, threshold: AGREED 2026-12-09 (user): 10** marketable fruit/h (≈ 6–7% of ≈ 150), consistent with Rule A; with the 95% CI excluding 0.
- **Q6, trees: 120, AGREED (user, 2026-12-09: "yes [foresight] is an important question to me, this is a comprehensive study, and im studying the fruit cycle on all fronts").**
  - Rule B arms are evaluated on **120 trees: 9000–9059 + 60 new seeds 9400–9459**. These were never used: training 50000+, validation 9000–9059, test 9100–9189 + 9300–9359, selection 9200–9229.
  - This brings the fruit-to-fruit MDE from ≈ 15–17 to ≈ 11–12, and the basket's from ≈ 10 to ≈ 7.
  - The reference (average-reward learner) is evaluated on the same 120 trees. Cost ≈ +1.5 h per arm.
  - New trees need the [camera] census (reachable counts) first.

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

## 2b. Rule C: the feedback loop from the pose level to the order level (E11, the forecast ablation)

**AGREED 2026-12-09 (user):** E11 is evaluated on the same **120 trees** as Rule B. User: "what the order learner reads from the pose level, yes i consider this to be part of our feedback loop from lower to higher level". It is therefore read by its own frozen rule, not descriptively.

**Question.** Does the order learner do better when it can see the pose level's per-fruit forecast (R53, slot feature `ll_forecast`)?

**Arms** (per cycle, same recipe, revision, pose level, trees and seed; only the input differs):
- main = the order learner of Rule A, with the forecast;
- E11 = the same recipe with `LL_FORECAST = False`: the feature set to 0, same network shape, its own model name.

Both are selected by the R111 rule and evaluated on the 120 trees (9000–9059 + 9400–9459).

**Existing pre-set rule (O13, 2026-11-05, written for full knowledge):** "the feature counts as limiting if main − ablation ≥ +4 with the interval above 0, in fruit/h at τ = 30 s, matched tuning".
- **Q8 (currency): AGREED 2026-12-09 (user): marketable fruit/h**, as Rules A and B, with fruit/h, harvest and G printed beside it.
- **Q9 (threshold): AGREED 2026-12-09 (user): option (a), keep +4 with CI > 0.** O13's +4 is below what 120 trees can reliably detect (≈ 7 in the basket, ≈ 11–12 in fruit to fruit). Options:
  - (a) keep +4 with CI > 0. A positive verdict needs a large real effect, and a tie is reported with its MDE.
  - (b) align with Rules A and B at 10.
  - Recommended: (a). It keeps the rule written before any data; only the currency changes.

**Outcomes:**
- main − E11 meets the rule → "the lower → upper feedback loop pays", per cycle.
- Otherwise → "no effect of the forecast larger than ≈ MDE".
- Seed 1 for both arms only if the rule is met on seed 0, as Rule B.

**Depends on the forecast source (§3).** If the pose level is shortest and the forecast source is (c) "none", the main learner IS E11 and Rule C cannot run. So choosing (c) would drop the feedback-loop question.

## 3. Depends on R149 (tonight) and on a decision after it

- **Pose level for both rules:**
  - the contact-aware pose selector in each cycle where it WINS its frozen rule (c1_win_rule.py, fc73335f);
  - otherwise SHORTEST (R142).
- **Forecast input of the order learner (R53):** if the pose level is shortest, the source is the user's choice:
  - (a) the C1 selector's value as an estimate only: its best Q over the legal poses (the current code, `_ll_forecasts`);
  - (a′) PROPOSED 2026-12-09: the C1 selector's Q **for the pose the shortest rule will execute**, instead of its best Q.
    - Then the forecast describes the attempt the robot actually makes.
    - Each Q is one attempt's return, 10 · (pick − contact cost − ρ·dt), so Q / 10 ≈ the expected marketable gain of that attempt in fruit, net of its time.
    - Needs a small code variant (a new flag; the R53 path unchanged);
  - (b) a rule-based estimate (e.g. number of feasible poses, shortest-move length);
  - (c) none (then the main learner equals the E11 ablation).
- Both rules are frozen only after this is settled, because the arms must name their pose level and forecast.

### 3a. Forecast (a′) + its accuracy score: AGREED 2026-12-09 (user: "i agree but we need to add a section in our code to score the percentage of times this was correct")

**Use:** in any cycle where the C1 selector does NOT win R149, the forecast is (a′): the C1 selector's Q for the pose the executing rule (shortest) will use, / 10. Where the selector wins, (a) and (a′) are the same number.

**Code** (a patch, after the chain, the wrist merge and the count fix; offline checks: existing models give identical results with the default mode):
1. **`FORECAST_MODE`** in the order-level env: `best` = R53, the default, unchanged; `rule` = (a′); `off` = E11 (feature 0). The model name carries the mode.
2. **Forecast log** (passive, in the option log; never read by the env):
   - per decision: the forecasts of every shown fruit in both versions (best and rule) and the fruit chosen;
   - per attempt: the realized gain r = picked − contact cost − ρ·dt, in fruit. ρ = the selector's own meta ρ, so r is in the units of Q / 10.
   - The 52-input selector observation is logged even when a rule executes the poses.
3. **Scorer `forecast_check.py`** (in src; also called at the end of every order-level evaluation, one line per arm):
   - **ranking accuracy** (the decision-relevant one): over all pairs of attempts within the same tree whose realized gains differ, the % where the higher forecast had the higher gain. 50% = a coin flip, 100% = perfect order;
   - **pays / doesn't-pay accuracy:** forecast > 0 vs r > 0, % correct. The base rate and the balanced accuracy are printed beside it, because "always yes" scores the base rate;
   - **calibration table:** five forecast bins, the mean realized gain in each;
   - 95% bootstrap CIs over trees (20,000, seed 0). Both versions (a) and (a′) are scored on the same attempts.

**Calibration run before the order-learner training:** nearest-first, shortest executing, the C1 selector loaded for forecasting only, 60 validation trees 9000–9059, per cycle where the selector did not win (≈ 1.5 h each).
- In the same revision as the learner, so this run is also Rule A's fresh nearest-first measurement (no extra run).

**Q10, the pre-set use rule: AGREED 2026-12-09 (user).**
- Score (a′), (a) and (b) on the calibration run (60 trees, per cycle where the selector did not win).
- Use (a′) if its ranking-accuracy 95% CI lower bound is > 50% (better than a coin flip). If not, (a) if it passes; then (b). No switching between passing versions on score: (a′) is preferred by design.
- If none passes, the forecast is OFF and that is recorded as a finding: the lower level carries no usable information about attempt outcomes under the camera. Rule C is then not run.
- Why a lenient bar: this test screens noise. Whether the signal is worth having is Rule C's question, under its own pre-set threshold.
- Frozen with Rules A–C.

**AGREED 2026-12-09 (user's idea: "running different tests on the same tree"; scope agreed: "agreed"): the counterfactual forecast test (F-CF). Role: DESCRIPTIVE check, beside the Q10 gate; it does not decide. Depth: the first decision of each tree; later decisions only if the determinism smoke passes.**
- The within-tree pairs compare attempts made at different moments. In simulation the same moment can be repeated: `reset(seed)` rebuilds the identical tree, camera view and arm start.
- At the FIRST decision of each tree, every fruit the order learner could choose is attempted from that identical state, one reset per candidate, with the executing pose rule. Its realized gain r = picked − contact cost − ρ·dt is logged beside its forecasts (a′), (a) and (b), computed at that state.
- Scores (exact, same moment):
  - ranking accuracy over candidate pairs;
  - top-1: does the highest-forecast fruit have the highest realized gain (vs chance 1/n);
  - regret: the best candidate's gain − the forecast's top pick's gain;
  - and, as a by-product, the same for nearest-first's first pick: the first-decision order headroom.
- Repeat noise: a subset of candidates is attempted twice, to measure how far a perfect forecast could agree with single noisy outcomes (the ceiling).
- Later decisions need replaying the prefix with a state-match check (fruit picked, arm joints within tolerance). The simulator is not fully deterministic (MoveIt's random planner, settle), so a determinism smoke comes first; branches whose prefix diverges are discarded.
- Cost (estimate, to be checked by a smoke): ≈ 60 trees × ≈ 5 candidates × (reset + attempt) ≈ 3–4 h per cycle at the first decision. Code: a branch evaluator script after the chain and the merges. Role (descriptive check vs part of the Q10 gate) is the user's choice.

**Early look (descriptive, no decision):** tonight's c1_ll_b/d logs hold the 52-input observations.
- On attempts where the selector's pose equals shortest's (computable from the travel inputs), its Q can be compared with the realized gain.
- It is a biased subset (only agreeing attempts), so it is a preview only.

## 4. Summary of OPEN items for the user

| # | item | recommendation |
|---|---|---|
| Q1 | headline model chosen on selection trees by | **AGREED 2026-12-09: marketable fruit/h** |
| Q2 | Rule A comparator | **AGREED 2026-12-09: lam1.0, chosen in advance and re-run beside the learner; nearest beside it** |
| Q3 | Rule A thresholds | **AGREED 2026-12-09: X = 10, Y = 5 pts, Z = 5 (as the pose rule)** |
| Q4 | γ of V8 in the basket | **AGREED 2026-12-09: 0.95** |
| Q5 | discounted reward under C1 | **AGREED 2026-12-09:** 10 · (picks − cost) · γ^(dt/10 s), LEAVE 0, same cap, no ρ. The 10 is the reward scale shared with the average-reward learner, 10 · (picks − ρ·dt) since R51; it does not change which policy is best |
| Q6 | Rule B threshold / trees | trees **AGREED 2026-12-09: 120 (9000–9059 + 9400–9459)**; threshold **AGREED 2026-12-09: 10** |
| Q7 | E11 (the forecast ablation) also on 120 trees? | **AGREED 2026-12-09: yes, 120 trees, with its own frozen rule (Rule C)** |
| Q8 | Rule C currency | **AGREED 2026-12-09: marketable fruit/h** |
| Q9 | Rule C threshold | **AGREED 2026-12-09: keep O13's +4 with CI > 0; MDE reported beside a tie** |
| — | forecast source if the pose level is shortest | decided after R149 |
