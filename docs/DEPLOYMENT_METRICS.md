# Deployment metrics: what the thesis reports (AGREED 2026-12-06, with the user's decisions below)

User, 2026-12-06: "I need to report BOTH throughput AND contact frequency and severity. I need to report any metric that is
essential to real orchard deployment… I'd rather not start a new run without considering all aspects." Drafted by agri-ws-17,
reviewed and extended by agri-ws-e1 (field names checked against the 6-R137 curves and option logs).

**Availability codes:**
- **(a)** already in our logs;
- **(b)** computable OFFLINE from existing records;
- **(c)** needs code or modelling.

Scope: the **[camera]** and **[wrist camera]** conditions. Full knowledge is a reference only (user 2026-12-06).

## 1. Throughput and time
- fruit/h at τ 30 s (a); seconds per pick (b).
- **Time breakdown per tree (b, option logs):** planning (wall, charged), motion, carry / release, retreat, escapes.
  - Reverse-out and step-away seconds ARE logged per event (a; corrected 2026-12-06): `contact_stop_log` (t_first_touch, t_stop, traj_s, charged_s = 2·t_stop, sim_reverse_s, reverse_ok) and `step_away_log` (kind, fruit, links, dist, ok, plan_s, traj_s, max_joint).
  - To verify: whether the global-camera look time is charged at all.
  - Wrist look compute is logged (a: wall time, not charged).
- Decision latency: planning time (a); network inference is not logged (negligible; state it). Real-time factor (a: wall vs modelled time).
- Dwell per tree and the LEAVE decision (a).

## 2. Completeness
- Harvest fraction: picked / reachable (a) and picked / all fruit (a).
- Fruit left behind, split into detected-unpicked / never detected / unreachable (a).
- By canopy zone (b: census positions matched to picks). By occlusion: per tree (a, green share); per fruit (c).
- Caveat: wrist vs camera reachability differs by IK noise (R143), so use the [camera] reachable count as the common denominator.

## 3. Attempt reliability
- Pick success per attempt, attempts per pick (b).
- Outcomes (a): picked, plan failure, contact-ended, "dropped".
  - **"dropped" = the pose selector CHOSE to drop the fruit (R58), not a physical drop.**
- Position misses (a); IK-infeasible fruit, masked and never attempted (b).
- Escapes and stuck arms (a); zero-pick trees (b); dead trees by the agreed start-in-collision rule (b).

## 4. Fruit damage (quality): frequency AND severity
- **Approach and grasp-envelope fruit contacts, PER EVENT (a):** depth, the stem's give, backed or not, detected or hidden, firm or brush.
  - Every logged contact is with a NEIGHBOUR: the target is excluded by design.
  - The target's own grasp damage is not modelled (c).
- Brushes with depths (a); share of fruit brushed / brushed then picked (a).
- **Carry contacts** (the held fruit): carry-into-fruit contacts ARE logged per event in contact_log with depth / stem / backing (a), but UNTAGGED (src = "path"); the logging patch only adds src = "carry". Carry-into-wood events have depth (a). (Corrected 2026-12-06; R144 v1 double-counted them, fixed in v2.)
- Release drop height: a design constant per cycle (≤ 0.30 m, R85). State it.
- **Not logged (c): contact velocity / force / impact energy.** The bruising literature measures impact energy, drop height or force; we measure penetration depth against the stem's give. Mapping one onto the other needs an assumed fruit and branch compliance (modelling). Without it, the weights stay per-event constants (firm vs brush).

## 5. Tree damage
- Wood contacts per event (a): where (approach / envelope / carry), wood class, depth.
- Not counted or modelled (c): leaf contacts, branch breakage.

## 6. Safety and downtime
- Firm-contact stops (reverse-outs, a stand-in for protective stops) (a); time per stop (a, contact_stop_log charged_s).
- Collisions with the net / desk during execution (c: MoveIt plans around them; the executed path is not re-scored).
- Human-intervention rate (b), with a definition fixed first (e.g. escape failed / stuck / fallback per tree).

## 7. Perception
- Detection share of reachable fruit (a); touch discoveries (a); position misses (a).
- Localisation error distribution, estimate − truth per attempt (b).
- Wrist vs global contribution: counts (a); per-fruit attribution (c).

## 8. Wear and energy (proxies)
- Joint displacement between decisions (b); trajectory time (a).
- Full path length / velocity peaks (c: trajectories are not stored).

## 9. Robustness
- Per-tree spread, the 10th-percentile tree (b).
- Sensitivity to fruit load, green share and cluster share (b).
- Generalisation: the 90 / 150 test trees (planned); a tree-distribution shift (c).

## 10. Combined
- **Marketable fruit/h** = fruit/h − the contact cost at the literature weights (b once the weights are fixed). **Always shown BESIDE its parts, never instead of them.**

## 11. Sim-to-real caveats
- Time-model calibration (the rig-timing protocol); contact thresholds PROVISIONAL (Q21d).
- **Human-robot safety** (ISO/TS 15066 speed limits for a UR5e near people): would change the time model; state it as a caveat.

## Missing for deployment: modelling gaps, to state as limitations unless modelled
- **Plugging / stem-end damage** (peel torn at the stem on detachment): the main fresh-market citrus harvest defect. Not modelled (c).
- **Fruit knocked off by contacts: (b) ESTIMATED offline, assumption-bound** (R145, knockoff_estimate.py): central 0–1.3 per 100 picks; range set by the stem's lateral stiffness and the arm's stopping overshoot (to measure on the rig).
- **Selectivity / ripeness:** not modelled; a scope statement.
- **Human-picker benchmark, cost per fruit, labour economics:** from the literature, for the discussion chapter.

## Decision rule (PROPOSED by agri-ws-e1; the user decides)
- Report side by side, NOT a single number.
- Training uses one scalar (marketable fruit/h). The WIN rule for a learned component is joint and pre-registered:
  1. marketable fruit/h vs the BEST heuristic: 95% CI above 0, **and**
  2. throughput not worse by more than **X = 10 fruit/h**, **and**
  3. harvest fraction not worse by more than **Y = 5 points**.
- Everything else is descriptive. With ≈ 30 metrics, only the pre-named ones decide; nothing is chosen afterwards.

## USER DECISIONS (2026-12-06, agri-ws-17's session)
- **Win rule: AGREED as proposed** ("Yes, X = 10, Y = 5"): marketable fruit/h vs the BEST simple rule with its CI above 0, AND throughput not worse by more than 10 fruit/h, AND harvest fraction not worse by more than 5 points. Pre-registered; everything else descriptive.
- **Severity: per-event weights first** ("Per-event weights first"): fixed weights per event type (firm fruit / brush / wood) from literature bruise rates; depth reported descriptively. A depth → energy model can come later.
- **Logging gaps: YES, logging-only, verified** before the contact-aware training: carry-into-fruit severity per event, reverse-out and step-away time logged separately, arm path length / speed peaks. A reviewed patch with a check that behaviour is unchanged on recorded trees; no version change.
- **Not modelled → limitations** (stem-end damage / plugging, ripeness / selectivity, human-safety speed limits; economics and the human-picker benchmark from the literature), **EXCEPT fruit knocked off by contacts:** the user asked "can we estimate this depending on contact severity?". To be done as an OFFLINE estimate from the per-event contact logs (depth vs stem give, backed or not) with literature citrus detachment forces and an assumed stem / branch stiffness range; reported as an estimate with its sensitivity. Method to be fixed before it is computed.
- **Logging hooks (DECIDED 2026-12-06, user: "Additive patch, proven unchanged"):** an additive patch to the existing camera env (allowed under the user's rule as discussed first):
  - (a) tag the held fruit's contact-log entries src = "carry";
  - (b) per executed motion: joint path length, tool path length, duration, peak joint speed.
  New log fields only; no decision, timing or RNG draw changed. A check proves every existing curve and option-log field is identical before and after on the same trees (stubbed MoveIt). agri-ws-e1 drafts it; agri-ws-17 reviews; applied before the contact-aware training. The wrist env inherits it.
- **SUPERSEDED the same day (user: "Yes, one new class"):** the logging goes into ONE NEW class together with the contact-aware reward (e.g. `ClusterFullTreeContactEnv(ContactAwareMixin, ClusterFullTreePerceptionEnv)`), reviewed as one unit with its own objective label.
  - The existing camera env stays BYTE-IDENTICAL, so every earlier [camera] result stays reproducible.
  - All new-objective runs (learned AND simple-rule re-runs) use the new class. The wrist version later = the same mixin on the wrist env.
  - The carry tag is done by wrapping (no copy of `_after_pick`). Runners and trainers get a class swap, as the wrist runner does.
- **Contact weights FROZEN (2026-12-06, user):** firm 0.3 / brush 0.025 / wood 0.125 fruit per event (docs/LITERATURE_CONTACT_WEIGHTS.md).
- **C1 (2026-12-06, user): "Merge + short tests, then ask".** The contact-aware class (agri-ws-e1, 18206b0, reviewed by agri-ws-17) is merged with the suite, then smokes only; the contact-aware training waits for the user's go.
- **The order learner's ρ under C1 (user: "Best rule's marketable rate"):** re-run the camera order rules under C1 first (needed anyway as the comparison), then set ρ from the best rule's marketable fruit/h.
- The order learner's forecast input: pending (the user asked whether the learned pose selector is dropped; answered, see the reply).
- **Comparison base for the C1 pose selector (DECIDED 2026-12-06, user: "lets go with the cleaner option"):** the simple pose rules (shortest, random, + the full-knowledge selector and the [oracle] as available) are RE-RUN under the C1 class (≈ 3 h per arm per cycle), so every arm in the win rule has marketable fruit/h computed the same way AND the full new logging (carry tags, motion log). Not computed from the old 6-R137 records.
- **Planned order (agri-ws-17):** (1) C1 merge + smokes [merge cc43479, suite PASS]; (2) camera order rules under C1 (comparison + the order learner's ρ); (3) the C1 pose selector training + the re-run pose arms + the win rule; (4) the forecast decision; (5) the camera sequencer under C1 + V8 / γ; (6) wrist full runs; (7) test trees incl. the weak arm. Each run block needs the user's go.
- **C1 merged 2026-12-06 (cc43479, suite PASS; smokes PASS).** **C1 EVALUATION block, user GO 2026-12-06 ("Go"):** `env6-R137/supervise/chain_c1_evals.sh` (sha256 6e69bc07cbac1da7…), launched 18:40.
  - (a) c1_rules_b / c1_rules_d: every order rule, shortest poses;
  - (b) c1_rand / c1_sel / c1_oracle, both cycles, nearest-first;
  - via run_contact_eval.py, 60 trees, cam_check health gates; ≈ 1.5 days.
  - The C1 pose-selector training waits for its own go, with the win-rule reading frozen first (agri-ws-e1 asked).
- **C1 chain STOPPED 2026-12-06 18:56 (user: "Stop now, restart after fix"):** the motion log missed every APPROACH move (env-v6 approaches are one MoveGroup execution; the wrapper only covered _move_to_joints) and overstated contact-attempt paths (the simulator executes the whole approach and retraces it; the real arm only goes to the stop and back).
  - agri-ws-e1 drafts a logging-only fix in contact_aware.py: log every executed MoveGroup motion with a role tag; contact approaches truncated at t_stop; reverse moves marked simulator-only; a MOTION_LOG version in META. The reward is unchanged (still C1).
  - Reviewed, then the chain is relaunched unchanged. The partial c1_rules_b records are set aside (`…_contact.stopped_motionlog_gap_20261206`).
  - The wrist env has the same gap (no wrist look after the approach move): a wrist-design question for later.
- **WIN RULE reading FROZEN 2026-12-06 19:08:** `env6-R137/analysis/c1_win_rule.py` (agri-ws-e1, sha256 f21c0fe904fa6dc0…), written before any C1 learned-arm data existed.
  - **User decision (in agri-ws-e1's session): criteria 2 and 3 use the POINT ESTIMATE** ("Point estimate"). The CI-bound reading is printed but does not decide.
  - Reason: a dry run on the old 6-R137 records (not C1 data) showed 95% CI half-widths of ≈ 4.4–5.5 harvest points and ≈ 6–10.6 fruit/h on 60 trees. A CI-bound reading would fail even a selector equal to the best heuristic, in fruit to fruit almost always.
  - **Per cycle:** (1) marketable fruit/h, learned − best heuristic, 95% CI lower bound > 0; (2) fruit/h difference ≥ −10 (point); (3) harvest fraction (Σpicks / Σn_reach) difference ≥ −5 points (point).
  - Best heuristic = shortest or random, whichever has the higher marketable point estimate, used in all three criteria. The full-knowledge selector and the [oracle] are descriptive only. The learned arm = the END model (pre-named).
  - Statistics: paired percentile bootstrap over trees, 20,000 resamples, seed 0, ratio of sums, τ 30.
  - Gates: 6-R137; META objective C1 with the frozen weights; motion_log_version ≥ 2; seeds 9000–9059; contact_cost = recomputed; n_reach identical across arms.
  - **Run names:** c1_ll_b / c1_ll_d (learned), c1_rules_b / d (their nearest curves = shortest), c1_rand_b / d, c1_sel_b / d, c1_oracle_b / d.
- **Motion log v2** (agri-ws-e1, branch motion-log-v2 cab5a49; reviewed and approved by agri-ws-17):
  - every executed MoveGroup goal is logged (plan-only probes skipped; no double count); role tags on every entry;
  - contact approaches are truncated at t_stop and counted out and back; the simulator's retrace is sim_only;
  - motion_totals() gives real-robot totals; MOTION_LOG_VERSION 2 goes in percept and META. Reward and decisions unchanged (still C1).
  - Merged before the chain is relaunched.
- **PERMISSION 2026-12-06 evening (user: "you have permission to launch or halt depending on the outcome"):** agri-ws-17 relaunches chain_c1_evals if the motion-log v2 merge + smoke pass, or halts it on a failure / hold, and handles infrastructure restarts. It does NOT cover the C1 pose-selector TRAINING, which keeps its own go.
- **Motion-log roles for the time breakdown (agri-ws-e1, 2026-12-07; logging stays frozen):** retreat = role 'carry' AND kind 'cartesian'; carry to the basket / release = role 'carry' AND kind 'move_group'; carry-down = role 'carry/carry_down'; carry recovery = role 'carry/recovery'; approach = role 'approach' (contact attempts: to_stop ×2; the retrace is sim_only). R146 verified independently by agri-ws-e1 (numbers; 75 stops = 75 to_stop approaches = 75 sim_only reverses; 0 logging errors).
- **C1 pose-selector training: user GO 2026-12-07 ("Go ahead")**, chained to start when chain_c1_evals ends: `env6-R137/supervise/chain_c1_ll.sh` (sha256 d8292b9080c155c0…), launched in waiting mode.
  - train_c1_ll_b / _d: train_pose_selector_contact.py [--direct] --seeds 0. Gate: the END models `lowlevel_v4[d]pt_contact_lambda0.0_seed0_final`, meta with objective_c C1, ρ marketable, inputs on, 6-R137.
  - Then c1_ll_b / _d: run_contact_eval.py --arms nearest --low-level <END>, 60 trees, cam_check.
  - Then STOP; the frozen win rule (c1_win_rule.py) is read and logged.
- chain_c1_ll.sh reviewed by agri-ws-e1 (training and evaluation steps OK). **WIN RULE AMENDMENT pending** (user, in agri-ws-e1's session, 2026-12-07): a 4th criterion, a CONTACT GUARD, point estimate, margin Z = 5 per 100 picks vs the same best heuristic. Its exact count (primary-branch hits included, laterals not) is being confirmed. c1_win_rule.py will be RE-FROZEN with a new sha BEFORE any c1_ll data exists, and the STOP reading uses the re-frozen version (f21c0fe9 superseded).
- **WIN RULE RE-FROZEN 2026-12-07 10:13 with the CONTACT GUARD:** `env6-R137/analysis/c1_win_rule.py` sha256 **fc73335f122d1f11…** (read-only; supersedes f21c0fe9; no c1_ll data existed). User decision (in agri-ws-e1's session): "Firm + primary, Z = 5", following "we can ignore secondary but not primary branches".
  - **Criterion 4:** G = (C1 firm events + arm / gripper hits on PRIMARY wood) × 100 / picks.
    - Primary-wood hits = wood_contact_log approach / envelope entries whose touched segment kinds include 0 (trunk) or 1 (scaffold).
    - Laterals (kind 2) are not in G; they stay priced in marketable fruit/h (the reward is unchanged, C1). The held fruit on primary wood is already a firm event and counts once.
  - WIN also needs G(learned) − G(best heuristic) ≤ +5 per 100 picks (point estimate), against the same best heuristic as criteria 1–3. The CI is printed, not deciding.
  - Accepted noise: the bootstrap SD of the G difference is ≈ 4–6, so Z = 5 fails an equal selector ≈ 9–20% of the time.
  - Context, descriptive, old 6-R137 records: primary-wood hits 5–9 per 100 picks (basket), 3–9 (direct); laterals 9–18; the trunk never hit. G ≈ 42–46 basket, 19–25 direct. A dry run on old records PASSES.
  - The comment in chain_c1_ll.sh still names f21c0fe9; it is not edited while that script runs (bash reads a running script incrementally). The chain does not read the win-rule script; the STOP reading uses fc73335f.
- **Wrist + contact class (user "go ahead", 2026-12-07, agri-ws-e1's session):** branch wrist-contact dd6e430 (3 files, all added: wrist_contact_env.py, run_wrist_contact_eval.py, check_wrist_contact.py). Reviewed by agri-ws-17: APPROVE. Test-merged onto d5c7c7d clean; check_wrist_contact 17 PASS; check_contact_aware and the wrist checks still PASS.
  - **Merge WAITS** until chain_c1_evals and chain_c1_ll have finished (their stale-install gate). At the merge, check_legacy's count goes 42 → 45.
  - The full wrist(+contact) runs also wait for the user's pending decision on wrist looks along the APPROACH (the W1 gap).
