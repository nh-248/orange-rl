# Changelog 2026-10-12: low-level v3 result; high level prepared on v3

## Low-level v3 seed 0 (first valid full-tree training run)

- **Run validity:**
  - 346 trees, 0 flat-cluster fallbacks;
  - carries 2016 ok / 22 failed (1.1%);
  - no IK goal beyond 10 rad;
  - 4388 stale scene objects purged;
  - plan success 95% in the evaluation.
- **Evaluation** (30 held-out trees, best-by-rollout-reward model):
  - 191 of 194 reachable fruit picked (97%);
  - 268 s per tree;
  - 42.1 s per pick;
  - 1.43 picks/min;
  - pose success 81%.
- **Provisional paired comparison** with the random-feasible-pose run on the first 15 trees. That baseline predates the planning-scene purge, so rerun it before quoting:

| same 15 trees | learned v3 | random feasible pose |
|---|---|---|
| time per pick | 42.8 s | 44.5 s |
| picks/min | 1.40 | 1.35 |
| median approach motion | 2.1 s | 2.7 s |
| approaches needing one IK call | 51% | 32% |
| plan success | 95% | 98% |

  - v3 was faster on 10 of 15 trees; mean difference −1.4 s per pick, sd 7.1 s. Not significant.
  - **Reading:** the selector learned to prefer poses near the current posture, but pose choice has little leverage. About 29 s of each ~42 s pick is carry plus grasp.
- **Implication for sequencing:** every attempt starts at the deposit pose, so there is no travel between fruit. Order can change throughput only through which fruit are done within the budget (shortest first), unblocking, and failed attempts.

## High level prepared (no run yet)

- **`run_hier_experiments.py`:**
  - `LOW_LEVEL_CKPT` → `lowlevel_v3_lambda0.0_seed0`.
  - v5 names: `hier_v5_seed<N>.zip`, `results_hier_v5.*`, `tb_hier_v5`. The September `hier_sequencer_seed*.zip` models (buggy env) and old result CSVs can no longer be picked up as "learned" or as "already trained".
  - New evaluation-only rules:
    - `_random_order` (floor);
    - `_quickest_first` (nearest to the deposit pose, ties → more free approaches);
    - `_easiest_first` (most free approaches now, ties → nearest; same family as the occlusion-plus-travel schedulers in the literature).
- **`run_hier_eval_only.py`:**
  - Arms: nearest, quickest, easiest, lam0.5, lam1.0, keystone, random.
  - The time-budget calibration uses the rules only; the random floor is excluded.
  - Each finished arm is saved to `eval_baselines_partial.json` and reused on a rerun with the same low level and tree count (`--fresh` ignores it).
  - Prints the env stats and warns if any episode fell back to the flat cluster.
- **Checks:** `offline_checks/check_hier_baselines.py` 12/12; `check_learner_fixes` and `check_failure_handling` pass.

## Next

1. 30-tree random baseline and the final-model evaluation (running / queued by the user).
2. Rebuild. Run `run_hier_eval_only.py --smoke` (plumbing check; the high-level env has not run in Gazebo since 10-05), then the full run overnight (~6 h, 7 arms × 30 trees).
3. Set `TIME_BUDGET_S`; train the high level.

## Addendum 1: RQ1 on 30 paired trees; census cache

**Random-feasible-pose baseline on the fixed code, same 30 trees as v3:**

| | learned v3 | random feasible pose |
|---|---|---|
| fruit picked | 191 | 191 |
| time per pick | 42.1 s | 43.3 s |
| picks/min | 1.43 | 1.39 |
| pose success | 81% | 79% |
| plan success | 95% | 95% |
| approaches needing one IK call | 51% | 41% |

- Paired per tree: −0.84 s per pick (sd 6.5, t(29) = −0.71, 95% bootstrap interval −3.1 to +1.4 s); v3 faster on 14 of 30. **A tie.**
- The 15-tree hint from the day before (−1.4 s) was mostly the stale-obstacle bug slowing the random run; on those 15 trees the difference is now 0.0 s.
- **Decision:** keep the learned low level (v3) in the hierarchy and report the tie.
- **Scope:** ground-truth scene knowledge only; untested under perception (noted in THESIS_PLAN.md).

**Census repeatability.** The reachable count of the same tree differed by one fruit on 2 of 30 trees between the two runs (totals equal at 194). The census is geometry plus IK calls with random restarts.
- **New:** `ClusterFullTreeEnv.CENSUS_CACHE` (None by default). The evaluations set it to `experiment_results/census_cache_eval.json`. The per-pose IK answers of each SEEDED tree are stored once and reused, so every arm and every later run is judged on the same reachable set and the same accessibility.
- **Guards:** a stored tree is reused only if the fruit positions match and the approach geometry signature is unchanged. Unseeded (training) resets and fallback episodes are never cached.
- **Checks:** `offline_checks/check_census_cache.py` 9/9.

**Reporting fix.** `apply_to_results` computed "real trees only" reachable clearance as all picked / reachable, which printed 99% where the correct figure was 97%. It now uses reachable-picked (new `per_episode_cleared_reachable`; older files are capped at the reachable count).
