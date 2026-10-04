# Change log — 4 October 2026

Follows `CHANGELOG_2026-10-02.md`. Not yet run in Gazebo.

## Problems found

| # | Problem | Effect | Status |
|---|---|---|---|
| 13 | **Left half of the canopy unreachable.** The low-level pose mask began with an axis-aligned workspace box (pose x ∈ (0.1, 0.85), \|y\| < 0.6, z ∈ (0.27, 0.85)), inherited from the old foliage layout whose cluster sat along +x (`_sample_cluster_centre`, x ∈ 0.42–0.66). The full tree stands along +y, so every pose for fruit left of x ≈ −0.12 was rejected before IK was asked. | All runs to date: only roughly the right half of each tree could ever be attempted, for every arm (learned and heuristic) and for the low-level training. Offline: fruit with a feasible, wood-clear pose went from left 0% / right 57% to **left 53% / right 51%**. | Fixed |
| 14 | **Census vs action-time mismatch.** The reachability census used IK + corridor but not that box, so it counted left-side fruit as reachable although they could never be attempted. | Every "per-reachable" number so far was depressed, equally for all arms. | Fixed (census now uses the same workspace filter) |
| 15 | **"Reachable" counted other fruit as blockers.** A fruit hidden behind a sibling counted as unreachable, although picking the sibling makes it reachable, which is exactly the sequencer's job. | The headline denominator hid the sequencer's main contribution. | Fixed (permanent wood only) |
| 16 | **Bare pole above the canopy.** The trunk continued 30–50 cm above the highest scaffold. | An unrealistic rigid obstacle in the middle of the tree. | Fixed |

## Changes

**Tree (`cluster_full_tree_env.py`).** All dimensions are ranges sampled per episode. Set them so every tree you'll test on lies inside them.
- **Height:** tree height scale 1.0–1.3 m above the platform. The visible trunk ends 8 cm above the highest scaffold.
- **Scaffolds:** 3–5 (was 2–3), **evenly spaced around 360°** with a random per-tree phase and ±20° jitter. This replaces the robot-facing fan.
- **Laterals:** the old short downward "feeder" twigs are now woody laterals: 2–3 per scaffold, 15–30 cm long, about 1 cm radius, outward and roughly horizontal (75–105° from vertical), heading within ±40° of their scaffold.
- **Fruit:** 1–3 per lateral, **hanging** below the outer half of the lateral. Fruit centre = branch radius + stem (1–5 cm) + fruit radius below the branch axis, with ±2 cm sway. At least 9 cm apart, never intersecting wood. Cap of 20 per tree, shared fairly across laterals (random removal, keeping ≥ 1 per lateral where possible, spawned in random order).
- **Corridor check** now also includes the woody laterals (except the fruit's own). An `include_fruit` switch lets the census ignore fruit occluders.
- **Census:** reachable = workspace filter ∧ IK ∧ an approach corridor clear of permanent wood. Other fruit don't count as blockers.

**Low-level mask (`cluster_foliage_env.py`).** `_pose_in_workspace()` replaces the box: flange within 0.85 m of the shoulder, z ≥ 0.27 m, at least 0.10 m from the base axis. It's symmetric.

**Evaluation.**
- `run_hier_experiments.py`: episodes with no reachable (or front) fruit are excluded from that average (NaN) instead of scoring 0%.
- `run_hier_eval_only.py`: per-reachable clearance (the headline) is printed first, then per-total, then front-180. The misleading "learned wins" verdict line is removed.

**Offline tools.** New `offline_checks/sample_tree_distribution.py` runs the real spawn code over many trees and reports the distributions, with an optional PNG of sample trees. `check_failure_handling.py` adds a regression check that the workspace filter is mirror-symmetric (27 checks pass).

## Offline tree statistics (300 trees)

| quantity | value |
|---|---|
| fruit per tree | mean 12.5, range 5–20 |
| scaffolds / laterals per tree | 4.1 / 10.2 → ~15 rigid objects (was ~10) |
| bare laterals per tree | 1.2 |
| layout attempts per tree | 1.2 |
| fruit height (5–95%) | 0.48–0.86 m |
| fruit on the robot side of the trunk | 56% |
| fruit within 0.85 m of the shoulder | 39% |
| fruit with a workspace + wood-clear pose (no IK) | 53% of all; 96% of those within reach |
| fruit blocked **only** by other fruit | **3% of all fruit** |

**Note for the thesis.** With realistic, sparse, hanging fruit, fruit-hiding-fruit is rare (~3% of all fruit, ~6% of reachable). Under full observability, the geometry gives harvest order little to work with. That supports making perception (leaves, camera occlusion, reveal-on-pick) the setting where sequencing can matter. Caveats: this is a geometric proxy, and MoveIt planning failures in clutter are also order-dependent.

## Consequences

- **The frozen low level** was trained with the old box and has never chosen a left-side pose. That strengthens the case for retraining it once the env is final.
- **The planner benchmark** must use the new tree.

## Addendum (same day): permanent vs removable blockers

**Measured problem (300 trees, geometric).**
- Permanently unreachable fruit (no approach that's in reach and clear of wood): 47%.
- Accessible: 49%.
- Blocked only by other fruit: 3% (all unlockable, 0 mutual-blocking deadlocks).

The old rules tagged both blocker types `blocked` and revived them after any pick within 25 cm. That cost **~7.7 wasted options per tree** on fruit that can never be picked (a tree has only ~6 accessible fruit), plus ~0.2 false revivals per tree of fruit-blocked fruit by a pick that wasn't their blocker.

**Changes (`cluster_full_tree_hier_env.py`).**
- `_access()`, recomputed whenever the scene or the known set changes: for each known fruit, its approaches that pass the workspace filter, IK (cached per fruit by the census as `ik_mask`) and the wood corridor, each with the set of known fruit blocking it.
- **Permanently unreachable fruit are never selectable** (same test as the census, so they're also outside the per-reachable denominator). Their observation slot is zeroed. Abandoned fruit are zeroed too.
- **Fruit blocked only by fruit become selectable the moment one approach has all its blockers picked.** Exact; the 25 cm radius, the `blocked` outcome and `_pick_events` are removed.
- **Only non-geometric failures are deferred:** `plan_fail` and `contact`, revived when the arm moves or a pick changes the scene, caps 3 / 2. A low-level "no pose found" (live IK disagreeing with the cached IK) counts as `plan_fail`.
- **Observation features (14 per slot, alive last):** wood-clear fraction, free-now fraction, fewest blockers, unlock value (fruit this one frees immediately), woody openness, last failure (plan_fail / contact), retries left, distance from gripper. `corridor_frac`, `was_deferred` and `last_true_feasibility` are removed.
- `_known_fruit()`: the single seam for perception. It returns all un-picked fruit now (perfect sensor); the perception env will override it with detected tracks.
- **Step guard:** any masked action is an illegal no-op.

**Metrics.** Defer-return is replaced by **unlocked picks** (fruit once blocked only by fruit, then picked) and **retry picks** (picked after a failed attempt).

**Baselines.** New **keystone-first** arm (most fruit freed, ties broken nearest-first) in `run_hier_eval_only.py`, alongside nearest and λ.

**Verification.** `check_failure_handling.py` rewritten for the new semantics: 32 checks pass. The real `_access` code on 300 sampled trees reproduces 47% / 49% / 3%, with selectable fruit identical to accessible fruit. Cost: 57 ms mean, 134 ms max per decision.

## Addendum 2: after the first sanity run in Gazebo

**Trunk.** Reverted the "trunk ends above the top scaffold" cut, which looked like a stump in Gazebo. `TRUNK_HEIGHT_RANGE` is back to the original (1.2, 1.4). So that the taller trunk doesn't lift the canopy out of reach, scaffold insertion is now an **absolute** height, `PRIMARY_INSERTION_Z_RANGE = (0.40, 0.88)` m above the platform. That's where the scaffolds sat in the verified geometry. It used to be a fraction (0.40–0.68) of trunk height. Offline re-check (300 trees): fruit 0.45–0.90 m, 12.2 per tree, 53% with a usable pose, symmetric left/right, 4% blocked only by fruit. Essentially unchanged.

**Spawn order** is parent before child again: trunk → each scaffold and its laterals → fruit. Fruit come after all the wood because the fair 20-fruit allocation needs every lateral first. Teardown stays fruit → laterals → scaffolds → trunk.

**`sanity_full_tree.py`.** The reachable-share line no longer says "pinned ~100%, ignore". It's now the per-reachable denominator. A new line counts **census false negatives**: picked fruit the census called unreachable.

**Sanity results (10 episodes, masked-random low level, base env, Gazebo).**

| metric | value |
|---|---|
| per-reachable clearance | **55/57 = 96%** |
| per-total clearance | 56/113 = 50% |
| front-180 clearance | 93% |
| reachable share (census) | 50% (offline prediction ~50%) |
| fruit / scaffolds per tree | 8–15 / 3–5 |
| pose attempts: success / plan-fail / infeasible / collision | 52% / **47%** / 1% / 0% |
| forced skips | 37% of steps (unreachable fruit, which the base env still targets; masked in the hierarchical env) |
| picked but census said unreachable | 1 (56 picked vs 55 reachable-and-picked) |

## Addendum 3: smoke results, cycle-time scoring, two-seed census

**Second sanity run (taller trunk).**
- Per-reachable 96% (50/52), per-total 47%, reachable share 48%.
- Front-180 down to 88%: the full-height trunk now blocks some approaches behind the centre of the tree.
- **Planning failures 52% of pose attempts** (from 47%).
- 1 census false negative again (2 across both runs, ~2% of reachable fruit).

**Smoke train + eval (Gazebo).** The whole pipeline ran: training, saving, loading, all metrics.
- 5.3–5.7 options per episode, with 88–94% of options ending in a pick (v3: 9.5 options with many hopeless attempts).
- Modelled cycle time ~35–50 s per pick. The untrained smoke model and λ 1.0 picked identical fruit but took 246 s vs 173 s. Same clearance, different time, partly from planner randomness amplified by the ×5 / ×10 real-speed rescaling. Real comparisons need many episodes on the same trees.

**Two-seed census** (`cluster_full_tree_env.py`, `cluster_orange_approach_env.py`).
- `_solve_ik_seeded(..., seed_joints=None)` accepts an explicit seed.
- `_census_ik_mask()`: per approach, skip IK if outside the workspace sphere; else IK seeded from home, then from the **deposit pose** if that fails.
- Reset now solves the deposit pose before the census.
- `env._census_rescued` counts approaches only the deposit seed solved; `sanity_full_tree.py` prints it.

**Cycle-time scoring.**
- Hierarchical env: `TIME_BUDGET` (None = unlimited) and `_pick_log` (modelled completion time and fruit of each pick). Reaching the budget **truncates** the episode as a time-out, so the TD target still bootstraps.
- `run_hier_experiments.py`: `TIME_BUDGET_S` (None until calibrated) and `BUDGET_TARGET = 0.80`, plus helpers `clearance_at(curves, T)`, `time_to_frac`, `calibrate_budget`. `evaluate()` records per-episode reachable-pick times and reports time to 50/80/90% of reachable.
- `run_hier_eval_only.py`: evaluates with **no** budget (full curves), calibrates the budget at which the best heuristic reaches 75/80/85% of reachable, prints a **CLEAR@T** column (the comparison metric) plus picks/min and t80 in the summary, and saves all curves to `eval_curves[_smoke].json`.

**Verification.** `check_failure_handling.py`: 38 checks pass, including deposit-seed rescue, pick log, budget truncation, and the curve and calibration helpers. `check_learner_fixes.py`: 5/5.

## Next

1. **User:** rebuild, then `sanity_full_tree.py` and `run_hier_experiments.py --smoke`. Check reset time with ~15 rigid objects, that picks happen on the left side, the reachable-from-home %, plus everything listed in the 10-02 log.
2. Planner benchmark on the new tree.
3. Measure the artificial rig tree and check it falls inside the ranges, using the sampler.
