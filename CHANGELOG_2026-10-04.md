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

## Next

1. **User:** rebuild, then `sanity_full_tree.py` and `run_hier_experiments.py --smoke`. Check reset time with ~15 rigid objects, that picks happen on the left side, the reachable-from-home %, plus everything listed in the 10-02 log.
2. Planner benchmark on the new tree.
3. Measure the artificial rig tree and check it falls inside the ranges, using the sampler.
