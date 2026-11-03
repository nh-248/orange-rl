# Fruit-to-fruit condition ("direct" topology): framework

Agreed 2026-10-31 (user: "add fruit-to-fruit as a second experimental condition, not a replacement ... i need the comparison"). Status: **D0 code IMPLEMENTED 2026-10-31** (offline checks pass: `check_direct_topology.py` 16/16, all 32 checks green); **smoke run PASSED 2026-11-01** (`supervise/smoke_direct/`, `eval_v5_direct_smoke/`: 8 rules × 3 trees, 28 min, 0 tracebacks, 0 alerts, 0 MoveIt start rejections; META topology = direct; 112 picks = 112 `release_in_place`, no carry/deposit counters; 3 failed options = 3 `escape_ok`; failed options 2.3%; times per tree 73–131 s vs ~200+ s under basket — 3 trees, NOT evidence). **D1 DONE 2026-11-01 (ledger R40): budget 161 s set in code; LL rule → keep v3; lam1.0 beats nearest-first (+8.3; +5.8 vs pooled nearest-first + its replicate quickest); tsp ≈ nearest; execution noise about 2× basket.** **D2 DONE 2026-11-02** (`supervise/demos_v8d/`, 3 h 01 min, attempt 1, 0 restarts, 0 tracebacks): `demos_nearest_v8d.npz` = 865 nearest-first decisions on training seeds 50000–50149 (150 trees, none empty, no NaN); basket `demos_nearest_v8.npz` for comparison = 841 on the same seeds, untouched since 2026-10-23. Direct vs basket demos: reward/tree 48.7 vs 42.8, mean time discount per decision 0.887 vs 0.811 (shorter options), truncated 64 vs 91, states with >1 legal choice 85% vs 87%. Options failed 37/865 (4.3%); retreats failed 37, skipped 32. These are data properties, not results. **D3 + D4 DONE 2026-11-03 (ledger R41):** v8ifd ties nearest-first (+1.0) and is 7.2 points below lam1.0; H2 not supported. Seed 1 trained (not evaluated). Next: D1p (direct + perception rules).
**Budget rule for the direct condition (fixed before D1):** nearest-first's own 80% point on the D1 curves, as R28 did for basket (243 s). The script's automatic calibration uses the BEST arm's 80% point, which can differ when rules spread apart; the budget is read from nearest-first's curve by hand after D1 and written to `TIME_BUDGET_S_DIRECT`. Background: ledger R38 (with a basket return after every pick, the order hardly matters) and LITERATURE_NOTES "Added 2026-10-31" (most sequencing papers go fruit to fruit because a tube, catcher or in-gripper store takes the fruit away).

## 1. The two conditions

| | **basket** (current, env-v5) | **direct** (new) |
|---|---|---|
| after a pick | validated 6 cm retreat → carry to the deposit pose → release | validated 6 cm retreat → release (fruit leaves the gripper) → **next approach starts from there** |
| shape of the task | star: every attempt starts at the deposit pose | path: travel between fruit depends on the order |
| what nearest-first means | nearest to the deposit pose = a fixed ranking per tree | nearest to the current gripper = nearest-neighbour tour |
| physical meaning | 2FG7 holds one fruit; basket on the desk | fruit released into a **catch net / padded tray under the canopy** (or a tube); nothing carried, **no payload change** |
| real rig now (approach-only, RIG_SETUP.md §6) | approach → retreat → empty carry → next | approach → retreat → next (the fruit is removed by hand in both) |

Everything else is identical: trees, census (reachable set), wood/fruit margins, low level v3 (frozen), time model, perception model, rules, learner. **The census does not depend on the topology, so both conditions are scored on exactly the same reachable fruit and every comparison is paired by tree.**

## 2. What changes in the code

1. **`cluster_full_tree_env.py`**
   - New constant `TOPOLOGY = "basket" | "direct"` (default `"basket"`, so nothing existing changes).
   - `_after_pick`: under `"direct"`, run the validated retreat (`_post_grasp_retreat`) and stop there; no carry and no carry recovery. Record `_last_deposit = {ok: True, plan_s: retreat planning, traj_s: 0, vel: 1, retreat_s: retreat time}`, so `_primitive_dt` charges the retreat but NOT `T_DEPOSIT_FALLBACK`. `T_GRASP_RELEASE` (4 s) stays: the gripper still closes and opens.
   - **Failure escape (default, for safety and repeatability on the real arm):** after a FAILED option the arm returns to the park pose (= the deposit pose), with the time charged. This stops failure cascades from folded in-canopy postures (the R28 self-collisions on 9008/9018) and is easy to reproduce on the UR5e. Counted as `escape_ok` / `escape_failed`.
2. **`cluster_full_tree_hier_env.py`**: no change. `dist_to_tool` is already measured from the CURRENT gripper, and plan-fail revival already keys on "the arm moved", which is now the normal case.
3. **Perception env**: no change. Each look is taken with the arm where it is, so under `"direct"` the arm sits in the canopy at most looks and **occludes the camera**. This is a real cost of the topology and is kept (logged as before).
4. **Trainer and evaluator** (`run_hier_experiments.py`, `run_hier_eval_only.py`):
   - Flag `--direct` → `TOPOLOGY = "direct"`; model prefix suffix `d` (e.g. `hier_v8d`, `hier_v8ifd`, `hier_v8idp`); demos `demos_nearest_v8d.npz` / `demos_nearest_v8dp.npz`; eval files tagged `_direct`; `META` records the topology. The census cache is shared.
   - `TIME_BUDGET_S_DIRECT`: set from the direct rules run (nearest-first's 80% point, same rule as before), before any direct training.
5. **New baseline `tsp`** (the routing literature's method, Kurtser & Edan 2020): at every decision, an exact open-path TSP (Held–Karp, ≤ 12 fruit; nearest-neighbour + 2-opt above that) over the legal fruit, starting from the current gripper position, using Cartesian distances. Take the first fruit of the tour, then re-plan after the attempt. Only meaningful under `"direct"` (under `"basket"`, a tour with a return after every fruit reduces to nearest-first).
6. **Offline checks** (`offline_checks/check_direct_topology.py`): no carry under direct; retreat executed; `dt` has no deposit/fallback term; escape after a failed option; prefix, demos and eval tags; census cache key unchanged; `tsp` equals brute force on small instances; basket default unchanged (all existing checks still pass).

## 3. Low level: the one real risk

Low level v3 was trained with every approach starting at the deposit pose (or home). Under `"direct"`, approaches start from the previous fruit, so the 6 joint angles in its observation are new to it.

**Decision rule (set now):** keep v3 frozen unless nearest-first's failed-option rate under direct (full knowledge) is more than **5 points** above its basket rate (R28: 8.8%). If it is, retrain the low level with mixed start poses before training any direct sequencer (about 1–2 extra machine nights).

## 4. Experiments, in order (full knowledge first)

| # | run | about | output |
|---|---|---|---|
| D0 | code + offline checks + smoke (5 trees) | 1 day (Claude) + 1 h | |
| D1 | 8 rules (nearest, quickest, easiest, lam0.5, lam1.0, keystone, random, **tsp**) under direct, 30 validation trees, unlimited time → budget calibration | 6 h | ledger R-next; `eval_v5_direct/` |
| D2 | nearest-first demonstrations under direct, 150 training trees | 3 h | `demos_nearest_v8d.npz` |
| D3 | train seed 0 (imitation variant chosen from the `v8if` result: free fine-tuning if it is at least as good as DQfD) | 11 h | `hier_v8ifd` (or `hier_v8id`) |
| D4 | evaluate D3 vs the D1 rules | 2 h | |
| D1p–D4p | the same under perception (if time before the draft) | about 2 nights | |

## 5. Analysis (fixed now, before any result)

Paired by tree, within the condition's own budget:

1. **Does the order matter more when there is travel?** Order spread = random − nearest and best rule − nearest, basket vs direct.
2. **Routing headroom:** `tsp` − nearest under direct. If it is near 0, nearest-neighbour is already near-optimal on these trees.
3. **Learned vs rules:** learned − nearest and learned − tsp, per condition.
4. **Is the learner still a copy?** Agreement with nearest-first on the direct demo states (R38 method).
5. Seconds per pick and the ceiling (unlimited time vs within budget), per condition.

**Hypotheses:** H1, the order spread is larger under direct. H2, the learned sequencer's gain over nearest-first is larger under direct than under basket. If neither holds, the order does not matter on trees of this size either. That is also a result, and `tsp` vs nearest shows why.

**Known risk:** about 5 reachable fruit per tree, within about 0.3 m of each other. On so few points, nearest-neighbour tours are close to optimal, and travel is small next to the 4 s grasp and the planning time. If D1 shows `tsp` ≈ nearest, the optional denser-canopy condition (up to 20 fruit, `N_MAX_FRUIT` already 20) is the follow-up.
