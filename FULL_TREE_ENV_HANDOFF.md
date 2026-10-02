# Full-Tree RL Environment — Handoff / Context Document

> Portable record of the `ClusterFullTreeEnv` work, written to be pasted into or
> referenced from another chat/project. Reflects the code state as of
> **2026-08-19**. Verify parameter values against the current source before
> trusting them — they were tuned iteratively and may have moved on.

---

## 1. Project context

- **Who/what:** PhD thesis work — reinforcement learning for **UR5e robotic
  orange (citrus) harvesting** in ROS2 + Gazebo (classic) + MoveIt.
- **Status:** The NILES2026 conference paper (cluster harvesting, Double DQN +
  action masking) has been **SUBMITTED**. Work has moved to the **larger
  thesis**, which needs the botanically-structured full-tree environment.
  Paper-era methodological constraints (gamma-sweep purity, keeping the foliage
  env comparable) **no longer bind** — free to relax the corridor check, retune
  rewards, guarantee fruit, etc., to get a genuinely trainable env.
- **Primary workspace:** `~/agri_ws`, package `orange_rl`.

## 2. Key files (source of truth: `src/orange_rl/orange_rl/`)

| file | role |
|---|---|
| `cluster_full_tree_env.py` | **The env under active development.** Full botanical tree. |
| `cluster_foliage_env.py` | Parent. Foliage-era 2-branch env; provides corridor check, `_spawn_branch`, obs expansion (22-dim), `WRIST_RADIUS`, ground plane. |
| `cluster_orange_approach_env.py` | Grandparent. The validated MDP core: reset/step lifecycle, seeded IK, action masking, cluster spawn/delete, planning scene. |
| `sanity_full_tree.py` | Validation harness — 10 episodes, masked-random actions, prints per-episode trunk/primary/feeder/orange counts + feasible poses + cleared. **Runs the INSTALLED copy** → `colcon build` before each test. |
| `launch/ur5e_gazebo.launch.py` | Gazebo launch (gzserver system plugins: init + factory). |

**Class hierarchy (MRO):**
`ClusterFullTreeEnv` → `ClusterFoliageEnv` → `ClusterOrangeApproachEnv` → `gym.Env`.

**Botanical hierarchy built per episode:**
`trunk` → 2-3 **primary** (scaffold) branches → 1 **feeder** branch per primary →
2-3 **fruit** at each feeder tip. Everything is spawned **relative to its parent**
(primary off the trunk, feeder off the primary's axis/insertion, fruit off the
feeder tip) — verified correct.

## 3. Coordinate conventions (important, was a source of confusion)

- Tree stands **in front of the robot on +y** (user confirmed +y is their front
  axis in Gazebo). Trunk base ≈ `x∈[-0.08,0.08]`, `y∈[0.85,0.95]`, `z=0`.
- Primaries fan **back toward the robot** (azimuth `CENTER = -π/2`, i.e. -y) so
  the fruit lands inside the arm's reach.
- Reachability is radial distance from the robot base origin `(0,0,0)`;
  `_is_in_workspace` accepts `0.15 < r < 0.95`. Practical reach ≈ 0.85 m.
- `ROBOT_COLUMN_*`: a conservative vertical cylinder at `(0,0)` from z=-0.1 to
  1.2, radius `ROBOT_COLUMN_RADIUS=0.15`. Branches/fruit must clear it at spawn.
  It's a cheap pre-filter; `_home_state_valid()` (real MoveIt
  `/check_state_validity`) is the actual home-pose safety check.

## 4. Bugs found and fixed (chronological themes)

1. **Detached branches / floating fruit after episode 1.** Root cause: `reset()`
   nulled `self.trunk` / `self.primary_branches` before the delete-before-rebuild
   ran → stale Gazebo entities leaked; name-colliding respawns failed silently.
   Fix: stopped nulling; added `res.success` checks to all spawn helpers.
2. **Silent spawn failures.** `_spawn_orange` / `_spawn_branch` / `_spawn_trunk`
   / `_spawn_primary` returned `future.result() is not None` (True even on
   Gazebo rejection). Now check `res.success` and log `status_message`.
3. **Cross-episode / cross-run orphans (trunk deleted, dependencies float).**
   Two causes fixed:
   - `close()` deleted the trunk but never the primaries → strays survived into
     the next process run. Now `close()` runs the full teardown.
   - Stable entity names + a teardown barrier that could time out → a raced
     respawn left an untracked, never-deleted entity. **Fixed structurally by
     UNIQUE per-spawn names** (`trunk_N`, `primary_N`, `feeder_N` via a monotonic
     `self._branch_uid` that never resets) — a respawn can no longer collide
     with a leftover. Oranges keep stable names (deleted with a long natural
     settle; planning-scene objects self-heal by stable ID).
4. **Teardown ordering + verification.** `_teardown_previous()` deletes in
   reverse-dependency order (fruit → feeders → primaries → trunk), then sweeps
   `/get_model_list` for any remaining tree entity, then barriers until the world
   is clear. `_sweep_orphan_tree_entities()` runs at startup for prior-run junk.
5. **`libgazebo_ros_state.so` load error.** It's a **WORLD** plugin, not a system
   plugin — cannot be loaded with `-s` (raises "incorrect plugin type"). Removed
   from the launch. `/get_model_list` is therefore NOT available; the code
   degrades gracefully (sweep is a no-op, barrier uses a fixed settle). Unique
   names cover correctness without it. To re-enable, load it from a world SDF.
6. **Fruit out of reach / zero-orange episodes / `feasible poses: 0/12`.** See §5.

## 5. The geometry tension and its resolution (the big design decision)

**The trap:** the UR5e reach sphere is small (~0.85 m). The user wanted the tree
far back (swing space) AND the primaries raised up the z-axis. Offline simulation
(`scratchpad/feeder_success.py`, which models the robot-column seg-seg check)
showed **raising the canopy makes zero-oranges WORSE**: a higher feeder tip is
forced toward the robot centerline by the reach gate (higher z ⇒ smaller allowed
horizontal radius) where it collides with the column check → feeder-placement
success dropped 29%→21%, reachable fruit 100%→35%.

**Resolution — tall trunk, LOW reachable canopy:**
- Make the **trunk** tall (1.2-1.4 m, taller than the UR5e) to satisfy the "trunk
  too short" visual.
- Keep the **fruit canopy LOW** (`PRIMARY_SCAFFOLD_BAND = 0.30-0.50` fraction ≈
  0.36-0.70 m absolute) so fruit stays reachable — a bare tall upper trunk over a
  low canopy, like a real citrus tree. Feeder-placement success recovered to
  ~46%.
- Column radius barely affects yield in this shape, so `ROBOT_COLUMN_RADIUS`
  stayed 0.15 (preserves swing space).

**Trainability package (thesis phase):**
- Loosened feeder reach gate: `FEEDER_TIP_MAX_RADIAL 0.82→0.90`,
  `FEEDER_TIP_Z_RANGE (0.32,0.80)→(0.30,0.85)`.
- **Retry-on-zero-oranges:** a home-safe layout that bore no fruit is regenerated
  (treated like an invalid attempt); `MAX_TREE_ATTEMPTS 5→8`.
- **Guarantee ≥1 fruit/feeder:** the first fruit is dropped exactly at the feeder
  tip (offset=0) in `_spawn_feeder_fruit` — the tip already passed the gate.
- **Relaxed corridor:** full-tree `_corridor_clear` NO LONGER checks sibling
  primaries (only the trunk); `WRIST_RADIUS 0.05→0.03` in `cluster_foliage_env`.
  Rationale: MoveIt's real planner still avoids primaries (they're in the
  planning scene); the corridor mask was over-rejecting → `feasible poses: 0/12`.

## 6. Current parameter values (`ClusterFullTreeEnv`, verify against source)

```
TRUNK_HEIGHT_RANGE      = (1.2, 1.4)      # tall trunk, > robot
TRUNK_RADIUS_RANGE      = (0.03, 0.05)
TRUNK_BASE_X_RANGE      = (-0.08, 0.08)   # lateral jitter, centred ahead
TRUNK_BASE_Y_RANGE      = (0.72, 0.82)    # forward (+y); OPTION B -- small tree close in front
ROBOT_COLUMN_RADIUS     = 0.15
N_PRIMARY_RANGE         = (2, 3)
PRIMARY_SCAFFOLD_BAND   = (0.40, 0.68)    # canopy ~0.48-0.95 m (wide: low reachable band up
                                          # to near reach limit). Higher end mostly unreachable
                                          # -> fewer reachable + more reach-retries.
# _corridor_clear now skips the fruit's OWN parent primary (ownership-aware) so a fruit isn't
# walled by the branch it hangs from; occlusion comes only from OTHER primaries + trunk.
# primary fan half-width (spread) = 70 deg (+/-70 => 140 deg front cone)
FEEDERS_PER_PRIMARY_RANGE = (1, 2)        # multiple feeders per primary (main orange-count lever)
# REACH GATE REMOVED (Option B): fruit spawns on ALL front branches (real occlusion), not
# just the reachable one. Instead: REACH_PROXY=0.85 -> _spawn_cluster retries until >=1 orange
# is within reach, so episodes stay clearable (~76% of trees qualify at 0.72-0.82).
REACH_PROXY             = 0.85
# primary fan half-width (spread) = 65 deg  (+/-65 => 120 deg FRONT cone; NARROWED from 90 so
#   2-3 branches bear reachable fruit instead of spraying to the unreachable sides)
PRIMARY_LENGTH_RANGE    = (0.38, 0.55)
PRIMARY_RADIUS          = 0.020
PRIMARY_TILT_RANGE_DEG  = (50.0, 72.0)    # from vertical, fans toward robot (-y)
FEEDER_ATTACH_FRAC_RANGE= (0.6, 1.0)
FEEDER_LENGTH_RANGE     = (0.10, 0.18)    # SHORT twigs (<< primary length)
FEEDER_RADIUS           = 0.008
FEEDER_EXTRA_DROOP_DEG  = (30.0, 50.0)
FRUIT_SUBCLUSTER_RADIUS = 0.09            # de-graped
FRUIT_PER_FEEDER_RANGE  = (2, 3)
# in _spawn_cluster: MAX_TREE_ATTEMPTS = 8; retries if 0 oranges OR 0 within REACH_PROXY
# in _spawn_feeder_fruit: fruit min-spacing 0.10; first fruit at tip (offset 0)
# _corridor_clear: TRUNK + PRIMARY branches (restored -- the occlusion signal); NOT feeders/oranges
# in cluster_foliage_env: WRIST_RADIUS = 0.03
```

Env interface (unchanged): `N_POSES = 12`, action space 13 (12 = skip), obs 22-dim.
Abandonment: per-orange after 6 consecutive failures OR zero legal poses;
per-episode `max_steps = 60`. **No per-orange or per-tree time limit.**

## 7. Offline analysis method (reusable)

Geometry decisions were grounded in numpy simulations (in the session scratchpad,
recreate as needed), NOT blind guesses:
- Replicate the exact placement math (`_place_primary_branch` /
  `_place_feeder_branch`), sample thousands of trees, and measure where feeder
  tips land vs. the reach envelope.
- Crucially, **model the robot-column seg-seg distance check** — earlier sims
  that omitted it over-predicted yield.
- Metrics that mattered: **feeder-placement success rate** (⇒ whether oranges
  exist), **fraction of fruit inside ~0.85 m reach**, primary insertion height,
  fruit z / horizontal distance.

## 8. How to build & test

```bash
# after any launch-file change, RELAUNCH Gazebo (+ MoveIt):
#   ros2 launch orange_rl ur5e_gazebo.launch.py
#   ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true
cd ~/agri_ws && colcon build --packages-select orange_rl   # installed copy is what runs
python3 ~/agri_ws/src/orange_rl/orange_rl/sanity_full_tree.py
```

**What good output looks like now:** tall trunk with a low canopy; per-episode
**orange count ≥ 1** essentially always (retry-on-zero); **no** trunk-churn /
floating leftovers between episodes; **feasible poses > 0**; `oranges cleared`
climbing (sanity uses random actions, so it won't clear everything).

## 9. Open items / pending

- **Pending validation:** confirm the §5 package produces reachable, pickable
  oranges in a live run (was the next step when this doc was written).
- **`plot_masking_ladder.py` has an IndentationError (~line 86)** — broken,
  unrelated to the env; fix before use.
- Orange counts may still run on the low side (~2-4). If denser clusters are
  wanted, bump `FRUIT_PER_FEEDER_RANGE` and/or `N_PRIMARY_RANGE` (watch density
  vs. corridor).
- `/get_model_list` not available (world-plugin issue) — verified teardown fast
  path + startup auto-sweep are off; unique names cover correctness.
- Real DQN training target: ≥ ~3000 timesteps (per-step MoveIt planning dominates
  wall-clock; ~3 days). Reset-time cost of the teardown/retries is amortized over
  many steps and is not the bottleneck.

## 10. Working-style notes

- User prefers to **confirm edits before they're finalized**, and wants **offline
  sim/analysis behind geometry changes**, not blind parameter guesses.
- Thesis phase: optimize for a **working, trainable env** over methodological
  purity.
```
