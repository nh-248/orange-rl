# orange_rl — Scripts Overview

Inventory of every `.py` in `src/orange_rl/orange_rl/`, grouped by role, with what
each **defines** (a class you import) or **executes** (a script you run). Generated
2026-08-20 from each file's own module docstring.

---

## 1. Environments (Gym `Env` classes you import, not run directly)

The cluster line forms one inheritance chain — each subclass changes ONE thing and
inherits the rest:

```
gym.Env
 └─ OrangeApproachEnv .................... single-orange approach (original)
     └─ ObstacleOrangeApproachEnv ........ + one random cylindrical obstacle
 └─ ClusterOrangeApproachEnv ............. MDP: one episode = a CLUSTER of N oranges
     ├─ ClusterObstacleEnv ............... + a branch obstacle
     └─ ClusterFoliageEnv ................ 2 shared feeder branches, 22-dim obs, corridor mask
         ├─ ClusterFoliageSeqBiasEnv ..... + occlusion-biased sequencing (λ knob)   [Phase 2a]
         └─ ClusterFullTreeEnv ........... botanical tree: trunk→primaries→feeders→fruit  ★ CURRENT
             └─ ClusterFullTreeSeqBiasEnv  + occlusion-biased sequencing (λ knob)   ★ CURRENT λ-study
```

| file | defines | what it is |
|---|---|---|
| `orange_approach_env.py` | `OrangeApproachEnv` | Original single-orange reach env (base of everything). No docstring. |
| `obstacle_approach_env.py` | `ObstacleOrangeApproachEnv` | Adds a randomized cylindrical obstacle blocking one of four approach azimuths each episode — tests masking under real collision risk. |
| `cluster_orange_approach_env.py` | `ClusterOrangeApproachEnv` | The MDP core: one episode = a cluster of N oranges; success is non-terminal (clear the whole cluster). Seeded IK, nearest-target selection, IK-aware masking. **Base of the cluster line.** |
| `cluster_obstacle_env.py` | `ClusterObstacleEnv` | Cluster env + a branch obstacle. Inherits all cluster MDP logic. |
| `cluster_foliage_env.py` | `ClusterFoliageEnv` | Realistic foliage: 2 shared feeder branches over the cluster, 22-dim observation, corridor-aware masking, ground plane. |
| `cluster_foliage_seqbias_env.py` | `ClusterFoliageSeqBiasEnv` | Foliage env + occlusion-aware target sequencing as a hand-weighted bias (`occlusion_lambda`). Phase 2a heuristic. |
| `cluster_full_tree_env.py` | `ClusterFullTreeEnv` | ★ The botanically-structured full tree (trunk → 2-3 primaries → feeders → fruit). The env under active development. |
| `cluster_full_tree_seqbias_env.py` | `ClusterFullTreeSeqBiasEnv` | ★ Full-tree + occlusion-biased sequencing (`occlusion_lambda`); occlusion proxy = distance to trunk+primaries. The env the current λ-sweep trains in. |
| `cluster_sequencing_env.py` | (a "high-level SEQUENCING env for the hierarchical harvester") | An earlier/separate high-level sequencing env — **relevant to the planned hierarchical-DQN layer 1**; review before building that. |

## 2. Sanity checks (run to VALIDATE an env before training)

Each steps its env with masked-random actions (no learning) and prints per-episode
diagnostics. Run these before committing a long training run.

| file | validates |
|---|---|
| `sanity_cluster.py` | `ClusterOrangeApproachEnv` (spawn/cluster/TF sanity). |
| `sanity_cluster2.py` | `ClusterOrangeApproachEnv` after the resolved-flag fix (random legal actions). |
| `sanity_obstacle.py` | `ClusterObstacleEnv`. |
| `sanity_foliage.py` | `ClusterFoliageEnv`. |
| `sanity_seqbias.py` | the seqbias env (⚠️ its docstring is a stale copy of `sanity_foliage.py`). |
| `sanity_full_tree.py` | ★ `ClusterFullTreeEnv` — the one we've been using; now prints overall + reachable clearance. |

## 3. Training / experiment runners (the scripts that actually train)

| file | runs |
|---|---|
| `train_dqn.py` | Trains a DQN on `OrangeApproachEnv` (single-orange). |
| `train_masked_obstacle.py` | MaskedDQN in the obstacle env (masking ablation, masked arm). |
| `train_unmasked_obstacle.py` | Plain DQN in the obstacle env (masking ablation, unmasked arm). |
| `run_experiments.py` | The main multi-cell harness (gamma sweep etc.), priority-ordered, resume-on-restart. Writes `results.json`. |
| `run_obstacle_experiments.py` | Obstacle experiment across 5 seeds (separate results file). |
| `run_foliage_experiments.py` | Full foliage experiment → `results_foliage_run2.csv`. |
| `run_foliage_1branch.py` | Foliage 1-branch variant → `results_foliage_1branch.csv` (⚠️ docstring is a stale copy of `run_foliage_experiments.py`). |
| `run_seqbias_experiments.py` | Foliage λ-sweep (Phase 2a): `occlusion_lambda` × seeds, gamma fixed. → `results_seqbias*`. |
| `run_fulltree_seqbias_experiments.py` | ★ **The current run.** Full-tree λ-sweep (`--smoke`/`--quick`), fixed eval seeds, overall+reachable clearance. → `results_fulltree_seqbias*`. |

## 4. Baselines & ablations (comparison policies)

| file | is |
|---|---|
| `baseline_random.py` | Random-policy baseline (success rate / reward / ep length). |
| `baseline_fixed_heuristic.py` | No-learning baseline: always action 10 (the pose the trained DQN preferred). |
| `ablation_a_no_masking.py` | Standard DQN (no masking) vs MaskedDQN. |
| `ablation_b_no_heuristics.py` | MaskedDQN with random Cartesian poses vs the structured 3-ring geometric action space. |

## 5. Evaluation, results & utilities

| file | does |
|---|---|
| `masked_dqn.py` | Defines `MaskedDQN` (SB3 `DQN` subclass with training-time action masking). No docstring; imported by every runner. |
| `evaluate_dqn.py` | Evaluates a trained DQN for 50 episodes (metrics comparable to `baseline_random.py`). |
| `show_results.py` | Prints `results.json` as a clean comparison table; safe to run while a sweep is going. |
| `plot_seqbias_training_curves.py` | Reads the seqbias TensorBoard logs → aggregated training-curve figure (mean ± std across seeds per λ). |
| `plot_masking_ladder.py` | Plotting utility — ⚠️ **currently has a syntax error (IndentationError ~line 86); broken until fixed.** |
| `backup_results.py` | Archives all experiment results into a timestamped folder. |
| `test_moveit_motion.py` | Sends a single pose goal to MoveIt2 — the pattern the envs use in `_execute_approach`. |
| `ompl_comparison.py` | Benchmarks OMPL planners (RRTConnect, RRTstar, LBKPIECE, TRRT, PRM) — planning time, path length, success. |
| `__init__.py` | Package marker (empty). |

---

### Notes / cleanups worth doing
- `sanity_seqbias.py` and `run_foliage_1branch.py` carry **copy-pasted docstrings** from other files — harmless, but update them so the headers match what the files actually do.
- `plot_masking_ladder.py` is **broken** (syntax error) — fix or remove.
- `cluster_sequencing_env.py` is the existing **high-level sequencing** env — check it before building the hierarchical-DQN layer 1, in case it already scaffolds what you need.
