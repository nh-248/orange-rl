# Current pipeline (environment revision 6-R59) — which code and which results belong to it

Written 2026-11-07 (ledger R60). It is kept current with every change to the environment revision.

## Results: one folder per environment definition
- **Everything the current pipeline writes goes to `~/agri_ws/experiment_results/env6-R59/`:** models, checkpoints, evaluations, census caches, demonstrations, option logs, supervisor logs and TensorBoard.
  - The folder name is `ENV_REVISION` (`orange_rl/env_revision.py`); see `orange_rl/paths.py`.
  - `MANIFEST.md` in it records when it was started and at which code commit. `RUNS.log` has one line per run (time, script, arguments, commit).
- **Everything older stays in the flat `~/agri_ws/experiment_results/`:** env-v1 … env-v5, the NILES paper, and the invalid first env-v6 run (`*_INVALID_minsep`). The current scripts never read or write there; the only exception is `run_fulltree_diagnostic.py --legacy`, which reproduces v3.
- **A change to the environment definition means bumping `ENV_REVISION` before any run.** The next run then starts a new, empty folder. Every reused file also carries the revision (`orange_rl/provenance.py`), and a file of another revision is refused unless `--cross-version`.
- **Code:** git tag `env6-R59` marks the commit from which these results are produced.

## The 23 modules of the current pipeline (import closure of its runners)

| role | modules |
|---|---|
| runners | `run_fulltree_diagnostic.py` (pose selector v4: L0/L1, RQ1), `run_hier_eval_only.py` (rules, learned, throughput; V1–V8), `run_hier_experiments.py` (demos, training) |
| analysis | `throughput.py`, `throughput_compare.py`, `extend_check.py`, `option_logger.py` |
| environment (class chain) | `cluster_orange_approach_env.py` → `cluster_foliage_env.py` → `cluster_full_tree_env.py` → `cluster_full_tree_seqbias_env.py` → `cluster_full_tree_hier_env.py` → `cluster_full_tree_perception_env.py`; plus `vision_model.py`, `gripper_model.py` |
| learning | `masked_dqn.py`, `set_policy.py`, `imitation.py`, `training_callbacks.py` |
| bookkeeping | `env_revision.py`, `provenance.py`, `paths.py`, `count_tree_fallbacks.py` |
| supervision | `scripts/supervise.sh` |

Offline checks: `offline_checks/check_*.py`. All must pass before any run.

## Not part of the current pipeline (41 modules)
- **Standalone tools, still usable:**
  - `planner_benchmark.py`, `plot_planner_benchmark.py`, `ompl_comparison.py` (planner study);
  - `view_perception_scene.py`, `measure_wood_margin.py`, `measure_tau.py`, `diag_trees.py`, `test_moveit_motion.py`;
  - `backup_results.py` (archives `experiment_results/`).
- **Paper-era and earlier environments (kept as the record, not used):**
  - **Runners and trainers:** `ablation_*`, `baseline_*`, `evaluate_dqn.py`, `run_experiments.py`, `run_foliage*.py`, `run_obstacle_experiments.py`, `run_seqbias_experiments.py`, `run_fulltree_seqbias_experiments.py`, `train_*.py`.
  - **Envs:** `obstacle_approach_env.py`, `orange_approach_env.py`, `cluster_obstacle_env.py`, `cluster_sequencing_env.py`, `cluster_foliage_seqbias_env.py`, `cluster_full_tree_vis_env.py`.
  - **Sanity and analysis scripts:** `sanity_*.py`, `analyze_eval_v4.py`, `analyze_rules_v5.py`, `plot_*` (training curves), `show_results.py`.
