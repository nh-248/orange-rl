# orange_rl/legacy — code whose results are obsolete

Moved here on 2026-11-07 (user decision: move the old scripts "if they yielded obsolete results"; ledger R62). Each file was moved with `git mv`, so its history is kept (`git log --follow`). The code is unchanged except for two things:
- imports between these files now read `orange_rl.legacy.<module>`;
- each file starts with the guard below.

**Guard.** Every file here first imports `orange_rl.legacy`, which refuses to run unless `ORANGE_RL_ALLOW_LEGACY=1` is set. The reason: several of these scripts use today's environment classes, but they write into the flat `experiment_results/` folder that holds the old record. Run by accident, they would put current-environment data among the old results.

Their results stay where they were, in the flat `~/agri_ws/experiment_results/` (see `README_FOLDERS.md` there). The current pipeline is listed in `docs/PIPELINE.md`. Nothing in it imports this folder; `offline_checks/check_legacy.py` checks that.

| group | files | results it produced (all superseded) |
|---|---|---|
| first environment: single orange, then obstacles | `orange_approach_env`, `obstacle_approach_env`, `train_dqn`, `train_masked_obstacle`, `train_unmasked_obstacle`, `evaluate_dqn`, `baseline_random`, `baseline_fixed_heuristic`, `ablation_a_no_masking`, `ablation_b_no_heuristics`, `test_moveit_motion` | early approach-pose DQN studies |
| NILES paper: clusters, obstacles, foliage | `cluster_obstacle_env`, `cluster_foliage_seqbias_env`, `run_experiments`, `run_obstacle_experiments`, `run_foliage_experiments`, `run_foliage_1branch`, `run_seqbias_experiments`, `sanity_cluster`, `sanity_cluster2`, `sanity_obstacle`, `sanity_foliage`, `sanity_seqbias`, `show_results`, `plot_seqbias_training_curves`, `backup_results` | the submitted NILES2026 paper |
| first full-tree and hierarchical drafts | `cluster_sequencing_env` (first cluster-level sequencer), `cluster_full_tree_vis_env`, `run_fulltree_seqbias_experiments`, `sanity_full_tree`, `plot_fulltree_training_curves`, `plot_fulltree_clearance_vs_lambda` | flat full-tree DQN; draft camera environment, replaced by `cluster_full_tree_perception_env` |
| analysis of earlier environment versions | `analyze_eval_v4`, `analyze_rules_v5` | env-v4 / env-v5 evaluations |
| planner harness | `ompl_comparison` | fixed-pose OMPL comparison, replaced by `planner_benchmark` |

**What stayed in `orange_rl/`.**
- The current pipeline (23 modules). This includes `cluster_orange_approach_env`, `cluster_foliage_env` and `cluster_full_tree_seqbias_env`: they are base classes of the current environment, so they are current code, even though they started out in the paper era.
- Six standalone tools that run on the current environment: `planner_benchmark`, `plot_planner_benchmark`, `view_perception_scene`, `measure_wood_margin`, `measure_tau`, `diag_trees`.
