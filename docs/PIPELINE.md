# Current pipeline (environment revision 6-R59) — which code and which results belong to it

Written 2026-11-07 (ledger R60). It is kept current with every change to the environment revision.

## Results: one folder per environment definition
- **Everything the current pipeline writes goes to `~/agri_ws/experiment_results/env6-R88/` (env<ENV_REVISION>/; from 2026-11-16, revision 6-R88, ledger R88). `env6-R79/` and `env6-R85/` hold the intermediate revisions' smokes and geometry. `env6-R61/` holds the previous revision's results (R61–R78), `env6-R59/` only the two pose-selector smoke runs of 2026-11-07:** models, checkpoints, evaluations, census caches, demonstrations, option logs, supervisor logs and TensorBoard.
  - The folder name is `ENV_REVISION` (`orange_rl/env_revision.py`); see `orange_rl/paths.py`.
  - `MANIFEST.md` in it records when it was started and at which code commit. `RUNS.log` has one line per run (time, script, arguments, commit).
- **Everything older stays in the flat `~/agri_ws/experiment_results/`:** env-v1 … env-v5, the NILES paper, and the invalid first env-v6 run (`*_INVALID_minsep`). The current scripts never read or write there; the only exception is `run_fulltree_diagnostic.py --legacy`, which reproduces v3.
- **A change to the environment definition means bumping `ENV_REVISION` before any run.** The next run then starts a new, empty folder. Every reused file also carries the revision (`orange_rl/provenance.py`), and a file of another revision is refused unless `--cross-version`.
- **Code:** git tag `env6-R88` marks the commit from which the current results are produced (`env6-R85`, `env6-R79`, `env6-R61`, `env6-R59` the previous revisions).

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

## Not part of the current pipeline
- **Six standalone tools that run on the current environment** (in `orange_rl/`):
  - `planner_benchmark.py` and `plot_planner_benchmark.py`, the planner study. By default they write to, and read from, the current revision's results folder (R62).
  - `view_perception_scene.py`, `measure_wood_margin.py`, `measure_tau.py`, `diag_trees.py`.
  - `measure_net_floor.py` (2026-11-13): the catch-net study, i.e. what a net under the canopy costs in reachability, and how low the planned arm motions go (R73, run queue #9a).
  - Offline analyses on saved records: `rescore_leaving.py` (every leaving rule, including `slower`, R75) and `switching_analysis.py` (adaptive policy by first-look difficulty, camera knowledge only).
- **Code whose results are obsolete (35 modules), in `orange_rl/legacy/`** (R62; list and reasons in `orange_rl/legacy/README.md`):
  - first-environment and obstacle studies;
  - the NILES paper runners and environments;
  - the first full-tree and hierarchical drafts;
  - analysis of env-v4/v5;
  - the old OMPL harness.

  Nothing current imports them (`offline_checks/check_legacy.py`). Each refuses to run unless `ORANGE_RL_ALLOW_LEGACY=1` is set, because several use today's environment classes but write into the flat folder of the old record.
