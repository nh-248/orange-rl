# Changelog 2026-10-19

- **v3 evaluation complete** (results ledger R22, supersedes R14/R17/R19):
  - nearest-first 80.0%; v6r best (decision 2,000) 80.5%, which ties nearest-first and beats v5 best by +4.5 (+1.4 to +7.6);
  - drift after decision 2,000;
  - robust to excluding the 5 flagged trees; the 214 s budget stays.
- **Early stopping (user decision):** checkpoints and snapshots every **250** decisions (`SAVE_FREQ`). Train to 2,500 and keep the snapshot that scores best on the validation trees; the final claims are made on the test trees.
- **`WOOD_MARGIN`** (`ClusterFullTreeEnv`, default 0 = unchanged): a clearance around trunk, scaffolds and laterals in MoveIt only (radius + m, length + 2m). Fruit, Gazebo and the env's own geometry are unchanged; the census cache signature gets `|wood<m>`. The value is still to be decided: the user prefers a minimal margin, 0.5–1 cm.
- **`orange_rl/measure_wood_margin.py`:** re-runs the census on each validation tree with margins 0 / 0.5 / 1 cm (same tree; MoveIt needed) and reports reachable fruit, IK-feasible poses and home-pose collisions. Output `wood_margin_study.json`.
- **Results ledger:** dated results index (measured date, environment version, use / obsolete).
- **Checks:** `check_wood_margin.py` 7/7 (new); `check_lateral_scene` 4, `check_camera_mount` 9, `check_scene_purge` 7, `check_snapshots` 5, `check_census_cache` 9.

## Addendum 1: DQfD phase 2 for the imitation variant (user approved)

- **`masked_dqn.SequencerDQfD`** (subclass of `SequencerDDQN`): during fine-tuning, every batch gets the masked Double-DQN TD loss on all samples. The demonstration samples in the batch (replay indices 0 .. n_demos-1, never overwritten because the memory is never full) also get DQfD's large-margin loss, summed over the batch and divided by the batch size, with the same margin (8.0) and weight (1.0) as pretraining. The loss is zero for the agent's own data, so its pull weakens as the agent's experience grows. Sampling is uniform (DQfD used prioritised replay).
- **Logging:** `train/demo_margin_loss`, `train/demo_fraction`.
- **Refactor:** `MaskedDQN._ddqn_target()` now holds the target computation, shared with `SequencerDQfD`; the result is unchanged (`check_learner_fixes` 3: max |target - hand-computed| = 0).
- **Trainer:** `--imitation` uses `SequencerDQfD` for fresh and resumed runs and sets `n_demos` / `demo_masks` / margin / weight after loading the demos; these survive save/load.
- **Offline evidence (synthetic env):** after 1,500 decisions of fine-tuning from the same pretrained network, agreement with nearest-first on unseen trees was DQfD 0.93–0.94 against plain DDQN 0.88–0.89.
- **Checks:** `check_dqfd_finetune.py` 7/7 (new); `check_learner_fixes` 5/5; `check_imitation` 15; `check_residual_prior` 11; `check_hier_baselines`, `check_eval_snapshots`, `check_snapshots`, `check_exec_retry` pass.

## Addendum 2: final environment (env-v4): 1 cm wood margin on (user decision)

- **Margin on:** `ClusterFullTreeEnv.WOOD_MARGIN = 0.01`. MoveIt keeps at least 1 cm from trunk, scaffolds and laterals. Cost per R23: about 1 of 194 reachable fruit and 3% of approach poses.
- **Evaluation v4:** `EVAL_VERSION = 4`, writing to `experiment_results/eval_v4/` with its own census cache (`census_cache_eval_v4.json`; signature `|lat2|wood0.01`). The low-level diagnostic's eval cache moved to v4 too. All v3 files are untouched.
- **Training v7** (`hier_v7*`) is defined as training in this final environment.
- **Literature:** DQfD read in full and added to `docs/LITERATURE_NOTES.md`, with a table of every difference from our imitation start.
- **Checks** (13 files, all pass): `check_wood_margin` (default now 1 cm), `check_lateral_scene` (version-agnostic), `check_eval_health`, `check_eval_snapshots`, `check_exec_retry`, `check_hier_baselines`, `check_census_cache`, `check_scene_purge`, `check_perception_env`, `check_tree_fallback`, `check_camera_mount`, `check_imitation`, `check_dqfd_finetune`.
