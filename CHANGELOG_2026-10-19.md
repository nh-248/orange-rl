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
