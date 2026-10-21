# Changelog 2026-10-21

- **v7i seed 0 COMPLETE** (env-v4, imitation + DQfD):
  - finished 2026-10-20 21:30, 2,500 decisions; snapshots every 250 (step 0 = pretrained) plus best and final models; `results_hier_v7i.csv` row written;
  - real training time: 08:33–about 12:25 (to the freeze; checkpoint 750 at 11:33), then 14:39–21:30, about 10.8 h (the CSV's 24,594 s counts only the part after the resume);
  - training-tree clearance by blocks of 500 decisions: 0.84 / 0.86 / 0.84 / 0.85 / 0.87; failed options 4–7%; demonstrations in each batch fell from 0.71 to 0.27.
- **v7i seed 1 started on its own** at 21:31 (the run had no `--seeds`):
  - pretraining agreement 0.40 → 0.985;
  - checkpoint and snapshot at decision 750 (00:28), then a Gazebo freeze stopped it ("no reply within 15 s", guard).
  - **It is an env-v4 run:** finish it in env-v4 (before env-v5) or discard it; do not resume it after RETREAT_DIST is switched on.
- **Next:** from-scratch v7 seed 0 under `scripts/supervise.sh` (first live run of the supervisor).
