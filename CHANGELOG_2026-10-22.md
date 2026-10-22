# Changelog 2026-10-22

- **v7 (from scratch) seed 0 COMPLETE** (env-v4, 2,500 decisions), 2026-10-22 00:05, under `scripts/supervise.sh`. The supervisor's first live run: a Gazebo freeze at 19:10 was caught by the guard, the simulator was restarted and the job resumed within 30 s, and it finished on attempt 2.
- **Best-by-training-reward model = snapshot 2,500 for BOTH v7 and v7i** (byte-identical files): training reward was still rising at the end, unlike v5/v6r, which peaked at about 2,000.
- **Training-tree clearance by blocks of 500** (with exploration, not comparable to evaluation):

  | blocks of 500 decisions | 0 | 500 | 1,000 | 1,500 | 2,000 |
  |---|---|---|---|---|---|
  | v7i | 0.84 | 0.86 | 0.84 | 0.85 | 0.87 |
  | v7 | 0.84 | 0.83 | 0.83 | 0.85 | 0.85 |

  Training reward: v7i 36.5 → 41.2; v7 36.4 → 40.2.
- **Evaluation:** an end-of-training model with the SAME weights as the best model is skipped (`_same_weights`). Here the final models differ slightly (a few updates after the last snapshot), so both are evaluated.
