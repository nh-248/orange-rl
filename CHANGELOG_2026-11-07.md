# Changelog 2026-11-07

- **Audit before the first env-v6 run** (user request; ledger R57; commit b5e0676). It covered the time discount, lower → upper feedback, update schedule and class hierarchy. Two fixes:
  - **`run_fulltree_diagnostic.AlignedLowLevel` (direct topology):** after the escape to park, the returned observation and next pose mask were the pre-move ones. They are now recomputed at park.
  - **`ClusterFullTreeHierEnv._ll_pose_mask_for`:** the forecast's mask used the old skip rule. Under v4 (`LL_FREE_SKIP`) drop is always legal, so the forecast is max(best pose, drop). The skip rule is now part of the forecast cache key.
- **Checks:** `check_lowlevel_v4.py` (+1), `check_ll_forecast.py` (+1). Suite passes (46). Install rebuilt and identical to src (nothing running).
