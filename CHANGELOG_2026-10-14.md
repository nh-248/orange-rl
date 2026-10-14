# Changelog 2026-10-14: DDS stalls fixed; Gazebo link guard

## What was stalling the runs

Two stalls the same day, both at the moment the Wi-Fi interface (wlo1) changed:
- 13:22: an automatic Wi-Fi reconnect stopped HL seed 1 at decision 2,385;
- 15:12: a switch to the "EUE 1" network stopped the seed-0 evaluation.

CycloneDDS was still affected by interface changes with `ROS_LOCALHOST_ONLY=1`. Processes kept running but could no longer reach each other ("ddsi_udp_conn_write ... failed", then "spawn_entity service unavailable").

## Fixes

- **DDS pinned to loopback (outside the repo).**
  - New file `~/cyclonedds_lo.xml`: interface `lo`, multicast off, peer 127.0.0.1, up to 100 participants.
  - `~/.bashrc`: `CYCLONEDDS_URI` now points to that file, replacing the two `ROS_LOCALHOST_ONLY=1` lines. Backup: `~/.bashrc.bak_2026-10-14`.
  - Verified: the seed-0 evaluation kept running through six Wi-Fi drops between 16:20 and 16:26.
- **Gazebo link guard** (`ClusterOrangeApproachEnv`, used by every spawn in the env chain).
  - *Patience:* each spawn waits up to `SPAWN_WAIT_S = 30` s for the service and `SPAWN_REPLY_S = 15` s for the reply (both were 5 s). A healthy Gazebo answers immediately, so normal runs lose no time.
  - *Guard:* `SPAWN_LOST_AFTER = 3` failures in a row, with no reply in between, raise `GazeboLinkLost`. Any reply resets the count, including a rejection.
  - *Effect:* the exception leaves `model.learn()` / the evaluation before the next checkpoint. Broken episodes are never trained on or saved, and rerunning the same command resumes from the last checkpoint or the saved per-arm and per-model results.
  - *Why it was needed:* after the 13:22 stall the trainer limped on at about 20 decisions per 40 minutes. A stall lasting a few hours overnight would have written broken episodes into the next 500-step checkpoint.
- **Evaluation: learned-model results are saved per finished model** (`run_hier_eval_only.py`). Each result is keyed by the model file's name and modification time, so a rerun after a stall keeps finished models.

## Data affected by the stalls

- **HL seed 0:** trained without a stall; clean.
- **HL seed 1:**
  - The TensorBoard point at decision 2,405 (14:00) spans the stall. Its failed-option share was 25%, against 0–9% before it. Discard that point.
  - Resuming from checkpoint 2,000 logs decisions 2,000–2,405 a second time into `tb_hier_v5/seed1_1`. When exporting thesis figures, keep the latest value at each step.
  - The checkpoint itself was saved at 11:47, before the stall, and is clean.
- **Census cache:** `census_cache_eval.json` was rewritten at 15:12. All 30 trees still match the rules run (same fruit count; every reachable fruit still has an IK solution).

**Checks:**
- `check_gazebo_guard.py` 13/13 (new);
- `check_tree_fallback` 12, `check_perception_env` 30, `check_deposit_seed` 7, `check_scene_purge` 7, `check_census_cache` 9;
- `check_hier_baselines` 24.
