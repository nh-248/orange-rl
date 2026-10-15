# Changelog 2026-10-15: Gazebo wedge during v6r seed 0; guard extended

## What happened overnight

- **Normal phase:** v6r seed 0 (started 2026-10-14 18:18) trained normally until about 00:30, at decision 1,570.
- **The stall:** Gazebo's spawn service then kept answering, but the simulation stopped creating entities. Every spawn came back rejected with "Entity pushed to spawn queue, but spawn service timed out waiting for entity to appear".
- **Not Wi-Fi:** the stall began about 1.5 h before the 02:03 Wi-Fi drop. It matches the Gazebo wedge seen before on long runs.
- **Why the guard missed it:** the guard treated any reply as proof the link worked, so the trainer limped on. It logged one episode at 02:39 and then one every ~2 h 20 min (decisions 1,581, 1,585, 1,589, 1,593), with every option failing, until it was stopped at about 10:45.

## Data

- **Clean:** the checkpoint, the best model and snapshot 1,500 were written at 00:16; snapshots 500 and 1,000 earlier. All are from before the stall.
- **TensorBoard `tb_hier_v6r/seed0_1`:** the points at decisions 1,581–1,593 are junk (ep_time 0.5 s, failed options 75–100%) and must be dropped. After the resume from 1,500, decisions 1,500–1,593 are logged twice; keep the latest value per step when exporting.

## Fix

- **What changed:** `ClusterOrangeApproachEnv._spawn_reply` now counts a reply whose message says Gazebo timed out toward the guard, as well as no reply at all. Three in a row raise `GazeboLinkLost`, so the run stops within a minute or two of a wedge.
- **Unchanged:** genuine rejections (for example "already exists") still reset the count.
- **Checks:** `check_gazebo_guard.py` 16/16; `check_tree_fallback` 12; `check_perception_env` 30.
