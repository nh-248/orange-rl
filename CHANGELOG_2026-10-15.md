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

## Addendum 1: global camera moved (user decision, R18)

- **New mount** in `vision_model.py`: (−0.57, −0.19, 0.07), tilt 35°, pan −30°, 16:9 colour view (69.4 × 42.5°). It sits on the ground 0.6 m from the base on the left-behind side, on a bracket with a fixed tilt and a fixed sideways angle, and never moves during operation.
- **Why:**

  | mount | detected (R18) | median distance to reachable fruit |
  |---|---|---|
  | old, about 1 m away | 74% | 1.25 m |
  | new, 0.6 m away | 76% | 1.02 m |
  | at the robot base (bracket height 7 cm) | 18–48% | — |

  At the base most of the reachable fruit fall outside the field of view.
- **The old mount is recorded** in the comments. The perception smoke run of 2026-10-14 used it.
- **Camera as a MoveIt obstacle:** `ClusterFullTreeEnv.CAMERA_IN_SCENE` / `_add_camera_to_scene()` adds the box `col_camera`, 0.12 × 0.12 × 0.09 m, from the floor up. It is on in the perception env and off in the full-knowledge env, so v5/v6r stay exactly as trained. It is 0.53 m from the arm at home and at the deposit pose, and at least 0.51 m from any wood or fruit on 100 sampled trees.
- **Real rig, to do:** in `oranges26/orange_detection_node.py`, set both streams to 848 × 480 and add the pan to the camera-to-base transform. Then read the real intrinsics and confirm the field of view.
- **Gazebo:** the camera box follows the constants and appears at the new pose on the next fresh Gazebo.
- **Checks:** `check_camera_mount.py` 9/9 (new); `check_vision_model` 30 (camera expectations updated); `check_perception_env` 30; `check_scene_purge` 7; `check_hier_baselines` 24.
- **Not built yet:** the user asked to wait until v6r seed 0 finishes.

## Addendum 2: evaluation options for v6r

- **`run_hier_eval_only.py --snapshots [--snapshot-steps 1500,2000,...]`** adds the training snapshots of every finished seed as rows (`s<seed>@<step>`).
- **`--also PREFIX[,PREFIX]`** adds the best and end-of-training models of other finished runs as rows (for example `v5b0`, `v5f0`). Their saved results are reused.
- **Paired differences:** the run now prints the paired per-tree difference from nearest-first within the budget for every learned row (95% bootstrap over trees, as in the results ledger).
- **Checks:** `check_eval_snapshots.py` 7/7 (new, end-to-end with stubs); `check_hier_baselines` 24 (one static expectation updated: three learned loops).
