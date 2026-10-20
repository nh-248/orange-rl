# Changelog 2026-10-20

- **Rules in the final environment (env-v4):** results ledger R24, the baseline for every v7 comparison. Nearest-first 78.8%; the margin removed the contact artefact except under random; the 214 s budget stays.
- **Demonstrations:** 821 nearest-first decisions on 150 training trees (`demos_nearest_v7.npz`).
- **v7i (imitation + DQfD) training started at 08:33:**
  - pretraining agreement with nearest-first went from 0.25 to 0.996;
  - a Gazebo freeze at about 12:25 was caught by the guard; the run resumed from decision 750 at 14:39.
- **R25:** the remaining start-state collisions are mostly the gripper vs a NEIGHBOURING fruit (72/90) and the gripper inside the scaffold margin (13/90).
- **Post-grasp retreat, implemented and tested, OFF by default** (`RETREAT_DIST = 0`):
  - After a pick, `_post_grasp_retreat()` backs the gripper straight out along the last approach line (`_last_approach_quat`) with a Cartesian move without collision checking, then the carry is planned. A failed retreat still lets the carry run. The retreat time is charged (`retreat_s`) and counted (`retreat_ok` / `retreat_failed`).
  - `_cartesian_move(..., avoid_collisions=True)` records `_last_cart_path`; the perception env checks retreat + carry paths for contacts.
  - Planned value 0.06 m as env-v5 (with EVAL_VERSION 5), switched on only after v7i and v7 have both trained in env-v4.
- **Checks:** `check_retreat.py` 9/9 (new); `check_perception_env` 30, `check_deposit_seed` 7, `check_wood_margin` 7, `check_exec_retry` 9, `check_tree_fallback` 12, `check_closest_ik` 19.

## Addendum 1: unattended runs (user approved)

- **`scripts/supervise.sh <run-name> <command ...>`:**
  - Starts Gazebo (gui:=false) and MoveIt, waits until both are ready (controller active + spawn service; "You can start planning now"), then runs the job.
  - If the job exits with an error (for example `GazeboLinkLost` from the env guard), or prints nothing for 30 min (`STALL_MIN`), it kills everything, restarts the simulator and runs the SAME command again; training and evaluation resume from their checkpoints and saved results.
  - It stops on exit 0, or after 6 restarts (`MAX_RESTARTS`).
  - It sets up the same environment as a terminal: ROS, the workspace, loopback DDS, unbuffered Python output.
  - Logs go to `experiment_results/supervise/<run-name>/`: `job.log`, `supervisor.log`, `gazebo_<n>.log`, `moveit_<n>.log`.
  - **Do not start it while another simulator run is going: it kills Gazebo/MoveIt on start.**
- **`run_hier_experiments.py --seeds 0`** (or `1,2`): train only those seeds. Without it, all three seeds run one after another. The evaluation follows the same option.
- **Checks:** `check_supervise.sh` 7/7 (new, dry mode with a fake simulator): restart after two failures then finish; stall killed after a silence and resumed; give up after MAX_RESTARTS; environment and readiness checks present.
