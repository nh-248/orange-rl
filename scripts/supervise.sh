#!/usr/bin/env bash
# supervise.sh -- run a long Gazebo/MoveIt job unattended, restarting the simulator when it
# freezes (2026-10-20). Starts Gazebo (gui:=false) and MoveIt, waits until both are ready, runs
# the job, and if the job exits with an error (e.g. GazeboLinkLost from the env's guard) or
# prints nothing for STALL_MIN minutes, kills everything, restarts the simulator and runs the
# SAME command again. Training and evaluation resume from their checkpoints / saved results.
# Stops when the job exits with 0, or after MAX_RESTARTS restarts.
#
#   scripts/supervise.sh <run-name> <command ...>
#   e.g.  scripts/supervise.sh train_v7 python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_experiments.py --steps 2500
#
# Logs: ~/agri_ws/experiment_results/env<ENV_REVISION>/supervise/<run-name>/  (R60)
#   job.log (the job's output, all attempts appended), gazebo_<n>.log, moveit_<n>.log,
#   supervisor.log (what the supervisor did and when).
# Env overrides: MAX_RESTARTS (default 6), STALL_MIN (default 30), READY_TIMEOUT_S (180),
#   SUPERVISE_GUI=1 (Gazebo window) and SUPERVISE_RVIZ=1 (MoveIt's RViz) to WATCH a run: both are
#   started with the simulator and restarted with it (default off: headless, lighter on RAM),
#   SUPERVISE_DRY=1 (offline test mode: fake simulator, see offline_checks/check_supervise.sh).

set -u
NAME="${1:?run name}"; shift
export SUPERVISE_RUN="$NAME"                # run name for the option log folder (option_logger.py)
[ $# -ge 1 ] || { echo "usage: $0 <run-name> <command ...>"; exit 2; }
MAX_RESTARTS="${MAX_RESTARTS:-6}"
STALL_MIN="${STALL_MIN:-30}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-180}"
STALL_S="${STALL_S:-$((STALL_MIN * 60))}"   # seconds of silence = stall
POLL_S="${POLL_S:-30}"
export PYTHONUNBUFFERED=1                    # the job's prints reach job.log at once
DRY="${SUPERVISE_DRY:-0}"
GUI=$([ "${SUPERVISE_GUI:-0}" = "1" ] && echo true || echo false)    # watch in the Gazebo window
RVIZ=$([ "${SUPERVISE_RVIZ:-0}" = "1" ] && echo true || echo false)  # watch in MoveIt's RViz
if [ "$DRY" != "1" ]; then
  # the same environment as an interactive terminal (ROS, workspace, loopback DDS)
  set +u
  source /opt/ros/iron/setup.bash
  source "$HOME/agri_ws/install/setup.bash"
  set -u
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  export CYCLONEDDS_URI="file://$HOME/cyclonedds_lo.xml"
  unset ROS_LOCALHOST_ONLY
fi
# R60: logs go to the results folder of the CURRENT environment revision (orange_rl/paths.py),
# experiment_results/env<ENV_REVISION>/supervise/<run-name>/ (flat folder if it cannot be read)
RESULTS_ROOT="$(python3 -m orange_rl.paths 2>/dev/null)"
LOGDIR="${SUPERVISE_LOGDIR:-${RESULTS_ROOT:-$HOME/agri_ws/experiment_results}/supervise/$NAME}"
mkdir -p "$LOGDIR"
SUP="$LOGDIR/supervisor.log"; JOB="$LOGDIR/job.log"
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$SUP"; }

kill_sim() {
  if [ "$DRY" = "1" ]; then return; fi
  pkill -9 -f gzserver; pkill -9 -f gzclient; pkill -9 -f move_group; pkill -9 -f rviz2
  pkill -9 -f "ros2 launch orange_rl ur5e_gazebo"; pkill -9 -f "ros2 launch ur_moveit_config"
  pkill -9 -f robot_state_publisher; pkill -9 -f "ros2_control_node|spawner"
  ros2 daemon stop >/dev/null 2>&1
  sleep 5
}

start_sim() {   # $1 = attempt number; returns 0 when Gazebo and MoveIt are both ready
  local n="$1" t
  if [ "$DRY" = "1" ]; then log "[dry] simulator started (attempt $n)"; return 0; fi
  ros2 launch orange_rl ur5e_gazebo.launch.py gui:=$GUI > "$LOGDIR/gazebo_$n.log" 2>&1 &
  t=0
  until ros2 control list_controllers 2>/dev/null | grep -q "joint_trajectory_controller.*active" \
        && ros2 service list 2>/dev/null | grep -q spawn_entity; do
    sleep 5; t=$((t + 5))
    [ $t -ge "$READY_TIMEOUT_S" ] && { log "Gazebo not ready after ${t}s"; return 1; }
  done
  log "Gazebo ready (${t}s)"
  ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true \
       launch_servo:=false launch_rviz:=$RVIZ > "$LOGDIR/moveit_$n.log" 2>&1 &
  t=0
  until grep -q "You can start planning now" "$LOGDIR/moveit_$n.log" 2>/dev/null; do
    sleep 5; t=$((t + 5))
    [ $t -ge "$READY_TIMEOUT_S" ] && { log "MoveIt not ready after ${t}s"; return 1; }
  done
  log "MoveIt ready (${t}s)"
  sleep 5
  return 0
}

run_job() {     # runs the job; returns its exit code, or 124 if it went silent (stall)
  local pid rc last now
  ( "$@" ) >> "$JOB" 2>&1 &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    sleep "$POLL_S"
    last=$(stat -c %Y "$JOB" 2>/dev/null || echo 0); now=$(date +%s)
    if [ $((now - last)) -ge "$STALL_S" ]; then
      log "job silent for >= ${STALL_S} s -> treating as a stall"
      pkill -9 -P "$pid" 2>/dev/null; kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
      return 124
    fi
  done
  wait "$pid"; rc=$?
  return $rc
}

trap 'log "supervisor interrupted"; kill_sim; exit 130' INT TERM
log "=== supervise '$NAME': $* (max restarts $MAX_RESTARTS, stall after ${STALL_MIN} min, gui $GUI, rviz $RVIZ) ==="
attempt=0
while :; do
  attempt=$((attempt + 1))
  kill_sim
  if ! start_sim "$attempt"; then
    log "simulator failed to start (attempt $attempt)"
  else
    echo "===== [supervise] attempt $attempt started $(date '+%Y-%m-%d %H:%M:%S') =====" >> "$JOB"
    run_job "$@"; rc=$?
    if [ $rc -eq 0 ]; then
      log "job finished successfully (attempt $attempt)"
      kill_sim; exit 0
    fi
    reason=$([ $rc -eq 124 ] && echo "stall (no output)" || echo "exit code $rc")
    tail -n 3 "$JOB" | sed 's/^/    | /' >> "$SUP"
    log "job stopped: $reason (attempt $attempt)"
  fi
  if [ "$attempt" -gt "$MAX_RESTARTS" ]; then
    log "giving up after $MAX_RESTARTS restarts"; kill_sim; exit 1
  fi
  log "restarting the simulator and resuming the job"
  sleep "${RESTART_PAUSE_S:-10}"
done
