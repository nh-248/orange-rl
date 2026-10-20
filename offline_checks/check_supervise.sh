#!/usr/bin/env bash
# Offline check of scripts/supervise.sh in dry mode (fake simulator): a job that fails twice
# then succeeds is restarted and finishes; a job that goes silent is killed as a stall and
# restarted; a job that keeps failing is given up after MAX_RESTARTS; the job's output and
# the supervisor's actions are logged.
set -u
S=/home/eue/agri_ws/src/orange_rl/scripts/supervise.sh
T=$(mktemp -d); pass=0; fail=0
ok() { if eval "$2"; then echo "PASS  $1"; pass=$((pass+1)); else echo "FAIL  $1"; fail=$((fail+1)); fi; }
export SUPERVISE_DRY=1 POLL_S=1 RESTART_PAUSE_S=0

# 1. fails twice (like GazeboLinkLost), then succeeds -> resumed and finished
cnt=$T/c1; echo 0 > $cnt
job1="n=\$(cat $cnt); echo \$((n+1)) > $cnt; echo attempt \$n; [ \$n -ge 2 ]"
SUPERVISE_LOGDIR=$T/a MAX_RESTARTS=5 bash $S j1 bash -c "$job1" > /dev/null; rc=$?
ok "job failing twice then succeeding: restarted twice and finished (exit 0)" "[ $rc -eq 0 ] && [ \$(cat $cnt) -eq 3 ]"
ok "supervisor log records both stops and the success" \
   "[ \$(grep -c 'job stopped: exit code 1' $T/a/supervisor.log) -eq 2 ] && grep -q 'finished successfully (attempt 3)' $T/a/supervisor.log"
ok "the job's output from every attempt is appended to job.log" "[ \$(grep -c '^attempt' $T/a/job.log) -eq 3 ]"

# 2. goes silent (hang without exiting) -> killed as a stall, then succeeds on the next attempt
cnt2=$T/c2; echo 0 > $cnt2
job2="n=\$(cat $cnt2); echo \$((n+1)) > $cnt2; echo start; if [ \$n -eq 0 ]; then sleep 30; fi; echo done"
start=$(date +%s)
SUPERVISE_LOGDIR=$T/b STALL_S=3 bash $S j2 bash -c "$job2" > /dev/null; rc=$?
took=$(( $(date +%s) - start ))
ok "silent job killed as a stall after ~3 s and resumed (exit 0, ${took} s total)" "[ $rc -eq 0 ] && [ $took -lt 20 ] && grep -q 'stall (no output)' $T/b/supervisor.log"

# 3. always fails -> gives up after MAX_RESTARTS
SUPERVISE_LOGDIR=$T/c MAX_RESTARTS=2 bash $S j3 bash -c "echo boom; exit 3" > /dev/null; rc=$?
ok "always-failing job: gives up after 2 restarts (3 attempts, exit 1)" \
   "[ $rc -eq 1 ] && [ \$(grep -c 'job stopped: exit code 3' $T/c/supervisor.log) -eq 3 ] && grep -q 'giving up' $T/c/supervisor.log"

# 4. real mode sets the interactive environment (static)
ok "real mode sources ROS + workspace and sets loopback DDS (CYCLONEDDS_URI), unbuffered output" \
   "grep -q 'source /opt/ros/iron/setup.bash' $S && grep -q 'CYCLONEDDS_URI=\"file://\$HOME/cyclonedds_lo.xml\"' $S && grep -q PYTHONUNBUFFERED=1 $S"
ok "waits for Gazebo (controller active + spawn service) and MoveIt ('You can start planning now')" \
   "grep -q 'joint_trajectory_controller.*active' $S && grep -q 'You can start planning now' $S"
rm -rf $T
echo; [ $fail -eq 0 ] && echo "ALL CHECKS PASSED ($pass)" || { echo "$fail FAILED"; exit 1; }
