"""Offline check of the start-state rejection retry (2026-10-18, results ledger R20), with
MoveIt and rclpy stubbed: a trajectory MoveIt rejects AT ONCE with CONTROL_FAILED is re-sent
after a settle; anything else is returned unchanged; the modelled time comes from the
successful attempt; v2 evaluation files keep v1 results untouched."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import types
import numpy as np
import orange_rl.cluster_orange_approach_env as coa
import orange_rl.cluster_full_tree_env as cfe
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

fake = types.SimpleNamespace(spin_until_future_complete=lambda n, f, timeout_sec=None: None,
                             spin_once=lambda n, timeout_sec=None: None)
coa.rclpy = fake; cfe.rclpy = fake

class Client:
    """script of (code, planning_time); planning_time -1 makes the call look like it ran
    > 0.75 s after planning (a failure partway through a motion)."""
    def __init__(self, script):
        self.script, self.sent = list(script), 0
    def send_goal_async(self, goal):
        self.sent += 1
        code, pt = self.script.pop(0)
        res = types.SimpleNamespace(error_code=types.SimpleNamespace(val=code), planning_time=pt,
                                    planned_trajectory=types.SimpleNamespace(joint_trajectory=types.SimpleNamespace(
                                        points=[types.SimpleNamespace(time_from_start=types.SimpleNamespace(sec=3, nanosec=0),
                                                                      positions=[0.0] * 6)],
                                        joint_names=list(ClusterFullTreeEnv.JOINT_NAMES))))
        gh = types.SimpleNamespace(accepted=True, get_result_async=lambda: types.SimpleNamespace(
            result=lambda: types.SimpleNamespace(result=res)))
        return types.SimpleNamespace(result=lambda: gh)

e = object.__new__(ClusterFullTreeEnv)
e.spawn_stats = {}
e._spawn_stat = lambda k, n=1: e.spawn_stats.__setitem__(k, e.spawn_stats.get(k, 0) + n)
e._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(info=lambda m: None, warn=lambda m: None))
e.EXEC_SETTLE_S = 0.0

def run(script):
    e._move_client = Client(script); e.spawn_stats.clear()
    r, n = e._move_group_result(object())
    return r, n, e._move_client.sent

r, n, sent = run([(1, 0.2)])
show("normal success: sent once, no retry", r.error_code.val == 1 and n == 0 and sent == 1 and not e.spawn_stats)
r, n, sent = run([(-4, 0.2), (1, 0.3)])
show(f"start rejection then success: re-sent, succeeded ({e.spawn_stats})",
     r.error_code.val == 1 and n == 1 and sent == 2 and e.spawn_stats == {"exec_start_rejected": 1, "exec_start_retry_ok": 1})
show("the returned result is the SUCCESSFUL attempt (its planning time is what gets charged)", r.planning_time == 0.3)
r, n, sent = run([(-4, 0.2), (-4, 0.2), (-4, 0.2)])
show(f"three start rejections: gives up after 2 retries ({e.spawn_stats})",
     r.error_code.val == -4 and n == 2 and sent == 3 and e.spawn_stats.get("exec_start_retry_gave_up") == 1)
r, n, sent = run([(-4, -1.0)])
show("CONTROL_FAILED partway through a motion (late): NOT retried, counts as a failure",
     r.error_code.val == -4 and n == 0 and sent == 1)
r, n, sent = run([(-1, 0.2)])
show("a genuine planning failure (-1) is not retried", r.error_code.val == -1 and n == 0 and sent == 1)

# the deposit move (_move_to_joints) uses the same path
e._move_client = Client([(-4, 0.2), (1, 0.4)]); e.spawn_stats.clear()
e.PLANNER_ID, e.PLANNING_ATTEMPTS, e.PLANNING_TIME = "RRTConnect", 1, 1.0
ok, plan_s, traj_s = e._move_to_joints(np.zeros(6))
show(f"deposit move: start rejection retried -> ok, planning {plan_s} s from the successful attempt, trajectory {traj_s} s",
     ok and plan_s == 0.4 and traj_s == 3.0 and e._move_client.sent == 2)

# every MoveIt goal of the env chain goes through the helper (the Cartesian path is unused: TWO_STAGE False)
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/cluster_orange_approach_env.py').read() + \
      open('/home/eue/agri_ws/src/orange_rl/orange_rl/cluster_full_tree_env.py').read()
show("only the helper sends MoveGroup goals", src.count("_move_client.send_goal_async") == 1
     and src.count("self._move_group_result(goal)") == 2 and not ClusterFullTreeEnv.TWO_STAGE)

# evaluation files: v2, v1 untouched
import orange_rl.run_hier_eval_only as ev
show(f"evaluation writes versioned files ({ev.PARTIAL.split('/')[-1]}); records of other versions are ignored",
     ev.EVAL_VERSION >= 2 and ev.PARTIAL.endswith(f"eval_baselines_partial_v{ev.EVAL_VERSION}.json")
     and ev.META.get("eval_version") == ev.EVAL_VERSION)
print("\nALL CHECKS PASSED")
