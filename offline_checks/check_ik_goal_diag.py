"""Offline check of the IK-goal diagnostic (2026-10-07): the real base _execute_approach
records how far the IK goal posture is from the current posture plus MoveIt's result code;
ClusterFullTreeEnv.step passes it on in info; the trainer's TensorBoard callback and eval
table aggregate it. MoveIt/ROS stubbed."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import io, contextlib, types
import numpy as np
import orange_rl.cluster_orange_approach_env as base
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

# ── MoveIt stubs: futures resolve immediately ──
base.rclpy.spin_until_future_complete = lambda node, fut, timeout_sec=None: None
class Fut:
    def __init__(self, v): self.v = v
    def result(self): return self.v
def moveit_result(code, traj_s):
    pt = types.SimpleNamespace(time_from_start=types.SimpleNamespace(sec=int(traj_s), nanosec=0))
    res = types.SimpleNamespace(error_code=types.SimpleNamespace(val=code), planning_time=0.7,
                                planned_trajectory=types.SimpleNamespace(
                                    joint_trajectory=types.SimpleNamespace(points=[pt])))
    gh = types.SimpleNamespace(accepted=True,
                               get_result_async=lambda: Fut(types.SimpleNamespace(result=res)))
    return Fut(gh)

e = object.__new__(ClusterFullTreeEnv)
e.TWO_STAGE = False
e.JOINT_NAMES = ['a', 'b', 'c', 'd', 'e', 'f']
e.PLANNER_ID, e.PLANNING_ATTEMPTS, e.PLANNING_TIME = "RRTConnect", 3, 4.0
e._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(
    info=lambda m: None, warn=lambda m: None))
e._get_approach_orientation = lambda pose: (0.0, 0.0, 0.0, 1.0)
e._joint_positions = np.array([0.0, -1.6, 1.7, -1.7, -1.6, -1.5], dtype=np.float32)
reply = {"code": 1, "traj": 4}
e._move_client = types.SimpleNamespace(send_goal_async=lambda goal: moveit_result(reply["code"], reply["traj"]))

# 1. near goal, plan succeeds
e._solve_ik_seeded = lambda *a, **k: [0.1, -1.5, 1.6, -1.7, -1.6, -1.4]
ok, _ = e._execute_approach(np.array([0.3, 0.4, 0.6]))
ex = e._last_exec
show(f"near IK goal: goal_dist = sum|dq| = 0.4 rad, max joint 0.1 (got {ex['goal_dist']:.2f}, "
     f"{ex['goal_maxjoint']:.2f}), error_code 1, success", ok and abs(ex["goal_dist"] - 0.4) < 1e-5
     and abs(ex["goal_maxjoint"] - 0.1) < 1e-5 and ex["error_code"] == 1)

# 2. reach-around goal, plan fails
reply["code"] = 99999
e._solve_ik_seeded = lambda *a, **k: [-2.53, 4.32, -1.19, -4.70, -1.57, -4.11]
ok, _ = e._execute_approach(np.array([0.3, 0.4, 0.6]))
ex = e._last_exec
show(f"reach-around IK answer: full-turn shift brings the goal from {e._last_ik['first_dist']:.1f} to "
     f"{ex['goal_dist']:.1f} rad (recorded: single-call distance + used distance), error_code "
     f"99999, failure", not ok and abs(e._last_ik["first_dist"] - 17.0) < 0.1
     and abs(ex["goal_dist"] - 11.4) < 0.1 and ex["error_code"] == 99999
     and e._last_ik["calls"] == e.IK_GOAL_SAMPLES)

# 3. step info carries it (stub the foliage step: one execute, no pick)
from orange_rl.cluster_foliage_env import ClusterFoliageEnv
e.oranges = [dict(picked=False)]
e.target_idx, e.orange_position = None, None
e.N_POSES = 12
def fake_foliage_step(self, a):
    self._execute_approach(np.array([0.3, 0.4, 0.6]))
    return np.zeros(28), -0.1, False, False, {}
orig = ClusterFoliageEnv.step
ClusterFoliageEnv.step = fake_foliage_step
reply["code"] = 1
e._solve_ik_seeded = lambda *a, **k: [0.1, -1.5, 1.6, -1.7, -1.6, -1.4]
_, _, _, _, info = e.step(0)
show(f"step info: ik_goal_dist {info.get('ik_goal_dist'):.2f}, plan_ok {info.get('plan_ok')}, "
     f"traj_s {info.get('traj_s')}, ik_calls {info.get('ik_calls')}", abs(info["ik_goal_dist"] - 0.4) < 1e-5
     and info["plan_ok"] is True and info["traj_s"] == 4.0 and info["plan_s"] == 0.7
     and info["ik_calls"] == 1 and abs(info["ik_first_dist"] - 0.4) < 1e-5)
e._solve_ik_seeded = lambda *a, **k: None
_, _, _, _, info = e.step(0)
reply["code"] = 99999
e._solve_ik_seeded = lambda *a, **k: [0.1, -1.5, 1.6, -1.7, -1.6, -1.4]
e.spawn_stats = {}
_, _, _, _, info = e.step(0)
show(f"failed plan: MoveIt code and instant/slow counted in the env stats ({e.spawn_stats}), "
     f"code in the step info ({info.get('plan_code')})", info["plan_code"] == 99999
     and e.spawn_stats == {"plan_fail_code_99999": 1, "plan_fail_instant": 1})
e._solve_ik_seeded = lambda *a, **k: None
_, _, _, _, info = e.step(0)
show("step info: live IK found no goal -> ik_failed, no distance",
     info.get("ik_failed") is True and "ik_goal_dist" not in info)
ClusterFoliageEnv.step = orig

# 4. TensorBoard callback records ik/* per planned attempt
from orange_rl.training_callbacks import HarvestTimeLogger
cb = HarvestTimeLogger()
rec = {}
# logger and training_env are read-only properties on SB3 callbacks -> stub what they read
cb.model = types.SimpleNamespace(
    logger=types.SimpleNamespace(record_mean=lambda k, v: rec.setdefault(k, []).append(v)),
    get_env=lambda: types.SimpleNamespace(num_envs=1))
cb._on_training_start()
cb.locals = dict(infos=[{"dt": 1.0, "ik_goal_dist": 0.4, "plan_ok": True}], rewards=[10.0], dones=[False])
cb._on_step()
cb.locals = dict(infos=[{"dt": 1.0, "ik_goal_dist": 17.0, "plan_ok": False}], rewards=[-0.1], dones=[False])
cb._on_step()
show(f"TensorBoard: ik/goal_dist, ik/plan_success, ik/goal_dist_success|fail ({sorted(rec)})",
     rec["ik/goal_dist"] == [0.4, 17.0] and rec["ik/plan_success"] == [1.0, 0.0]
     and rec["ik/goal_dist_success"] == [0.4] and rec["ik/goal_dist_fail"] == [17.0])

# 5. eval table bins by distance
import orange_rl.run_fulltree_diagnostic as rfd
planned = ([dict(dist=1.0, maxj=0.5, ok=True, plan_s=0.5, traj_s=3.0, first=17.0, calls=3)] * 8
           + [dict(dist=2.0, maxj=0.8, ok=False, plan_s=4.0, traj_s=0.0, first=2.0, calls=1)] * 2
           + [dict(dist=15.0, maxj=4.0, ok=False, plan_s=4.0, traj_s=0.0, first=15.0, calls=12)] * 3
           + [dict(dist=12.0, maxj=3.5, ok=True, plan_s=1.0, traj_s=9.0, first=18.0, calls=12)])
out = rfd.ik_distance_table(planned, ik_failed=2)
print(out)
rows = {l.split()[0]: l.split() for l in out.splitlines()[3:]}
show("table header: single-call vs used goal distance (86% vs 29% beyond 10 rad here)",
     "86% beyond 10 rad" in out.splitlines()[1] and "29% beyond 10 rad" in out.splitlines()[1])
show("table: 0-3 rad bin = 10 attempts, 80% ok, median motion 3.0 s; >10 bin = 4, 25% ok, 100% max-joint > pi",
     rows["0-3"][1] == "10" and rows["0-3"][2] == "80%" and rows["0-3"][3] == "3.0"
     and rows[">10"][1] == "4" and rows[">10"][2] == "25%" and rows[">10"][5] == "100%"
     and "2 with no IK goal" in out)
print("\nALL CHECKS PASSED")
