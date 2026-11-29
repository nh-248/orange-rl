#!/usr/bin/env python3
"""check_settle_net.py -- R122 safety net (user 2026-11-29 "Yes, add it"), both conditions.
The SIMULATED arm sometimes oscillates while holding (R122); before every plan / execution the arm must be still.
  1. a still arm passes at once (zero wait, no re-hold);
  2. a moving arm forces a wait; if it stays moving past SETTLE_MAX_S, a hold is re-sent and it waits again;
     settle_failed when it never settles; counters recorded;
  3. a joint stream that settles while waiting ends the wait early;
  4. modelled time is unaffected: _move_to_joints' plan_s comes from MoveIt (planning_time), and the wait
     happens BEFORE its clock starts; the Cartesian request plans from the arm's actual state (is_diff);
  5. SETTLE_NET False = the old behaviour (0.5 s settles between retries).
Real code; ROS spinning and publishing stubbed."""
import inspect
import json
import os
import sys
import tempfile
import time
import types

TMP = tempfile.mkdtemp()
os.environ["ORANGE_RL_RESULTS"] = TMP           # the onset log goes to a temp results root

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import numpy as np
import orange_rl.cluster_orange_approach_env as base
from orange_rl.cluster_orange_approach_env import ClusterOrangeApproachEnv as E
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as F

ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


class Pub:
    def __init__(self):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)


def env(stream):
    """stream(t) -> joint positions at wall time t; the stub 'spin' appends a sample at 500 Hz."""
    m = object.__new__(F)
    m._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(
        info=lambda s: None, warn=lambda s: None, error=lambda s: None))
    m._joint_positions = np.zeros(6, dtype=np.float32)
    m._joint_traj_pub = Pub()
    m.stats = {}
    m._spawn_stat = lambda k, n=1: m.stats.__setitem__(k, m.stats.get(k, 0) + n)
    m.JOINT_NAMES = list(E.JOINT_NAMES)
    t0 = time.time()

    def feed():                                        # 0.1 s of history at 500 Hz up to now
        now = time.time()
        from collections import deque
        if getattr(m, "_jhist", None) is None:
            m._jhist = deque(maxlen=400)
        last = m._jhist[-1][0] if m._jhist else now - 0.2
        for t in np.arange(last + 0.002, now + 1e-9, 0.002):
            m._jhist.append((float(t), np.asarray(stream(t - t0), float)))
    m._feed = feed
    return m


def spin_stub(node, timeout_sec=0.0):
    time.sleep(min(float(timeout_sec or 0.0), 0.02))
    for mm in ENVS:
        mm._feed()


ENVS = []
base.rclpy.spin_once = spin_stub
F.SETTLE_MAX_S = 0.3                                   # short for the check (production 3.0 s)

still = env(lambda t: np.zeros(6))
ENVS[:] = [still]; still._feed()
w = still._ensure_still()
show(f"a still arm passes at once: wait {w:.4f} s, no re-hold", w == 0.0 and not still._joint_traj_pub.msgs
     and still.stats.get("settle_checks") == 1 and not still.stats.get("settle_waits"))

shaky = env(lambda t: np.full(6, 0.3 * np.sin(2 * np.pi * 3.0 * t)))      # ~5.7 rad/s peak, never settles
ENVS[:] = [shaky]; shaky._feed()
w = shaky._ensure_still()
show(f"an oscillating arm: waits ({w:.2f} s), re-sends a hold once, then settle_failed",
     w >= 2 * F.SETTLE_MAX_S - 0.05 and len(shaky._joint_traj_pub.msgs) == 1 and shaky.stats.get("settle_rehold") == 1
     and shaky.stats.get("settle_failed") == 1 and shaky.stats.get("settle_waits") == 1)
hold = shaky._joint_traj_pub.msgs[0]
show("the re-hold targets the recent median position, all six joints", list(hold.joint_names) == list(E.JOINT_NAMES)
     and len(hold.points) == 1 and np.max(np.abs(np.asarray(hold.points[0].positions))) < 0.31)

t_settle = [None]
def damped(t):
    if t_settle[0] is None:
        t_settle[0] = t + 0.12
    return np.full(6, 0.3 * np.sin(2 * np.pi * 3.0 * t)) if t < t_settle[0] else np.zeros(6)
settles = env(damped)
ENVS[:] = [settles]; settles._feed()
w = settles._ensure_still()
show(f"an arm that settles while waiting: the wait ends early ({w:.2f} s < {F.SETTLE_MAX_S} s), no re-hold",
     0 < w < F.SETTLE_MAX_S and not settles._joint_traj_pub.msgs and not settles.stats.get("settle_failed"))

off = env(lambda t: np.full(6, 0.3 * np.sin(2 * np.pi * 3.0 * t)))
off.SETTLE_NET = False
ENVS[:] = [off]
show("SETTLE_NET False: no check, no wait", off._ensure_still() == 0.0 and not off.stats)

src_m = inspect.getsource(F._move_to_joints)
show("_move_to_joints: the wait happens BEFORE its planning clock (t0) starts",
     src_m.index("self._ensure_still()") < src_m.index("t0 = time.time()"))
src_c = inspect.getsource(F._cartesian_plan)
show("Cartesian request: planned from the actual joint state, is_diff (keeps the attached gripper), after the wait",
     "req.start_state.is_diff = True" in src_c and "req.start_state.joint_state.position" in src_c
     and src_c.index("self._ensure_still()") < src_c.index("t0 = time.time()"))
src_r = inspect.getsource(E._move_group_result)
show("MoveIt retries: every attempt waits until still (the old 0.5 s settle only without the net)",
     "self._ensure_still()" in src_r and "if not self.SETTLE_NET:" in src_r)
src_t = inspect.getsource(F._primitive_dt)
show("the time model does not read any settle counter (wall time only)", "settle" not in src_t)
show("defaults: on, 0.01 rad/s over 0.1 s, at most 3 s per wait (+ one re-hold)",
     E.SETTLE_NET is True and E.SETTLE_V == 0.01 and E.SETTLE_WIN_S == 0.1 and E.SETTLE_MAX_S == 3.0)

# ── the onset diagnostic (user 2026-11-29: "add a diagnostic ... to try and find out what it is") ──
from orange_rl import paths as _paths
LOGF = os.path.join(_paths.results_root(), "shake_onsets.jsonl")
os.makedirs(_paths.results_root(), exist_ok=True)
amp = [0.0]
d = env(lambda t: np.full(6, amp[0] * np.sin(2 * np.pi * 3.0 * t)))
ENVS[:] = [d]
d._journal("movegroup_send", plan_only=False); d._motion(True)
d._feed(); amp[0] = 0.3
for _ in range(30):
    d._feed(); d._shake_onset_check()
show("no onset while a commanded motion runs", not os.path.exists(LOGF))
d._journal("movegroup_result", code=1); d._motion(False); d._journal("delete", name="orange_7")
for _ in range(10):
    d._feed(); d._shake_onset_check()
show("no onset within SHAKE_IDLE_S of the motion's end", not os.path.exists(LOGF))
time.sleep(0.6)
d._feed(); d._shake_onset_check()
recs = [json.loads(l) for l in open(LOGF)] if os.path.exists(LOGF) else []
show(f"an oscillation while HOLDING is recorded once, with the journal of what came before ({len(recs)} record)",
     len(recs) == 1 and [j["kind"] for j in recs[0]["journal"]] == ["movegroup_send", "movegroup_result", "delete"]
     and recs[0]["since_motion_end"] >= 0.5 and max(recs[0]["ptp_100ms"]) > F.SHAKE_PTP and d.stats.get("shake_onsets") == 1)
d._feed(); d._shake_onset_check()
show("one record per episode (cooldown)", len(open(LOGF).read().splitlines()) == 1)
src = inspect.getsource(E) + inspect.getsource(F)
show("the journal covers MoveIt goals / results, Cartesian and retrace executions, holds, resets, spawns, deletes, scene updates",
     all(f'self._journal("{k}"' in src for k in ("movegroup_send", "movegroup_result", "cartesian_exec", "joint_path_exec",
                                                  "rehold", "hard_reset_home", "spawn", "delete", "scene_update")))
show("recording only: the time model reads no diagnostic", "shake" not in inspect.getsource(F._primitive_dt)
     and "journal" not in inspect.getsource(F._primitive_dt))

print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
