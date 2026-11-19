#!/usr/bin/env python3
"""check_pose_oracle.py -- N9 (user, 2026-11-18: "agree on this, add it to the queue please"): the pose
oracle (pose_rules.make_pose_rule('oracle'), run_fulltree_diagnostic.py --baseline oracle). Real
pose_rules code against a stub env (no Gazebo / MoveIt): the oracle plans every legal pose with
plan_only, never moves the arm while probing, takes the cheapest (plan + trajectory time), falls back
to the shortest rule when no probe succeeds, skips when nothing is legal, logs every decision; the other
rules are unchanged. ORANGE_RL_SRC overrides the source tree (to test the patch before it is applied)."""
import os, sys, types
SRC = os.environ.get('ORANGE_RL_SRC', '/home/eue/agri_ws/src/orange_rl')
sys.path.insert(0, SRC)
import numpy as np
from orange_rl import pose_rules as P
ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


class Res:
    def __init__(self, ok, plan_s, traj_s):
        self.error_code = types.SimpleNamespace(val=1 if ok else -2)
        self.planning_time = plan_s
        sec = int(traj_s); ns = int(round((traj_s - sec) * 1e9))
        pt = types.SimpleNamespace(time_from_start=types.SimpleNamespace(sec=sec, nanosec=ns))
        self.planned_trajectory = types.SimpleNamespace(joint_trajectory=types.SimpleNamespace(points=[pt] if ok else []))


class Stub:
    """Pose i's stand-off goal = joint vector [i]*6; plan time / trajectory time per pose from tables."""
    TWO_STAGE = True; APPROACH_VEL = 1.0; REAL_TRAJ_SCALE = 1.0
    PLANNER_ID = 'RRTConnect'; PLANNING_ATTEMPTS = 1; PLANNING_TIME = 1.0
    JOINT_NAMES = [f'j{k}' for k in range(6)]

    def __init__(self, plan, traj, fail=(), noik=(), dist=None):
        self.plan, self.traj, self.fail, self.noik = plan, traj, set(fail), set(noik)
        self.dist = dist or {}
        self._joint_positions = np.zeros(6); self.target_idx = 3
        self.goals = []; self.moves = 0; self._cur = None

    def _get_candidate_pose(self, i): return ('pose', i)
    def _get_approach_orientation(self, pose): return (0, 0, 0, 1)
    def _standoff_point(self, pose): return ('stand', pose[1])

    def _solve_ik_seeded(self, pose, *q, **kw):
        i = pose[1]
        if i in self.noik: return None
        if pose[0] == 'pose':                     # goal_distance (shortest rule): distance table
            return np.full(6, self.dist.get(i, float(i)) / 6.0)
        self._cur = i; return [float(i)] * 6

    def _goal_config_valid(self, sol): return True
    def _move_to_joints(self, *a, **k): self.moves += 1; raise AssertionError('oracle must not execute')

    def _move_group_result(self, goal):
        self.goals.append(goal)
        i = int(goal.request.goal_constraints[0].joint_constraints[0].position)
        return Res(i not in self.fail, self.plan[i], self.traj[i]), 0


def mask(legal):
    m = np.zeros(13, bool); m[list(legal)] = True; m[12] = True; return m


plan = {i: 0.2 for i in range(12)}; traj = {i: 3.0 for i in range(12)}
traj[5] = 1.0; traj[7] = 1.5; plan[7] = 0.1
u = Stub(plan, traj)
act, info = P.make_pose_rule('oracle', u)
a = act(None, mask([2, 5, 7, 9]))
show(f"cheapest legal pose taken: pose 5 (0.2 + 1.0 s) over 7 (1.6 s) and 2, 9 (3.2 s) -> {a}", a == 5)
show(f"every legal pose probed once, plan_only=True on every goal ({len(u.goals)} goals)",
     len(u.goals) == 4 and all(g.planning_options.plan_only for g in u.goals))
show("probes use the env's planner settings and approach speed",
     all(g.request.planner_id == 'RRTConnect' and g.request.max_velocity_scaling_factor == 1.0 for g in u.goals))
show("the arm is never moved while probing (_move_to_joints not called)", u.moves == 0)
dd = info['decisions'][-1]
show(f"decision logged: legal, costs, choice, shortest's choice ({dd})",
     dd['legal'] == [2, 5, 7, 9] and dd['oracle'] == 5 and dd['cost_s'][1] == 1.2 and dd['fallback'] is False
     and dd['shortest'] == 2 and dd['target'] == 3)

u2 = Stub(plan, traj, fail={5}, noik={7})
act2, info2 = P.make_pose_rule('oracle', u2)
a2 = act2(None, mask([2, 5, 7, 9]))
show(f"a failing plan (5) and a pose without IK (7) cost inf; cheapest of the rest (2 = lowest of the tie) -> {a2}",
     a2 == 2 and info2['decisions'][-1]['cost_s'][1] is None and info2['decisions'][-1]['cost_s'][2] is None)

u3 = Stub(plan, traj, fail={2, 5, 9}, noik={7}, dist={2: 5.0, 5: 1.0, 9: 3.0})
act3, info3 = P.make_pose_rule('oracle', u3)
a3 = act3(None, mask([2, 5, 9]))
show(f"no probe succeeds -> the shortest rule's choice (5, smallest joint move), flagged as fallback -> {a3}",
     a3 == 5 and info3['decisions'][-1]['fallback'] is True)
a4 = act3(None, mask([]))
show(f"nothing legal -> skip (12), no decision logged -> {a4}", a4 == 12 and len(info3['decisions']) == 1)

us = Stub(plan, traj, dist={2: 5.0, 5: 1.0, 9: 3.0})
acts, infos = P.make_pose_rule('shortest', us)
show("shortest rule unchanged: smallest joint move (5), no planning calls", acts(None, mask([2, 5, 9])) == 5 and not us.goals)
show("POSE_RULES (the --pose-rule choices of the system runs) unchanged; oracle only in ORACLE_RULES",
     P.POSE_RULES == ('learned', 'random', 'shortest', 'fixed') and P.ORACLE_RULES == ('oracle',))

src = open(os.path.join(SRC, 'orange_rl', 'run_fulltree_diagnostic.py')).read()
show("trainer: --baseline oracle accepted, built through make_pose_rule, named <kind>_pose[_direct]_v4env",
     "kind not in (None, 'random', 'shortest', 'fixed', 'oracle')" in src
     and "elif kind in ('shortest', 'fixed', 'oracle'):" in src and "name = (f'{kind}_pose'" in src)
show("tree time is the sum of info['dt'] (the probes run in act(), before env.step, so off the clock)",
     't += float(info.get("dt", 0.0))' in src)

print("\nALL PASS" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
