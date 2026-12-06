"""Offline check of the contact-aware objective C1 (contact_aware.py, run_contact_eval.py,
train_pose_selector_contact.py; agri-ws-e1, 2026-12-06; user: "Yes, one new class", weights frozen).
No ROS node, no simulator: MoveIt, execution and the parent's step are stubbed where needed.
  1. NOTHING EXISTING CHANGED: the camera env, the hierarchical / full-tree envs, the evaluator, the experiment
     runner, the camera pose trainer, the replay buffer and the option logger are identical at the branch's fork
     and its tip (commits, not the working tree).
  2. THE CLASS: contact mixin first in the MRO, then the camera env; ENV_REVISION is the camera env's; objective C1
     with the frozen weights (firm 0.30, wood 0.125, brush 0.025).
  3. SAME WORLD: contact class vs camera class on the same offline trees (5 seeds): the first look, approach-path
     contacts and the carry (_after_pick, parent motion stubbed) give identical returns, fruit state, random
     states and scene updates; percept identical apart from the NEW keys and the contact_log src, which is "carry"
     exactly for the entries made during the carry. Not vacuous: firm, brush, approach and carry entries occur.
  4. THE REWARD (parent step stubbed, events injected): reward = parent's - 10 * cost; the per-primitive costs
     add up to the option's, each event lands on the primitive that made it (events after the last pose choice:
     the last primitive); info and percept carry the cost; the camera class's reward is the parent's, unchanged.
  5. THE EVENT DEFINITION = the evaluation metric's (contact_rescore_v2.py, R144) on recorded 6-R137 trees
     (if present): same firm / wood / brush per tree, and K_mid(shortest, basket) = 21.0 fruit/h.
  6. MOTION LOG: values = direct computation; malformed -> counted; off from reset until _first_look_green.
  7. RUNNER and TRAINER wrappers (own processes): class swapped for that process only; names / folders *_contact;
     the census tag unchanged (same reachable sets as [camera]); META objective; the pose trainer folds each
     primitive's cost into 'picked' (reward and stored info) and reports marketable picks for rho; the plain
     evaluator with the same flags is untouched.
Usage: ORANGE_RL_SRC (default this repository); ROS sourced."""
import json
import os
import re
import subprocess
import sys
import types

ROOT = os.environ.get('ORANGE_RL_SRC', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import numpy as np
from orange_rl import vision_model as vm
from orange_rl import contact_aware as CA
import orange_rl.cluster_full_tree_env as FT
import orange_rl.cluster_full_tree_perception_env as PMOD
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as CAM
from orange_rl.contact_aware import ClusterFullTreeContactEnv as CON

ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


def git(*a):
    return subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True).stdout


# ── 1. nothing existing changed ──
FORK = 'e2064b6'                                   # master commit the contact-logging branch started from
SUBJ = 'Contact-aware C1:'
tips = [l.split('\t')[0] for l in git('log', '--format=%H\t%s', f'{FORK}..HEAD').splitlines()
        if l.split('\t', 1)[-1].startswith(SUBJ)]
tip = tips[0] if tips else 'HEAD'
SHARED = ['orange_rl/cluster_full_tree_perception_env.py', 'orange_rl/cluster_full_tree_hier_env.py',
          'orange_rl/cluster_full_tree_env.py', 'orange_rl/cluster_orange_approach_env.py',
          'orange_rl/run_hier_eval_only.py', 'orange_rl/run_hier_experiments.py',
          'orange_rl/train_pose_selector_camera.py', 'orange_rl/masked_dqn.py', 'orange_rl/option_logger.py',
          'orange_rl/vision_model.py', 'orange_rl/cluster_full_tree_wrist_env.py']
changed = git('diff', '--name-only', FORK, tip, '--', *SHARED).split()
rows = [l.split('\t') for l in git('diff', '--name-status', FORK, tip).splitlines() if l.strip()]
show(f"shared env / runner / trainer / buffer / logger files identical at the fork {FORK} and {tip[:7]} "
     f"({changed or 'none changed'}); the branch's commits only ADD files "
     f"({sorted(f[-1] for s, *f in rows if s != 'A') or 'none modified'})",
     not changed and all(s == 'A' for s, *f in rows))

# ── 1b. motion log v2 (logging only): its commit changes only the C1 files ──
FORK2, SUBJ2 = '6490ec9', 'Motion log v2:'
tips2 = [l.split('\t')[0] for l in git('log', '--format=%H\t%s', f'{FORK2}..HEAD').splitlines()
         if l.split('\t', 1)[-1].startswith(SUBJ2)]
if tips2:
    ch2 = sorted(git('diff', '--name-only', FORK2, tips2[0]).split())
    show(f"motion log v2 commit {tips2[0][:7]} changes only {ch2}",
         ch2 == ['offline_checks/check_contact_aware.py', 'orange_rl/contact_aware.py'])
else:
    print("NOTE  motion log v2 not committed yet (1b skipped)")

# ── 2. the class ──
mro = [c.__name__ for c in CON.__mro__]
show(f"MRO: {mro[:3]} ...; ENV_REVISION {CON.ENV_REVISION} = the camera env's; objective {CON.OBJECTIVE_REVISION}, "
     f"weights {CON.CONTACT_WEIGHTS}",
     mro[:3] == ['ClusterFullTreeContactEnv', 'ContactAwareMixin', 'ClusterFullTreePerceptionEnv']
     and CON.ENV_REVISION == CAM.ENV_REVISION and CON.OBJECTIVE_REVISION == 'C1'
     and CON.CONTACT_WEIGHTS == dict(firm=0.30, wood=0.125, brush=0.025))

# ── offline env (check_wrist_env pattern) ──
HOME = np.array([0.0, -1.5707, 0.0, -1.5707, 0.0, 0.0])


class _Node:
    def get_logger(self):
        return types.SimpleNamespace(warn=lambda m: None, info=lambda m: None, error=lambda m: None,
                                     debug=lambda m: None)


def make(cls, seed):
    e = object.__new__(cls)
    e.with_foliage, e.np_random, e._branch_uid = True, np.random.default_rng(seed), 0
    e.trunk, e.primary_branches, e.branches, e.oranges = None, [], [], []
    e._node, e.target_idx, e.orange_position, e.N_POSES = _Node(), None, None, 12
    e.BRANCH_LENGTH, e.BRANCH_RADIUS = 0.26, 0.010
    e.DEPOSIT_ENABLED, e.attempts = False, 0

    def teardown():
        e.attempts += 1
        e.trunk, e.primary_branches, e.branches, e.oranges = None, [], [], []
    e._teardown_previous = teardown
    for n in ("_spawn_trunk", "_spawn_primary", "_spawn_branch", "_spawn_orange", "_home_state_valid"):
        setattr(e, n, lambda *a, **k: True)
    for n in ("_spin_once", "_show_foliage_in_gazebo", "_ensure_still", "_journal", "_motion"):
        setattr(e, n, lambda *a, **k: None)
    e.scene_updates = 0

    def scene():
        e.scene_updates += 1
    e._update_planning_scene = scene
    e._camera = None
    e._scene_version = 0
    e._joint_positions = HOME.copy()
    e._spawn_cluster()
    return e


def eq(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


# the parent's retreat + carry (motion) stubbed: it only sets the carry path the camera env then scores
_CARRY = {}


def _base_after_pick(self):
    self._last_cart_path, self._last_move_path = _CARRY.get('path'), None
FT.ClusterFullTreeEnv._after_pick = _base_after_pick

# ── 3. same world ──
NEW_KEYS = {'motion_log', 'motion_log_errors', 'contact_cost', 'objective_revision', 'motion_log_version'}


def run(cls, seed):
    np.random.seed(4321)
    e = make(cls, seed)
    if hasattr(e, '_motion_live'):
        e._motion_live = False
    e._init_perception()
    rng = np.random.default_rng(seed + 91)
    lo = np.array([-1.2, -2.4, 0.3, -3.0, -2.0, -1.0])
    hi = np.array([1.2, -0.6, 2.6, -0.5, 2.0, 1.0])
    out, carry_ranges = [], []
    for k in range(120):
        a, b = rng.uniform(lo, hi), rng.uniform(lo, hi)
        path = [list(a + (b - a) * s) for s in np.linspace(0, 1, 12)]
        unk, det = e._unknown_fruit(), e._detected_fruit()
        if k % 2 == 0:                                  # an approach-path classification
            out.append((e._classify_contacts(path, unk), e._classify_detected(path, det)))
        else:                                           # a carry: the held fruit = a detected, un-picked fruit
            cand = [i for i, o in enumerate(e.oranges) if not o['picked'] and not o.get('unknown')]
            if not cand:
                continue
            e.target_idx = cand[k % len(cand)]
            e.oranges[e.target_idx]['picked'] = True       # as after a real pick: the fruit is in the gripper
            _CARRY['path'] = path
            n0 = len(e.percept.get('contact_log', []))
            e._after_pick()
            carry_ranges.append((n0, len(e.percept.get('contact_log', []))))
            out.append(('carry', e._held_idx))
    return e, out, carry_ranges, np.random.get_state()[1].tobytes(), e.np_random.bit_generator.state


SEEDS = [9000, 9003, 9006, 9011, 9020]
tot = dict(firm=0, brush=0, carry=0, path=0)
for seed in SEEDS:
    eo, ro, cro, go, so = run(CAM, seed)
    en, rn, crn, gn, sn = run(CON, seed)
    po, pn = dict(eo.percept), dict(en.percept)
    newk = set(pn) - set(po)
    clo, cln = po.pop('contact_log', []), pn.pop('contact_log', [])
    in_carry = set(j for a, b in crn for j in range(a, b))
    src_ok = len(clo) == len(cln) and cro == crn and all(
        {k: v for k, v in a.items() if k != 'src'} == {k: v for k, v in b.items() if k != 'src'}
        and (b['src'] == ('carry' if j in in_carry and a['src'] == 'path' else a['src']))
        for j, (a, b) in enumerate(zip(clo, cln)))
    for k in newk:
        pn.pop(k)
    same = eq(po, pn) and eq(eo.oranges, en.oranges) and eq(ro, rn) and go == gn and so == sn \
        and eo.scene_updates == en.scene_updates
    tot['firm'] += sum(1 for x in cln if x['firm'])
    tot['brush'] += sum(1 for x in cln if not x['firm'])
    tot['carry'] += sum(1 for x in cln if x['src'] == 'carry')
    tot['path'] += sum(1 for x in cln if x['src'] == 'path')
    show(f"tree {seed}: contact class = camera class (returns, fruit state, percept, RNG, {en.scene_updates} scene "
         f"updates); new keys {sorted(newk)}; contact_log identical but src='carry' on the {len(in_carry)} carry "
         f"entries", same and src_ok and newk == NEW_KEYS)
show(f"not vacuous: {tot['firm']} firm, {tot['brush']} brush; {tot['carry']} carry entries, {tot['path']} approach",
     min(tot.values()) > 0)

# ── 4. the reward ──
R0 = 7.0


def fake_parent_step(self, action):
    """Stands in for the camera env's step: two pose choices with events between them, one event after."""
    pc = self.percept
    self._option_primitives = []
    self._ll_predict(np.zeros(3), np.ones(13, bool))
    pc['contact_log'].append(dict(src='path', firm=True))                     # primitive 0: firm
    pc['contact_log'].append(dict(src='path', firm=False))                    # primitive 0: brush
    self._option_primitives.append(dict(ll_action=0))
    self._ll_predict(np.zeros(3), np.ones(13, bool))
    pc['wood_contact_log'].append(dict(where='approach'))                     # primitive 1: wood
    pc['contact_log'].append(dict(src='carry', firm=True))                    # primitive 1: held fruit, firm
    pc['carry_wood_contacts'] = pc.get('carry_wood_contacts', 0) + 1          # primitive 1: held fruit on wood
    pc['wood_contact_log'].append(dict(where='carry'))
    self._option_primitives.append(dict(ll_action=1))
    pc['wood_contact_log'].append(dict(where='envelope'))                     # after the last choice (escape)
    return None, R0, False, False, dict(dt=10.0)


_real_step = CAM.step
CAM.step = fake_parent_step
try:
    w = CA.CONTACT_WEIGHTS
    e = make(CON, SEEDS[0])
    e._init_perception()
    e._pose_rule = lambda o, m: 0
    cost0 = e.percept['contact_cost']
    _o, r, _t, _tr, info = e.step(0)
    exp_p = [w['firm'] + w['brush'], w['wood'] + 2 * w['firm'] + w['wood']]
    exp = sum(exp_p)
    got_p = [p['contact_cost'] for p in e._option_primitives]
    c = make(CAM, SEEDS[0])
    c._init_perception()
    c._pose_rule = lambda o, m: 0
    _o, rc, _t, _tr, infoc = c.step(0)
    show(f"reward {r:.4f} = parent {R0} - 10 x cost {exp:.4f}; per primitive {np.round(got_p, 4).tolist()} = "
         f"{np.round(exp_p, 4).tolist()} (escape wood on the last); info {info['contact_events']} (firm, wood, brush); "
         f"percept cost +{e.percept['contact_cost'] - cost0:.4f}; camera class reward {rc} unchanged",
         abs(r - (R0 - 10.0 * exp)) < 1e-9 and np.allclose(got_p, exp_p) and abs(info['contact_cost'] - exp) < 1e-9
         and info['contact_events'] == (3, 2, 1) and abs(e.percept['contact_cost'] - cost0 - exp) < 1e-9
         and rc == R0 and 'contact_cost' not in infoc)
finally:
    CAM.step = _real_step

# ── 5. the event definition = the evaluation metric's ──
REC = '/home/eue/agri_ws/experiment_results/env6-R137/supervise/g1_short_b/job.log'
if os.path.exists(REC):
    D = json.load(open(re.findall(r'curves saved to (\S+)', open(REC, errors='replace').read())[-1]))
    cs = sorted(D['curves']['nearest'], key=lambda c: c['seed'])
    sys.argv = ['x']
    an = '/home/eue/agri_ws/experiment_results/env6-R137/analysis/'
    src = open(an + 'contact_rescore.py').read().split("\nfor cyc, runs in R137.items():")[0]
    src = src.replace("    F = sum(1 for x in cl if x['firm']) + p.get('carry_contacts', 0)\n",
                      "    F = sum(1 for x in cl if x['firm']) + p.get('carry_wood_contacts', 0)\n")
    g = {}
    exec(src, g)
    same_ev = all(CA.contact_events(c['percept']) == tuple(int(v) for v in g['events'](c)) for c in cs)
    t = sum(c['ep_time'] + 30.0 for c in cs)
    K = sum(CA.contact_cost(CA.contact_events(c['percept'])) for c in cs) * 3600 / t
    show(f"recorded [basket] [camera] 6-R137 shortest, 60 trees: events = contact_rescore_v2's per tree; "
         f"K_mid = {K:.1f} fruit/h (R144 v2: 21.0)", same_ev and abs(K - 21.0) < 0.05)
else:
    print("SKIP  recorded-tree cross-check (6-R137 records not on this machine)")

# ── 6. motion log ──
e = make(CON, SEEDS[0])
e._motion_live = False                                   # as reset() leaves it
P = np.array([HOME + 0.1 * j * np.array([1, -1, 1, 0.5, -0.5, 1]) for j in range(5)])
T = np.array([0.0, 0.4, 0.9, 1.5, 2.0])
FT.ClusterFullTreeEnv._execute_joint_path = lambda self, points, t: True
FT.ClusterFullTreeEnv._cartesian_execute = lambda self, res, traj_s: True


def jt_msg(P, T, order):
    names = list(CON.JOINT_NAMES)
    pts = [types.SimpleNamespace(positions=[float(q[k]) for k in order],
                                 time_from_start=types.SimpleNamespace(sec=int(t), nanosec=int(round((t % 1) * 1e9))))
           for q, t in zip(P, T)]
    return types.SimpleNamespace(joint_names=[names[k] for k in order], points=pts)


e._execute_joint_path([list(p) for p in P], list(T))
show("motion log off from reset until this tree's percept exists", not (getattr(e, 'percept', None) or {}).get('motion_log'))
e._init_perception()
n0 = len(e.percept['motion_log'])
e._cartesian_execute(types.SimpleNamespace(solution=types.SimpleNamespace(joint_trajectory=jt_msg(P, T, [3, 1, 0, 2, 5, 4]))), 2.0)
m = e.percept['motion_log'][-1]
dq = np.abs(np.diff(P, axis=0))
tool = np.array([vm.ur5e_tool0(q)[0] for q in P])
dx = np.linalg.norm(np.diff(tool, axis=0), axis=1)
exp = dict(kind='cartesian', ok=True, n=5, dur_s=2.0, joint_rad=round(float(dq.sum()), 4),
           joint_max_rad=round(float(dq.sum(axis=0).max()), 4), tool_m=round(float(dx.sum()), 4),
           peak_joint_rad_s=round(float((dq.max(axis=1) / np.diff(T)).max()), 3),
           peak_tool_m_s=round(float((dx / np.diff(T)).max()), 3), role='')
show(f"one entry per motion, values = direct computation (joint order by name): {m}",
     len(e.percept['motion_log']) == n0 + 1 and m == exp)
e._execute_joint_path([[0.0] * 5], [0.0])
show("a malformed trajectory is counted, not raised",
     e.percept['motion_log_errors'] == 1 and len(e.percept['motion_log']) == n0 + 1)

# ── 6b. motion log v2: every executed MoveGroup goal, roles, the contact attempt ──
import orange_rl.cluster_orange_approach_env as AMOD                     # noqa: E402
from moveit_msgs.action import MoveGroup                                 # noqa: E402
_real_mgr = AMOD.ClusterOrangeApproachEnv._move_group_result
_MG = dict(code=1)


def fake_mgr(self, goal, *a, **k):
    r = types.SimpleNamespace(error_code=types.SimpleNamespace(val=_MG['code']), planning_time=0.1,
                              planned_trajectory=types.SimpleNamespace(joint_trajectory=jt_msg(P, T, list(range(6)))))
    return r, 0
AMOD.ClusterOrangeApproachEnv._move_group_result = fake_mgr
saved = {n: CAM.__dict__.get(n) for n in ('_execute_approach', '_contact_stop', '_recover_carry', '_validated_descent',
                                         '_escape_backout', '_escape_to_park', '_step_away')}
try:
    e = make(CON, SEEDS[0])
    e._motion_live = False
    e._init_perception()
    L = e.percept['motion_log']
    n0 = len(L)
    g = MoveGroup.Goal()
    g.planning_options.plan_only = True
    e._move_group_result(g)
    show("a plan_only MoveGroup goal (oracle / pose-rule probe) is not logged", len(L) == n0)
    ok_mtj = e._move_to_joints(list(HOME))
    _MG['code'] = -4
    e._move_group_result(MoveGroup.Goal())
    _MG['code'] = 1
    show(f"_move_to_joints logged ONCE (through _move_group_result), kind move_group, code 1; a failed goal "
         f"ok=False code -4: {[(m['kind'], m['ok'], m.get('code')) for m in L[n0:]]}",
         ok_mtj[0] and len(L) == n0 + 2 and L[n0]['kind'] == 'move_group' and L[n0]['ok'] and L[n0]['code'] == 1
         and not L[n0 + 1]['ok'] and L[n0 + 1]['code'] == -4 and L[n0]['dur_s'] == 2.0)

    # roles: each wrapped method passes its arguments and return value through, with its role set
    seen = {}

    def stub(name):
        def f(self, *a, **k):
            seen[name] = (list(self._motion_roles), a, k)
            return ('ret', name)
        return f
    for n in ('_recover_carry', '_validated_descent', '_escape_backout', '_escape_to_park', '_step_away'):
        setattr(CAM, n, stub(n))
    outs = [e._recover_carry(1.0, 2.0, 3.0), e._validated_descent(0.1, (0, 0, 0, 1)), e._escape_backout(),
            e._escape_to_park(stat='final_look'), e._step_away('return', touched=(1,))]
    exp_r = {'_recover_carry': (['recovery'], (1.0, 2.0, 3.0), {}),
             '_validated_descent': (['carry_down'], (0.1, (0, 0, 0, 1)), {}), '_escape_backout': (['backout'], (), {}),
             '_escape_to_park': (['park_final_look'], (), {'stat': 'final_look'}),
             '_step_away': (['step_away'], ('return',), {'touched': (1,)})}
    show(f"roles set, arguments and returns passed through: {[v[0] for v in seen.values()]}",
         seen == exp_r and all(o == ('ret', n) for o, n in zip(outs, exp_r)) and e._motion_roles == [])

    # the contact attempt: approach (MoveGroup, whole path in the sim), stop at t_stop, simulated retrace
    T_STOP = 1.2

    def fake_contact_stop(self, *a, **k):
        self.percept.setdefault('contact_stop_log', []).append(dict(kind='fruit', t_stop=T_STOP))
        self._execute_joint_path([list(p) for p in P[::-1]], list(T))
        return None

    def fake_approach(self, pose):
        self._move_group_result(MoveGroup.Goal())
        self._step_away('approach')                              # stub above: no motion, role nested
        self._contact_stop()
        return False, True
    CAM._contact_stop, CAM._execute_approach = fake_contact_stop, fake_approach
    n1 = len(L)
    e._execute_approach(0)
    a, rv = L[n1], L[n1 + 1]
    k = int(np.searchsorted(T, T_STOP, side='right'))
    q = P[k - 1] + (T_STOP - T[k - 1]) / (T[k] - T[k - 1]) * (P[k] - P[k - 1])
    exp_cut = CA._path_metrics(np.vstack([P[:k], q]), np.append(T[:k], T_STOP))
    tot = CA.motion_totals(e.percept)
    show(f"contact attempt: approach role '{a['role']}', to_stop {a.get('to_stop')} (= direct computation up to "
         f"t_stop {T_STOP}); retrace role '{rv['role']}' sim_only; step-away role nested",
         len(L) == n1 + 2 and a['role'] == 'approach' and a['to_stop'] == exp_cut and a['t_stop'] == T_STOP
         and rv['role'] == 'approach/contact_reverse_sim' and rv.get('sim_only') is True
         and seen['_step_away'][0] == ['approach', 'step_away'] and e._motion_attempt is None)
    real = [m for m in L if m['ok'] and not m.get('sim_only')]
    exp_tot = sum(2 * m['to_stop']['tool_m'] if m.get('to_stop') else m['tool_m'] for m in real)
    show(f"motion_totals: to_stop counted out and back, sim_only left out, failures counted apart: {tot}",
         abs(tot['tool_m'] - exp_tot) < 1e-9 and tot['n'] == len(real) and tot['n_failed'] == 1
         and abs(tot['tool_m'] - (sum(m['tool_m'] for m in real if not m.get('to_stop'))
                                  + 2 * exp_cut['tool_m'])) < 1e-9
         and CA.motion_totals(dict(motion_log=[dict(ok=True, tool_m=1.0)])) is None)
    # an approach with no contact: no to_stop
    CAM._execute_approach = lambda self, pose: (self._move_group_result(MoveGroup.Goal()), (True, False))[1]
    n2 = len(L)
    e._execute_approach(0)
    show("an approach without a contact: logged with role approach, no to_stop, nothing sim_only",
         len(L) == n2 + 1 and L[n2]['role'] == 'approach' and 'to_stop' not in L[n2] and 'sim_only' not in L[n2])
finally:
    AMOD.ClusterOrangeApproachEnv._move_group_result = _real_mgr
    for n, f in saved.items():
        if f is None:
            if n in CAM.__dict__:
                delattr(CAM, n)
        else:
            setattr(CAM, n, f)
show("META objective carries motion_log_version 2", CA.objective_meta().get('motion_log_version') == 2)

# ── 7. runner and trainer wrappers ──


def proc(code, argv):
    c = f"import sys, os; sys.argv = {['x'] + argv!r}; sys.path.insert(0, {ROOT!r})\n" + code
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get('PYTHONPATH', ''), ORANGE_RL_OPTION_LOG='1')
    r = subprocess.run([sys.executable, '-c', c], capture_output=True, text=True, cwd=ROOT, env=env, timeout=600)
    L = dict(l.split(' ', 1) for l in r.stdout.splitlines() if ' ' in l and l.split(' ', 1)[0].isupper())
    return r.returncode, L, r.stdout + r.stderr


RUNNER = r'''
import orange_rl.run_contact_eval as W
EV = W.install(); EV2 = W.install()
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as Env
import orange_rl.option_logger as OL
print('CLASS', Env.__name__); print('TAG', EV._TAG, EV2._TAG.count('_contact'))
print('RUN_DIR', os.path.basename(EV.RUN_DIR)); print('CENSUS', EV._CENSUS_TAG)
print('OPTLOG', OL.condition_name('basket', True, False, touch=True))
print('OBJ', EV.META['objective']['objective_revision'], EV.META['objective']['contact_weights']['firm'])
'''
PLAIN = r'''
import orange_rl.run_hier_eval_only as EV
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as Env
print('CLASS', Env.__name__); print('RUN_DIR', os.path.basename(EV.RUN_DIR)); print('OBJ', 'objective' in EV.META)
'''
for cyc, extra in (('basket', []), ('fruit to fruit', ['--direct'])):
    argv = ['--perception'] + extra + ['--trees', '3', '--arms', 'nearest']
    rc, L, out = proc(RUNNER, argv)
    good = (rc == 0 and L.get('CLASS') == 'ClusterFullTreeContactEnv' and L.get('TAG', '').endswith('_contact 1')
            and L.get('RUN_DIR', '').endswith('_contact') and L.get('CENSUS') == '_perception'
            and L.get('OPTLOG') == 'basket_perception_touch_contact' and L.get('OBJ') == 'C1 0.3')
    show(f"[{cyc}] runner: contact class; {L.get('RUN_DIR')}; census tag {L.get('CENSUS')} (= [camera]); option logs "
         f"*_contact; META objective C1; install() idempotent" + ('' if good else '\n' + out[-2500:]), good)
    rc, L, out = proc(PLAIN, argv)
    show(f"[{cyc}] plain evaluator, same flags: camera class, {L.get('RUN_DIR')}, no objective in META"
         + ('' if rc == 0 else '\n' + out[-2000:]),
         rc == 0 and L.get('CLASS') == 'ClusterFullTreePerceptionEnv' and '_contact' not in L.get('RUN_DIR', '_contact')
         and L.get('OBJ') == 'False')
TRAINER = r'''
import numpy as np
import orange_rl.train_pose_selector_contact as TC
TP = TC.install(); TC.install()
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as Env
from orange_rl.masked_dqn import RhoReward
print('CLASS', Env.__name__); print('PREFIX', TP.PREFIX, os.path.basename(TP.TB_DIR))
rf = RhoReward(150.0 / 3600.0)
prims = [dict(ll_obs=np.zeros(TP.OBS_DIM), ll_mask=np.ones(13, bool), ll_action=0, ll_dt=4.0, contact_cost=0.325),
         dict(ll_obs=np.zeros(TP.OBS_DIM), ll_mask=np.ones(13, bool), ll_action=1, ll_dt=6.0, contact_cost=0.3)]
tr = TP.option_transitions(prims, 12.0, 1, rf)
exp = [float(rf(0.0 - 0.325, 4.0)), float(rf(1.0 - 0.3, 8.0))]
print('REW', all(abs(t[3] - x) < 1e-9 for t, x in zip(tr, exp)), [round(t[5]['picked'], 4) for t in tr])
TC._run_tree = lambda env, rule, seed: ([], 10, 100.0, dict(contact_cost=1.5))
print('TREE', TP.run_tree(None, None, 0)[1])
'''
argv = ['--seeds', '0', '--smoke']
rc, L, out = proc(TRAINER, argv)
good = (rc == 0 and L.get('CLASS') == 'ClusterFullTreeContactEnv'
        and L.get('PREFIX', '').split() == ['lowlevel_smoke_v4pt_contact', 'tb_lowlevel_smoke_v4pt_contact']
        and L.get('REW') == 'True [-0.325, 0.7]' and L.get('TREE') == '8.5')
show(f"pose trainer: contact class; {L.get('PREFIX')}; reward per primitive 10 x (pick - cost - rho dt), stored "
     f"'picked' {L.get('REW', '?').split(' ', 1)[-1]}; marketable picks for rho {L.get('TREE')} (10 - 1.5)"
     + ('' if good else '\n' + out[-2500:]), good)
rc, L, out = proc(r'''import orange_rl.train_pose_selector_contact''', ['--no-camera'])
show("pose trainer refuses --no-camera", rc != 0 and 'camera only' in out)
print("\nALL PASS" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
