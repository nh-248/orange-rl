"""Offline check of the WRIST-CAMERA (W2) + CONTACT-AWARE (C1) class and runner (wrist_env_w2.py, wrist_contact_env.py,
run_wrist_contact_eval.py; agri-ws-e1, 2026-12-07). No ROS node, no simulator: execution / MoveIt stubbed.
  1. NOTHING EXISTING CHANGED: the branch's commits only ADD files (read from commits, not the working tree).
  2. THE CLASS: MRO contact mixin -> W2 wrist env -> W1 wrist env -> camera env; ENV_REVISION the camera env's;
     objective C1 + frozen weights; WRIST_REVISION W2.
  3. SAME WORLD: wrist+contact class vs the W2 wrist class on 5 offline trees: first look (global + wrist), approach-path
     contacts, the carry, and wrist looks along a stubbed executed move give identical returns, fruit state, RNG and
     scene updates; percept identical apart from the C1 keys and src='carry' exactly on the carry entries.
  4. THE REWARD (parent step stubbed): reward = parent - 10 x cost; per-primitive costs; wrist class reward unchanged.
  5. MOTION LOG under the wrist env: a wrist look along a move that starts a step-away -> both motions logged once,
     roles right (step-away nested), totals count both; the SIMULATED contact reverse is sim_only and (W2) gets no
     wrist looks.
  W2 (looks along the approach; user "A now, B later"): along an executed approach the looks are exactly
     path_samples of its path (W1: none); a contact attempt: only up to t_stop (the stop point interpolated); a look
     that changes the map starts NO step-away (dirty flag, scene updated); a failed approach: no looks; W2 = W1 on
     everything else (section 3 runs W1 too).
  6. RUNNER (own process): class swapped for that process only; folder / option logs *_wrist_contact; census tag
     the wrist runs' (_wrist); META wrist_camera (wrist_revision W2) + objective C1 (motion_log_version 2); install()
     idempotent; the wrist runner and the contact runner, same flags, unchanged.
Usage: ORANGE_RL_SRC (default this repository); ROS sourced."""
import os
import subprocess
import sys
import types

ROOT = os.environ.get('ORANGE_RL_SRC', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('ORANGE_RL_WRIST_RIG', os.path.join(ROOT, 'config', 'wrist_camera.yaml'))
sys.path.insert(0, ROOT)
import numpy as np
from orange_rl import contact_aware as CA
import orange_rl.cluster_full_tree_env as FT
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as PE
from orange_rl.cluster_full_tree_wrist_env import ClusterFullTreeWristEnv as WE
from orange_rl.wrist_env_w2 import ClusterFullTreeWristEnvW2 as W2
from orange_rl.wrist_contact_env import ClusterFullTreeWristContactEnv as WC
from orange_rl import wrist_camera as wcam

ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


def git(*a):
    return subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True).stdout


# ── 1. nothing existing changed ──
FORK, SUBJ = 'd5c7c7d', ('Wrist + contact C1:', 'Wrist W2:')
tips = [l.split('\t')[0] for l in git('log', '--format=%H\t%s', f'{FORK}..HEAD').splitlines()
        if l.split('\t', 1)[-1].startswith(SUBJ)]                 # newest first
tip = tips[0] if tips else 'HEAD'
rows = [l.split('\t') for l in git('diff', '--name-status', FORK, tip).splitlines() if l.strip()]
show(f"{tip[:7]} vs {FORK}: only ADDED files {sorted(f[-1] for s, *f in rows)}",
     rows and all(s == 'A' for s, *f in rows))

# ── 2. the class ──
mro = [c.__name__ for c in WC.__mro__]
show(f"MRO {mro[:5]}; ENV_REVISION {WC.ENV_REVISION}; objective {WC.OBJECTIVE_REVISION} {WC.CONTACT_WEIGHTS}; "
     f"WRIST_REVISION {WC.WRIST_REVISION} (W1 module constant {wcam.WRIST_REVISION})",
     mro[:5] == ['ClusterFullTreeWristContactEnv', 'ContactAwareMixin', 'ClusterFullTreeWristEnvW2',
                 'ClusterFullTreeWristEnv', 'ClusterFullTreePerceptionEnv'] and WC.WRIST_REVISION == 'W2'
     and wcam.WRIST_REVISION == 'W1'
     and WC.ENV_REVISION == PE.ENV_REVISION and WC.OBJECTIVE_REVISION == 'C1'
     and WC.CONTACT_WEIGHTS == dict(firm=0.30, wood=0.125, brush=0.025) and WC.WRIST_CAMERA)

# ── offline env (check_wrist_env / check_contact_aware pattern) ──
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


_CARRY = {}


def _base_after_pick(self):
    self._last_cart_path, self._last_move_path = _CARRY.get('path'), None
FT.ClusterFullTreeEnv._after_pick = _base_after_pick
FT.ClusterFullTreeEnv._execute_joint_path = lambda self, points, t: True
FT.ClusterFullTreeEnv._cartesian_execute = lambda self, res, traj_s: True

# ── 3. same world ──
NEW_KEYS = {'motion_log', 'motion_log_errors', 'contact_cost', 'objective_revision', 'motion_log_version'}
PARK = np.array([1.2, -1.2, 1.6, -2.0, -1.57, 0.0])


def run(cls, seed):
    np.random.seed(4321)
    e = make(cls, seed)
    for a in ('_motion_live', '_wrist_live'):
        setattr(e, a, False)
    e._init_perception()
    rng = np.random.default_rng(seed + 91)
    lo = np.array([-1.2, -2.4, 0.3, -3.0, -2.0, -1.0])
    hi = np.array([1.2, -0.6, 2.6, -0.5, 2.0, 1.0])
    out, carry_ranges = [], []
    for k in range(60):
        a, b = rng.uniform(lo, hi), rng.uniform(lo, hi)
        path = [list(a + (b - a) * s) for s in np.linspace(0, 1, 12)]
        unk, det = e._unknown_fruit(), e._detected_fruit()
        if k % 3 == 0:
            out.append((e._classify_contacts(path, unk), e._classify_detected(path, det)))
        elif k % 3 == 1:                                 # an executed move: wrist looks along it
            out.append(('move', e._execute_joint_path(path, list(np.linspace(0.0, 2.0, 12)))))
        else:
            cand = [i for i, o in enumerate(e.oranges) if not o['picked'] and not o.get('unknown')]
            if not cand:
                continue
            e.target_idx = cand[k % len(cand)]
            e.oranges[e.target_idx]['picked'] = True
            _CARRY['path'] = path
            n0 = len(e.percept.get('contact_log', []))
            e._after_pick()
            carry_ranges.append((n0, len(e.percept.get('contact_log', []))))
            out.append(('carry', e._held_idx))
    return e, out, carry_ranges, np.random.get_state()[1].tobytes(), e.np_random.bit_generator.state


SEEDS = [9000, 9003, 9006, 9011, 9020]
tot = dict(firm=0, carry=0, wrist_move_looks=0, motion=0)
same_w = []
for seed in SEEDS:
    e1, r1, _c1, g1, s1 = run(WE, seed)
    eo, ro, cro, go, so = run(W2, seed)
    p1, p2 = dict(e1.percept), dict(eo.percept)
    p1.pop('wrist_look_s', None), p2.pop('wrist_look_s', None)
    same_w.append(eq(p1, p2) and eq(e1.oranges, eo.oranges) and eq(r1, ro) and g1 == go and s1 == so
                  and e1.scene_updates == eo.scene_updates)
    en, rn, crn, gn, sn = run(WC, seed)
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
    po.pop('wrist_look_s', None), pn.pop('wrist_look_s', None)       # wall time
    same = eq(po, pn) and eq(eo.oranges, en.oranges) and eq(ro, rn) and go == gn and so == sn \
        and eo.scene_updates == en.scene_updates
    tot['firm'] += sum(1 for x in cln if x['firm'])
    tot['carry'] += sum(1 for x in cln if x['src'] == 'carry')
    tot['wrist_move_looks'] += en.percept.get('wrist_move_looks', 0)
    tot['motion'] += len(en.percept['motion_log'])
    show(f"tree {seed}: wrist+contact = wrist class (returns, fruit state, percept, RNG, {en.scene_updates} scene "
         f"updates, {en.percept.get('wrist_move_looks', 0)} looks along moves); new keys {sorted(newk)}; "
         f"src='carry' on the {len(in_carry)} carry entries", same and src_ok and newk == NEW_KEYS)
show(f"not vacuous: {tot}", min(tot.values()) > 0)
show(f"W2 = W1 wrist class on the same 5 trees without approaches (first look, looks along moves, contacts, carry)",
     all(same_w))

# ── 4. the reward ──
R0 = 7.0


def fake_parent_step(self, action):
    pc = self.percept
    self._option_primitives = []
    self._ll_predict(np.zeros(3), np.ones(13, bool))
    pc['contact_log'].append(dict(src='path', firm=True))
    self._option_primitives.append(dict(ll_action=0))
    self._ll_predict(np.zeros(3), np.ones(13, bool))
    pc['wood_contact_log'].append(dict(where='approach'))
    self._option_primitives.append(dict(ll_action=1))
    return None, R0, False, False, dict(dt=10.0)


_real_step = PE.step
PE.step = fake_parent_step
try:
    w = CA.CONTACT_WEIGHTS
    e = make(WC, SEEDS[0])
    e._init_perception()
    e._pose_rule = lambda o, m: 0
    _o, r, _t, _tr, info = e.step(0)
    got_p = [p['contact_cost'] for p in e._option_primitives]
    c = make(W2, SEEDS[0])
    c._init_perception()
    c._pose_rule = lambda o, m: 0
    _o, rc, _t, _tr, infoc = c.step(0)
    show(f"reward {r:.4f} = {R0} - 10 x ({w['firm']} + {w['wood']}); per primitive {got_p}; wrist class reward {rc}",
         abs(r - (R0 - 10.0 * (w['firm'] + w['wood']))) < 1e-9 and np.allclose(got_p, [w['firm'], w['wood']])
         and rc == R0 and 'contact_cost' not in infoc)
finally:
    PE.step = _real_step

# ── 5. motion log under the wrist env ──
P = np.array([HOME + 0.1 * j * np.array([1, -1, 1, 0.5, -0.5, 1]) for j in range(5)])
T = np.array([0.0, 0.4, 0.9, 1.5, 2.0])


def jt_msg(P, T):
    names = list(WC.JOINT_NAMES)
    pts = [types.SimpleNamespace(positions=[float(v) for v in q],
                                 time_from_start=types.SimpleNamespace(sec=int(t), nanosec=int(round((t % 1) * 1e9))))
           for q, t in zip(P, T)]
    return types.SimpleNamespace(joint_names=names, points=pts)


RES = types.SimpleNamespace(solution=types.SimpleNamespace(joint_trajectory=jt_msg(P, T)))
saved = {n: PE.__dict__.get(n) for n in ('_step_away', '_contact_stop')}
_real_look = WE._wrist_look
try:
    def fake_step_away(self, charge="approach", touched=()):
        self._cartesian_execute(RES, 2.0)                    # a real (charged) step-away motion
        return 1.5
    PE._step_away = fake_step_away
    flips = {'n': 0}

    def look_once_changes(self, q):
        flips['n'] += 1
        return flips['n'] == 1                               # the first look along the move changes the map
    WE._wrist_look = look_once_changes
    e = make(WC, SEEDS[0])
    e._motion_live = e._wrist_live = False
    WE._wrist_look = _real_look
    e._init_perception()
    WE._wrist_look = look_once_changes
    L = e.percept['motion_log']
    n0 = len(L)
    e._cartesian_execute(RES, 2.0)
    roles = [m['role'] for m in L[n0:]]
    tot5 = CA.motion_totals(e.percept)
    show(f"a wrist look along a move starts a step-away: both logged once, roles {roles} (step-away first: appended "
         f"when its executor returns); totals count both ({tot5['n']} motions)",
         roles == ['step_away', ''] and e.percept['wrist_step_aways'] == 1 and tot5['n'] == len(L))

    def fake_contact_stop(self, *a, **k):
        self.percept.setdefault('contact_stop_log', []).append(dict(kind='fruit', t_stop=1.0))
        self._execute_joint_path([list(p) for p in P[::-1]], list(T))   # the simulated reverse; its look -> step-away
        return None
    PE._contact_stop = fake_contact_stop
    flips['n'] = 0
    n1 = len(L)
    e._contact_stop()
    seg = [(m['role'], bool(m.get('sim_only'))) for m in L[n1:]]
    show(f"the simulated reverse: {seg}: sim_only, and (W2) no wrist looks along it, so no step-away "
         f"({flips['n']} looks)", seg == [('contact_reverse_sim', True)] and flips['n'] == 0)
finally:
    WE._wrist_look = _real_look
    for n, f in saved.items():
        if f is None:
            if n in PE.__dict__:
                delattr(PE, n)
        else:
            setattr(PE, n, f)

# ── W2: looks along the approach ──
from orange_rl.wrist_env_w2 import _until                                 # noqa: E402
PA = np.array([HOME + 0.15 * j * np.array([1, -0.5, 0.8, 0.5, -0.5, 1]) for j in range(7)])
TA = np.array([0.0, 0.3, 0.7, 1.2, 1.8, 2.3, 2.9])
_APP = {}


def fake_approach(self, pose):
    """Stands in for the camera env's approach: the MoveGroup result recorded in _last_exec, its checks done."""
    self._last_exec = dict(planned=True, error_code=_APP['code'], path=[list(q) for q in PA], path_t=list(TA),
                           **({'contact_t': _APP['t_stop']} if _APP.get('t_stop') is not None else {}))
    return _APP['code'] == 1, False


saved = {n: PE.__dict__.get(n) for n in ('_execute_approach', '_step_away')}
_real_look = WE._wrist_look
try:
    PE._execute_approach = fake_approach
    steps = []
    PE._step_away = lambda self, charge="approach", touched=(): steps.append(charge) or 1.0
    seen, change = [], {'on': False}

    def rec_look(self, q):
        seen.append(np.asarray(q, float).copy())
        return change['on']
    hz = None
    res = {}
    for name, cls in (('W1', WE), ('W2', W2), ('W2+C1', WC)):
        WE._wrist_look = _real_look
        e = make(cls, SEEDS[0])
        e._init_perception()
        hz = float(e._wrist.mount.get('look_hz', 5.0))
        WE._wrist_look = rec_look
        out = {}
        for case, code, t_stop in (('ok', 1, None), ('contact', 1, 1.0), ('failed', -1, None)):
            _APP.update(code=code, t_stop=t_stop)
            seen.clear()
            r = e._execute_approach(0)
            out[case] = ([q.copy() for q in seen], r)
        change['on'] = True
        _APP.update(code=1, t_stop=None)
        seen.clear(); steps.clear()
        sc0, dirty0 = e.scene_updates, getattr(e, '_wrist_dirty', False)
        e._execute_approach(0)
        out['change'] = (len(seen), list(steps), e.scene_updates - sc0, getattr(e, '_wrist_dirty', False), dirty0)
        change['on'] = False
        out['counter'] = e.percept.get('wrist_approach_looks')
        res[name] = out
    exp_ok = wcam.path_samples(PA, TA, hz)
    Pc, Tc = _until(PA, TA, 1.0)
    exp_ct = wcam.path_samples(Pc, Tc, hz)
    q_stop = PA[2] + (1.0 - 0.7) / (1.2 - 0.7) * (PA[3] - PA[2])
    for name in ('W2', 'W2+C1'):
        o = res[name]
        show(f"[{name}] approach looks = path_samples of the executed approach ({len(o['ok'][0])} at {hz:g} Hz, end "
             f"included); contact at t_stop 1.0: {len(o['contact'][0])} looks, the last at the stop point; failed "
             f"approach: none; returns unchanged; counter {o['counter']}",
             len(o['ok'][0]) == len(exp_ok) and np.allclose(o['ok'][0], exp_ok)
             and len(o['contact'][0]) == len(exp_ct) and np.allclose(o['contact'][0], exp_ct)
             and np.allclose(o['contact'][0][-1], q_stop) and o['failed'][0] == []
             and o['ok'][1] == (True, False) and o['failed'][1] == (False, False)
             and o['counter'] == len(exp_ok) * 2 + len(exp_ct))
        n_l, st, sc, dirty, dirty0 = o['change']
        show(f"[{name}] a look along the approach that changes the map: scene updated ({sc}), NO step-away "
             f"({st}), reported at the next look (dirty {dirty0} -> {dirty})",
             n_l == len(exp_ok) and st == [] and sc == 1 and dirty and not dirty0)
    show(f"[W1] no looks along the approach (the gap W2 closes): {[len(res['W1'][c][0]) for c in ('ok', 'contact')]}",
         res['W1']['ok'][0] == [] and res['W1']['contact'][0] == [] and res['W1']['counter'] is None)
finally:
    WE._wrist_look = _real_look
    for n, f in saved.items():
        if f is None:
            if n in PE.__dict__:
                delattr(PE, n)
        else:
            setattr(PE, n, f)

# ── 6. runner ──


def proc(code, argv):
    c = f"import sys, os; sys.argv = {['x'] + argv!r}; sys.path.insert(0, {ROOT!r})\n" + code
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get('PYTHONPATH', ''), ORANGE_RL_OPTION_LOG='1')
    r = subprocess.run([sys.executable, '-c', c], capture_output=True, text=True, cwd=ROOT, env=env, timeout=600)
    L = dict(l.split(' ', 1) for l in r.stdout.splitlines() if ' ' in l and l.split(' ', 1)[0].isupper())
    return r.returncode, L, r.stdout + r.stderr


RUNNER = r'''
import orange_rl.run_wrist_contact_eval as W
EV = W.install(); EV2 = W.install()
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as Env
import orange_rl.option_logger as OL
print('CLASS', Env.__name__); print('TAG', EV._TAG, EV2._TAG.count('_contact'), EV2._TAG.count('_wrist'))
print('RUN_DIR', os.path.basename(EV.RUN_DIR)); print('CENSUS', EV._CENSUS_TAG)
print('OPTLOG', OL.condition_name('direct' if '--direct' in sys.argv else 'basket', True, False, touch=True))
print('OBJ', EV.META['objective']['objective_revision'], EV.META['objective']['motion_log_version'])
print('WRIST', EV.META['wrist_camera']['wrist_revision'])
'''
OTHERS = r'''
import importlib
M = importlib.import_module(sys.argv.pop(1))
EV = M.install()
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as Env
print('CLASS', Env.__name__); print('RUN_DIR', os.path.basename(EV.RUN_DIR)); print('CENSUS', EV._CENSUS_TAG)
'''
for cyc, extra in (('basket', []), ('fruit to fruit', ['--direct'])):
    argv = ['--perception'] + extra + ['--trees', '3', '--arms', 'nearest']
    rc, L, out = proc(RUNNER, argv)
    opt = ('direct' if extra else 'basket') + '_perception_touch_wrist_contact'
    good = (rc == 0 and L.get('CLASS') == 'ClusterFullTreeWristContactEnv'
            and L.get('TAG', '').endswith('_wrist_contact 1 1') and L.get('RUN_DIR', '').endswith('_wrist_contact')
            and L.get('CENSUS', '').endswith('_wrist') and L.get('OPTLOG') == opt
            and L.get('OBJ') == 'C1 2' and L.get('WRIST') == 'W2')
    show(f"[{cyc}] runner: {L.get('CLASS')}; {L.get('RUN_DIR')}; census tag {L.get('CENSUS')} (= the wrist runs'); "
         f"option logs {L.get('OPTLOG')}; objective {L.get('OBJ')}; wrist {L.get('WRIST')}; install() idempotent"
         + ('' if good else '\n' + out[-2500:]), good)
    for mod, cls, suffix, census in (('orange_rl.run_wrist_eval', 'ClusterFullTreeWristEnv', '_wrist', '_wrist'),
                                     ('orange_rl.run_contact_eval', 'ClusterFullTreeContactEnv', '_contact', '')):
        rc, L, out = proc(OTHERS, [mod] + argv)
        good = (rc == 0 and L.get('CLASS') == cls and L.get('RUN_DIR', '').endswith(suffix)
                and not L.get('RUN_DIR', '').endswith('_wrist_contact')
                and L.get('CENSUS', '').endswith(census) and not L.get('CENSUS', '').endswith('_contact'))
        show(f"[{cyc}] {mod.split('.')[-1]} unchanged: {L.get('CLASS')}, {L.get('RUN_DIR')}, census {L.get('CENSUS')}"
             + ('' if good else '\n' + out[-2000:]), good)
print("\nALL PASS" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
