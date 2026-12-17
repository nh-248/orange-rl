"""Offline check of the order level's forecast switch + forecast log (order_c1_env.py) and the scorer
(forecast_check.py) (agri-ws-17, 2026-12-11; POST-CHAIN QUEUE step 4). No ROS, no simulator: the selector, masks,
observations and the parent step are stubbed.
  1. NOTHING EXISTING CHANGED: against the merge commit this branch starts from, the existing files are unchanged
     except set_policy.py (count classes appended, check_set_count.py) and check_legacy.py (module count).
  2. THE CLASS: ForecastModeMixin, then the contact mixin, then the camera env; ENV_REVISION = the camera env's;
     OBJECTIVE_REVISION C1; FORECAST_MODE defaults to 'best'.
  3. MODES: 'best' = the parent's R53 value exactly, from ONE sweep shared with the log (counted); 'off' returns {};
     'rule' without an executing rule = best; 'rule' with 'shortest' = Q at argmin(travel) over the legal poses (ties -> lowest index; no legal pose ->
     skip); an unsupported rule or travel inputs off -> refused.
  4. LOG: one entry per fruit decision with the chosen fruit's rows, the outcome, picked, contact cost, dt, the
     first executed pose and whether it equals the derived rule pose; LEAVE logged as "leave"; the step's return
     values are the parent's, unchanged.
  6. γ: the cost is discounted with the pick's own factor, also with an end stow; 7. the wrappers (own processes),
     incl. the γ demonstrations' rewards; 8. F-CF scoring.
  5. SCORER on synthetic logs with known answers: a perfectly ordered forecast -> 100% ranking, a reversed one -> 0%,
     a constant one -> 50%; pays accuracy, base rate and balanced accuracy as computed by hand; realized gain uses rho.
Usage: python3 offline_checks/check_order_c1.py"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import torch                                                         # noqa: E402
from orange_rl import order_c1_env as OC                             # noqa: E402
from orange_rl import forecast_check as FC                           # noqa: E402
from orange_rl.contact_aware import ContactAwareMixin, OBJECTIVE_REVISION   # noqa: E402
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv   # noqa: E402
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv   # noqa: E402

FAILS = []


def show(msg, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(msg)


def git(*a):
    return subprocess.run(['git', '-C', HERE, *a], capture_output=True, text=True).stdout


# 1. the branch's changes to EXISTING files
base = git('log', '--format=%H', '--grep', '^Merge branch wrist-contact', '-n', '1').strip()
changed = [l.split('\t') for l in git('diff', '--name-status', base, 'HEAD').splitlines() if l]
changed += [['M', p] for p in git('diff', '--name-only').split()]          # uncommitted edits too
existing = sorted({p for s, p in changed if s != 'A' and not p.startswith('docs/')
                   and subprocess.run(['git', '-C', HERE, 'cat-file', '-e', f'{base}:{p}']).returncode == 0})
new = sorted({p for s, p in changed if s == 'A'} | set(git('ls-files', '--others', '--exclude-standard').split()))
# run_hier_eval_only.py may carry ONLY additions (the opt-in fgreedy arm, 2026-12-15): no line removed or changed
_num = git('diff', '--numstat', base, '--', 'orange_rl/run_hier_eval_only.py').split()
_wt = subprocess.run(['git', '-C', HERE, 'diff', '--numstat', '--', 'orange_rl/run_hier_eval_only.py'],
                     capture_output=True, text=True).stdout.split()
_only_added = (not _num or _num[1] == '0') and (not _wt or _wt[1] == '0')
show(f'existing files changed since the merge ({base[:7]}): only set_policy.py, check_legacy.py and run_hier_eval_only.py '
     f'(additions only: {_only_added}) ({existing})',
     set(existing) <= {'orange_rl/set_policy.py', 'offline_checks/check_legacy.py', 'orange_rl/run_hier_eval_only.py'}
     and _only_added)
print(f'      new files: {new}')

# 2. the class
C = OC.ClusterFullTreeOrderC1Env
mro = C.__mro__
show('MRO: ForecastModeMixin, DiscountedC1Mixin, ContactAwareMixin, the camera env (then the order-level env)',
     mro[1] is OC.ForecastModeMixin and mro[2] is OC.DiscountedC1Mixin and mro[3] is ContactAwareMixin
     and mro[4] is ClusterFullTreePerceptionEnv and ClusterFullTreeHierEnv in mro)
show('ENV_REVISION = the camera env\'s; OBJECTIVE_REVISION C1; FORECAST_MODE default best',
     C.ENV_REVISION == ClusterFullTreePerceptionEnv.ENV_REVISION and C.OBJECTIVE_REVISION == OBJECTIVE_REVISION == 'C1'
     and C.FORECAST_MODE == 'best')


# 3. modes, on a stubbed instance (no __init__: no ROS)
class StubQ:
    device = 'cpu'

    def __init__(self, table):
        self.table = table                                           # {first obs value (fruit id): q row}

    def q_net(self, x):
        return torch.as_tensor(np.stack([self.table[int(round(float(r[0])))] for r in x.numpy()]), dtype=torch.float32)


def stub(mode, rule, masks, travel, qtab, cls=None):
    """Census path: _ll_pose_mask_for / _ll_obs_for (first obs value = fruit id). EXECUTION path (what step() does):
    a fresh IK sweep, _pose_masks (exec_masks, and it RESETS the target's failed-pose memory, as the real one may),
    _ll_obs_now (first obs value = 100 + fruit id: other Q rows), and the executing rule (argmin of live_dist)."""
    e = object.__new__(cls or C)
    e.FORECAST_MODE, e._pose_rule_name = mode, rule
    e.N_POSES, e.PICK_REWARD, e.LL_TRAVEL_INPUT, e.LL_FORECAST, e.LL_FREE_SKIP = 12, 10.0, True, True, True
    e.LL_HIDDEN_INPUT, e.use_ik_mask = True, True
    e._ll_model = StubQ(qtab)
    e._scene_version, e._joint_positions = 0, np.zeros(6)
    e.oranges = [dict(pos=np.array([i, 0, 0.0])) for i in range(len(masks))]
    e.target_idx, e.orange_position, e._cached_ik_mask, e._mask_config = None, None, 'CACHE0', 'CONFIG0'
    e._ll_pose_mask_for = lambda i: masks[i]
    e._ll_obs_for = lambda i, m: np.r_[float(i), np.zeros(27), travel[i], np.zeros(12)].astype(np.float32)
    def sweep():
        e._mask_config = 'SWEPT'
        return 'SWEEP'
    def pmask(apply_failed=True):
        o = e.oranges[e.target_idx]
        o['failed_poses'], o['failed_cfg'] = set(), None                 # the real reset, a side effect
        return exec_masks[e.target_idx]
    e._compute_ik_feasibility_mask = sweep
    e._pose_masks = pmask
    e._draw = {}
    def obs_now():                       # the fruit's draw d of a live replay: marker 100 * (1 + d % 3) + fruit
        d = e._draw.get(e.target_idx, 0)
        e._draw[e.target_idx] = d + 1
        return np.r_[100.0 * (1 + d % 3) + e.target_idx, np.zeros(51)].astype(np.float32)
    e._ll_obs_now = obs_now
    def act(obs, m):
        legal = np.flatnonzero(np.asarray(m)[:12])
        i = int(round(float(obs[0]))) % 100
        return 12 if not len(legal) else int(legal[np.argmin(live_dist[i][legal])])
    e._pose_rule = act if rule is not None else None
    return e


rng = np.random.default_rng(0)
masks, travel, qtab = [], [], {}
for i in range(4):
    m = np.zeros(13, bool)
    m[rng.choice(12, size=3 + i % 2, replace=False)] = True
    m[12] = True                                                     # free skip
    masks.append(m)
    t = np.full(12, 3.0, np.float32)
    t[m[:12]] = rng.uniform(0.2, 2.0, m[:12].sum())
    travel.append(t)
    qtab[i] = rng.normal(size=13) * 5
m4 = np.zeros(13, bool); m4[12] = True                               # fruit 4: no legal pose
masks.append(m4); travel.append(np.full(12, 3.0, np.float32)); qtab[4] = rng.normal(size=13) * 5
t5 = np.full(12, 3.0, np.float32); m5 = np.zeros(13, bool); m5[[2, 7]] = True; m5[12] = True
t5[[2, 7]] = 1.0                                                     # fruit 5: a travel tie -> lowest index (2)
masks.append(m5); travel.append(t5); qtab[5] = rng.normal(size=13) * 5
idxs = list(range(6))
# the EXECUTION view differs from the census view (as in the 2026-12-11 smoke): other legal poses (fruit 0: none at
# all -> skip; fruit 3: a different set) and live distances that differ from the capped travel inputs
exec_masks = [m.copy() for m in masks]
exec_masks[0][:12] = False
exec_masks[3][:12] = False; exec_masks[3][[1, 5, 9]] = True
live_dist = {i: rng.uniform(0.1, 12.0, 12) for i in idxs}
for i in idxs:
    for base in (100, 200, 300):
        qtab[base + i] = rng.normal(size=13) * 5


def expect_rule(i):
    m = exec_masks[i]
    legal = np.flatnonzero(m[:12])
    a = 12 if not len(legal) else int(legal[np.argmin(live_dist[i][legal])])
    return qtab[100 + i][a] / 10.0, a


e = stub('best', 'shortest', masks, travel, qtab)
parent = ClusterFullTreeHierEnv._ll_forecasts(e, idxs)                 # R53's own code on the same stub
mine = e._ll_forecasts(idxs)
show("'best' = the parent's R53 value exactly (masked max Q / PICK_REWARD, non-finite -> 0; 6 fruit)",
     set(parent) == set(mine) and all(parent[i] == mine[i] for i in idxs))
e2 = stub('best', 'shortest', masks, travel, qtab)
calls = [0]
_ofor = e2._ll_obs_for
e2._ll_obs_for = lambda i, m: (calls.__setitem__(0, calls[0] + 1), _ofor(i, m))[1]
e2._ll_forecasts(idxs); e2._ll_forecasts(idxs); e2._fc_rows(idxs)      # observation built twice + the log
show(f"'best': ONE selector sweep per decision state shared by the observation and the log ({calls[0]} "
     f"observations built for {len(idxs)} fruit)", calls[0] == len(idxs))
show("'off' returns {}", stub('off', 'shortest', masks, travel, qtab)._ll_forecasts(idxs) == {})
er = stub('rule', 'shortest', masks, travel, qtab)
CFG2 = np.full(6, 0.5)
er.oranges[2]['failed_poses'], er.oranges[2]['failed_cfg'] = {4, 7}, CFG2
fr = er._ll_forecasts(idxs)
ok = all(np.isclose(fr[i], expect_rule(i)[0], atol=1e-6) for i in idxs)
rows = er._fc_rows(idxs)
show("'rule' + shortest = Q of the EXECUTION observation at the pose the executing rule picks on the EXECUTION mask "
     "(6 fruit; incl. no live legal pose -> skip, a legal set that differs from the census one)",
     ok and all(rows[i][4] == expect_rule(i)[1] for i in idxs) and rows[0][4] == 12)
show("'rule': the target, the IK-mask cache and the fruit's failed-pose memory are restored after each query",
     er.target_idx is None and er.orange_position is None and er._cached_ik_mask == 'CACHE0'
     and er._mask_config == 'CONFIG0' and er.oranges[2]['failed_poses'] == {4, 7}
     and er.oranges[2]['failed_cfg'] is CFG2 and 'failed_poses' not in er.oranges[1])
show("rows: best = max legal Q / 10, n_legal and shortest travel (rad) as built",
     all(np.isclose(rows[i][0], np.max(np.where(masks[i], qtab[i], -np.inf)) / 10, atol=1e-6)
         and rows[i][2] == int(masks[i][:12].sum()) for i in idxs)
     and np.isclose(rows[0][3], np.min(travel[0][masks[0][:12]]) * np.pi, atol=1e-5))
def live_max(i, base):
    return np.max(np.where(exec_masks[i], qtab[base + i], -np.inf)) / 10.0


el = stub('live', None, masks, travel, qtab)                       # R150: the selector executes
fl = el._ll_forecasts(idxs)
rl = el._fc_rows(idxs)
show("'live' (K = 1) = the selector's max Q on ONE live replay / 10; the live argmax pose recorded; no a_rule",
     all(np.isclose(fl[i], 0.0 if not np.isfinite(live_max(i, 100)) else live_max(i, 100), atol=1e-6) for i in idxs)
     and all(rl[i][4] == -1 and rl[i][1] is not None and not np.isfinite(rl[i][1]) for i in idxs))
e3 = stub('live', None, masks, travel, qtab); e3.FORECAST_K = 3
f3 = e3._ll_forecasts(idxs)
want3 = {i: np.nanmean([live_max(i, b) for b in (100, 200, 300)]) for i in idxs}
show(f"'live' K = 3: every draw logged (row[9] = {len(e3._fc_rows(idxs)[0][9])} values)", len(e3._fc_rows(idxs)[0][9]) == 3)
show("'live' with K = 3 = the mean of the selector's max Q over 3 independent live replays",
     all(np.isclose(f3[i], 0.0 if not np.isfinite(want3[i]) else want3[i], atol=1e-6) for i in idxs))
try:
    stub('rule', None, masks, travel, qtab)._ll_forecasts(idxs); refused0 = False
except ValueError:
    refused0 = True
bad = stub('rule', 'random', masks, travel, qtab)
try:
    bad._ll_forecasts(idxs); refused = False
except ValueError:
    refused = True
refused2 = refused0
show("refused: 'rule' while the selector executes (it is the shortest ablation's forecast); an unsupported "
     "executing rule ('random')", refused and refused2)


# 4. the log, with a stubbed parent step
class FakeParent:
    def step(self, action):
        self._option_primitives = [dict(ll_action=self._exec_pose)]
        return 'OBS', 1.5, False, False, dict(outcome='picked', contact_cost=0.4, dt=12.0)


class T(OC.ForecastModeMixin, FakeParent):
    pass


t = stub('rule', 'shortest', masks, travel, qtab, cls=T)
t.percept, t._hl_steps = {}, 3
t._fc_shown = lambda: idxs
t._is_leave = lambda a: a == 20
t.action_masks = lambda: np.ones(21, bool)
rows_t = t._fc_rows(idxs)
t._exec_pose = rows_t[1][4]
ret = t.step(1)
t._exec_pose = 99
t.step(2)
t.step(20)
log = t.percept['forecast_log']
r0 = log[0]
show('log v2: the step returns the parent\'s values; one entry per decision; chosen fruit rows; outcome, picked, cost, dt; '
     'executing policy and K',
     ret == ('OBS', 1.5, False, False, dict(outcome='picked', contact_cost=0.4, dt=12.0)) and len(log) == 3
     and r0['chosen'] == 1 and r0['picked'] == 1 and r0['contact_cost'] == 0.4 and r0['dt'] == 12.0
     and np.isclose(r0['fruit']['1'][1], rows_t[1][1]) and t.percept['forecast_log_version'] == 2
     and r0['executing'] == 'shortest' and r0['K'] == 1 and len(r0['fruit']['1']) == 10
     and len(r0['fruit']['1'][9]) == 1 and t.percept.get('forecast_computes', 0) >= 1)
show('log v2: pred_pose = the executing policy\'s pose on draw 1; pose_draw2 from one more replay (self_match); '
     'exec_match True when executed = predicted, False when not; LEAVE logged as "leave"',
     r0['pred_pose'] == rows_t[1][4] and r0['self_match'] is True and r0['exec_match'] is True
     and log[1]['exec_match'] is False and log[2]['chosen'] == 'leave' and 'pred_pose' not in log[2])
tl = stub('live', None, masks, travel, qtab, cls=T)
tl.percept, tl._hl_steps = {}, 0
tl._fc_shown = lambda: idxs
tl._is_leave = lambda a: a == 20
tl.action_masks = lambda: np.ones(21, bool)
rl2 = tl._fc_rows(idxs)
tl._exec_pose = rl2[2][6]
tl.step(2)
l0 = tl.percept['forecast_log'][0]
d2_pose = int(np.argmax(np.where(exec_masks[2], qtab[200 + 2], -np.inf)))
show(f"log v2, selector executing: pred_pose = the live argmax (draw 1) {l0['pred_pose']}, pose_draw2 = the argmax on "
     f"the next draw {l0['pose_draw2']} (expected {d2_pose}), exec_match {l0['exec_match']}",
     l0['executing'] == 'selector' and l0['pred_pose'] == rl2[2][6] and l0['pose_draw2'] == d2_pose
     and l0['exec_match'] is True and l0['self_match'] == (rl2[2][6] == d2_pose))


# 5. the scorer on synthetic logs
def curves_from(trees):
    out = []
    for seed, recs in trees.items():
        fl = [dict(chosen=i, picked=p, contact_cost=c, dt=dt, fruit={str(i): [fb, fr_, 3, 1.0, 0]})
              for i, (fb, fr_, p, c, dt) in enumerate(recs)]
        out.append(dict(seed=seed, percept=dict(forecast_log=fl)))
    return out


rho = 3600.0                                                          # 1 fruit per second
trees = {s: [(g, g, 1, 0.0, 1.0 - g) for g in np.linspace(0.1, 0.9, 5)] for s in range(10)}   # r = g: perfect
with tempfile.TemporaryDirectory() as td:
    def run(tr, flip=False, const=False):
        cv = curves_from(tr)
        for e_ in cv:
            for rec in e_['percept']['forecast_log']:
                v = rec['fruit'][str(rec['chosen'])]
                if flip:
                    v[0], v[1] = -v[0], -v[1]
                if const:
                    v[0] = v[1] = 0.3
        p = os.path.join(td, 'c.json')
        json.dump(dict(meta={}, curves=dict(arm=cv)), open(p, 'w'))
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            return FC.main([p, '--rho', str(rho), '--boot', '200'])['arm']
    good, rev, const = run(trees), run(trees, flip=True), run(trees, const=True)
    show(f"scorer ranking: perfect {100 * good['a_rule']['ranking']:.0f}%, reversed {100 * rev['a_rule']['ranking']:.0f}%, "
         f"constant {100 * const['a_rule']['ranking']:.0f}% (expect 100 / 0 / 50); pairs {good['a_rule']['pairs']} (10 x 10)",
         np.isclose(good['a_rule']['ranking'], 1) and np.isclose(rev['a_rule']['ranking'], 0)
         and np.isclose(const['a_rule']['ranking'], 0.5) and good['a_rule']['pairs'] == 100)
    # pays: r = 1 - 0 - 1*dt; dt chosen so r = +-0.5; forecast signs chosen to give 3 right of 4
    tr2 = {s: [(+0.2, +0.2, 1, 0.0, 0.5), (+0.2, +0.2, 1, 0.0, 1.5), (-0.2, -0.2, 1, 0.0, 1.5),
               (-0.2, -0.2, 1, 0.0, 0.5)] for s in range(4)}
    for s in tr2:
        tr2[s][3] = (-0.2, -0.2, 1, 0.0, 1.5)                         # r -0.5, forecast negative: right
    pay = run(tr2)['a_rule']
    # per tree: r = [+.5, -.5, -.5, -.5], f>0 = [T, T, F, F] -> right 3 / 4; base rate 1/4; balanced (1 + 2/3) / 2
    show(f"scorer pays accuracy {100 * pay['pays']:.0f}% (75), base rate {100 * pay['base_rate']:.0f}% (25), "
         f"balanced {100 * pay['balanced']:.1f}% (83.3); realized gain uses rho",
         np.isclose(pay['pays'], 0.75) and np.isclose(pay['base_rate'], 0.25) and np.isclose(pay['balanced'], 5 / 6))



# 6. the γ learner's cost discount (DiscountedC1Mixin) on a stubbed parent
class P2:
    avg, stow, SMDP_GAMMA, SMDP_T0 = True, 0.0, 0.8, 10.0

    def _average_reward(self):
        return self.avg

    def _transition_discount(self, dt):
        return 1.0 if self.avg else self.SMDP_GAMMA ** (dt / self.SMDP_T0)

    def step(self, a):                    # the parent: pick paid at gamma^(dt/T0) BEFORE the stow; info after it
        dt = 10.0
        r = 10.0 * 1 * self._transition_discount(dt) - 10.0 * 0.4          # pick - the contact mixin's 10 * cost
        info = dict(contact_cost=0.4, dt=dt + self.stow, end_stow_s=self.stow,
                    discount=self._transition_discount(dt + self.stow))
        return 'O', r, False, False, info


class D(OC.DiscountedC1Mixin, P2):
    PICK_REWARD = 10.0


d = D()
r_avg = d.step(0)[1]
d.avg = False
r_disc = d.step(0)[1]
d.stow = 5.0
r_stow = d.step(0)[1]
show(f'6. DiscountedC1Mixin: average reward unchanged ({r_avg}); discounted = 10 * (1 - 0.4) * 0.8 = {r_disc:.2f}; '
     f'with a 5 s end stow still {r_stow:.2f} (the cost discounted with the pick\'s own factor)',
     r_avg == 10.0 - 4.0 and np.isclose(r_disc, 4.8) and np.isclose(r_stow, 4.8))

# 7. the wrappers, in their own processes, results redirected to a temporary folder (ORANGE_RL_RESULTS)
PROBE_TR = r"""
import sys, json, os
sys.path.insert(0, sys.argv[1]); sys.argv = ['x'] + sys.argv[2:]
import orange_rl.train_order_contact as T
RH = T.install()
import orange_rl.cluster_full_tree_perception_env as PM, orange_rl.imitation as IM, orange_rl.option_logger as OL
from orange_rl.set_policy import SetDQNPolicyCount
m = json.load(open(os.path.join(RH.OUT_DIR, RH.MODEL_PREFIX + '_c1_meta.json')))
print(json.dumps(dict(cls=PM.ClusterFullTreePerceptionEnv.__name__, mode=PM.ClusterFullTreePerceptionEnv.FORECAST_MODE,
    count=RH.SetDQNPolicy is SetDQNPolicyCount, rho=RH.RHO_FRUIT_PER_H, cap=RH.TIME_CAP_S, leave=RH.DEMO_LEAVE_RULE,
    prefix=RH.MODEL_PREFIX, demo=os.path.basename(RH.DEMO_FILE), collect=IM.collect_demos.__qualname__,
    cond=OL.condition_name('direct', True, touch=True), meta_mode=m['forecast_mode'], meta_gamma=m['gamma_per_10s'],
    budget=getattr(RH, 'TIME_BUDGET_S', None), fixed_gamma=RH.FIXED_GAMMA)))
"""
PROBE_EV = r"""
import sys, json
sys.path.insert(0, sys.argv[1]); sys.argv = ['x'] + sys.argv[2:]
import orange_rl.run_order_contact_eval as E
EV = E.install()
import orange_rl.cluster_full_tree_perception_env as PM
print(json.dumps(dict(cls=PM.ClusterFullTreePerceptionEnv.__name__, tag=EV._TAG, run=EV.RUN_DIR,
    meta=EV.META.get('order_c1'), obj=(EV.META.get('objective') or {}).get('objective_revision'))))
"""
with tempfile.TemporaryDirectory() as td:
    envv = dict(os.environ, ORANGE_RL_RESULTS=td, ORANGE_RL_OPTION_LOG='0')
    def probe(code, *args):
        o = subprocess.run([sys.executable, '-c', code, HERE, *args], capture_output=True, text=True, env=envv)
        try:
            return json.loads(o.stdout.strip().splitlines()[-1])
        except Exception:
            print(o.stdout[-600:], o.stderr[-1500:])
            return {}
    # the constants files the frozen c1_order_constants.py writes after o1_cal (R150): direct, and direct _short
    rev = subprocess.run([sys.executable, '-c', 'import sys; sys.path.insert(0, sys.argv[1]); from orange_rl import '
                          'paths; print(paths.results_root())', HERE], capture_output=True, text=True,
                         env=envv).stdout.strip().splitlines()[-1]
    os.makedirs(os.path.join(rev, 'analysis'), exist_ok=True)
    json.dump(dict(rho_fruit_per_h=150.5, time_cap_s=205), open(os.path.join(rev, 'analysis', 'c1_order_constants_d.json'), 'w'))
    json.dump(dict(rho_fruit_per_h=151.5, time_cap_s=210), open(os.path.join(rev, 'analysis', 'c1_order_constants_d_short.json'), 'w'))
    t = probe(PROBE_TR, '--perception', '--direct', '--low-level', '/nonexistent/sel', '--forecast', 'live',
              '--imitation', '--free-finetune')
    show(f"7a. trainer (fruit to fruit, selector, live): class {t.get('cls')}, mode {t.get('mode')}, count network "
         f"{t.get('count')}, rho {t.get('rho')}, cap {t.get('cap')} (from the constants file), leave {t.get('leave')}",
         t.get('cls') == 'ClusterFullTreeOrderC1Env' and t.get('mode') == 'live' and t.get('count') is True
         and t.get('rho') == 150.5 and t.get('cap') == 205 and t.get('leave') == 'never')
    show(f"7b. trainer names: models {t.get('prefix')}, demos {t.get('demo')}, option logs {t.get('cond')}; "
         f"C1 demo collector; meta sidecar written",
         t.get('prefix', '') == 'hier_v9ifdpt_cnt_fclive_k1_plsel_contact'
         and t.get('demo') == 'demos_nearest_v9dpt_plsel_fclive_k1_contact.npz'
         and t.get('cond', '').endswith('_contact') and 'collect_demos' in t.get('collect', '') and '_collect_c1' in t.get('collect', '')
         and t.get('meta_mode') == 'live' and t.get('meta_gamma') is None)
    ts = probe(PROBE_TR, '--perception', '--direct', '--low-level', '/nonexistent/sel', '--forecast', 'rule',
               '--pose-level', 'shortest', '--forecast-k', '1', '--imitation', '--free-finetune')
    show(f"7h. trainer, the shortest ABLATION: rho {ts.get('rho')}, cap {ts.get('cap')} (its own _short constants), "
         f"prefix {ts.get('prefix')}",
         ts.get('rho') == 151.5 and ts.get('cap') == 210
         and ts.get('prefix', '') == 'hier_v9ifdpt_cnt_fcrule_k1_plshort_contact')
    om = subprocess.run([sys.executable, '-c', PROBE_TR, HERE, '--perception', '--direct', '--low-level', 'x',
                         '--forecast', 'live', '--pose-level', 'shortest'], capture_output=True, text=True, env=envv)
    om2 = subprocess.run([sys.executable, '-c', PROBE_TR, HERE, '--perception', '--direct', '--low-level', 'x',
                          '--forecast', 'rule'], capture_output=True, text=True, env=envv)
    show('7i. trainer refuses a forecast that describes another actor: shortest + live, selector + rule (R150)',
         om.returncode != 0 and 'another actor' in om.stderr + om.stdout
         and om2.returncode != 0 and 'another actor' in om2.stderr + om2.stdout)
    ob = subprocess.run([sys.executable, '-c', PROBE_TR, HERE, '--perception', '--low-level', 'x', '--forecast', 'live'],
                        capture_output=True, text=True, env=envv)
    tb = probe(PROBE_TR, '--perception', '--low-level', '/nonexistent/sel', '--forecast', 'best', '--smoke')
    show(f"7c. trainer refuses a real run without its constants file (basket); a smoke uses the shortest-run values "
         f"(rho {tb.get('rho')}, cap {tb.get('cap')})",
         ob.returncode != 0 and 'missing' in ob.stderr + ob.stdout and tb.get('rho') == 124.8 and tb.get('cap') == 363)
    tg = probe(PROBE_TR, '--perception', '--direct', '--low-level', '/nonexistent/sel', '--forecast', 'live',
               '--discounted', '--gamma', '0.8')
    PROBE_G = PROBE_TR.split('m = json.load')[0] + r'''
import numpy as np
p = os.path.join(RH.OUT_DIR, 'g_demo_test.npz')
np.savez(p, picked=np.array([0.7, -0.125]), dt=np.array([20.0, 10.0]), end_stow_s=np.array([5.0, 0.0]),
         rew=np.zeros(2), disc=np.zeros(2))
d = IM.load_demos(p)
print(json.dumps(dict(rew=d['rew'].tolist(), disc=d['disc'].tolist())))
'''
    gd = probe(PROBE_G, '--perception', '--direct', '--low-level', '/nonexistent/sel', '--forecast', 'live',
               '--discounted', '--gamma', '0.8')
    want_r = [10 * 0.7 * 0.8 ** 1.5, 10 * -0.125 * 0.8 ** 1.0]
    show(f"7g. γ demonstrations: rew {np.round(gd.get('rew', []), 4).tolist()} (pick and cost to the option's end "
         f"before the stow: {np.round(want_r, 4).tolist()}), disc {np.round(gd.get('disc', []), 4).tolist()} (whole dt)",
         np.allclose(gd.get('rew', [0]), want_r, atol=1e-4) and np.allclose(gd.get('disc', [0]), [0.8 ** 2, 0.8], atol=1e-5))
    show(f"7d. trainer γ learner: prefix {tg.get('prefix')}, time limit {tg.get('budget')} s (= the cap), "
         f"fallback gamma {tg.get('fixed_gamma')}, meta gamma {tg.get('meta_gamma')}",
         tg.get('prefix', '') == 'hier_v9gdpt_cnt_fclive_k1_plsel_g0.8_contact' and tg.get('budget') == 205
         and tg.get('fixed_gamma') == 0.8 and tg.get('meta_gamma') == 0.8)
    o = subprocess.run([sys.executable, '-c', PROBE_TR, HERE, '--perception', '--low-level', 'x', '--forecast', 'live',
                        '--gamma', '0.8'], capture_output=True, text=True, env=envv)
    show('7e. trainer refuses --gamma without --discounted', o.returncode != 0 and 'go together' in o.stderr + o.stdout)
    ev = probe(PROBE_EV, '--perception', '--direct', '--pose-rule', 'shortest', '--forecast', 'rule',
               '--trees', '60', '--arms', 'nearest')
    show(f"7f. evaluator: class {ev.get('cls')}, tag {ev.get('tag')}, objective {ev.get('obj')}, META order_c1 "
         f"{ev.get('meta')}", ev.get('cls') == 'ClusterFullTreeOrderC1Env' and ev.get('tag', '').endswith('_order_fcrule_k1_contact')
         and ev.get('obj') == 'C1' and (ev.get('meta') or {}).get('forecast_mode') == 'rule')

# 8. F-CF scoring (run_fcf_eval.score) on synthetic trees with known answers
from orange_rl import run_fcf_eval as FCF                             # noqa: E402
def fcf_tree(seed, gains, fc, nearest, rep1=None, bad=None):
    att = [dict(fruit=f, rep=0, same_state=(f != bad), legal=True, picked=1, contact_cost=0.0, dt=1.0 - g)
           for f, g in gains.items()]
    if rep1:
        att += [dict(fruit=f, rep=1, same_state=True, legal=True, picked=1, contact_cost=0.0, dt=1.0 - g)
                for f, g in rep1.items()]
    return dict(seed=seed, candidates=list(gains), nearest=nearest,
                rows={str(f): [fc[f], fc[f], 3, 1.0, 0] for f in gains}, attempts=att)
trees = [fcf_tree(s, {0: 0.1, 1: 0.5, 2: 0.9}, {0: 0.0, 1: 0.4, 2: 0.8}, nearest=0, rep1={0: 0.1, 1: 0.5, 2: 0.9})
         for s in range(6)]
trees.append(fcf_tree(99, {0: 0.1, 1: 0.5, 9: 0.95}, {0: 0.0, 1: 0.4, 9: 5.0}, nearest=1, bad=9))   # 9: other state
with tempfile.TemporaryDirectory() as td:
    pth = os.path.join(td, 'fcf.json')
    json.dump(dict(meta=dict(rho_fruit_per_h=3600.0), trees=trees), open(pth, 'w'))
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        sc = FCF.score(pth, n_boot=200)
show(f"8. F-CF score: ranking {100 * sc['a_rule'][0]:.0f}% (100), top-1 {100 * sc['a_rule'][1]:.0f}% (100), regret "
     f"{sc['a_rule'][3]:.2f} (0); nearest top-1 {100 * sc['nearest'][1]:.0f}% (1/7: right only on the tree whose "
     f"best attempt came from another state), regret {sc['nearest'][3]:.3f} (6 x 0.8 / 7 = {6 * 0.8 / 7:.3f}); repeat ceiling {100 * sc['repeat'][0]:.0f}% (100); "
     f"an attempt from another state left out",
     np.isclose(sc['a_rule'][0], 1) and np.isclose(sc['a_rule'][1], 1) and np.isclose(sc['a_rule'][3], 0)
     and np.isclose(sc['nearest'][1], 1 / 7) and np.isclose(sc['nearest'][3], 6 * 0.8 / 7)
     and np.isclose(sc['repeat'][0], 1))
class SU:
    _joint_positions = np.zeros(6) + 0.1234
    _scene_version = 3
    oranges = [dict(pos=np.array([0.1, 0.2, 0.3]), picked=False), dict(pos=np.array([1.0, 0, 0]), unknown=True)]
s1 = FCF.signature(SU())
SU._scene_version = 99                                                  # a session counter: ignored
s_same = FCF.signature(SU())
SU._joint_positions = SU._joint_positions + 0.005                       # settle jitter within 0.01 rad: same
s_jit = FCF.signature(SU())
SU._joint_positions = SU._joint_positions + 0.05
s_far = FCF.signature(SU())
show('8b. state comparison: ignores the scene counter and unknown fruit; joints within 0.01 rad are the same state, '
     '0.05 rad is not', FCF.state_diff(s1, s_same)[0] and FCF.state_diff(s1, s_jit)[0]
     and not FCF.state_diff(s1, s_far)[0] and len(s1[1]) == 1)

# 9. --extra-trees (Rules B / C): reset seeds 9400-9459, own folder, META trees; refused with the other tree sets
PROBE_X = r'''
import sys, json
sys.path.insert(0, sys.argv[1]); sys.argv = ['x'] + sys.argv[2:]
import orange_rl.run_order_contact_eval as E
EV = E.install()
import orange_rl.run_hier_experiments as RH
print(json.dumps(dict(base=RH.EVAL_SEED_BASE, ev=EV.EVAL_SEED_BASE, tag=EV._TAG, trees=EV.META.get('trees'))))
'''
with tempfile.TemporaryDirectory() as td:
    envv = dict(os.environ, ORANGE_RL_RESULTS=td, ORANGE_RL_OPTION_LOG='0')
    o = subprocess.run([sys.executable, '-c', PROBE_X, HERE, '--perception', '--direct', '--pose-rule', 'shortest',
                        '--forecast', 'rule', '--trees', '60', '--arms', 'learned', '--models', 'hier_m',
                        '--extra-trees'], capture_output=True, text=True, env=envv)
    x = json.loads(o.stdout.strip().splitlines()[-1]) if o.returncode == 0 else {}
    o2 = subprocess.run([sys.executable, '-c', PROBE_X, HERE, '--perception', '--pose-rule', 'shortest', '--forecast',
                         'rule', '--selection-trees', '--trees', '30', '--extra-trees'], capture_output=True, text=True,
                        env=envv)
    o3 = subprocess.run([sys.executable, '-c', PROBE_X, HERE, '--perception', '--pose-rule', 'shortest', '--forecast',
                         'rule', '--trees', '60'], capture_output=True, text=True, env=envv)
    x3 = json.loads(o3.stdout.strip().splitlines()[-1]) if o3.returncode == 0 else {}
show(f"9. --extra-trees: reset seeds from {x.get('base')} (evaluator {x.get('ev')}), tag {x.get('tag')}, META trees "
     f"{x.get('trees')}; refused with --selection-trees; without it seeds from {x3.get('base')}",
     x.get('base') == 9400 and x.get('ev') == 9400 and x.get('tag', '').endswith('_order_fcrule_k1_hier_m_x_contact')
     and x.get('trees') == 'extra 9400-9459' and o2.returncode != 0 and x3.get('base') == 9000)

# 11. learned-only evaluation (o1_val_d held 2026-12-15): no rule arm -> no budget calibration crash; the learned arms'
#     cap = the order learner's training cap from the constants file
PROBE_L = r'''
import sys, json
sys.path.insert(0, sys.argv[1]); sys.argv = ['x'] + sys.argv[2:]
import orange_rl.run_order_contact_eval as E
EV = E.install()
print(json.dumps(dict(cal=EV.calibrate_budget({}, 0.8), cap=EV.TIME_CAP_S, meta_cap=EV.META['order_c1'].get('time_cap_s'))))
'''
with tempfile.TemporaryDirectory() as td:
    envv = dict(os.environ, ORANGE_RL_RESULTS=td, ORANGE_RL_OPTION_LOG='0')
    rev = subprocess.run([sys.executable, '-c', 'import sys; sys.path.insert(0, sys.argv[1]); from orange_rl import '
                          'paths; print(paths.results_root())', HERE], capture_output=True, text=True,
                         env=envv).stdout.strip().splitlines()[-1]
    os.makedirs(os.path.join(rev, 'analysis'), exist_ok=True)
    json.dump(dict(rho_fruit_per_h=150.5, time_cap_s=312), open(os.path.join(rev, 'analysis', 'c1_order_constants_d.json'), 'w'))
    o = subprocess.run([sys.executable, '-c', PROBE_L, HERE, '--perception', '--direct', '--forecast', 'live',
                        '--forecast-k', '3', '--trees', '60', '--arms', 'learned', '--models', 'hier_m'],
                       capture_output=True, text=True, env=envv)
    lp = json.loads(o.stdout.strip().splitlines()[-1]) if o.returncode == 0 else {}
    if o.returncode:
        print(o.stderr[-800:])
show(f"11. learned-only evaluation: budget calibration on no rule arm -> {lp.get('cal')} (no crash); learned cap "
     f"{lp.get('cap')} s = the constants file's (META {lp.get('meta_cap')})",
     o.returncode == 0 and lp.get('cal') is None and lp.get('cap') == 312 and lp.get('meta_cap') == 312)

# 12. the forecast-greedy rule (run_hier_eval_only._forecast_greedy; opt-in arm 'fgreedy', agreed 2026-12-13)
PROBE_FG = r'''
import sys, json, types
import numpy as np
sys.path.insert(0, sys.argv[1]); sys.argv = ['x', '--perception', '--direct', '--forecast', 'live', '--trees', '60',
                                             '--arms', 'nearest,fgreedy']
import orange_rl.run_order_contact_eval as E
EV = E.install()
N, F = 20, 16
class U:
    N_MAX_FRUIT, HL_FEATURES = N, F
    oranges = [dict(pos=np.array([0.1 * i, 0.0, 0.0])) for i in range(N)]
    def _get_tool0_position(self): return np.zeros(3)
class Env:
    unwrapped = U()
obs = np.zeros(N * F + 9, np.float32); sl = obs[:N * F].reshape(N, F)
for i, f in ((2, 0.3), (5, 0.7), (7, 0.7), (9, 0.9)):
    sl[i, 13] = f
mask = np.zeros(N + 1, bool); mask[[2, 5, 7]] = True                        # 9 (the highest) is NOT legal
pick = EV._forecast_greedy(Env(), obs, mask)
src = open(EV.__file__).read()
print(json.dumps(dict(pick=pick, optin=("if ARMS is not None and 'fgreedy' in ARMS" in src))))
'''
with tempfile.TemporaryDirectory() as td:
    envv = dict(os.environ, ORANGE_RL_RESULTS=td, ORANGE_RL_OPTION_LOG='0')
    o = subprocess.run([sys.executable, '-c', PROBE_FG, HERE], capture_output=True, text=True, env=envv)
    fg = json.loads(o.stdout.strip().splitlines()[-1]) if o.returncode == 0 else {}
    if o.returncode:
        print(o.stderr[-800:])
show(f"12. forecast-greedy: among the LEGAL fruit the highest forecast (0.7 at fruit 5 and 7 -> the tie goes to the nearer, "
     f"5; the illegal 0.9 ignored): picked {fg.get('pick')}; the arm is opt-in only ({fg.get('optin')})",
     fg.get('pick') == 5 and fg.get('optin') is True)

# 13. --snapshots-only (opt-in, 2026-12-15, the shortest ablation): the best and END loops stop at once, the --snapshots
#     rows still run; without the flag nothing changes (the pre-flight smoke checks the arms of a real run: {s0@<step>})
PROBE_SO = r'''
import sys, json, re
sys.path.insert(0, sys.argv[1]); flag = sys.argv[2] == '1'
sys.argv = ['x', '--perception', '--direct', '--forecast', 'live', '--trees', '60', '--arms', 'learned', '--snapshots',
            '--snapshot-steps', '4000'] + (['--snapshots-only'] if flag else [])
import orange_rl.run_order_contact_eval as E
EV = E.install()
src = open(EV.__file__).read()
best = re.search(r"for seed in SEEDS:\n(.*?)\n.*?_seed\{seed\}\.zip'\)", src, re.S)
loops = re.findall(r"    for seed in SEEDS:\n        if SNAPSHOTS_ONLY: break\n.*?ckpt = os\.path\.join\(OUT_DIR, f'\{MODELS\}_(seed|final_seed)\{seed\}\.zip'\)", src, re.S)
snap = re.search(r"    if SNAPSHOTS:\n        for seed in sorted\(done_seeds & set\(SEEDS\)\):\n            snaps = \[\]", src) is not None
print(json.dumps(dict(flag=EV.SNAPSHOTS_ONLY, loops=sorted(loops), snap=snap, n=src.count('if SNAPSHOTS_ONLY: break'))))
'''
so = {}
with tempfile.TemporaryDirectory() as td:
    envv = dict(os.environ, ORANGE_RL_RESULTS=td, ORANGE_RL_OPTION_LOG='0')
    for k in ('0', '1'):
        o = subprocess.run([sys.executable, '-c', PROBE_SO, HERE, k], capture_output=True, text=True, env=envv)
        so[k] = json.loads(o.stdout.strip().splitlines()[-1]) if o.returncode == 0 else {}
        if o.returncode:
            print(o.stderr[-800:])
show(f"13. --snapshots-only: flag off by default ({so.get('0', {}).get('flag')}), on with the flag ({so.get('1', {}).get('flag')}); "
     f"the best and END loops break first ({so.get('1', {}).get('loops')}, {so.get('1', {}).get('n')} breaks); the snapshot rows unguarded ({so.get('1', {}).get('snap')})",
     so.get('0', {}).get('flag') is False and so.get('1', {}).get('flag') is True
     and so.get('1', {}).get('loops') == ['final_seed', 'seed'] and so.get('1', {}).get('n') == 2 and so.get('1', {}).get('snap') is True)

# 14. shortest's pose is computed INSIDE the replay (fix 2026-12-17; smoke_vs_d crashed on 15 Dec): a STRICT stub
#     whose shortest rule, like the real one (goal_distance -> _get_candidate_pose), reads the env's target and refuses
#     any other fruit. Both sites: the rows (rule_pose / rq) and the log's pose_draw2; at reset (target None) and
#     mid-episode (the target = another fruit); modes 'live' (the shortest ablation) and 'rule'.
def strict(mode, cls=None):
    e = stub(mode, 'shortest', masks, travel, qtab, cls=cls)
    seen = []
    def act(obs, m):
        i = int(round(float(obs[0]))) % 100
        if e.target_idx != i or e.orange_position is None or not np.allclose(e.orange_position, e.oranges[i]['pos']):
            raise TypeError(f'shortest read the target {e.target_idx} while replaying fruit {i}')
        seen.append(i)
        legal = np.flatnonzero(np.asarray(m)[:12])
        return 12 if not len(legal) else int(legal[np.argmin(live_dist[i][legal])])
    e._pose_rule = act
    return e, seen
res14 = {}
for mode in ('live', 'rule'):
    for when in ('reset', 'mid'):
        e14, seen = strict(mode, cls=T)
        if when == 'mid':
            e14.target_idx, e14.orange_position = 3, np.asarray(e14.oranges[3]['pos'], np.float32)
        e14.percept, e14._hl_steps = {}, 0
        e14._fc_shown = lambda: idxs
        e14._is_leave = lambda a: a == 20
        e14.action_masks = lambda: np.ones(21, bool)
        try:
            r14 = e14._fc_rows(idxs)
            e14._exec_pose = r14[2][4]
            e14.step(2)
            lg = e14.percept['forecast_log'][0]
            ok = (all(r14[i][4] == expect_rule(i)[1] for i in idxs) and lg['pred_pose'] == r14[2][4]
                  and lg['pose_draw2'] == expect_rule(2)[1] and lg['self_match'] is True
                  and sorted(set(seen)) == idxs and seen.count(2) >= 2
                  and (e14.target_idx, None if e14.orange_position is None else 'set') == ((None, None) if when == 'reset' else (3, 'set')))
        except Exception as ex:
            ok = f'{type(ex).__name__}: {ex}'
        res14[f'{mode}/{when}'] = ok
try:
    stub('live', 'shortest', masks, travel, qtab)._fc_exec_pose(np.zeros(52), exec_masks[0], np.zeros(13)); guard = False
except RuntimeError:
    guard = True
show(f"14. shortest's pose inside the replay (strict stub, target checked): rows' rule pose + the log's pose_draw2 "
     f"= shortest on the EXECUTION mask; the target restored ({res14}); _fc_exec_pose refuses shortest ({guard})",
     all(v is True for v in res14.values()) and guard)

print('ALL PASS' if not FAILS else f'{len(FAILS)} FAILED')
sys.exit(1 if FAILS else 0)
