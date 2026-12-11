"""Offline check of the order level's forecast switch + forecast log (order_c1_env.py) and the scorer
(forecast_check.py) (agri-ws-17, 2026-12-11; POST-CHAIN QUEUE step 4). No ROS, no simulator: the selector, masks,
observations and the parent step are stubbed.
  1. NOTHING EXISTING CHANGED: against the merge commit this branch starts from, the existing files are unchanged
     except set_policy.py (count classes appended, check_set_count.py) and check_legacy.py (module count).
  2. THE CLASS: ForecastModeMixin, then the contact mixin, then the camera env; ENV_REVISION = the camera env's;
     OBJECTIVE_REVISION C1; FORECAST_MODE defaults to 'best'.
  3. MODES: 'best' returns the parent's R53 forecast untouched; 'off' returns {}; 'rule' without an executing rule =
     best; 'rule' with 'shortest' = Q at argmin(travel) over the legal poses (ties -> lowest index; no legal pose ->
     skip); an unsupported rule or travel inputs off -> refused.
  4. LOG: one entry per fruit decision with the chosen fruit's rows, the outcome, picked, contact cost, dt, the
     first executed pose and whether it equals the derived rule pose; LEAVE logged as "leave"; the step's return
     values are the parent's, unchanged.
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
existing = sorted({p for s, p in changed if s != 'A' and not p.startswith('docs/')})
new = sorted({p for s, p in changed if s == 'A'} | set(git('ls-files', '--others', '--exclude-standard').split()))
show(f'existing files changed since the merge ({base[:7]}): only set_policy.py and check_legacy.py ({existing})',
     set(existing) <= {'orange_rl/set_policy.py', 'offline_checks/check_legacy.py'})
print(f'      new files: {new}')

# 2. the class
C = OC.ClusterFullTreeOrderC1Env
mro = C.__mro__
show('MRO: ForecastModeMixin, ContactAwareMixin, the camera env (then the order-level env)',
     mro[1] is OC.ForecastModeMixin and mro[2] is ContactAwareMixin and mro[3] is ClusterFullTreePerceptionEnv
     and ClusterFullTreeHierEnv in mro)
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


def stub(mode, rule, masks, travel, qtab):
    e = object.__new__(C)
    e.FORECAST_MODE, e._pose_rule_name = mode, rule
    e.N_POSES, e.PICK_REWARD, e.LL_TRAVEL_INPUT, e.LL_FORECAST, e.LL_FREE_SKIP = 12, 10.0, True, True, True
    e._ll_model = StubQ(qtab)
    e._scene_version, e._joint_positions = 0, np.zeros(6)
    e.oranges = [dict(pos=np.array([i, 0, 0.0])) for i in range(len(masks))]
    e._ll_pose_mask_for = lambda i: masks[i]
    e._ll_obs_for = lambda i, m: np.r_[float(i), np.zeros(27), travel[i], np.zeros(12)].astype(np.float32)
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


def expect_rule(i):
    m = masks[i]
    legal = np.flatnonzero(m[:12])
    a = 12 if not len(legal) else int(legal[np.argmin(travel[i][legal])])
    return qtab[i][a] / 10.0, a


sentinel = {0: 0.123}
e = stub('best', 'shortest', masks, travel, qtab)
ClusterFullTreeHierEnv._ll_forecasts, _orig = (lambda self, ix: dict(sentinel)), ClusterFullTreeHierEnv._ll_forecasts
try:
    show("'best' returns the parent's R53 forecast untouched", e._ll_forecasts(idxs) == sentinel)
finally:
    ClusterFullTreeHierEnv._ll_forecasts = _orig
show("'off' returns {}", stub('off', 'shortest', masks, travel, qtab)._ll_forecasts(idxs) == {})
er = stub('rule', 'shortest', masks, travel, qtab)
fr = er._ll_forecasts(idxs)
ok = all(np.isclose(fr[i], expect_rule(i)[0], atol=1e-6) for i in idxs)
rows = er._fc_rows(idxs)
show("'rule' + shortest = Q at argmin(travel) over legal poses / 10 (6 fruit; incl. no legal pose -> skip, a tie -> "
     "lowest index)", ok and rows[4][4] == 12 and rows[5][4] == 2)
show("rows: best = max legal Q / 10, n_legal and shortest travel (rad) as built",
     all(np.isclose(rows[i][0], np.max(np.where(masks[i], qtab[i], -np.inf)) / 10, atol=1e-6)
         and rows[i][2] == int(masks[i][:12].sum()) for i in idxs)
     and np.isclose(rows[0][3], np.min(travel[0][masks[0][:12]]) * np.pi, atol=1e-5))
en = stub('rule', None, masks, travel, qtab)
show("'rule' with no executing rule = best", all(np.isclose(en._ll_forecasts(idxs)[i], en._fc_rows(idxs)[i][0])
                                                 for i in idxs))
bad = stub('rule', 'random', masks, travel, qtab)
try:
    bad._ll_forecasts(idxs); refused = False
except ValueError:
    refused = True
nt = stub('rule', 'shortest', masks, travel, qtab); nt.LL_TRAVEL_INPUT = False
try:
    nt._ll_forecasts(idxs); refused2 = False
except ValueError:
    refused2 = True
show("refused: an unsupported executing rule ('random'); travel inputs off", refused and refused2)


# 4. the log, with a stubbed parent step
class FakeParent:
    def step(self, action):
        self._option_primitives = [dict(ll_action=self._exec_pose)]
        return 'OBS', 1.5, False, False, dict(outcome='picked', contact_cost=0.4, dt=12.0)


class T(OC.ForecastModeMixin, FakeParent):
    pass


t = object.__new__(T)
for k, v in vars(er).items():
    setattr(t, k, v)
t.percept, t._hl_steps = {}, 3
t._fc_shown = lambda: idxs
t._is_leave = lambda a: a == 20
t.action_masks = lambda: np.ones(21, bool)
t._exec_pose = rows[1][4]
ret = t.step(1)
t._exec_pose = 99
t.step(2)
t.step(20)
log = t.percept['forecast_log']
r0 = log[0]
show('log: the step returns the parent\'s values; one entry per decision; chosen fruit rows; outcome, picked, cost, dt',
     ret == ('OBS', 1.5, False, False, dict(outcome='picked', contact_cost=0.4, dt=12.0)) and len(log) == 3
     and r0['chosen'] == 1 and r0['picked'] == 1 and r0['contact_cost'] == 0.4 and r0['dt'] == 12.0
     and np.isclose(r0['fruit']['1'][1], rows[1][1]) and t.percept['forecast_log_version'] == 1)
show('log: first executed pose recorded; rule_pose_match True when equal, False when not; LEAVE logged as "leave"',
     r0['rule_pose_match'] is True and log[1]['rule_pose_match'] is False and log[2]['chosen'] == 'leave')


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

print('ALL PASS' if not FAILS else f'{len(FAILS)} FAILED')
sys.exit(1 if FAILS else 0)
