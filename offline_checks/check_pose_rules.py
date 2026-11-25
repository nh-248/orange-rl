#!/usr/bin/env python3
"""check_pose_rules.py -- heuristic pose rules (pose_rules.py, 2026-11-10, L1-RQ1h/o): random,
shortest joint move, fixed preference; wired into the pose-selector evaluator
(--baseline, --occlusion-lambda) and the rule evaluator (--pose-rule, via _ll_predict).
Real rule code and real env helpers; MoveIt stubbed."""
import json
import os
import sys
import tempfile
import types

import numpy as np

sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
from orange_rl import pose_rules as PR  # noqa: E402
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as E  # noqa: E402
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv as H  # noqa: E402

ok_all = True


def show(msg, cond):
    global ok_all
    print(('PASS  ' if cond else 'FAIL  ') + msg)
    ok_all &= bool(cond)


def stub(goals, valid=None):
    """Env whose IK goal for pose i is goals[i] (None = no solution)."""
    u = object.__new__(E)
    u.TOPOLOGY = 'basket'
    u._joint_positions = np.zeros(6, np.float32)
    u.calls = []
    u._get_candidate_pose = lambda i: np.array([0.5, 0.0, 0.5 + 0.01 * i])
    u._get_approach_orientation = lambda pose: (0.0, 0.0, 0.0, 1.0)

    def ik(pose, qx, qy, qz, qw, timeout_sec=1.0, log_debug=True, seed_joints=None):
        i = int(round((pose[2] - 0.5) / 0.01))
        u.calls.append(i)
        return None if goals[i] is None else list(goals[i])
    u._solve_ik_seeded = ik
    u._goal_config_valid = (lambda q: True) if valid is None else valid
    return u


def mask(legal):
    m = np.zeros(13, bool)
    m[list(legal)] = True
    m[12] = True
    return m


# ── random ──
act, info = PR.make_pose_rule('random', stub([None] * 12))
picks = {act(None, mask([2, 5, 9])) for _ in range(200)}
show(f"random: only legal poses ({sorted(picks)}), skip only when none legal",
     picks == {2, 5, 9} and act(None, mask([])) == 12)

# ── shortest ──
g = [np.full(6, 3.0) for _ in range(12)]
g[4] = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])       # 0.6 rad
g[7] = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.2])       # 0.2 rad, but not legal below
g[3] = np.array([2 * np.pi - 0.05, 0, 0, 0, 0, 0])    # a full turn away = 0.05 rad after normalisation
u = stub(g)
act, info = PR.make_pose_rule('shortest', u)
show("shortest: picks the legal pose with the smallest joint move (pose 4 of {1, 4, 9})",
     act(None, mask([1, 4, 9])) == 4 and sorted(u.calls) == [1, 4, 9])
show("shortest: the full-turn normalisation of the approach is applied (pose 3: 2π − 0.05 → 0.05 rad)",
     act(None, mask([3, 4])) == 3 and abs(PR.goal_distance(u, 3) - 0.05) < 1e-9)
g2 = list(g); g2[4] = None
u2 = stub(g2)
act2, _ = PR.make_pose_rule('shortest', u2)
show("shortest: a pose whose IK fails now counts as infinitely far (pose 4 → pose 9)",
     act2(None, mask([4, 9])) == 9 and PR.goal_distance(u2, 4) == np.inf)
u3 = stub(g, valid=lambda q: q[5] != 0.1)
show("shortest: an IK goal the env rejects (_goal_config_valid) counts as infinitely far",
     PR.goal_distance(u3, 4) == np.inf)
show("shortest: skip only when no pose is legal; never asks IK then", act(None, mask([])) == 12)

# ── fixed ──
d = tempfile.mkdtemp()
rows = [dict(model='random_legal_pose_v4env', pose_chosen=[16, 2, 15, 30, 16, 0, 3, 19, 37, 16, 32, 68, 485],
             pose_picked=[7, 2, 13, 19, 15, 0, 1, 14, 34, 12, 23, 48, 0]),
        dict(model='random_legal_pose_direct_v4env', pose_chosen=[10] * 12 + [0],
             pose_picked=[0] * 11 + [10, 0])]
json.dump(rows, open(os.path.join(d, 'results_lowlevel_baselines.json'), 'w'))
order, tab = PR.preference_order('basket', results_root=d)
show(f"fixed: order by smoothed success (basket: {order[:4]}...: p8 35/39 = 0.897 before p4 16/18 = 0.889)",
     order[:2] == [8, 4] and tab['table']['p5']['rate'] == 0.5 and tab['source'] == 'random_legal_pose_v4env')
od, _ = PR.preference_order('direct', results_root=d)
show("fixed: each condition uses ITS OWN random-pose run (direct: p11 first)", od[0] == 11)
act, info = PR.make_pose_rule('fixed', stub(g), order=order)
show("fixed: takes the most preferred LEGAL pose", act(None, mask([0, 8, 11])) == 8 and act(None, mask([])) == 12)
try:
    PR.preference_order('basket', results_root=tempfile.mkdtemp())
    show("fixed: refuses without the random-pose run", False)
except SystemExit as e:
    show("fixed: refuses without the random-pose run", 'needs the random-pose evaluation' in str(e))
try:
    PR.make_pose_rule('nearest', stub(g))
    show("unknown rule refused", False)
except SystemExit:
    show("unknown rule refused", True)

# ── the hierarchical env executes the rule when set, the selector otherwise ──
h = object.__new__(H)
_q = [0.0] * 13; _q[9] = 9.0; _q[2] = 3.0                 # best overall = 9 (illegal), best legal = 2
h._ll_model = types.SimpleNamespace(device='cpu', q_net=lambda t: __import__('torch').tensor([_q]))
m = mask([2, 6]); m[12] = False
show("hier env without a rule: masked greedy of the frozen selector (pose 2; illegal pose 9 never)",
     h._ll_predict(np.zeros(28, np.float32), m) == 2)
h._pose_rule = lambda o, mm: 6
show("hier env with a rule: the rule's pose is executed (6)", h._ll_predict(np.zeros(28, np.float32), m) == 6)

# ── wiring in the scripts (source checks; they need ROS to import) ──
root = '/home/eue/agri_ws/src/orange_rl/orange_rl/'
diag = open(root + 'run_fulltree_diagnostic.py').read()
show("pose-selector evaluator: --baseline random|shortest|fixed, own result names, rule stored",
     "kind not in (None, 'random', 'shortest', 'fixed', 'oracle')" in diag   # + oracle (N9, a1bfa23) and "f'{kind}_pose'" in diag
     and 'pose_rule=rule_info' in diag)
show("pose-selector evaluator: --occlusion-lambda sets the fruit order, '_lam' in every name",
     "make_env(EVAL_SEED_BASE, occlusion_lambda=EVAL_LAMBDA)" in diag and diag.count('+ lam_tag') >= 2
     and "os.path.basename(path) + lam_tag" in diag)
ev = open(root + 'run_hier_eval_only.py').read()
show("rule evaluator: --pose-rule gives its own folder (_pose<R>) and META key, learned default unchanged",
     "('' if POSE_RULE == 'learned' else f'_pose{POSE_RULE}')" in ev and "META['pose_rule'] = POSE_RULE" in ev
     and "env.unwrapped._pose_rule = _act" in ev)
show("rule evaluator: trainer settings from a heuristic pose run are flagged NOT FOR TRAINING",
     'NOT FOR TRAINING' in ev)
print('\nALL CHECKS PASSED' if ok_all else '\nSOME CHECKS FAILED')
sys.exit(0 if ok_all else 1)
