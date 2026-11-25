#!/usr/bin/env python3
"""check_env_v6.py -- env-v6 (2026-11-04, user): 65 mm fruit. Every fruit-size use follows
ORANGE_RADIUS, the version is carried by every name, and env-v5 files are never picked up."""
import io
import contextlib
import os
import re
import subprocess
import sys

import numpy as np

SRC = '/home/eue/agri_ws/src/orange_rl/orange_rl/'
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl/offline_checks')
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as CFE  # noqa: E402
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as PE  # noqa: E402

ok = True


def show(msg, cond):
    global ok
    print(('PASS  ' if cond else 'FAIL  ') + msg)
    ok &= bool(cond)


R = CFE.ORANGE_RADIUS
show(f"fruit radius {R} m = 65 mm diameter", abs(2 * R - 0.065) < 1e-9)
show(f"R56: fruit may touch (centre spacing >= 2r + 2 mm = {CFE.FRUIT_TOUCH_SEP:.4f} m) because fruit-fruit "
     f"blocking uses the gripper envelope; the old tube rule's spacing (R50) is kept for GRIPPER_ENVELOPE False "
     f"({CFE.FRUIT_MIN_SEP:.4f} m)", CFE.GRIPPER_ENVELOPE and abs(CFE.FRUIT_TOUCH_SEP - (2 * R + 0.002)) < 1e-9
     and abs(CFE.FRUIT_MIN_SEP - (CFE.WRIST_RADIUS + R)) < 1e-9)
show(f"perception contact clearance = arm 5 cm + fruit radius ({PE.CONTACT_CLEARANCE:.4f} m)",
     abs(PE.CONTACT_CLEARANCE - (0.05 + R)) < 1e-9)
show("environment version 6", CFE.ENV_VERSION == 6)
srcs = {f: open(SRC + f).read() for f in ('cluster_orange_approach_env.py', 'cluster_full_tree_env.py',
                                            'cluster_full_tree_perception_env.py', 'cluster_foliage_env.py')}
left = [(f, m.group(0)) for f, s in srcs.items()
        for m in re.finditer(r'<radius>0\.04</radius>|dimensions = \[0\.04|< 0\.08 for o in', s)]
show(f"no hard-coded 80 mm fruit size left in the tree code ({left or 'none'})", not left)
show("Gazebo fruit spheres and MoveIt fruit spheres take ORANGE_RADIUS",
     'sdf.replace("RADIUS", f"{float(self.ORANGE_RADIUS):.4f}")' in srcs['cluster_orange_approach_env.py']
     and 'float(self.ORANGE_RADIUS) + float(getattr(self, "FRUIT_MARGIN"' in srcs['cluster_orange_approach_env.py']
     and '% (name, float(self.ORANGE_RADIUS))' in srcs['cluster_full_tree_perception_env.py'])
x = object.__new__(CFE)
for k, v in dict(APPROACH_FRAME='world', APPROACH_ROLL='fingers_horizontal', GRIPPER_LEN=0.144,
                 GRASP_INSET=0.02, N_POSES=12, TWO_STAGE=False, WOOD_MARGIN=0.01, FRUIT_MARGIN=0.0).items():
    setattr(x, k, v)
show(f"census cache key carries the radius, so no env-v5 mask is reused ({x._census_signature()})",
     '|r0.0325' in x._census_signature())


def run(code):
    return subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                          env={**os.environ, 'PYTHONPATH': '/home/eue/agri_ws/src/orange_rl:' +
                               os.environ.get('PYTHONPATH', '')})


ev = ("import sys; sys.argv=['run_hier_eval_only.py']+%r\n"
      "try:\n import orange_rl.run_hier_eval_only as e; print('OK', e.RUN_DIR.split('/')[-1], e.META['eval_version'], e.TIME_BUDGET_S)\n"
      "except SystemExit as x: print('REFUSED', x)")
r0 = run(ev % ([],)).stdout.strip().splitlines()[-1]
# budgets calibrated from the env-v6 rules runs: 6-R88 R95 basket 106 s, R98 direct 73 s (6-R61: R69 108 s, R70 79 s; None before)
show(f"evaluator: folder eval_v6, META version 6, budget from V1 ({r0})", r0 == 'OK eval_v6 6 106.0')
r1 = run(ev % (['--direct', '--models', 'hier_v8ifd'],)).stdout.strip().splitlines()[-1]
show("evaluator refuses an env-v5 model (hier_v8ifd) in env-v6", r1.startswith('REFUSED [env version]'))
r2 = run(ev % (['--direct', '--models', 'hier_v8ifd', '--cross-version'],)).stdout.strip().splitlines()[-1]
show("... unless --cross-version is given on purpose", r2.startswith('OK'))
tr = ("import sys; sys.argv=['x']+%r; import orange_rl.run_hier_experiments as r; "
      "print(r.MODEL_PREFIX, r.DEMO_FILE.split('/')[-1], r.TIME_BUDGET_S)")
t0 = run(tr % (['--direct', '--imitation', '--free-finetune'],)).stdout.split()[-3:]
show(f"trainer names carry v9 (= env-v6) and the direct budget is V2's ({t0})",
     t0 == ['hier_v9ifd', 'demos_nearest_v9d.npz', '73.0'])
main = open(SRC + 'run_hier_experiments.py').read().split('def main():')[1]
show("trainer refuses demos and training until the env-v6 settings are set (both topologies): the budget "
     "(--discounted ablation) or rho / safety cap / demo leaving rule (average reward, R51)",
     'if DISCOUNTED and TIME_BUDGET_S is None:' in main and 'if not DISCOUNTED:' in main
     and max(main.index('if DISCOUNTED and TIME_BUDGET_S is None:'), main.index('if missing:'))
     < main.index('if COLLECT_DEMOS:'))
show("option logs live under option_logs/v6/", "f'v{env.ENV_VERSION}/' + condition_name(" in open(SRC + 'run_hier_experiments.py').read())

# the trees themselves: offline sample at 65 mm (same generator, new geometry)
from sample_tree_distribution import make_env  # noqa: E402
n, inreach = [], []
for seed in range(9000, 9030):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        e = make_env(seed); e._spawn_cluster()
    p = np.array([o['pos'] for o in e.oranges])
    n.append(len(p)); inreach.append(int((np.linalg.norm(p, axis=1) <= 0.85).sum()))
    d = np.linalg.norm(p[:, None] - p[None], axis=-1) + np.eye(len(p)) * 9
    assert d.min() >= CFE.FRUIT_TOUCH_SEP - 1e-6, f"tree {seed}: two fruit interpenetrate"
    # R56 invariant (replaces R50's spacing): no set of fruit whose every wood-clear approach is
    # blocked by the others -> every tree can be cleared of its reachable fruit in SOME order
    alive = [i for i in range(len(p)) if e._wood_clear_poses(p[i])]
    changed = True
    while changed and alive:
        changed = False
        for k in list(alive):
            others = [p[j] for j in alive if j != k]
            if any(not np.any(e._fruit_blocks(z, p[k], others)) for z in e._wood_clear_poses(p[k])):
                alive.remove(k); changed = True
    assert not alive, f"tree {seed}: fruit {alive} block each other forever (deadlock)"
show(f"30 validation layouts at 65 mm: {np.mean(n):.1f} fruit per tree ({min(n)}-{max(n)}), "
     f"{np.mean(inreach):.1f} within 0.85 m; no interpenetration, no deadlocked fruit (R56 invariant)", min(n) > 0)
print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED')
sys.exit(0 if ok else 1)
