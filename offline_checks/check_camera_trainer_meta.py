#!/usr/bin/env python3
"""check_camera_trainer_meta.py -- N5 in 6-R137 (2026-12-04): the camera pose-selector trainer configures the env from
ITS OWN settings (current revision), not from the default frozen selector's meta (made in 6-R88, refused in 6-R137).
Real code, offline (no ROS / Gazebo): imports the trainer next to this check; RH.make_env's env class is stubbed."""
import os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
code = r'''
import sys, types
sys.argv = ['x'] + ARGS
sys.path.insert(0, ROOT)
import orange_rl.train_pose_selector_camera as T
import orange_rl.run_hier_experiments as RH
from orange_rl import env_revision as er
m = RH.low_level_meta()
print('META', m)
assert RH.low_level_meta is T._own_ll_meta, 'not patched'
assert m['env_revision'] == er.ENV_REVISION and m['hidden_input'] is True and m['travel_input'] is True
assert m['obs_dim'] == 52 and m['free_skip'] is True and m['topology'] == TOPO and m['perception'] is True
# the gate in RH.make_env: with this meta, provenance.require must pass (no SystemExit) -- run that branch only
from orange_rl import provenance
provenance.require(m['env_revision'], 'own meta', is_revision=True)
# and the DEFAULT selector file is never read: point it at a file that would be refused
import json, tempfile, os
d = tempfile.mkdtemp(); stem = os.path.join(d, 'foreign'); json.dump({'env_revision': '6-R88'}, open(stem + '_meta.json', 'w'))
RH.LOW_LEVEL_CKPT = stem
assert RH.low_level_meta()['env_revision'] == er.ENV_REVISION
# a pre-6-R137 world: the unpatched function would have returned the foreign revision
import importlib
src = open(os.path.join(ROOT, 'orange_rl', 'run_hier_experiments.py')).read()
assert "meta = low_level_meta()" in src
print('OK')
'''
ok = True
for args, topo in ((['--smoke', '--seeds', '0'], 'basket'), (['--direct', '--smoke', '--seeds', '0'], 'direct')):
    c = code.replace('ARGS', repr(args)).replace('ROOT', repr(ROOT)).replace('TOPO', repr(topo))
    r = subprocess.run([sys.executable, '-c', c], capture_output=True, text=True, cwd=ROOT,
                       env=dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get('PYTHONPATH', ''), ORANGE_RL_OFFLINE='1'))
    good = r.returncode == 0 and 'OK' in r.stdout
    print(('PASS  ' if good else 'FAIL  ') + f"{topo}: the trainer's own meta (current revision, inputs on, obs 52) configures the env; the default selector file is not read" + ('' if good else '\n' + r.stdout[-800:] + r.stderr[-1500:]))
    ok &= good
print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED'); sys.exit(0 if ok else 1)
