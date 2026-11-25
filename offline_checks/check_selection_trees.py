#!/usr/bin/env python3
"""check_selection_trees.py -- the SELECTION tree set (2026-11-23, user: choose the "best" saved sequencer
model on trees used for nothing else, "it's important to identify the 'best' model and when I reach it").
Checks: (1) the trainer module's tree bases: validation 9000 (default, unchanged), test 9100, selection 9200
(--selection-trees), and --test with --selection-trees is refused; (2) the evaluator: the flag is imported,
results go to their own folder (_sel) with META trees 'selection', and without the flag the folder name and
META are exactly as before (existing validation and test records stay valid and reusable); (3) the guard
that keeps the three tree sets apart, run on the evaluator's own lines: the runs in use pass (validation
30 / 60, test 90, selection 30 / 100) and a run past its set is refused; (4) the census cache is keyed by
tree seed (new trees add entries, never overwrite). Real code; ROS, Gazebo and MoveIt not needed. Imports
the code next to this check (worktree-safe)."""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, 'orange_rl')
ok_all = True


def show(msg, cond):
    global ok_all
    print(('PASS  ' if cond else 'FAIL  ') + msg)
    ok_all &= bool(cond)


# (1) the trainer module, imported with each set of flags in a fresh interpreter
def base(flags):
    code = ('import sys; sys.argv = ["x"] + %r; sys.path.insert(0, %r)\n'
            'import orange_rl.run_hier_experiments as R\n'
            'print("BASE", R.EVAL_SEED_BASE, R.SELECTION_TREES, R.TEST_TREES)' % (flags, ROOT))
    p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=600)
    m = re.search(r'^BASE (\d+) (\w+) (\w+)$', p.stdout, re.M)
    return (int(m.group(1)), m.group(2), m.group(3)) if m else (None, p.returncode, (p.stdout + p.stderr)[-300:])


show('trainer default = validation trees from 9000 (unchanged)', base([]) == (9000, 'False', 'False'))
show('--test = test trees from 9100 (unchanged)', base(['--test']) == (9100, 'False', 'True'))
show('--selection-trees = selection trees from 9200', base(['--selection-trees']) == (9200, 'True', 'False'))
r = base(['--test', '--selection-trees'])
show('--test with --selection-trees is refused', r[0] is None and 'different tree sets' in str(r[2]))

# (2) the evaluator's source (importing it needs rclpy and the installed package)
src = open(os.path.join(PKG, 'run_hier_eval_only.py')).read()
show('evaluator imports SELECTION_TREES from the trainer module',
     re.search(r'TEST_TREES, EVAL_SEED_BASE,\s*SELECTION_TREES,\s*\)', src) is not None)
show("own folder: '_sel' in the run tag, after '_test', before '_smoke'",
     "+ ('_test' if TEST_TREES else '') + ('_sel' if SELECTION_TREES else '') + ('_smoke' if SMOKE else '')" in src)
show("META trees 'selection' only with the flag",
     "if SELECTION_TREES:   # only on the selection trees: validation and test records stay valid\n"
     "    META['trees'] = 'selection'" in src)
show("META trees 'test' kept for --test", "if TEST_TREES:   # only on the test trees" in src
     and "META['trees'] = 'test'" in src)
show('the summary names the selection trees', '"SELECTION" if SELECTION_TREES else "validation"' in src)


# (3) the set guard, executed from the evaluator's own lines
m = re.search(r"^_SET_END = .*?\n(?:.*\n)*?^if not SMOKE and EVAL_SEED_BASE \+ N_TREES > _SET_END:\n(?:    .*\n)+", src, re.M)
show('the tree-set guard is in the evaluator', m is not None)
guard = m.group(0) if m else 'raise SystemExit("no guard")'


def guarded(test, sel, n, smoke=False):
    env = dict(TEST_TREES=test, SELECTION_TREES=sel, N_TREES=n, SMOKE=smoke,
               EVAL_SEED_BASE=9100 if test else (9200 if sel else 9000))
    try:
        exec(guard, env)
        return 'ok'
    except SystemExit as e:
        return str(e)


for test, sel, n, what in [(False, False, 30, 'validation 30 (9000-9029)'), (False, False, 60, 'validation 60 (camera)'),
                           (False, False, 100, 'validation 100 (to 9099)'), (True, False, 90, 'test 90 (9100-9189)'),
                           (False, True, 30, 'selection 30 (9200-9229)'), (False, True, 100, 'selection 100 (to 9299)')]:
    show(f'guard passes {what}', guarded(test, sel, n) == 'ok')
for test, sel, n, what in [(False, False, 101, 'validation 101 (into the test trees)'),
                           (True, False, 91, 'test 91 (past 9189)'), (False, True, 101, 'selection 101 (past 9299)')]:
    msg = guarded(test, sel, n)
    show(f'guard refuses {what}', msg != 'ok' and 'another tree set' in msg)
show('guard skipped for smoke runs', guarded(False, False, 500, smoke=True) == 'ok')

# (4) the census cache is keyed by the tree's reset seed
env_src = open(os.path.join(PKG, 'cluster_full_tree_env.py')).read()
show('census cache keyed by reset seed (new trees add entries)',
     '.get(str(int(seed)))' in env_src and 'data[str(int(seed))] =' in env_src)

print('\nALL PASS' if ok_all else '\nSOME CHECKS FAILED')
sys.exit(0 if ok_all else 1)
