"""Offline check of the legacy split (2026-11-07, user decision: move the old scripts "if they
yielded obsolete results"; ledger R62): code with obsolete results lives in orange_rl/legacy/,
nothing current depends on it, and it cannot run by accident."""
import sys, os, ast, glob, subprocess, tempfile
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

PKG = '/home/eue/agri_ws/src/orange_rl/'
os.chdir(PKG)

def orange_imports(f):
    out = []
    for n in ast.walk(ast.parse(open(f).read())):
        if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith('orange_rl'):
            out += [n.module] if n.module != 'orange_rl' else ['orange_rl.' + a.name for a in n.names]
        elif isinstance(n, ast.Import):
            out += [a.name for a in n.names if a.name.startswith('orange_rl')]
    return out

legacy = sorted(f for f in glob.glob('orange_rl/legacy/*.py') if not f.endswith('__init__.py'))
current = sorted(glob.glob('orange_rl/*.py'))
checks = sorted(glob.glob('offline_checks/*.py'))
show(f"{len(legacy)} legacy modules in orange_rl/legacy/, {len(current)} modules left in orange_rl/",
     len(legacy) == 35 and len(current) == 50)   # 33 since pose_rules.py (L1-RQ1h) + pose_visibility.py, train_pose_selector_camera.py (L1p); 36 since measure_net_floor.py, rescore_leaving.py, switching_analysis.py (2026-11-13); 39 since the wrist-camera merge (wrist_camera.py, cluster_full_tree_wrist_env.py, run_wrist_eval.py; 2026-12-06); 42 since the C1 merge (contact_aware.py, run_contact_eval.py, train_pose_selector_contact.py; 2026-12-06); 45 since the wrist + C1 + W2 merge (run_wrist_contact_eval.py, wrist_contact_env.py, wrist_env_w2.py; 2026-12-11); 50 since the C1 order-learner branch (order_c1_env.py, forecast_check.py, train_order_contact.py, run_order_contact_eval.py, run_fcf_eval.py; 2026-12-11)

users = [(f, m) for f in current + checks if f != 'offline_checks/check_legacy.py'
         for m in orange_imports(f) if m.startswith('orange_rl.legacy')]
show("no current module and no offline check imports orange_rl.legacy", users == [])

unresolved = [(f, m) for f in legacy + current for m in orange_imports(f)
              if not (os.path.exists(m.replace('.', '/') + '.py') or os.path.isdir(m.replace('.', '/')))]
show("every orange_rl import (legacy and current) resolves after the move", unresolved == [])

first = [f for f in legacy if 'import orange_rl.legacy  # noqa' not in open(f).read()]
show("every legacy file imports the guard", first == [])

env = dict(os.environ, PYTHONPATH=PKG + ':' + os.environ.get('PYTHONPATH', ''))
env.pop('ORANGE_RL_ALLOW_LEGACY', None)
r = subprocess.run([sys.executable, PKG + 'orange_rl/legacy/show_results.py'], capture_output=True,
                   text=True, env=env, timeout=60)
show("running a legacy script (show_results.py, run directly) is refused without ORANGE_RL_ALLOW_LEGACY=1",
     r.returncode != 0 and '[legacy]' in r.stderr)
r = subprocess.run([sys.executable, '-c', 'import orange_rl.legacy.analyze_rules_v5'], capture_output=True,
                   text=True, env=env, timeout=60)
show("... and so is importing one", r.returncode != 0 and '[legacy]' in r.stderr)
r = subprocess.run([sys.executable, '-c', 'import orange_rl.legacy; print("OK")'], capture_output=True,
                   text=True, env=dict(env, ORANGE_RL_ALLOW_LEGACY='1'), timeout=60)
show("... allowed on purpose with ORANGE_RL_ALLOW_LEGACY=1", r.stdout.strip() == 'OK')

setup = open('setup.py').read()
show("setup.py installs orange_rl.legacy (so the record stays runnable on purpose)",
     "package_name + '.legacy'" in setup)

base = tempfile.mkdtemp()
r = subprocess.run([sys.executable, '-c', 'from orange_rl import paths; print(paths.results_root())'],
                   capture_output=True, text=True, env=dict(env, ORANGE_RL_RESULTS=base), timeout=60)
root = r.stdout.strip()
pb, pp = open('orange_rl/planner_benchmark.py').read(), open('orange_rl/plot_planner_benchmark.py').read()
show(f"kept tools write to the revision folder: planner benchmark default out-dir and the plot's default "
     f"CSV are in {os.path.basename(root)}/",
     'a.out_dir = _paths.results_root()' in pb and '"--out-dir", default=None' in pb
     and 'os.path.join(_paths.results_root(), "planner_benchmark_*.csv")' in pp
     and 'experiment_results/planner_benchmark_' not in pp)
print("ALL PASS")
