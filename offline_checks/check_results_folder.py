"""Offline check that the current pipeline writes ONLY into the results folder of the current
environment revision (2026-11-07, user request: never combine environment versions; ledger R60)."""
import sys, os, subprocess, tempfile
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

base = tempfile.mkdtemp()
env = dict(os.environ, ORANGE_RL_RESULTS=base, PYTHONPATH='/home/eue/agri_ws/src/orange_rl:' + os.environ.get('PYTHONPATH', ''))
def run(argv, code):
    c = ("import sys; sys.argv=['x']+%r; sys.path.insert(0,'/home/eue/agri_ws/src/orange_rl'); " % (argv,)) + code
    r = subprocess.run([sys.executable, '-c', c], capture_output=True, text=True, env=env, timeout=300)
    return (r.stdout.strip().splitlines() or ['']) if r.stdout.strip() else (r.stdout + r.stderr).strip().splitlines()

from orange_rl.env_revision import ENV_REVISION
root = os.path.join(base, f'env{ENV_REVISION}')
o = run([], "import orange_rl.run_hier_experiments as r, orange_rl.run_hier_eval_only as v, orange_rl.run_fulltree_diagnostic as d; "
            "print(r.OUT_DIR); print(v.RUN_DIR); print(d.OUT_DIR); print(r.LOW_LEVEL_CKPT)")
show(f"trainer, evaluator and pose-selector trainer all write under {os.path.basename(root)}/ "
     f"(models, evaluations, census, demos, the pose selector the high level loads)",
     o[-4] == root and o[-3].startswith(root + '/eval_v') and o[-2] == root and o[-1].startswith(root + '/lowlevel_v4'))
show("importing the scripts creates nothing (folders appear when a run starts)", not os.path.exists(root))
o = run(['--legacy'], "import orange_rl.run_fulltree_diagnostic as d; print(d.OUT_DIR)")
show("--legacy (the v3 reproduction) keeps the flat folder of the old results", o[-1] == base)
o = run([], "from orange_rl.option_logger import default_root; print(default_root())")
show("option logs go to <revision folder>/option_logs", o[-1] == os.path.join(root, 'option_logs'))
o = run([], "from orange_rl import paths; paths.log_run('check'); print(paths.results_root())")
man, runs = os.path.join(root, 'MANIFEST.md'), os.path.join(root, 'RUNS.log')
show("a run creates the folder with MANIFEST.md (revision, start, code commit) and a RUNS.log line",
     os.path.exists(man) and ENV_REVISION in open(man).read() and 'commit' in open(man).read()
     and '[check]' in open(runs).read())
run([], "from orange_rl import paths; paths.log_run('second')")
show("... later runs append to RUNS.log; MANIFEST.md (the start) is never rewritten",
     open(runs).read().count('\n') == 2 and open(man).read().count('Started') == 1)
# 2026-11-10 (user: "don't write any runs that aren't real"): an offline check that runs a script's
# main() with the simulator stubbed must never write RUNS.log (check_eval_snapshots.py did, R60 folder)
base2 = tempfile.mkdtemp(); root2 = os.path.join(base2, f'env{ENV_REVISION}')
fake_dir = os.path.join(tempfile.mkdtemp(), 'offline_checks'); os.makedirs(fake_dir)
fake = os.path.join(fake_dir, 'check_fake.py')
open(fake, 'w').write("import sys; sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')\n"
                      "from orange_rl import paths; print(paths.log_run())\n")
r = subprocess.run([sys.executable, fake], capture_output=True, text=True, env=dict(env, ORANGE_RL_RESULTS=base2), timeout=60)
show("a script in offline_checks/ calling log_run() writes nothing and creates no folder",
     r.returncode == 0 and r.stdout.strip() == root2 and not os.path.exists(root2))
r = subprocess.run([sys.executable, '-c', "import sys; sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl'); "
                    "from orange_rl import paths; paths.log_run()"], capture_output=True, text=True,
                   env=dict(env, ORANGE_RL_RESULTS=base2, ORANGE_RL_OFFLINE='1'), timeout=60)
show("... nor does any process with ORANGE_RL_OFFLINE=1", r.returncode == 0 and not os.path.exists(root2))
p = subprocess.run([sys.executable, '-m', 'orange_rl.paths'], capture_output=True, text=True, env=env)
show(f"scripts/supervise.sh reads the folder with python3 -m orange_rl.paths ({os.path.basename(p.stdout.strip())})",
     p.stdout.strip() == root and 'python3 -m orange_rl.paths' in open('/home/eue/agri_ws/src/orange_rl/scripts/supervise.sh').read())
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_hier_experiments.py').read()
show("trainer and evaluator log every run (RUNS.log)", "_paths.log_run()" in src and
     "_paths.log_run()" in open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py').read()
     and "_paths.log_run()" in open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_fulltree_diagnostic.py').read())
print("ALL PASS")
