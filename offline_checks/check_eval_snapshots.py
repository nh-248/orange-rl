"""Offline check of run_hier_eval_only.py --snapshots / --snapshot-steps / --also and the
paired-difference printout (2026-10-15), with Gazebo, ROS and the models stubbed."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
sys.argv += ['--prior', '--snapshots', '--snapshot-steps', '1500,2000', '--also', 'hier_v5',
             '--cross-version']   # R59: hier_v5 (env-v4) is refused without it; this tests the plumbing
import io, os, json, tempfile, types, contextlib
import numpy as np
import orange_rl.run_hier_eval_only as ev

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

show("flags parsed: --prior -> hier_v9r models; snapshots 1500 and 2000; also hier_v5",
     ev.MODELS == 'hier_v9r' and ev.SNAPSHOTS and ev.SNAP_STEPS == {1500, 2000} and ev.ALSO == ['hier_v5'])

d = tempfile.mkdtemp(); ev.OUT_DIR = d; ev.RUN_DIR = d; ev.PARTIAL = os.path.join(d, 'partial.json')
for f in ['hier_v9r_seed0.zip', 'hier_v9r_final_seed0.zip', 'hier_v5_seed0.zip', 'hier_v5_final_seed0.zip',
          'hier_v9r_snap_seed1_step1500.zip'] + [f'hier_v9r_snap_seed0_step{s}.zip' for s in (500, 1000, 1500, 2000, 2500)]:
    open(os.path.join(d, f), 'w').write('x')
for p in ('hier_v9r', 'hier_v5'):
    open(os.path.join(d, f'results_{p}.csv'), 'w').write('seed,train_seconds\n0,1\n')

rng = np.random.default_rng(0)
def curves(shift):
    out = []
    for i in range(30):
        n = 4 + i % 5
        out.append(dict(n_reach=n, n_spawn=n + 3, ep_time=250.0,
                        reach_times=sorted(rng.uniform(30, 260 + shift, n).tolist()), all_times=[]))
    return out
calls = []
def fake_eval(env, n, chooser, first=0):
    calls.append(n)
    return ev.aggregate(curves(chooser(None, None, None)))
ev.evaluate = fake_eval
ev.rclpy = types.SimpleNamespace(ok=lambda: True, init=lambda: None)
ev.load_low_level = lambda p: None
env = types.SimpleNamespace(observation_space=types.SimpleNamespace(shape=(289,)), close=lambda: None,
                            unwrapped=types.SimpleNamespace(spawn_stats={}))
ev.make_env = lambda s, ll: env
shift = {'nearest': 0}
for k in ['quickest', 'easiest', 'lam0.5', 'lam1.0', 'keystone', 'random']:
    shift[k] = 40
loaded = []
class FakeModel:
    observation_space = types.SimpleNamespace(shape=(289,))
def fake_load(path, device='auto'):
    loaded.append(os.path.basename(path)); return FakeModel()
ev.SequencerDDQN = types.SimpleNamespace(load=fake_load)
ev._same_weights = lambda a, b: False          # stub models carry no weights to compare
ev._masked_greedy = lambda model, o, m: 20
ev._nearest_first = lambda e, m: 0
for name in ('_quickest_first', '_easiest_first', '_keystone_first'):
    setattr(ev, name, lambda e, m: 40)
ev._lambda_heuristic = lambda e, m, l: 40
ev._random_order = lambda e, m, r: 40
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ev.main()
out = buf.getvalue()
snaps = [l for l in loaded if '_snap_' in l]
show(f"only the requested snapshots of FINISHED seeds are loaded: {snaps}",
     snaps == ['hier_v9r_snap_seed0_step1500.zip', 'hier_v9r_snap_seed0_step2000.zip'])
show("v5 best and final are added as rows (v5b0, v5f0)",
     'hier_v5_seed0.zip' in loaded and 'hier_v5_final_seed0.zip' in loaded
     and '===== v5b0' in out and '===== v5f0' in out)
rows = [l.split()[0] for l in out.split('SUMMARY')[1].splitlines()[2:] if l.strip() and not l.startswith('=')]
show(f"summary rows include learned, final, snapshots and v5: {rows[:6]}",
     {'learned', 'final0', 's0@1500', 's0@2000', 'v5b0', 'v5f0'} <= set(rows))
show("a paired difference from nearest (95% bootstrap) is printed for every learned row",
     all(f'{a:>12}:' in out for a in ('learned0', 'final0', 's0@1500', 's0@2000', 'v5b0', 'v5f0')))
n_before = len(calls)
with contextlib.redirect_stdout(io.StringIO()):
    ev.main()
show("a second run reuses every saved result (no new evaluations)", len(calls) == n_before)
saved = json.load(open(os.path.join(d, f'eval_curves_v{ev.EVAL_VERSION}.json')))['curves']
show("snapshot and v5 curves are saved for plotting", {'s0@1500', 's0@2000', 'v5b0', 'v5f0'} <= set(saved))
print("\nALL CHECKS PASSED")
