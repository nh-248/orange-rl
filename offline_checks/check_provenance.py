"""Offline check that updated scripts never reuse artefacts of an OLD environment definition
(2026-11-07, user request; ledger R59), and that a dropped fruit costs no escape to park."""
import sys, os, json, types, subprocess, tempfile, csv, inspect
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
from orange_rl import provenance as pv
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as C
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv as H

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

SRC = '/home/eue/agri_ws/src/orange_rl/orange_rl/'
cur = pv.current()
_e = object.__new__(C); _e.N_POSES = 12
show(f"environment revision {cur} (env-v{C.ENV_VERSION}); the census key carries it ({_e._census_signature()})",
     cur.startswith(f"{C.ENV_VERSION}-") and f"|rev{cur}" in _e._census_signature())

# stamp / require
d = tempfile.mkdtemp(); stem = os.path.join(d, 'm_seed0')
pv.stamp(stem, note='x')
show("a stamped artefact of this revision is accepted", pv.require(stem, 'm') is None)
json.dump(dict(env_revision='6-R58'), open(pv.sidecar(stem), 'w'))
try:
    pv.require(stem, 'm'); refused = False
except SystemExit as e:
    refused = 'made in environment revision 6-R58' in str(e)
show("an artefact of an older revision is refused", refused)
os.remove(pv.sidecar(stem))
try:
    pv.require(stem, 'm'); refused = False
except SystemExit as e:
    refused = 'no environment revision recorded' in str(e)
show("an artefact without a revision (made before R59) is refused", refused)
sys.argv.append('--cross-version')
show("... unless --cross-version is given on purpose", pv.require(stem, 'm') is not None)
sys.argv.remove('--cross-version')

def run(argv, code):
    c = ("import sys; sys.argv=['x']+%r; sys.path.insert(0,'/home/eue/agri_ws/src/orange_rl'); " % (argv,)) + code
    try:
        r = subprocess.run([sys.executable, '-c', c], capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return 'TIMEOUT'
    return r.stdout + r.stderr

# high-level trainer: done-markers, checkpoints, demos, the pose selector
out_dir = tempfile.mkdtemp()
with open(os.path.join(out_dir, 'results_hier_v9if.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['seed', 'train_seconds', 'decisions', 'env_revision'])
    w.writeheader()
    w.writerow(dict(seed=0, train_seconds=1, decisions=5000, env_revision='6-R56'))
    w.writerow(dict(seed=1, train_seconds=1, decisions=5000, env_revision=cur))
o = run(['--imitation', '--free-finetune'],
        f"import orange_rl.run_hier_experiments as r; r.OUT_DIR={out_dir!r}; print('DONE', sorted(r.load_completed()))")
show("HL trainer: a finished row of another env revision does not count as done (seed 0 retrains, seed 1 skips)",
     "DONE [1]" in o and "trained in another env definition" in o)
hs = open(SRC + 'run_hier_experiments.py').read()
show("HL trainer: resume only a checkpoint of this revision; a fresh seed is stamped; demos stamped and "
     "checked before appending or training; rows record the revision; the pose selector's meta must match",
     "provenance.require(final_stem, f'checkpoint" in hs and "provenance.stamp(final_stem" in hs
     and hs.count("provenance.require(DEMO_FILE[:-4]") == 2 and "provenance.stamp(DEMO_FILE[:-4]" in hs
     and "'env_revision': provenance.current()" in hs and "provenance.require(meta.get('env_revision')" in hs)
o = run([], "import orange_rl.run_hier_experiments as r; r.LOW_LEVEL_CKPT='/nonexistent/lowlevel_v3'; "
            "r.make_env(0, None)")
show("HL env refuses a pose selector without (or with another) revision -- e.g. v3 -- unless --cross-version",
     "[env revision] pose selector lowlevel_v3" in o)

# evaluator
o = run(['--models', 'hier_v6r'], "import orange_rl.run_hier_eval_only as v")
show("evaluator refuses an unknown model generation (hier_v6r, env-v4 era), not only a known other one",
     "[env version] hier_v6r" in o)
o = run([], "import orange_rl.run_hier_eval_only as v; print('META', v.META.get('env_revision'))")
show(f"evaluation META carries the revision, so partial records of another definition are never reused",
     f"META {cur}" in o)
ck = os.path.join(out_dir, 'hier_v9if_snap_seed3_step1500.zip'); open(ck, 'w').close()
o = run([], f"import orange_rl.run_hier_eval_only as v; v._require_revision({ck!r})")
show("evaluator refuses a model (here a snapshot) whose seed has no revision sidecar", "[env revision] model" in o)
pv.stamp(os.path.join(out_dir, 'hier_v9if_seed3'))
o = run([], f"import orange_rl.run_hier_eval_only as v; print('OK', v._require_revision({ck!r}))")
show("... and accepts it once the seed's sidecar (written when its training started) matches", "OK True" in o)
es = open(SRC + 'run_hier_eval_only.py').read()
show("eval_curves files carry META; --select-from refuses validation records of another revision",
     "json.dump({'meta': META," in es and "_prov.require((d.get('meta') or {}).get('env_revision')" in es)

# low-level trainer
ls = open(SRC + 'run_fulltree_diagnostic.py').read()
show("LL trainer: stale-install guard, revision in its meta and results rows, done-rows / resume / "
     "--eval-model checked",
     "_check_installed_package()\n" in ls and "env_revision=str(getattr(env.unwrapped, 'ENV_REVISION', ''))" in ls
     and "metrics['env_revision']" in ls and "provenance.mismatch(r.get('env_revision') or None) is None" in ls
     and "provenance.require(best_stem, f'checkpoint" in ls and "f'pose selector {os.path.basename(path)}'" in ls)
show("option logs record the revision", "out['env_revision'] = np.asarray(current())" in open(SRC + 'option_logger.py').read())

# the drop costs no escape to park
import orange_rl.run_fulltree_diagnostic as rfd
import gymnasium as gym
class Fake(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (3,), np.float32); action_space = gym.spaces.Discrete(13)
    TOPOLOGY, target_idx, orange_position, N_POSES = "direct", None, None, 12
    def __init__(self, script): self.script, self.k, self.escapes = script, 0, []
    def _escape_to_park(self, stat="escape"): self.escapes.append(stat); return 4.0
    def _get_observation(self): return np.zeros(3, np.float32)
    def _pose_masks(self): return np.ones(13, bool)
    def reset(self, seed=None, options=None): return np.zeros(3, np.float32), {}
    def step(self, a):
        info = dict(self.script[self.k]); self.k += 1
        return np.zeros(3, np.float32), 0.0, False, False, info
w = rfd.AlignedLowLevel(Fake([dict(dt=0.5, picked=0, attempt_end=True, dropped=True, moved=False)])); w.reset(); w.step(0)
show("v4 trainer (direct): a drop with no motion in the attempt -> no escape to park", w.env.escapes == [])
w = rfd.AlignedLowLevel(Fake([dict(dt=6.0, picked=0, attempt_end=False, moved=True),
                              dict(dt=0.5, picked=0, attempt_end=True, dropped=True, moved=False)])); w.reset(); w.step(0); w.step(0)
show("... but a drop after a try that MOVED the arm (e.g. a contact) still escapes", w.env.escapes == ["escape"])
w = rfd.AlignedLowLevel(Fake([dict(dt=1.0, picked=0, attempt_end=True, dropped=False, moved=False)])); w.reset(); w.step(0)
show("... and a failed attempt escapes as before", w.env.escapes == ["escape"])
hsrc = inspect.getsource(H.step)
show("hierarchical step: the same rule (no escape after a drop without motion in the option)",
     "if picked_after == picked_before and not (dropped and not moved):" in hsrc)
csrc = inspect.getsource(C.step)
show("the primitive step reports 'dropped' and 'moved'", 'info["dropped"]' in csrc and 'info["moved"]' in csrc)
print("ALL PASS")
