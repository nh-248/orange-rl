"""Offline check of run_wrist_eval.py (agri-ws-e1, 2026-12-05; user: "Separate runner script"). Each case runs in its
own Python process with its own command line (the evaluator reads it at import). No ROS node, no simulator.
  1. With the wrapper (META.wrist_camera.wrist_revision = wrist_camera.WRIST_REVISION = "W1"): run_hier_experiments.make_env's import of ClusterFullTreePerceptionEnv resolves to the WRIST
     class; results folder, partial file, pose-usage file and census cache carry '_wrist'; option logs go to
     <cycle>_perception_touch_wrist; META has the wrist mount (and survives the JSON round trip); install() twice
     changes nothing more.
  2. WITHOUT the wrapper (plain run_hier_eval_only, same flags): no '_wrist' anywhere, the camera class is the
     original one, META has no wrist key -> the [camera] results are untouched.
  3. Without --perception the wrapper refuses to start.
  4. The shared evaluator and env modules are identical at the branch's fork point and its tip, and the merge commit
     (if any) does not touch them (wrist_branch_history.py: commits, not the working tree).
Usage: ORANGE_RL_SRC (default this repository); ROS sourced."""
import os
import subprocess
import sys

ROOT = os.environ.get('ORANGE_RL_SRC', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


def run(code, argv):
    c = (f"import sys; sys.argv = {['x'] + argv!r}; sys.path.insert(0, {ROOT!r})\n" + code)
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get('PYTHONPATH', ''),
               ORANGE_RL_WRIST_RIG=os.path.join(ROOT, 'config', 'wrist_camera.yaml'), ORANGE_RL_OPTION_LOG='1')
    r = subprocess.run([sys.executable, '-c', c], capture_output=True, text=True, cwd=ROOT, env=env, timeout=600)
    return r.returncode, r.stdout, r.stderr


WRAP = r'''
import orange_rl.run_wrist_eval as W
EV = W.install(); EV2 = W.install()
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as Env
import orange_rl.option_logger as OL
print('CLASS', Env.__name__)
print('TAG', EV._TAG, EV2._TAG.count('_wrist'))
print('RUN_DIR', os.path.basename(EV.RUN_DIR)); print('PARTIAL', os.path.basename(EV.PARTIAL))
print('POSE_CSV', os.path.basename(EV.POSE_CSV)); print('CENSUS', EV._CENSUS_TAG)
print('OPTLOG', OL.condition_name('basket', True, False, touch=True), OL.condition_name('direct', True, False, touch=True))
print('META', sorted(EV.META.get('wrist_camera', {}).keys()), EV.META['wrist_camera']['rpy_deg'])
from orange_rl import wrist_camera as wcam
print('WREV', EV.META['wrist_camera'].get('wrist_revision'), wcam.WRIST_REVISION)
'''.replace('import orange_rl.run_wrist_eval', 'import os\nimport orange_rl.run_wrist_eval')
PLAIN = r'''
import os
import orange_rl.run_hier_eval_only as EV
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as Env
import orange_rl.option_logger as OL
print('CLASS', Env.__name__); print('RUN_DIR', os.path.basename(EV.RUN_DIR)); print('CENSUS', EV._CENSUS_TAG)
print('OPTLOG', OL.condition_name('basket', True, False, touch=True)); print('META', 'wrist_camera' in EV.META)
'''
for cyc, extra in (('basket', []), ('fruit to fruit', ['--direct'])):
    argv = ['--perception'] + extra + ['--trees', '3', '--arms', 'nearest']
    rc, out, err = run(WRAP, argv)
    L = dict(l.split(' ', 1) for l in out.splitlines() if ' ' in l and l.split(' ', 1)[0].isupper())
    good = (rc == 0 and L.get('CLASS') == 'ClusterFullTreeWristEnv' and L.get('TAG', '').endswith('_wrist 1')
            and L.get('RUN_DIR', '').endswith('_wrist') and L.get('PARTIAL', '').endswith('_wrist.json')
            and L.get('POSE_CSV', '').endswith('_wrist.csv') and L.get('CENSUS') == '_perception_wrist'
            and L.get('OPTLOG') == 'basket_perception_touch_wrist direct_perception_touch_wrist'
            and 'xyz' in L.get('META', '') and 'look_hz' in L.get('META', '')
            and L.get('WREV', '').split() == ['W1', 'W1'])
    show(f"[{cyc}] wrapper: wrist class built; folder {L.get('RUN_DIR')}; census {L.get('CENSUS')}; option logs "
         f"*_wrist; META has the mount and wrist_revision {L.get('WREV', '?').split()[0]}; install() is idempotent" + ('' if good else f"\n{out[-1500:]}\n{err[-2500:]}"), good)
    rc, out, err = run(PLAIN, argv)
    L = dict(l.split(' ', 1) for l in out.splitlines() if ' ' in l and l.split(' ', 1)[0].isupper())
    good = (rc == 0 and L.get('CLASS') == 'ClusterFullTreePerceptionEnv' and '_wrist' not in out
            and L.get('META') == 'False')
    show(f"[{cyc}] plain evaluator, same flags: no '_wrist' anywhere, original class, no wrist META "
         f"({L.get('RUN_DIR')})" + ('' if good else f"\n{out[-1500:]}\n{err[-2500:]}"), good)
rc, out, err = run('import orange_rl.run_wrist_eval as W\nW.install()', ['--trees', '3', '--arms', 'nearest'])
show("without --perception the wrapper refuses to start", rc != 0 and 'add --perception' in (out + err))
sys.path.insert(0, os.path.join(ROOT, 'offline_checks'))
import wrist_branch_history as WH   # a claim about commits: same answer on the branch and on master after the merge
same, msg = WH.unchanged(ROOT, ['orange_rl/run_hier_eval_only.py', 'orange_rl/run_hier_experiments.py',
                                'orange_rl/cluster_full_tree_perception_env.py', 'orange_rl/option_logger.py',
                                'orange_rl/vision_model.py', 'config/rig.yaml'])
show(f"shared evaluator, env, option logger, vision model and rig.yaml {msg}", same)
print("\nALL PASS" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
