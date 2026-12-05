#!/usr/bin/env python3
"""run_wrist_eval.py -- evaluate under the WRIST camera (global + wrist), with the shared evaluator UNCHANGED
(agri-ws-e1, 2026-12-05; user 2026-12-05: "Separate runner script": every existing file, the shared runners included,
stays untouched).

Same flags as run_hier_eval_only.py (it IS run_hier_eval_only.main(), configured by the same command line), plus:
  - the camera env class is ClusterFullTreeWristEnv (cluster_full_tree_wrist_env.py): run_hier_experiments.make_env
    imports ClusterFullTreePerceptionEnv by name when it builds an env, so this runner points that name at the wrist
    class for THIS process only (the module file is not changed);
  - everything the run writes is kept apart from the [camera] results, label [wrist camera]:
      results folder   eval_v6<tag>_wrist/   (curves, partial file, pose usage, health, TensorBoard)
      census cache     census_cache_eval_v6_perception_wrist.json  (the camera body changes what is reachable)
      option logs      v6/<cycle>_perception_touch_wrist/
      META             + wrist_camera: the mount and view cone used (config/wrist_camera.yaml) and the wrist
                       sub-revision (wrist_revision, e.g. W1), so a partial file of another condition or W version
                       is never reused (load_partial compares META)
  - --perception is required (the wrist camera is added to the global one).
Usage: run_wrist_eval.py --perception [--direct] --trees 60 --arms nearest [...]   (as run_hier_eval_only.py)"""
import json
import os
import sys


def _check_installed_package():
    """As run_hier_eval_only: refuse to start if the installed orange_rl differs from this source tree."""
    import filecmp
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.find_spec('orange_rl')
    if spec is None or not spec.submodule_search_locations:
        return
    inst = list(spec.submodule_search_locations)[0]
    if os.path.exists(inst) and os.path.samefile(inst, here):
        return
    stale = [f for f in sorted(os.listdir(here)) if f.endswith('.py')
             and (not os.path.exists(os.path.join(inst, f))
                  or not filecmp.cmp(os.path.join(here, f), os.path.join(inst, f), shallow=False))]
    if stale:
        raise SystemExit(f'[stale install] the installed orange_rl differs from (or lacks) the source in: '
                         f'{", ".join(stale)}\n  run:  cd ~/agri_ws && colcon build --packages-select orange_rl '
                         f'&& source install/setup.bash')


def install():
    """Configure this process for the wrist condition; returns the (configured) run_hier_eval_only module."""
    if '--perception' not in sys.argv:
        raise SystemExit('run_wrist_eval.py: add --perception (the wrist camera is added to the global camera)')
    import orange_rl.cluster_full_tree_perception_env as PM
    import orange_rl.option_logger as OL
    from orange_rl.cluster_full_tree_wrist_env import ClusterFullTreeWristEnv
    from orange_rl import wrist_camera as wcam
    PM.ClusterFullTreePerceptionEnv = ClusterFullTreeWristEnv     # make_env's import picks the wrist class
    if not getattr(OL.condition_name, '_wrist', False):
        _cn = OL.condition_name

        def condition_name(*a, **k):
            return _cn(*a, **k) + '_wrist'
        condition_name._wrist = True
        OL.condition_name = condition_name
    import orange_rl.run_hier_eval_only as EV                    # reads the command line (flags -> tags, META)
    if not EV._TAG.endswith('_wrist'):
        EV._TAG += '_wrist'
        EV._CENSUS_TAG += '_wrist'
        EV.RUN_DIR = os.path.join(EV.OUT_DIR, f"eval{EV._V}{EV._TAG}")
        EV.PARTIAL = os.path.join(EV.RUN_DIR, f"eval_baselines_partial{EV._V}{EV._TAG}.json")
        EV.POSE_CSV = os.path.join(EV.RUN_DIR, f"pose_usage{EV._V}{EV._TAG}.csv")
        m = wcam.wrist_mount()
        EV.META['wrist_camera'] = {k: m[k] for k in ('parent', 'xyz', 'rpy_deg', 'hfov_deg', 'vfov_deg',
                                                     'depth_range', 'body_size', 'body_centre', 'look_hz', 'source')}
        EV.META['wrist_camera']['wrist_revision'] = wcam.WRIST_REVISION     # W sub-revision (user 2026-12-05)
        EV.META = json.loads(json.dumps(EV.META))
        print(f"[wrist camera] {wcam.WRIST_REVISION} ({EV.META['env_revision']}), {m['source']}: on {m['parent']} at {m['xyz']} m, rpy {m['rpy_deg']} deg, "
              f"{m['hfov_deg']} x {m['vfov_deg']} deg, depth {m['depth_range']} m, looks {m['look_hz']} Hz; "
              f"results -> {EV.RUN_DIR}", flush=True)
    return EV


if __name__ == '__main__':
    _check_installed_package()
    install().main()
