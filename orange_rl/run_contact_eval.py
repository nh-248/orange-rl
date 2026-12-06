#!/usr/bin/env python3
"""run_contact_eval.py -- evaluate under the CONTACT-AWARE objective C1 (contact_aware.py), with the shared evaluator
UNCHANGED (agri-ws-e1, 2026-12-06; user: "Yes, one new class"). Same flags as run_hier_eval_only.py (it IS
run_hier_eval_only.main(), configured by the same command line); --perception is required.
  - the camera env class is ClusterFullTreeContactEnv: run_hier_experiments.make_env imports
    ClusterFullTreePerceptionEnv by name when it builds an env, so this runner points that name at the contact class
    for THIS process only (the module file is not changed);
  - outputs are kept apart from the [camera] results: results folder eval_v6<tag>_contact/, option logs
    v6/<cycle>_perception_touch_contact/, META + objective (objective revision, weights, metric). The CENSUS is the
    camera runs' own file (the objective does not change what is reachable), so reachable sets match the [camera]
    runs on the same trees (no fresh IK draw).
  - the robot, the trees and every check are the camera env's (ENV_REVISION unchanged); a rule's choices do not
    depend on the reward, so rule arms differ from their [camera] runs only through run-to-run noise.
Usage: run_contact_eval.py --perception [--direct] --trees 60 --arms nearest [...]"""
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


def install_class():
    """Point the camera env name at the contact class and tag option logs; shared by the contact trainer."""
    if '--perception' not in sys.argv:
        raise SystemExit('the contact-aware objective runs under the camera: add --perception')
    import orange_rl.cluster_full_tree_perception_env as PM
    import orange_rl.option_logger as OL
    from orange_rl.contact_aware import ClusterFullTreeContactEnv
    PM.ClusterFullTreePerceptionEnv = ClusterFullTreeContactEnv
    if not getattr(OL.condition_name, '_contact', False):
        _cn = OL.condition_name

        def condition_name(*a, **k):
            return _cn(*a, **k) + '_contact'
        condition_name._contact = True
        OL.condition_name = condition_name


def install():
    """Configure this process for the C1 objective; returns the (configured) run_hier_eval_only module."""
    install_class()
    from orange_rl import contact_aware as CA
    import orange_rl.run_hier_eval_only as EV                    # reads the command line (flags -> tags, META)
    if not EV._TAG.endswith('_contact'):
        EV._TAG += '_contact'                                    # census tag NOT changed: same reachable sets
        EV.RUN_DIR = os.path.join(EV.OUT_DIR, f"eval{EV._V}{EV._TAG}")
        EV.PARTIAL = os.path.join(EV.RUN_DIR, f"eval_baselines_partial{EV._V}{EV._TAG}.json")
        EV.POSE_CSV = os.path.join(EV.RUN_DIR, f"pose_usage{EV._V}{EV._TAG}.csv")
        EV.META['objective'] = CA.objective_meta()
        EV.META = json.loads(json.dumps(EV.META))
        print(f"[contact-aware] objective {CA.OBJECTIVE_REVISION} ({EV.META['env_revision']}), weights "
              f"{CA.CONTACT_WEIGHTS}; results -> {EV.RUN_DIR}", flush=True)
    return EV


if __name__ == '__main__':
    _check_installed_package()
    install().main()
