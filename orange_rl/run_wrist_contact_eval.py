#!/usr/bin/env python3
"""run_wrist_contact_eval.py -- evaluate under the WRIST camera AND the contact-aware objective C1, with the shared
evaluator UNCHANGED (agri-ws-e1, 2026-12-07). It IS run_wrist_eval.install() (the wrist condition: tags, wrist
census, META wrist_camera) followed by the contact-aware configuration (as run_contact_eval.install()), with the env
class pointed at ClusterFullTreeWristContactEnv for THIS process only. Same flags as run_hier_eval_only.py;
--perception is required.
  results folder  eval_v6<tag>_wrist_contact/      option logs  v6/<cycle>_perception_touch_wrist_contact/
  census          the WRIST runs' own file (census tag _wrist: the camera body changes what is reachable; the
                  objective does not), so reachable sets match the [wrist camera] runs on the same trees
  META            + wrist_camera (mount; wrist_revision = the class's, W2) + objective (C1, weights, motion_log_version)
Usage: run_wrist_contact_eval.py --perception [--direct] --trees 60 --arms nearest [...]"""
import json
import os

from orange_rl import run_wrist_eval as RW

_EV = None                                                       # install() once per process (idempotent)


def install():
    """Configure this process for [wrist camera] + C1; returns the configured run_hier_eval_only module."""
    global _EV
    if _EV is not None:
        return _EV
    EV = RW.install()                                            # wrist class, _wrist tags / census, META wrist
    import orange_rl.cluster_full_tree_perception_env as PM
    import orange_rl.option_logger as OL
    from orange_rl import contact_aware as CA
    from orange_rl.wrist_contact_env import ClusterFullTreeWristContactEnv
    PM.ClusterFullTreePerceptionEnv = ClusterFullTreeWristContactEnv
    if not getattr(OL.condition_name, '_contact', False):
        _cn = OL.condition_name

        def condition_name(*a, **k):
            return _cn(*a, **k) + '_contact'
        condition_name._contact = True
        OL.condition_name = condition_name
    if not EV._TAG.endswith('_contact'):
        EV._TAG += '_contact'                                    # census tag stays _wrist
        EV.RUN_DIR = os.path.join(EV.OUT_DIR, f"eval{EV._V}{EV._TAG}")
        EV.PARTIAL = os.path.join(EV.RUN_DIR, f"eval_baselines_partial{EV._V}{EV._TAG}.json")
        EV.POSE_CSV = os.path.join(EV.RUN_DIR, f"pose_usage{EV._V}{EV._TAG}.csv")
        EV.META['objective'] = CA.objective_meta()
        EV.META['wrist_camera']['wrist_revision'] = ClusterFullTreeWristContactEnv.WRIST_REVISION   # W2
        EV.META = json.loads(json.dumps(EV.META))
        print(f"[wrist camera {ClusterFullTreeWristContactEnv.WRIST_REVISION} + contact-aware] objective {CA.OBJECTIVE_REVISION}, weights {CA.CONTACT_WEIGHTS}; "
              f"results -> {EV.RUN_DIR}", flush=True)
    _EV = EV
    return EV


if __name__ == '__main__':
    RW._check_installed_package()
    install().main()
