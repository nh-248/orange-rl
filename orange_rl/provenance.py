#!/usr/bin/env python3
"""
provenance.py -- which ENVIRONMENT DEFINITION an artefact was made in (2026-11-07, user request:
"make sure we're not loading old environments with our updated scripts"; ledger R59).

ENV_VERSION (6) names the environment family (65 mm fruit, ...). env-v6 has been REDEFINED several
times before its first valid result (R50 spacing, R56 clusters, R58 observation, R59 drop), and a
file made under an earlier definition can have the right shapes and names and still be wrong (other
trees, other blocking rule, other time model). ClusterFullTreeEnv.ENV_REVISION is therefore stamped
on everything a script REUSES -- census cache key, evaluation META (partial records), the trainers'
"already trained" rows, checkpoints (resume), saved models (sidecar <stem>_env.json), demonstrations,
the pose selector's meta, option logs -- and every loader refuses a different or missing revision
unless --cross-version is given on purpose.

Rule: bump ENV_REVISION with ANY change to the environment definition (tree generator, geometry,
blocking rules, time model, observation or action layout, reward semantics) -- before any run.
The existing guards stay (EVAL_VERSION == ENV_VERSION, model generation -> env version, contact-rule
and topology names); this stamp is the finer one inside a version.
"""
import json
import os
import sys
import time


def current():
    from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv
    return str(ClusterFullTreeEnv.ENV_REVISION)


def allowed_cross():
    return '--cross-version' in sys.argv


def sidecar(stem):
    """<stem>_env.json (stem without .zip)."""
    stem = stem[:-4] if stem.endswith('.zip') else stem
    return stem + '_env.json'


def stamp(stem, **extra):
    """Write <stem>_env.json: the environment revision this artefact belongs to."""
    d = dict(env_revision=current(), written=time.strftime('%Y-%m-%d %H:%M:%S'), **extra)
    with open(sidecar(stem), 'w') as fh:
        json.dump(d, fh, indent=1)
    return d


def read(stem):
    p = sidecar(stem)
    if not os.path.exists(p):
        return None
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def mismatch(revision):
    """None if `revision` is the current one, else a reason string."""
    cur = current()
    if revision is None:
        return f'no environment revision recorded (made before R59, current {cur})'
    if str(revision) != cur:
        return f'made in environment revision {revision}, current {cur}'
    return None


def require(stem_or_revision, what, is_revision=False):
    """Refuse (SystemExit) unless the artefact's revision is the current one or --cross-version."""
    rev = stem_or_revision if is_revision else (read(stem_or_revision) or {}).get('env_revision')
    why = mismatch(rev)
    if why and not allowed_cross():
        raise SystemExit(f'[env revision] {what}: {why}. Refused so environments are not mixed; '
                         f'add --cross-version if this is intended.')
    return why
