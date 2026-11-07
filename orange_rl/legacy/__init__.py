"""
orange_rl.legacy -- code whose results are obsolete (2026-11-07, user decision; ledger R62).

The paper-era and earlier runners, trainers, sanity scripts, analysis/plot scripts and environments
(env-v1 .. env-v5): their results are superseded and stay as the record in the flat
~/agri_ws/experiment_results/. Kept so the record can be traced to the code that made it.
List and reasons: README.md in this folder; current pipeline: docs/PIPELINE.md.

Guard: several of these scripts import TODAY's environment classes (cluster_foliage_env,
cluster_full_tree_env, ...) but write into the flat folder, so running one now would put
current-environment data among the old results. Every file here imports this package first, and it
refuses to run unless ORANGE_RL_ALLOW_LEGACY=1 is set on purpose.
"""
import os

if os.environ.get('ORANGE_RL_ALLOW_LEGACY') != '1':
    raise SystemExit('[legacy] this script is in orange_rl/legacy/: its results are obsolete (paper era '
                     'or earlier) and it may run on today\'s environment classes while writing into the '
                     'flat experiment_results/ of the old record. Refused so environment versions are not '
                     'mixed. Set ORANGE_RL_ALLOW_LEGACY=1 only to reproduce the record on purpose.')
