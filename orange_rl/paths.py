#!/usr/bin/env python3
"""
paths.py -- where results go (2026-11-07, user request: "make sure that we don't combine different
versions of the environment ... keep new scripts and results in a clean folder"; ledger R60).

Every output of the current pipeline (models, checkpoints, evaluations, census caches, demos, option
logs, supervisor logs, TensorBoard) goes under ONE folder per environment definition:

    ~/agri_ws/experiment_results/env<ENV_REVISION>/      e.g.  experiment_results/env6-R59/

so a later revision (env_revision.py) automatically starts an empty folder and nothing of another
definition can be picked up by path. The folder holds MANIFEST.md (revision, when it was started,
the code commit) and RUNS.log (one line per run: time, script, arguments, code commit). Everything
from before (env-v1 .. env-v5, the paper, the invalid first env-v6 run) stays where it was, in the
flat experiment_results/. ORANGE_RL_RESULTS overrides the base (offline checks use a temp dir).
"""
import os
import subprocess
import sys
import time

BASE = os.path.expanduser(os.environ.get('ORANGE_RL_RESULTS', '~/agri_ws/experiment_results'))
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # .../src/orange_rl (or install)
GIT_DIR = os.path.expanduser('~/agri_ws/src/orange_rl')


def revision():
    from orange_rl.env_revision import ENV_REVISION
    return str(ENV_REVISION)


def results_root():
    """experiment_results/env<ENV_REVISION> (the path only; ensure_root() creates it)."""
    return os.path.join(BASE, f'env{revision()}')


def git_commit():
    try:
        out = subprocess.run(['git', '-C', GIT_DIR, 'rev-parse', '--short', 'HEAD'], capture_output=True,
                             text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(['git', '-C', GIT_DIR, 'status', '--porcelain', '--', 'orange_rl'],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return out + ('+uncommitted' if dirty else '') if out else 'unknown'
    except Exception:
        return 'unknown'


def ensure_root():
    """Create the revision's results folder (with MANIFEST.md on first use) and return it."""
    root = results_root()
    os.makedirs(root, exist_ok=True)
    man = os.path.join(root, 'MANIFEST.md')
    if not os.path.exists(man):
        with open(man, 'w') as fh:
            fh.write(f"# Results of environment revision {revision()}\n\n"
                     f"Started {time.strftime('%Y-%m-%d %H:%M:%S')} at code commit {git_commit()}.\n\n"
                     f"Everything in this folder was produced by the pipeline at environment revision "
                     f"{revision()} (orange_rl/env_revision.py; definition and history: "
                     f"docs/RESULTS_LEDGER.md). Results of earlier environments stay in the flat "
                     f"experiment_results/ folder and are never mixed with these. RUNS.log lists every run.\n")
    return root


def is_offline_check():
    """True when the running script is an offline check (offline_checks/*.py) or ORANGE_RL_OFFLINE=1.
    Offline checks call the real scripts' main() with the simulator stubbed; they are not runs."""
    if os.environ.get('ORANGE_RL_OFFLINE') == '1':
        return True
    main = os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] not in ('', '-c', '-m') else ''
    return os.path.basename(os.path.dirname(main)) == 'offline_checks'


def log_run(tag=None):
    """Append one line to RUNS.log: time, script, arguments, code commit. Real runs only: from an
    offline check it writes nothing and creates nothing (2026-11-10, user: "don't write any runs
    that aren't real"; check_eval_snapshots.py had added lines to env6-R61/RUNS.log)."""
    if is_offline_check():
        return results_root()
    root = ensure_root()
    with open(os.path.join(root, 'RUNS.log'), 'a') as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {os.path.basename(sys.argv[0])}  "
                 f"{' '.join(sys.argv[1:])}  commit {git_commit()}" + (f"  [{tag}]" if tag else '') + "\n")
    return root


if __name__ == '__main__':      # used by scripts/supervise.sh
    print(results_root())
