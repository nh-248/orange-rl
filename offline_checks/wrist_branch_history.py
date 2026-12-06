"""Shared by check_wrist_env.py and check_wrist_runner.py (agri-ws-e1, 2026-12-06): the claim "the wrist-camera work
changed no older file" (user, 2026-12-04: "make no changes to the older environments ... inherit then change in our own
class"), stated as a fact about COMMITS, so that it gives the same answer on the branch and on master after the merge,
and an uncommitted edit elsewhere in the working tree cannot affect it.

  (a) BRANCH: the commits FORK..TIP are all "Wrist camera, step N" commits, and `git diff FORK TIP` only ADDS files.
      FORK = the master commit the branch started from; TIP = the "Wrist camera, step LAST_STEP" commit found in
      HEAD's history (on the branch before that commit exists: HEAD).
  (b) MERGE: if a merge commit M brought TIP in, `git diff M^1 M` only adds the branch's files, apart from
      ALLOWED_AT_MERGE (check_legacy.py pins the number of orange_rl modules; the merge adds 3). A fast-forward merge
      has no M, and (a) already covers it.
The earlier form (`git diff $(git merge-base master HEAD)` against the working tree) failed on master after the merge:
merge-base(master, HEAD) is then HEAD, so the diff is empty. It also counted uncommitted edits to other files."""
import subprocess

FORK = '80a481d'                       # master commit the wrist-camera branch forked from
STEP_SUBJECT = 'Wrist camera, step '
LAST_STEP = 7                          # step 7 = this history check; bump with each further step commit on the branch
ALLOWED_AT_MERGE = {'offline_checks/check_legacy.py'}


def _git(root, *a):
    r = subprocess.run(['git', *a], cwd=root, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(a)}: {r.stderr.strip()}")
    return r.stdout


def find_tip(root):
    """(sha, note): the LAST_STEP commit in HEAD's history, else HEAD (branch, before that commit is made)."""
    want = f'{STEP_SUBJECT}{LAST_STEP}:'
    hits = [l.split('\t', 1)[0] for l in _git(root, 'log', '--format=%H\t%s', f'{FORK}..HEAD').splitlines()
            if l.split('\t', 1)[-1].startswith(want)]
    if len(hits) == 1:
        return hits[0], f"step {LAST_STEP} {hits[0][:7]}"
    if not hits:
        return _git(root, 'rev-parse', 'HEAD').strip(), f"step {LAST_STEP} not committed yet: HEAD"
    raise RuntimeError(f"{len(hits)} commits titled '{want}'")


def branch_claim(root):
    """(ok, message, added files) for claim (a)."""
    tip, note = find_tip(root)
    subjects = [l.split('\t', 1)[-1] for l in _git(root, 'log', '--format=%H\t%s', f'{FORK}..{tip}').splitlines()]
    not_step = [s for s in subjects if not s.startswith(STEP_SUBJECT)]
    rows = [l.split('\t') for l in _git(root, 'diff', '--name-status', FORK, tip).splitlines() if l.strip()]
    changed = [f for s, *f in rows if s != 'A']
    added = [f[0] for s, *f in rows if s == 'A']
    ok = bool(rows) and not changed and not not_step and bool(subjects)
    msg = (f"branch {FORK}..{tip[:7]} ({note}): {len(subjects)} step commits, {len(rows)} files, all ADDED, "
           f"no existing file changed ({changed or 'none changed'})"
           + (f"; commits that are not wrist steps: {not_step}" if not_step else ''))
    return ok, msg, added


def merge_claim(root, added):
    """(ok, message) for claim (b); ok=True with a note if the branch is not merged by a merge commit."""
    tip, _ = find_tip(root)
    merges = [l.split() for l in _git(root, 'log', '--merges', '--format=%H %P', 'HEAD').splitlines()]
    m = [r[0] for r in merges if tip in r[2:]]
    if not m:
        return True, "merge: no merge commit brings the branch in (on the branch, or merged fast-forward: (a) covers it)"
    rows = [l.split('\t') for l in _git(root, 'diff', '--name-status', f'{m[-1]}^1', m[-1]).splitlines() if l.strip()]
    bad = [(s, f[-1]) for s, *f in rows if not ((s == 'A' and f[-1] in added) or f[-1] in ALLOWED_AT_MERGE)]
    return (not bad, f"merge commit {m[-1][:7]}: {len(rows)} files vs its first parent, only the branch's added "
                     f"files + {sorted(ALLOWED_AT_MERGE)} ({bad or 'nothing else'})")


def unchanged(root, files):
    """(ok, message): `files` are identical at FORK and TIP, and the merge commit (if any) does not touch them."""
    tip, _ = find_tip(root)
    diff = _git(root, 'diff', '--name-only', FORK, tip, '--', *files).split()
    merges = [l.split() for l in _git(root, 'log', '--merges', '--format=%H %P', 'HEAD').splitlines()]
    m = [r[0] for r in merges if tip in r[2:]]
    at_merge = _git(root, 'diff', '--name-only', f'{m[-1]}^1', m[-1], '--', *files).split() if m else []
    return (not diff and not at_merge,
            f"identical at the fork {FORK} and the branch tip {tip[:7]}"
            + (f", untouched by merge {m[-1][:7]}" if m else '') + f" ({diff + at_merge or 'none changed'})")
