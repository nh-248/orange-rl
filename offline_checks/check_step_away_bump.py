#!/usr/bin/env python3
"""check_step_away_bump.py -- revision 6-R137 (user decision 2026-12-03, R135: the step away from a mapped fruit,
camera environment only). Checks the revision stamp and that the FULL-KNOWLEDGE definition is identical to 6-R124,
which is what FULL_KNOWLEDGE_SAME_AS = ("6-R124",) claims:
  1. ENV_REVISION 6-R137, FULL_KNOWLEDGE_SAME_AS ("6-R124",), POLICIES_VALID_FROM ("6-R88",);
  2. every full-knowledge module (and the shared vision / pose modules) is byte-identical to the commit that
     introduced 6-R124 (found by git, the OLDEST commit adding 'ENV_REVISION = "6-R124"');
  3. the camera module changed, and its STEP_AWAY switch is on; the full-knowledge env classes have no STEP_AWAY.
(A later change to a full-knowledge module must bump the revision AND update FULL_KNOWLEDGE_SAME_AS; this check
then fails on purpose.)"""
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


def git(*a):
    r = subprocess.run(['git', '-C', REPO, *a], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


from orange_rl import env_revision as er
show(f"ENV_REVISION {er.ENV_REVISION}, FULL_KNOWLEDGE_SAME_AS {er.FULL_KNOWLEDGE_SAME_AS}, POLICIES_VALID_FROM {er.POLICIES_VALID_FROM}",
     er.ENV_REVISION == "6-R137" and er.FULL_KNOWLEDGE_SAME_AS == ("6-R124",) and er.POLICIES_VALID_FROM == ("6-R88",))
log = git('log', '--reverse', '--format=%H', '-S', 'ENV_REVISION = "6-R124"', '--', 'orange_rl/env_revision.py')
h124 = (log or '').split()[0] if (log or '').split() else None
show(f"the 6-R124 commit found by git: {h124}", h124 is not None)
FK = ['cluster_orange_approach_env.py', 'cluster_foliage_env.py', 'cluster_full_tree_env.py',
      'cluster_full_tree_seqbias_env.py', 'cluster_full_tree_hier_env.py', 'vision_model.py', 'pose_rules.py',
      'gripper_model.py']
same = []
for f in FK:
    old = git('show', f'{h124}:orange_rl/{f}') if h124 else None
    new = open(os.path.join(REPO, 'orange_rl', f)).read()
    same.append(old is not None and old == new)
show(f"full-knowledge and shared modules byte-identical to 6-R124 ({', '.join(FK)})", all(same))
oldp = git('show', f'{h124}:orange_rl/cluster_full_tree_perception_env.py') if h124 else None
newp = open(os.path.join(REPO, 'orange_rl', 'cluster_full_tree_perception_env.py')).read()
show("the camera module changed (the step away)", oldp is not None and oldp != newp and "def _step_away(" in newp)
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as P
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv as Hh
show(f"STEP_AWAY on in the camera env ({P.STEP_AWAY}; dists {P.STEP_AWAY_DISTS} m, joint guard {P.STEP_AWAY_MAX_JOINT} rad, PROVISIONAL)",
     P.STEP_AWAY is True and tuple(P.STEP_AWAY_DISTS) == (0.02, 0.04, 0.06) and P.STEP_AWAY_MAX_JOINT == 0.35)
show("the full-knowledge env has no step away", not hasattr(Hh, "STEP_AWAY") and not hasattr(Hh, "_step_away"))
print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
