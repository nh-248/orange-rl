"""Offline check (2026-10-26, user decision: decisions use only what the robot knows): in the
perception env the sequencer's per-pose IK feasibility and reachable flag come from the DETECTED
position; they are recomputed when an estimate changes; undetected fruit are never reachable; the
truth census flag stays untouched for scoring; the eval META survives a JSON round trip."""
import sys, types
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
sys.argv = [sys.argv[0]]
import numpy as np
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as CPE

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

e = object.__new__(CPE)
e.N_POSES, e.N_MAX_FRUIT, e.use_ik_mask = 12, 20, True
e.target_idx, e.orange_position = None, None
calls = []
def ik_mask():
    """stub IK: feasible only if the queried position's x < 0.5 (stands in for MoveIt)"""
    calls.append(tuple(float(round(float(v), 3)) for v in e.orange_position))
    ok = e.orange_position[0] < 0.5
    return np.array([ok] * 12 + [True]), 0
e._census_ik_mask = ik_mask
e._pose_in_workspace = lambda pose: True
e._corridor_clear = lambda pose, include_fruit=True: True
e._get_candidate_pose = lambda k: np.zeros(3)
truth = np.array([0.49, 0.6, 0.8])
e.oranges = [dict(pos=np.array([0.52, 0.6, 0.8], np.float32), true_pos=truth, picked=False, unknown=False,
                  reachable_from_home=True, ik_mask=None, reachable_dec=False, dec_stale=True, resolved=False),
             dict(pos=truth.copy(), true_pos=truth, picked=False, unknown=True,
                  reachable_from_home=True, ik_mask=None, reachable_dec=False, dec_stale=True, resolved=False)]
show("detected fruit whose DETECTED position is infeasible is not reachable for decisions, although the truth is",
     e._reachable(e.oranges[0]) is False and e.oranges[0]["reachable_from_home"] is True)
show(f"IK was queried at the detected position {calls[0]}, never at the truth", calls == [(0.52, 0.6, 0.8)])
show("undetected fruit: never reachable for decisions", e._reachable(e.oranges[1]) is False)
e.oranges[0]["pos"] = np.array([0.48, 0.6, 0.8], np.float32); e.oranges[0]["dec_stale"] = True
show("a better estimate (camera sees it better) is re-checked and becomes reachable",
     e._reachable(e.oranges[0]) is True and calls[-1] == (0.48, 0.6, 0.8) and e.oranges[0]["ik_mask"].all())
n = len(calls); e._reachable(e.oranges[0])
show("no re-computation while the estimate is unchanged", len(calls) == n)
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/cluster_full_tree_perception_env.py').read()
show("estimates that change mark the fruit for re-checking; the truth census mask is kept separately",
     'o["dec_stale"] = True                 # re-check' in src and 'o["ik_mask_true"] = o.get("ik_mask")' in src)
src2 = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py').read()
show("eval META normalised by a JSON round trip (a restart reuses finished arms)", "META = json.loads(json.dumps(META))" in src2)
print("\nALL CHECKS PASSED")
