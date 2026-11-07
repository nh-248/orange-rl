"""Offline check of the LOWER -> UPPER feedback feature (2026-11-05, user decision; ledger R53;
ROBUSTNESS_PLAN O13/E11): before each choice the sequencer sees, per fruit, the frozen pose
selector's own forecast = its best Q over the poses still available for that fruit from the
current arm posture, / PICK_REWARD. Census IK (no live IK sweep), live workspace / corridor,
failed-pose memory read-only; the env's state is untouched. Simulator stubbed."""
import sys, types
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
import torch
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv as H
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv
import orange_rl.run_hier_experiments as rh

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

F, N = H.HL_FEATURES, H.N_MAX_FRUIT
show(f"slot layout: {F} features, forecast at 13, dropped flag at 14 (R58), alive LAST at {F - 1}; obs = 20 x {F} + 9 = {N * F + 9}",
     F == 16 and H.HL_DIST_INDEX == 12 and H.LL_FORECAST is True and H.OUTCOME_SLOTS["dropped"] == 14)
stub = types.SimpleNamespace(unwrapped=H)
show("the trainer's network reads alive at the last slot feature (make_policy_kwargs)",
     rh.make_policy_kwargs(stub)["alive_index"] == F - 1 and rh.make_policy_kwargs(stub)["slot_features"] == F)

P = lambda *v: np.array(v, dtype=np.float32)
e = object.__new__(H)
e.N_POSES, e.use_ik_mask, e.TWO_STAGE, e.MAX_TOTAL_FRUIT = 12, True, False, 20
e.PICK_REWARD = 10.0
e._joint_positions = np.full(6, 0.3, np.float32); e._scene_version = 4
e.target_idx, e.orange_position = 7, P(9, 9, 9)            # what the env "was doing": must survive
e._cached_ik_mask, e._mask_config = np.zeros(12, bool), np.full(6, -1.0)
# fruit 0: census IK allows poses 0-5; fruit 1: IK allows all, corridor blocks poses >= 4;
# fruit 2: picked (excluded from neighbours)
e.oranges = [dict(pos=P(0.5, 0.1, 0.6), picked=False, ik_mask=np.array([1] * 6 + [0] * 6, bool)),
             dict(pos=P(0.4, -0.2, 0.7), picked=False, ik_mask=np.ones(12, bool)),
             dict(pos=P(0.45, 0.0, 0.65), picked=True, ik_mask=np.ones(12, bool))]
e._get_candidate_pose = lambda k: P(0.5, 0.0, 0.30 + 0.01 * k)
pose_of = lambda pose: int(round((pose[2] - 0.30) / 0.01))
e._pose_in_workspace = lambda pose: True
e._corridor_clear = lambda pose, include_fruit=True: not (e.target_idx == 1 and pose_of(pose) >= 4)
e._get_joint_angles = lambda: e._joint_positions.copy()
def no_ik():
    raise AssertionError("live IK sweep called")
e._compute_ik_feasibility_mask = no_ik

class FakeLL:                                  # Q(pose k) = k / 2 + 10 * target_x ; Q(skip) = -3
    device = "cpu"
    def q_net(self, x):
        b = x.shape[0]
        q = torch.arange(13, dtype=torch.float32).repeat(b, 1) / 2 + 10 * x[:, :1]
        q[:, 12] = -3.0
        return q
e._ll_model = FakeLL()

m0 = e._ll_pose_mask_for(0)
m1 = e._ll_pose_mask_for(1)
show("pose mask from the census IK (fruit 0: poses 0-5) and the live corridor (fruit 1: poses 0-3); "
     "no live IK sweep", m0[:12].tolist() == [True] * 6 + [False] * 6 and m1[:12].tolist() == [True] * 4 + [False] * 8
     and not m0[12] and not m1[12])
show("the env's state is untouched (target, position, cached IK mask and its config restored)",
     e.target_idx == 7 and np.allclose(e.orange_position, 9) and not e._cached_ik_mask.any()
     and np.allclose(e._mask_config, -1.0))
f = e._ll_forecasts([0, 1])
show(f"forecast = best Q over the LEGAL poses / 10: fruit 0 (5/2 + 5)/10 = 0.75, fruit 1 (3/2 + 4)/10 = 0.55; got {f}",
     np.isclose(f[0], (5 / 2 + 10 * 0.5) / 10) and np.isclose(f[1], (3 / 2 + 10 * 0.4) / 10))
# failed-pose memory: same arm posture and scene -> poses 4, 5 failed for fruit 0
e.oranges[0].update(failed_poses={4, 5}, failed_cfg=e._joint_positions.copy(), failed_version=4)
f = e._ll_forecasts([0])
show(f"poses that already failed here are not 'still available': fruit 0 forecast falls to (3/2 + 5)/10 = 0.65 ({f[0]:.2f})",
     np.isclose(f[0], 0.65))
show("... and the failed-pose memory itself is untouched (read-only)",
     e.oranges[0]["failed_poses"] == {4, 5} and e.oranges[0]["failed_cfg"] is not None)
e._joint_positions = np.full(6, 0.9, np.float32)                 # the arm moved: memory no longer applies
show("after the arm moved, the failed poses are available again (as the pose selector sees them)",
     np.isclose(e._ll_forecasts([0])[0], 0.75) and e.oranges[0]["failed_poses"] == {4, 5})
e.oranges[0]["ik_mask"] = np.zeros(12, bool)
calls = []
_m = e._ll_pose_mask_for
e._ll_pose_mask_for = lambda i: (calls.append(i), _m(i))[1]
e._ll_forecasts([0, 1]); calls.clear(); e._ll_forecasts([0, 1])
show("cached within one decision state (the observation is built twice per step): no recomputation",
     calls == [])
e._scene_version += 1; e._ll_forecasts([0, 1]); e._scene_version -= 1
show("... recomputed when the scene changes", calls == [0, 1])
calls.clear(); e.oranges[1]["ik_mask"] = np.zeros(12, bool); e._ll_forecasts([0, 1])
show("... and when a fruit's IK answers change (perception: refreshed decision census)", calls == [0, 1])
e.oranges[1]["ik_mask"] = np.ones(12, bool)
e._ll_pose_mask_for = _m
show("no pose available -> only skip is legal -> forecast = Q(skip)/10 = -0.3",
     np.isclose(e._ll_forecasts([0])[0], -0.3))
e.oranges[0]["ik_mask"] = np.array([1] * 6 + [0] * 6, bool); e.oranges[0]["failed_cfg"] = None
# v4 pose selector: dropping is always legal, so the forecast is max(best pose, drop)
e.oranges.append(dict(pos=P(-0.5, 0.1, 0.7), picked=False, ik_mask=np.array([1] + [0] * 11, bool)))   # pose 0 worth -5
e.LL_FREE_SKIP = False
f_restricted = e._ll_forecasts([3])[3]
e.LL_FREE_SKIP = True
m_free = e._ll_pose_mask_for(3)
show(f"v4 free skip: the forecast's mask has drop legal next to the poses ({m_free[12]}), so a fruit whose "
     f"best pose is worth less than dropping gets the drop value ({e._ll_forecasts([3])[3]:.2f} vs "
     f"{f_restricted:.2f} with the old skip rule)",
     m_free[12] and m_free[0] and np.isclose(e._ll_forecasts([3])[3], -0.3) and np.isclose(f_restricted, -0.5))
e.LL_FREE_SKIP = False; e.oranges.pop()

# the observation built for the forecast = the pose selector's own observation
e.target_idx, e.orange_position = 1, e.oranges[1]["pos"].copy()
e._pose_masks = lambda apply_failed=True: m1
real = ClusterFullTreeEnv._get_observation(e)
del e._pose_masks
show("the forecast's 28-dim input equals ClusterFullTreeEnv._get_observation for that fruit",
     np.allclose(e._ll_obs_for(1, m1), real) and real.shape == (28,))
e.target_idx, e.orange_position = 7, P(9, 9, 9)

show("switched off (LL_FORECAST False, the E11 ablation) or no pose selector -> no forecast (feature 0)",
     (lambda q: (setattr(q, "LL_FORECAST", False), q._ll_forecasts([0, 1]))[1])(e) == {}
     and (setattr(e, "LL_FORECAST", True) or True)
     and (lambda q: (setattr(q, "_ll_model", None), q._ll_forecasts([0]))[1])(e) == {})
e._ll_model = FakeLL()

# end to end: the forecast lands in slot feature 13 of the high-level observation
e._known_fruit = lambda: [0, 1]
e._access = lambda: {0: dict(n_wood=6, n_free=6, n_blockers=0, n_unlocks=0),
                     1: dict(n_wood=4, n_free=4, n_blockers=0, n_unlocks=0)}
e._reachable = lambda o: True
e._get_tool0_position = lambda: np.zeros(3)
e._nearest_woody_dist = lambda pos: 0.2
e._reach_mode = "proxy"
for o in e.oranges:
    o.setdefault("resolved", False)
obs = e._get_observation()
slots = obs[:N * F].reshape(N, F)
show(f"high-level observation: slot feature 13 = the forecast ({slots[0, 13]:.2f}, {slots[1, 13]:.2f}), "
     f"alive at {F - 1}, total size {obs.size}",
     np.isclose(slots[0, 13], 0.75) and np.isclose(slots[1, 13], 0.55) and slots[0, F - 1] == 1 and slots[1, F - 1] == 1
     and not slots[2].any() and obs.size == N * F + 9)
print("ALL PASS")
