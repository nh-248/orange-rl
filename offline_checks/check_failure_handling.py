"""Offline test of item 2 (failure types, revival rules, failed-pose masking, arm state,
pose-mask bug fix). Real env logic; only simulator-facing calls are stubbed."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np, torch
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv

e = object.__new__(ClusterFullTreeHierEnv)          # skip ROS/MoveIt/Gazebo __init__
P = lambda *v: np.array(v, dtype=np.float32)
# A and B are neighbours (B blocked by A); C far, always plan-fails; D easy.
e.oranges = [dict(name=n, pos=p, picked=False, resolved=False, deferred_at=None,
                  was_deferred=False, last_true_feasibility=-1.0)
             for n, p in [("A", P(0.50, 0.10, 0.60)), ("B", P(0.55, 0.15, 0.62)),
                          ("C", P(-0.40, 0.30, 0.50)), ("D", P(0.40, -0.30, 0.70))]]
FEAS = {0: {0, 1, 2}, 1: set(), 2: {3, 4}, 3: {5}}   # IK+corridor-feasible poses per fruit
SUCCEED = {(0, 1), (3, 5)}                            # (fruit, pose) that plan+execute OK

# --- minimal state the real code reads ---
e.N_POSES, e.use_ik_mask, e._reach_mode = 12, True, 'proxy'
e.target_idx, e.orange_position = None, None
e._joint_positions = np.zeros(6, np.float32); e._mask_config = None
e._scene_version, e._hl_steps, e._defer_return_count = 0, 0, 0
e._ep_time, e._pick_events, e.max_steps, e.step_count = 0.0, [], 200, 0
e._consecutive_failures = e._consecutive_skips = 0
e._pose_counts = np.zeros(13); e._pose_success = np.zeros(13); e._pose_steps_sum = np.zeros(13)

# --- simulator-facing stubs ---
e._get_candidate_pose = lambda k: P(0.5, 0.0, 0.30 + 0.01 * k)       # encodes pose index
pose_of = lambda pose: int(round((pose[2] - 0.30) / 0.01))
e._compute_ik_feasibility_mask = lambda: np.ones(12, bool)
e._corridor_clear = lambda pose: pose_of(pose) in FEAS[e.target_idx]
e._is_pose_feasible = lambda pose: True
def exec_(pose):
    e._last_exec = {"planned": True, "plan_s": 1.0, "traj_s": 2.0}
    ok = (e.target_idx, pose_of(pose)) in SUCCEED
    if ok:
        e._joint_positions = np.random.uniform(-1, 1, 6).astype(np.float32)  # arm moved
    return ok, False
e._execute_approach = exec_
for name in ("_spin_once", "_update_planning_scene", "_delete_entity"):
    setattr(e, name, lambda *a, **k: None)
e._cluster_cleared = lambda: False
e._terminal_unpicked_penalty = lambda: 0.0
e._get_joint_angles = lambda: e._joint_positions.copy()
e._get_tool0_position = lambda: P(0.3, 0.0, 0.5)
e._nearest_woody_dist = lambda pos: 0.3
class LL:   # frozen low level stub: prefers the LOWEST pose index
    device = 'cpu'
    q_net = staticmethod(lambda x: -torch.arange(13, dtype=torch.float32)[None])
e._ll_model = LL()
# basket deposit: every pick ends at the SAME deposit configuration
DEP = np.full(6, 0.7, np.float32)
e._deposit_joints = DEP
def move_to(j, vel=1.0):
    e._joint_positions = np.array(j, np.float32).copy()
    return True, 0.5, 1.5                     # plan 0.5 s, planned duration 1.5 s at vel 1.0
e._move_to_joints = move_to

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

# 1. pose-mask bug: low-level obs feasibility must be the TARGET'S POSES, not fruit slots
e.target_idx, e.orange_position = 0, e.oranges[0]["pos"]
feas = ClusterFullTreeEnv._get_observation(e)[9:21]
show("LL obs feasibility = pose mask of target A (poses 0,1,2)",
     list(np.where(feas > 0.5)[0]) == [0, 1, 2])
e.target_idx = None

# 2. obs layout
obs = e._get_observation()
show(f"HL obs dim = 20*14 + 9 = 289 (got {obs.size})", obs.size == 289)
show("alive flag is the LAST slot feature", obs.reshape(-1)[:280].reshape(20, 14)[:4, 13].tolist() == [1, 1, 1, 1])

# 3. B is blocked -> outcome 'blocked', masked until a LOCAL pick
_, r, *_, info = e.step(1)
show(f"B outcome = blocked (got {info['outcome']}), tau = 1", info["outcome"] == "blocked" and info["tau"] == 1)
show("B masked after blocked deferral", not e.action_masks()[1])

# 4. C plan-fails on BOTH feasible poses (failed-pose masking moves 3 -> 4), then defers
_, r, *_, info = e.step(2)
show(f"C outcome = plan_fail after tau=2 (tried pose 3 then 4, not 3 twice) (tau={info['tau']})",
     info["outcome"] == "plan_fail" and info["tau"] == 2)
show("C masked: arm has not moved since", not e.action_masks()[2])

# 5. A: pose 0 plan-fails, failed-pose masking -> pose 1 succeeds
_, r, *_, info = e.step(0)
show(f"A picked with tau=2 (pose 0 fail -> pose 1 success) (tau={info['tau']})",
     info["outcome"] == "picked" and info["tau"] == 2)
show(f"A dt = 2*0.5 decide + 2*1.0 plan + 2*5 traj + (0.5 + 1.5*1.0/0.1) carry + 4 grasp "
     f"= 32.5 s (got {info['dt']})", abs(info["dt"] - 32.5) < 1e-6)
show(f"reward discounted: 10*0.95^(32.5/10) = {10 * 0.95 ** 3.25:.3f} (got {r:.3f})",
     abs(r - 10 * 0.95 ** 3.25) < 1e-6)
show("after the pick the arm is at the DEPOSIT pose", np.allclose(e._joint_positions, DEP))
m = e.action_masks()
show("B revived by the LOCAL pick of A (within R_LOCAL)", m[1])
show("C revived because the arm moved", m[2])

# 6. retries / abandonment: C fails twice more -> plan_fail cap 3 -> resolved
o = e.oranges[2]
obs = e._get_observation().reshape(-1)[:280].reshape(20, 14)
show(f"C obs: plan_fail flag set, retries_left = 2/3 (got {obs[2, 11]:.3f})",
     obs[2, 9] == 1 and abs(obs[2, 11] - 2 / 3) < 1e-6)
e.step(2)                                     # 2nd plan_fail (from the deposit pose)
show("C masked right after failing from the deposit pose", not e.action_masks()[2])
e.step(3)                                     # D picked -> arm returns to the SAME pose
show("C revived after D's pick although the arm is back at the SAME deposit pose "
     "(scene changed)", e.action_masks()[2])
e.step(2)                                     # 3rd plan_fail -> cap
show("C abandoned after 3 plan_fail options", o["resolved"])

# 7. far pick does NOT revive a blocked fruit: re-block B, then nothing local happens
FEAS[1] = set(); e.step(1)
show("B blocked again; D's earlier far pick does not revive it", not e.action_masks()[1])
show(f"episode ends when nothing is legal (mask={e.action_masks().astype(int).tolist()})",
     e._hl_cleared())

# 8. failed-pose memory resets when the SCENE changes at the same arm configuration
e.target_idx = 3; FEAS[3] = {5, 6}
e._record_failure(5, "plan_fail")
show("failed pose 5 masked in the same planning problem", not e._pose_masks()[5])
e._scene_version += 1
show("failed pose 5 unmasked after a scene change (same arm config)", e._pose_masks()[5])
e.target_idx = None

# 9. basket spawn gate
C, H = e.BASKET_CENTER, e.BASKET_SIZE / 2
show("fruit inside the basket rejected", not e._clears_basket(C, C, 0.04))
show("fruit 3 cm above the rim rejected (needs 4 cm radius + 5 cm clearance)",
     not e._clears_basket(C + [0, 0, H[2] + 0.03], C + [0, 0, H[2] + 0.03], 0.04))
show("fruit in the canopy (0.0, 0.55, 0.6) accepted", e._clears_basket(P(0, .55, .6), P(0, .55, .6), 0.04))
show("branch segment passing over the basket rejected",
     not e._clears_basket(P(0.2, 0.15, 0.22), P(0.7, 0.15, 0.22), 0.02))

# 10. workspace pre-filter is mirror-symmetric about the robot's forward axis
#     (regression guard for the old +x box that made the left half unreachable)
pts = [P(x, y, z) for x in (0.1, 0.3, 0.5) for y in (0.3, 0.5, 0.7) for z in (0.3, 0.6)]
show("workspace filter symmetric left/right (x -> -x)",
     all(e._pose_in_workspace(p) == e._pose_in_workspace(p * P(-1, 1, 1)) for p in pts))
show("a left-side pose in reach is accepted", e._pose_in_workspace(P(-0.3, 0.5, 0.5)))
print("\nALL CHECKS PASSED")
