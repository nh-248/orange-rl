"""Offline check of the high-level env logic: geometric blockers (permanent vs fruit),
non-geometric failures (plan_fail / contact) with revival + caps, failed-pose masking,
arm state + accessibility features, the low-level pose-mask fix, basket deposit and
time model, spawn gate, workspace symmetry, keystone baseline.
Real env logic; only simulator-facing calls are stubbed (no ROS/MoveIt/Gazebo)."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np, torch
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv
from orange_rl.run_hier_experiments import (_keystone_first, _nearest_first, clearance_at,
                                            time_to_frac, calibrate_budget)

e = object.__new__(ClusterFullTreeHierEnv)          # skip ROS/MoveIt/Gazebo __init__
# time-model constants PINNED to the values the arithmetic below was written for (env-v5:
# approach x5, carry at sim vel 1.0 rescaled to 0.1), so this check tests the logic, not the
# arm speed (env-v6 plans at the real 0.6 with REAL_TRAJ_SCALE 1; 2026-11-04)
e.REAL_TRAJ_SCALE, e.REAL_VEL_SCALE, e.DEPOSIT_VEL = 5.0, 0.1, 1.0
e.OBJECTIVE = 'discounted'   # this check tests the discounted reward (the average-reward one: check_average_reward.py)
P = lambda *v: np.array(v, dtype=np.float32)
A, B, C, D, E = range(5)
# A: easy after one plan failure.  B: no wood-clear approach (permanently unreachable).
# C: always plan-fails.  D: easy.  E: its only approaches are blocked by fruit A.
e.oranges = [dict(name=n, pos=p, picked=False, resolved=False, deferred_at=None,
                  was_deferred=False)
             for n, p in [("A", P(0.50, 0.10, 0.60)), ("B", P(0.55, 0.15, 0.62)),
                          ("C", P(-0.40, 0.30, 0.50)), ("D", P(0.40, -0.30, 0.70)),
                          ("E", P(0.45, 0.05, 0.55))]]
WOOD_CLEAR = {A: {0, 1, 2}, B: set(), C: {3, 4}, D: {5}, E: {6, 7}}  # approaches clear of wood
FRUIT_BLK = {(E, 6): {A}, (E, 7): {A}}                               # fruit in the corridor
SUCCEED = {(A, 1), (D, 5), (E, 6)}                                   # (fruit, pose) that work

# --- minimal state the real code reads ---
# The stub poses below are artificial (they encode a pose index in z), so their stand-off
# points are meaningless: this suite tests sequencing/failure logic with the single-stage
# approach; the two-stage geometry and execution have their own check_two_stage.py.
e.TWO_STAGE = False
e.N_POSES, e.use_ik_mask, e._reach_mode = 12, True, 'proxy'
e.target_idx, e.orange_position, e.trunk = None, None, None
e._joint_positions = np.zeros(6, np.float32); e._mask_config = None
e._scene_version, e._hl_steps, e._ep_time, e._pick_log = 0, 0, 0.0, []
e._access_key = e._access_cache = None
e.max_steps, e.step_count = 200, 0
e._consecutive_failures = e._consecutive_skips = 0
e._pose_counts = np.zeros(13); e._pose_success = np.zeros(13); e._pose_steps_sum = np.zeros(13)

# --- simulator-facing stubs ---
e._get_candidate_pose = lambda k: P(0.5, 0.0, 0.30 + 0.01 * k)       # encodes pose index
pose_of = lambda pose: int(round((pose[2] - 0.30) / 0.01))
e._compute_ik_feasibility_mask = lambda: np.ones(12, bool)
def corridor(pose, include_fruit=True):
    k = pose_of(pose)
    if k not in WOOD_CLEAR[e.target_idx]:
        return False
    if include_fruit:
        live = {j for j, o in enumerate(e.oranges) if not o["picked"]}
        return not (FRUIT_BLK.get((e.target_idx, k), set()) & live)
    return True
e._corridor_clear = corridor
e._approach_blockers = lambda i, pose, known: FRUIT_BLK.get((i, pose_of(pose)), set()) & set(known)
e._is_pose_feasible = lambda pose: True
def exec_(pose):
    e._last_exec = {"planned": True, "plan_s": 1.0, "traj_s": 2.0}
    ok = (e.target_idx, pose_of(pose)) in SUCCEED
    if ok:
        e._joint_positions = np.random.uniform(-1, 1, 6).astype(np.float32)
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
    q_net = staticmethod(lambda x: -torch.arange(13, dtype=torch.float32)[None].repeat(x.shape[0], 1))  # batched (R53 forecast)
e._ll_model = LL()
DEP = np.full(6, 0.7, np.float32)                 # every pick ends at the SAME deposit pose
e._deposit_joints = DEP
def move_to(j, vel=1.0):
    e._joint_positions = np.array(j, np.float32).copy()
    return True, 0.5, 1.5                         # plan 0.5 s, planned duration 1.5 s at vel 1.0
e._move_to_joints = move_to
# census IK (two seeds): D's only wood-clear approach (pose 5) solves ONLY from the
# deposit seed -> a single-seed census would wrongly call D unreachable
def ik(pose, qx, qy, qz, qw, timeout_sec=1.0, log_debug=True, seed_joints=None):
    home_seed = seed_joints is None or np.allclose(seed_joints, e.HOME_JOINTS)  # explicit since 10-07
    if e.target_idx == D and pose_of(pose) == 5 and home_seed:
        return None
    return np.zeros(6)
e._solve_ik_seeded = ik
e._get_approach_orientation = lambda pose: (0.0, 0.0, 0.0, 1.0)
e._goal_config_valid = lambda sol: True
class W:                                           # minimal wrapper for the heuristics
    unwrapped = e

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond
F_ = ClusterFullTreeHierEnv.HL_FEATURES
slots = lambda: e._get_observation().reshape(-1)[:20 * F_].reshape(20, F_)

# 1. census = workspace + IK + WOOD-clear approach; fruit occluders don't count
e._census_reachable_from_home()
show("census: B unreachable (no wood-clear approach), E reachable (only fruit blocks it)",
     [o["reachable_from_home"] for o in e.oranges] == [True, False, True, True, True])
show("census caches per-pose IK for the high level", all("ik_mask" in o for o in e.oranges))
show(f"two-seed census: D rescued by the deposit seed (rescued approaches = {e._census_rescued})",
     e.oranges[D]["reachable_from_home"] and e._census_rescued == 1)

# 2. pose-mask bug fix: low-level obs feasibility = the TARGET'S POSES, not fruit slots
e.target_idx, e.orange_position = A, e.oranges[A]["pos"]
feas = ClusterFullTreeEnv._get_observation(e)[9:21]
show("LL obs feasibility = pose mask of target A (poses 0,1,2)",
     list(np.where(feas > 0.5)[0]) == [0, 1, 2])
e.target_idx = None

# 3. observation layout + accessibility features
s = slots()
show(f"HL obs dim = 20 x {F_} + 9 = {20 * F_ + 9} (got {e._get_observation().size})", e._get_observation().size == 20 * F_ + 9)
show("alive flag LAST: A,C,D,E alive; B (unreachable) slot all zero",
     s[:5, F_ - 1].tolist() == [1, 0, 1, 1, 1] and not s[B].any())
show("E: wood-clear 2/12, free-now 0, 1 blocker", np.allclose(s[E, 4:7], [2 / 12, 0, 1]))
show("A: unlock value 1 (picking A frees E)", s[A, 7] == 1)

# 4. mask: unreachable and fruit-blocked fruit are not selectable
m = e.action_masks()
show(f"mask: A,C,D selectable; B (unreachable) and E (blocked by A) not (got {m[:5].astype(int).tolist()})",
     m[:5].tolist() == [True, False, True, True, False])

# 5. keystone baseline picks the unlocker even when another fruit is nearer
e._get_tool0_position = lambda: P(0.4, -0.3, 0.65)              # gripper right next to D
show(f"nearest-first picks D, keystone picks A (frees E)",
     _nearest_first(W, m) == D and _keystone_first(W, m) == A)
e._get_tool0_position = lambda: P(0.3, 0.0, 0.5)

# 6. masked action -> illegal no-op
_, r, *_, info = e.step(B)
show("selecting unreachable B is an illegal no-op", info["outcome"] == "illegal" and r == -0.1)

# 7. C plan-fails on both approaches (failed-pose masking: 3 then 4, not 3 twice)
_, r, *_, info = e.step(C)
show(f"C outcome plan_fail after tau=2 (got {info['outcome']}, tau={info['tau']})",
     info["outcome"] == "plan_fail" and info["tau"] == 2)
show("C masked: nothing changed since it failed", not e.action_masks()[C])

# 8. A: pose 0 fails, pose 1 picks; deposit; time + discount; E unlocked; pick log; budget
t_before = e._ep_time
e.TIME_BUDGET = t_before + 20.0                 # A's pick (32.5 s) will overrun it
_, r, _term, trunc, info = e.step(A)
show(f"pick logged at its completion time {t_before + 32.5:.1f} s (got {e._pick_log[-1][0]:.1f})",
     e._pick_log[-1] == (t_before + 32.5, A))
show("time budget reached -> episode TRUNCATED (time-out, not termination)", trunc and not _term)
e.TIME_BUDGET = None
show(f"A picked, tau=2 (got {info['outcome']}, {info['tau']})",
     info["outcome"] == "picked" and info["tau"] == 2)
show(f"A dt = 2*0.5 + 2*1.0 + 2*5 + (0.5 + 1.5/0.1) + 4 = 32.5 s (got {info['dt']})",
     abs(info["dt"] - 32.5) < 1e-6)
show(f"reward = 10*0.95^3.25 = {10 * 0.95 ** 3.25:.3f} (got {r:.3f})", abs(r - 10 * 0.95 ** 3.25) < 1e-6)
show("arm at the deposit pose after the pick", np.allclose(e._joint_positions, DEP))
m = e.action_masks()
show("E selectable the moment its blocker A is picked (exact defer-and-return)", m[E])
show("C revived (arm moved + scene changed)", m[C])

# 9. E picked -> counted as an unlocked pick
_, r, *_, info = e.step(E)
show(f"E picked; unlocked_picks = 1 (got {info['unlocked_picks']})",
     info["outcome"] == "picked" and info["unlocked_picks"] == 1)

# 10. plan_fail revival from the SAME deposit pose, retries, abandonment
show(f"C obs: plan_fail flag, retries_left 2/3 (got {slots()[C, 11]:.3f})",
     slots()[C, 9] == 1 and abs(slots()[C, 11] - 2 / 3) < 1e-6)
e.step(C)
show("C masked right after failing from the deposit pose", not e.action_masks()[C])
e.step(D)
show("C revived after D's pick although the arm is back at the SAME deposit pose",
     e.action_masks()[C])
e.step(C)
show("C abandoned after 3 plan_fail options (slot zeroed)", e.oranges[C]["resolved"] and not slots()[C].any())
show("episode over: nothing selectable (B unreachable, C abandoned, rest picked)", e._hl_cleared())

# 11. failed-pose memory resets when the SCENE changes at the same arm configuration
e.target_idx = D; WOOD_CLEAR[D] = {5, 6}
e._record_failure(5, "plan_fail")
show("failed pose 5 masked in the same planning problem", not e._pose_masks()[5])
e._scene_version += 1
show("failed pose 5 unmasked after a scene change (same arm config)", e._pose_masks()[5])
e.target_idx = None

# 12. basket spawn gate
Cb, H = e.BASKET_CENTER, e.BASKET_SIZE / 2
show("fruit inside the basket rejected", not e._clears_basket(Cb, Cb, 0.04))
show("fruit 3 cm above the rim rejected", not e._clears_basket(Cb + [0, 0, H[2] + .03], Cb + [0, 0, H[2] + .03], .04))
show("fruit in the canopy accepted", e._clears_basket(P(0, .55, .6), P(0, .55, .6), 0.04))
show("branch passing over the basket rejected", not e._clears_basket(P(.2, .15, .22), P(.7, .15, .22), .02))

# 13. workspace pre-filter is mirror-symmetric (guard against the old +x box)
pts = [P(x, y, z) for x in (0.1, 0.3, 0.5) for y in (0.3, 0.5, 0.7) for z in (0.3, 0.6)]
show("workspace filter symmetric left/right",
     all(e._pose_in_workspace(p) == e._pose_in_workspace(p * P(-1, 1, 1)) for p in pts))
show("a left-side pose in reach is accepted", e._pose_in_workspace(P(-0.3, 0.5, 0.5)))

# 14. cycle-time scoring helpers (hand-checkable synthetic curves)
c1 = dict(n_reach=4, reach_times=[10.0, 20.0, 30.0, 40.0])
c2 = dict(n_reach=2, reach_times=[50.0])
show("clearance_at(25 s) = mean(2/4, 0/2) = 0.25", abs(clearance_at([c1, c2], 25.0) - 0.25) < 1e-9)
show("time_to_frac: 80% of 4 needs 4 picks -> 40 s; 80% of 2 never reached -> NaN",
     time_to_frac(c1, 0.8) == 40.0 and np.isnan(time_to_frac(c2, 0.8)))
fast = [dict(n_reach=2, reach_times=[5.0, 15.0])]
slow = [dict(n_reach=2, reach_times=[20.0, 60.0])]
show("calibrate_budget: best arm reaches 100% at 15 s; 50% at 5 s",
     calibrate_budget({'fast': fast, 'slow': slow}, 1.0) == 15.0
     and calibrate_budget({'fast': fast, 'slow': slow}, 0.5) == 5.0)
print("\nALL CHECKS PASSED")
