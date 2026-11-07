#!/usr/bin/env python3
"""
planner_benchmark.py -- compare MoveIt OMPL planners on the REAL harvesting planning
problems of the current full-tree env, to choose ONE planner for sim AND the real robot.

Problems: sampled trees (fixed seeds). Start = the DEPOSIT pose (where every attempt
after the first starts). Goal = the IK solution (seeded from the deposit pose, checked
collision-free) of each ACCESSIBLE approach to a reachable fruit -- i.e. exactly what the
low level would attempt, with every fruit still on the tree (the most cluttered scene).
Planning only (plan_only=True): the arm does not move, so it is fast and repeatable.

Per call: success, planning time, planned trajectory duration (also rescaled to real
speed with REAL_TRAJ_SCALE), joint-space path length, error code, and for successes:
  - COLLISION (dense recheck): the path re-checked with /check_state_validity at a joint
    step of --recheck-step rad (MoveIt itself checks segments at
    longest_valid_segment_fraction=0.01 of the state-space extent, which is coarser).
    Any invalid state -> the path counts as colliding.
  - TRANSIT CLEARANCE: minimum distance between the arm (capsules along the UR5e links +
    gripper, from /compute_fk) and the tree (trunk, scaffolds, laterals, OTHER fruit),
    over the path EXCLUDING its last 10% (the final approach ends next to the target by
    design and is identical for every planner). Small clearance = risky on the real tree
    (real branches are not exactly where the model says; hanging fruit swing).

Ranking: expected seconds per successful pick move = mean planning time over ALL calls /
success rate + mean real-scaled trajectory duration, among planners with ZERO dense-
recheck collisions and 10th-percentile transit clearance >= --min-clearance.

Run (Gazebo + MoveIt up, after colcon build):
  python3 planner_benchmark.py --quick                 # ~3 trees, shortlist, 1 repeat
  python3 planner_benchmark.py                         # full: 10 trees, all planners, 2 repeats
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

from orange_rl import paths as _paths
try:        # ROS only needed to RUN the benchmark; the pure helpers (summarize, ...) are
            # also imported by plot_planner_benchmark.py, which must work without ROS
    import rclpy
    from moveit_msgs.action import MoveGroup
    from moveit_msgs.msg import Constraints, JointConstraint
    from moveit_msgs.srv import GetPositionFK, GetCartesianPath
    from geometry_msgs.msg import Pose
except ImportError:                     # pragma: no cover
    rclpy = None

try:                                    # TensorBoard logging is optional
    from torch.utils.tensorboard import SummaryWriter
except Exception:                       # pragma: no cover
    SummaryWriter = None


class PlannerTB:
    """One TensorBoard run per (planner, time limit) under tb_root, so TensorBoard
    overlays the planners: per-call scalars + running success rate / expected s per
    pick (Scalars tab), and distributions of planning time, trajectory duration and
    clearance (Histograms / Distributions tabs)."""

    def __init__(self, tb_root):
        self.root, self.w, self.n, self.acc = tb_root, {}, {}, {}

    def log(self, row):
        if SummaryWriter is None:
            return
        key = (row["planner"], row["time_limit"])
        if key not in self.w:
            name = f"{row['planner'].replace('kConfigDefault', '')}_{row['time_limit']:g}s"
            self.w[key] = SummaryWriter(os.path.join(self.root, name))
            self.n[key], self.acc[key] = 0, []
        self.n[key] += 1
        n, w = self.n[key], self.w[key]
        self.acc[key].append(row)
        w.add_scalar("per_call/success", float(row["success"]), n)
        w.add_scalar("per_call/plan_s", row["plan_s"], n)
        if row["success"]:
            w.add_scalar("per_call/traj_real_s", row["traj_real_s"], n)
            w.add_scalar("per_call/collides", float(row["collides"]), n)
            if np.isfinite(row["clearance"]):
                w.add_scalar("per_call/clearance_cm", 100 * row["clearance"], n)
        rs = self.acc[key]
        ok = [r for r in rs if r["success"]]
        p = len(ok) / len(rs)
        w.add_scalar("running/success_rate", p, n)
        if ok:
            exp_s = np.mean([r["plan_s"] for r in rs]) / p + np.mean([r["traj_real_s"] for r in ok])
            w.add_scalar("running/expected_s_per_pick", exp_s, n)

    def close(self, summary):
        if SummaryWriter is None:
            return
        for key, w in self.w.items():
            rs = self.acc[key]
            ok = [r for r in rs if r["success"]]
            w.add_histogram("dist/plan_s", np.array([r["plan_s"] for r in rs]), 0)
            if ok:
                w.add_histogram("dist/traj_real_s", np.array([r["traj_real_s"] for r in ok]), 0)
                clr = [100 * r["clearance"] for r in ok if np.isfinite(r["clearance"])]
                if clr:
                    w.add_histogram("dist/clearance_cm", np.array(clr), 0)
            s = next((s for s in summary if (s["planner"], s["time_limit"]) == key), None)
            if s is not None:
                w.add_text("summary", "  \n".join(f"{k}: {v}" for k, v in s.items()), 0)
            w.flush()
            w.close()

ALL_PLANNERS = ["RRTConnectkConfigDefault", "ESTkConfigDefault", "KPIECEkConfigDefault",
                "BKPIECEkConfigDefault", "LBKPIECEkConfigDefault", "SBLkConfigDefault",
                "RRTkConfigDefault", "TRRTkConfigDefault", "PRMkConfigDefault",
                "RRTstarkConfigDefault", "PRMstarkConfigDefault"]
QUICK_PLANNERS = ["RRTConnectkConfigDefault", "ESTkConfigDefault", "BKPIECEkConfigDefault",
                  "RRTstarkConfigDefault"]
FK_LINKS = ["upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link",
            "wrist_3_link", "tool0"]
# UR5e tube offsets along each link's local z (ur_description physical_parameters.yaml /
# default_kinematics): the upper-arm tube sits 0.138 m off the joint-axis line, the forearm
# tube 0.007 m, and the wrist_1 joint is 0.1333 m along the forearm z from the tube line.
SHOULDER_OFFSET, ELBOW_OFFSET, WRIST1_D4 = 0.138, 0.007, 0.1333
UPPER_R, FORE_R, WRIST_R, GRIPPER_RADIUS = 0.050, 0.045, 0.045, 0.045   # approximate radii


# ── pure helpers (offline-testable) ───────────────────────────────
def seg_point_dist(a, b, p):
    a, b, p = (np.asarray(v, dtype=float) for v in (a, b, p))
    ab = b - a
    t = 0.0 if not np.any(ab) else float(np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1))
    return float(np.linalg.norm(a + t * ab - p))


def seg_seg_dist(p1, p2, p3, p4, n=12):
    """Segment-segment distance (sampled on the first segment; exact enough here)."""
    return min(seg_point_dist(p3, p4, np.asarray(p1) + s * (np.asarray(p2) - np.asarray(p1)))
               for s in np.linspace(0.0, 1.0, n))


def dense_path(waypoints, step):
    """Linear joint-space interpolation so no joint moves more than `step` rad between
    consecutive states. Returns a list of joint vectors (includes all waypoints)."""
    w = [np.asarray(q, dtype=float) for q in waypoints]
    if not w:
        return []
    out = [w[0]]
    for q0, q1 in zip(w[:-1], w[1:]):
        n = max(1, int(np.ceil(np.max(np.abs(q1 - q0)) / step)))
        out += [q0 + (q1 - q0) * (k / n) for k in range(1, n + 1)]
    return out


def path_length(waypoints):
    w = np.asarray(waypoints, dtype=float)
    return float(np.sum(np.linalg.norm(np.diff(w, axis=0), axis=1))) if len(w) > 1 else 0.0


def quat_z_axis(qx, qy, qz, qw):
    return np.array([2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)])


def arm_capsules(link_pos, link_quat, gripper_len):
    """APPROXIMATE capsules (a, b, radius) for the UR5e + gripper from FK link frames
    (positions and quaternions, in FK_LINKS order), with the tube offsets of the real arm:
    upper-arm tube, elbow knuckle, forearm tube, wrist_1 knuckle, wrist chain, gripper."""
    p = [np.asarray(v, dtype=float) for v in link_pos]
    ua, fa, w1, w2, w3, t0 = p
    z_ua, z_fa = quat_z_axis(*link_quat[0]), quat_z_axis(*link_quat[1])
    ua0, ua1 = ua + z_ua * SHOULDER_OFFSET, fa + z_ua * SHOULDER_OFFSET     # upper-arm tube
    fa0 = fa + z_fa * ELBOW_OFFSET
    fa1 = w1 - z_fa * (WRIST1_D4 - ELBOW_OFFSET)                           # forearm tube end
    return [(ua0, ua1, UPPER_R), (ua1, fa0, FORE_R),                       # + elbow knuckle
            (fa0, fa1, FORE_R), (fa1, w1, WRIST_R),                        # + wrist_1 knuckle
            (w1, w2, WRIST_R), (w2, w3, WRIST_R), (w3, t0, WRIST_R),
            (t0, t0 + quat_z_axis(*link_quat[-1]) * gripper_len, GRIPPER_RADIUS)]


def clearance(capsules, wood, fruit):
    """Min surface distance between arm capsules and obstacles. wood: (p0, p1, r);
    fruit: (centre, r). Negative = penetration (by these approximate shapes)."""
    best = np.inf
    for a, b, rc in capsules:
        for p0, p1, r in wood:
            best = min(best, seg_seg_dist(a, b, p0, p1) - rc - r)
        for c, r in fruit:
            best = min(best, seg_point_dist(a, b, c) - rc - r)
    return float(best)


def summarize(rows, min_clearance, gate_clearance=False):
    """Per (planner, time limit): success rate (overall and on SOLVABLE problems, i.e.
    those at least one call solved -- where planners actually differ), failure types,
    timing, collisions, clearance, expected time per successful move; eligibility
    (0 dense-recheck collisions; clearance gate only if gate_clearance, because the
    capsule clearance is an approximation) and ranking."""
    pid = lambda r: (r.get("tree", 0), r.get("problem", id(r)))
    solvable = {pid(r) for r in rows if r["success"]}
    out = []
    for key in sorted({(r["planner"], r["time_limit"]) for r in rows}):
        rs = [r for r in rows if (r["planner"], r["time_limit"]) == key]
        ok = [r for r in rs if r["success"]]
        p = len(ok) / len(rs)
        rs_solv = [r for r in rs if pid(r) in solvable]
        codes = [int(r.get("error_code", 1)) for r in rs if not r["success"]]
        plan_all = float(np.mean([r["plan_s"] for r in rs]))
        traj = float(np.mean([r["traj_real_s"] for r in ok])) if ok else np.nan
        coll = float(np.mean([r["collides"] for r in ok])) if ok else np.nan
        clr = [r["clearance"] for r in ok if np.isfinite(r["clearance"])]
        s = dict(planner=key[0], time_limit=key[1], calls=len(rs), success=p,
                 success_solvable=(sum(r["success"] for r in rs_solv) / len(rs_solv)
                                   if rs_solv else np.nan),
                 fail_timeout=codes.count(99999) / len(rs),       # no path within the limit
                 fail_invalid=codes.count(-2) / len(rs),          # MoveIt rejected its own path
                 plan_s_all=plan_all,
                 plan_s_success=float(np.mean([r["plan_s"] for r in ok])) if ok else np.nan,
                 traj_real_s=traj,
                 path_len=float(np.median([r["path_len"] for r in ok])) if ok else np.nan,
                 collision_rate=coll,
                 clear_med=float(np.median(clr)) if clr else np.nan,
                 clear_p10=float(np.percentile(clr, 10)) if clr else np.nan,
                 expected_s=(plan_all / p + traj) if p > 0 else np.inf)
        clear_ok = (np.isfinite(s["clear_p10"]) and s["clear_p10"] >= min_clearance) \
            if gate_clearance else True
        s["eligible"] = bool(p > 0 and coll == 0.0 and clear_ok)
        out.append(s)
    out.sort(key=lambda s: (not s["eligible"], s["expected_s"]))
    return out


# ── ROS-side helpers ───────────────────────────────────────────────
def plan_only(env, start, goal, planner, tlim, attempts, vel):
    g = MoveGroup.Goal()
    r = g.request
    r.group_name = "ur_manipulator"
    r.planner_id = planner
    r.num_planning_attempts = attempts
    r.allowed_planning_time = float(tlim)
    r.max_velocity_scaling_factor = r.max_acceleration_scaling_factor = float(vel)
    r.start_state.joint_state.name = list(env.JOINT_NAMES)
    r.start_state.joint_state.position = [float(x) for x in start]
    cs = Constraints()
    for name, q in zip(env.JOINT_NAMES, goal):
        jc = JointConstraint()
        jc.joint_name, jc.position = name, float(q)
        jc.tolerance_above = jc.tolerance_below = 0.05
        jc.weight = 1.0
        cs.joint_constraints.append(jc)
    r.goal_constraints.append(cs)
    g.planning_options.plan_only = True
    t0 = time.time()
    fut = env._move_client.send_goal_async(g)
    rclpy.spin_until_future_complete(env._node, fut, timeout_sec=tlim + 10.0)
    gh = fut.result()
    if gh is None or not gh.accepted:
        return False, time.time() - t0, 0.0, [], -999
    rf = gh.get_result_async()
    rclpy.spin_until_future_complete(env._node, rf, timeout_sec=tlim + 15.0)
    if rf.result() is None:
        return False, time.time() - t0, 0.0, [], -998
    res = rf.result().result
    plan_s = float(getattr(res, "planning_time", 0.0) or (time.time() - t0))
    pts = res.planned_trajectory.joint_trajectory.points
    traj_s = (float(pts[-1].time_from_start.sec) + 1e-9 * float(pts[-1].time_from_start.nanosec)
              if pts else 0.0)
    return res.error_code.val == 1, plan_s, traj_s, [list(p.positions) for p in pts], res.error_code.val


def fk(env, client, joints):
    req = GetPositionFK.Request()
    req.header.frame_id = "base_link"
    req.fk_link_names = list(FK_LINKS)
    req.robot_state.joint_state.name = list(env.JOINT_NAMES)
    req.robot_state.joint_state.position = [float(q) for q in joints]
    fut = client.call_async(req)
    rclpy.spin_until_future_complete(env._node, fut, timeout_sec=2.0)
    res = fut.result()
    if res is None or len(res.pose_stamped) != len(FK_LINKS):
        return None
    pos = [np.array([p.pose.position.x, p.pose.position.y, p.pose.position.z])
           for p in res.pose_stamped]
    quat = [(p.pose.orientation.x, p.pose.orientation.y, p.pose.orientation.z,
             p.pose.orientation.w) for p in res.pose_stamped]
    return pos, quat


def tree_obstacles(env, target_idx):
    wood = []
    if env.trunk is not None:
        wood.append((env.trunk["base"], env.trunk["top"], env.trunk["radius"]))
    for p in env.primary_branches:
        wood.append((p["insertion"], p["insertion"] + p["axis"] * p["length"], env.PRIMARY_RADIUS))
    for b in env.branches:
        if "base" in b:
            wood.append((b["base"], b["tip"], env.FEEDER_RADIUS))
    fruit = [(o["pos"], env.ORANGE_RADIUS) for j, o in enumerate(env.oranges)
             if j != target_idx and not o["picked"]]
    return wood, fruit


def cartesian_check(env, client, start_joints, xyz, quat, vel):
    """Plan-only straight tool0 move from start_joints to (xyz, quat). Returns
    (feasible, duration_s). Planner-independent (MoveIt's Cartesian interpolation)."""
    req = GetCartesianPath.Request()
    req.header.frame_id = "base_link"
    req.start_state.joint_state.name = list(env.JOINT_NAMES)
    req.start_state.joint_state.position = [float(q) for q in start_joints]
    req.group_name, req.link_name = "ur_manipulator", "tool0"
    p = Pose()
    p.position.x, p.position.y, p.position.z = (float(v) for v in xyz[:3])
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = (float(v) for v in quat)
    req.waypoints = [p]
    req.max_step, req.jump_threshold, req.avoid_collisions = float(env.CART_MAX_STEP), 0.0, True
    req.max_velocity_scaling_factor = req.max_acceleration_scaling_factor = float(vel)
    fut = client.call_async(req)
    rclpy.spin_until_future_complete(env._node, fut, timeout_sec=5.0)
    res = fut.result()
    if res is None or res.fraction < env.CART_MIN_FRACTION:
        return False, 0.0
    pts = res.solution.joint_trajectory.points
    return True, (float(pts[-1].time_from_start.sec) + 1e-9 * float(pts[-1].time_from_start.nanosec)
                  if pts else 0.0)


def make_problems(env, rng, per_fruit, max_per_tree, mode, cart_client, vel):
    """Accessible approaches to reachable fruit; start = deposit pose.
    mode 'two_stage' (as the env executes): goal = the STAND-OFF pose's IK solution, and the
      straight Cartesian move stand-off -> pre-grasp must be feasible (checked once per
      problem; its duration is added to every planner's motion time).
    mode 'direct': goal = the pre-grasp pose itself (the old single-stage execution).
    Returns (problems, n_cartesian_infeasible)."""
    start = env._deposit_joints
    env.TWO_STAGE = (mode == "two_stage")
    probs, n_cart_fail = [], 0
    for i, o in enumerate(env.oranges):
        if not o.get("reachable_from_home"):
            continue
        env.target_idx, env.orange_position = i, o["pos"].astype(np.float32)
        cands = []
        for k in range(env.N_POSES):
            if "ik_mask" in o and not o["ik_mask"][k]:
                continue
            pose = env._get_candidate_pose(k)
            if not (env._pose_in_workspace(pose) and env._corridor_clear(pose)):
                continue
            q = env._get_approach_orientation(pose)
            target = env._standoff_point(pose) if mode == "two_stage" else pose
            goal = env._solve_ik_seeded(target, *q, timeout_sec=0.6, log_debug=False,
                                        seed_joints=start)
            if goal is None or not env._goal_config_valid(goal):
                continue
            cart_s = 0.0
            if mode == "two_stage":
                ok, cart_s = cartesian_check(env, cart_client, goal, pose, q, vel)
                if not ok:
                    n_cart_fail += 1
                    continue
            cands.append((k, list(goal), cart_s))
        # INSIDE = the pre-grasp lies closer to the trunk axis than the fruit, i.e. the
        # approach comes from the trunk side, through the canopy (world-fixed azimuths
        # produce ~45% of these, compare_approach_frames.py)
        txy = np.asarray(env.trunk["base"][:2], dtype=float) if env.trunk is not None else None
        r_fruit = np.linalg.norm(o["pos"][:2] - txy) if txy is not None else 0.0
        for j in rng.permutation(len(cands))[:per_fruit]:
            pose = env._get_candidate_pose(cands[j][0])
            inside = bool(txy is not None and np.linalg.norm(np.asarray(pose[:2]) - txy) < r_fruit)
            probs.append(dict(fruit=i, pose=cands[j][0], start=list(start), goal=cands[j][1],
                              cart_s=cands[j][2], inside=inside))
    env.target_idx = env.orange_position = None
    rng.shuffle(probs)
    return probs[:max_per_tree], n_cart_fail


def print_inside_split(rows):
    """Planning success for approaches from INSIDE the canopy (trunk side) vs OUTSIDE,
    all planners pooled -- tests whether world-fixed approach directions are the problem."""
    if not rows or "inside" not in rows[0]:
        return
    for label, flag in (("from OUTSIDE the canopy", False), ("from INSIDE (trunk side)", True)):
        rs = [r for r in rows if bool(r["inside"]) == flag]
        if rs:
            ok = sum(1 for r in rs if r["success"])
            probs = {(r.get("tree"), r.get("problem")) for r in rs}
            print(f"  approaches {label:<26}: {len(probs):>3} problems, planning success "
                  f"{100 * ok / len(rs):.0f}% of {len(rs)} calls")


def print_summary(summ, a, n_calls, header):
    W = 134
    print("\n" + "=" * W)
    print(f"PLANNER BENCHMARK  ({n_calls} calls; {header})")
    print(f"{'planner':<14}{'limit':>6}{'success':>9}{'solvable':>10}{'timeout':>9}{'invalid':>9}"
          f"{'plan s':>8}{'(ok)':>7}{'traj s*':>9}{'E[s]/pick':>11}{'collide':>9}"
          f"{'clr med':>9}{'clr p10':>9}{'path rad':>10}  eligible")
    for s in summ:
        print(f"{s['planner'].replace('kConfigDefault', ''):<14}{s['time_limit']:>6.1f}"
              f"{100 * s['success']:>8.0f}%{100 * s['success_solvable']:>9.0f}%"
              f"{100 * s['fail_timeout']:>8.0f}%{100 * s['fail_invalid']:>8.0f}%"
              f"{s['plan_s_all']:>8.2f}{s['plan_s_success']:>7.2f}"
              f"{s['traj_real_s']:>9.1f}{s['expected_s']:>11.1f}{100 * s['collision_rate']:>8.0f}%"
              f"{100 * s['clear_med']:>8.1f}c{100 * s['clear_p10']:>8.1f}c{s['path_len']:>10.2f}"
              f"  {'YES' if s['eligible'] else 'no'}")
    print("=" * W)
    gate = (f"0% collisions and clr p10 >= {100 * a.min_clearance:.0f} cm"
            if a.gate_clearance else "0% collisions (clearance advisory)")
    print("solvable = success on problems at least one call solved (where planners differ); "
          "timeout = no path within the limit;\ninvalid = MoveIt rejected the path it found "
          "(fails its own finer validity check); traj s* = planned duration at real speed;\n"
          "E[s]/pick = mean planning time over all calls / success + traj s*; clr = APPROX. transit "
          f"clearance (cm, last 10% excluded);\neligible = {gate}. Top eligible row = "
          "recommended PLANNER_ID.")


def git_hash():
    try:
        return subprocess.check_output(["git", "-C", os.path.dirname(os.path.abspath(__file__)),
                                        "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trees", type=int, default=10)
    ap.add_argument("--seed-base", type=int, default=9000)
    ap.add_argument("--per-fruit", type=int, default=2, help="approaches sampled per fruit")
    ap.add_argument("--max-problems-per-tree", type=int, default=12)
    ap.add_argument("--planners", default="all", help="'all' or comma-separated planner ids")
    ap.add_argument("--time-limits", default="4.0", help="comma-separated seconds, e.g. 2.0,4.0")
    ap.add_argument("--attempts", type=int, default=3, help="num_planning_attempts (env uses 3)")
    ap.add_argument("--repeats", type=int, default=2, help="calls per problem/planner (randomness)")
    ap.add_argument("--vel", type=float, default=0.5, help="velocity scaling (env approach = 0.5)")
    ap.add_argument("--recheck-step", type=float, default=0.05, help="dense recheck joint step (rad)")
    ap.add_argument("--fk-step", type=float, default=0.10, help="clearance sampling joint step (rad)")
    ap.add_argument("--min-clearance", type=float, default=0.01, help="m, 10th-percentile threshold")
    # R62: the results folder of the current environment revision (paths.py), not the flat old record
    ap.add_argument("--out-dir", default=None, help="default: experiment_results/env<ENV_REVISION>/")
    ap.add_argument("--quick", action="store_true", help="3 trees, shortlist planners, 1 repeat")
    ap.add_argument("--gate-clearance", action="store_true",
                    help="also require clearance p10 >= --min-clearance for eligibility "
                         "(off by default: the capsule clearance is an approximation)")
    ap.add_argument("--from-csv", help="re-summarize an existing benchmark CSV (no planning)")
    ap.add_argument("--approach-frame", choices=["world", "outward", "outbot"], default="world",
                    help="approach directions: world-fixed (current), outward from the trunk, "
                         "or outward+toward the robot (see ClusterFullTreeEnv.APPROACH_FRAME)")
    ap.add_argument("--approach-roll", choices=["min_rotation", "fingers_horizontal"],
                    default="fingers_horizontal",
                    help="gripper roll about the approach axis (ClusterFullTreeEnv.APPROACH_ROLL)")
    ap.add_argument("--mode", choices=["two_stage", "direct"], default="direct",
                    help="direct = plan straight to the pre-grasp (as the env executes, "
                         "TWO_STAGE=False); two_stage = plan to a stand-off then straight in")
    a = ap.parse_args()
    if a.out_dir is None:
        a.out_dir = _paths.results_root()
    if a.from_csv:
        from orange_rl.plot_planner_benchmark import load
        rows = load(a.from_csv)
        print_summary(summarize(rows, a.min_clearance, a.gate_clearance), a,
                      n_calls=len(rows), header=a.from_csv)
        print_inside_split(rows)
        return
    if a.quick:
        a.trees, a.repeats = 3, 1
        if a.planners == "all":
            a.planners = ",".join(QUICK_PLANNERS)
    planners = ALL_PLANNERS if a.planners == "all" else a.planners.split(",")
    tlims = [float(t) for t in a.time_limits.split(",")]

    from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv
    from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv
    real_scale = ClusterFullTreeHierEnv.REAL_TRAJ_SCALE
    if not rclpy.ok():
        rclpy.init()
    env = ClusterFullTreeEnv(use_ik_mask=True, with_foliage=True)
    env.TWO_STAGE = (a.mode == "two_stage")   # before any reset: census uses the same rule
    env.APPROACH_FRAME = a.approach_frame     # (same for the approach directions)
    env.APPROACH_ROLL = a.approach_roll       # (and the gripper roll)
    fk_client = env._node.create_client(GetPositionFK, "/compute_fk")
    if not fk_client.wait_for_service(timeout_sec=5.0):
        print("WARNING: /compute_fk unavailable -> clearance will be NaN")
    cart_client = env._node.create_client(GetCartesianPath, "/compute_cartesian_path")
    if a.mode == "two_stage" and not cart_client.wait_for_service(timeout_sec=5.0):
        print("/compute_cartesian_path unavailable -> cannot run two_stage mode; aborting")
        return
    n_cart_fail_total = 0
    rng = np.random.default_rng(a.seed_base)
    rows, tag = [], time.strftime("%Y%m%d_%H%M")
    tb_root = os.path.join(a.out_dir, "tb_planner_benchmark", tag)
    tb = PlannerTB(tb_root)
    t_start = time.time()
    for t in range(a.trees):
        env.reset(seed=a.seed_base + t)
        if env._deposit_joints is None:
            print("deposit pose unavailable -> cannot build problems; aborting")
            break
        probs, n_cart_fail = make_problems(env, rng, a.per_fruit, a.max_problems_per_tree,
                                           a.mode, cart_client, a.vel)
        n_cart_fail_total += n_cart_fail
        dep_ok = env._goal_config_valid(env._deposit_joints)
        print(f"[tree {t + 1}/{a.trees}] deposit start state {'free' if dep_ok else 'BLOCKED'} "
              f"(layouts regenerated for blocking it so far: {getattr(env, '_deposit_blocked', 0)})")
        print(f"[tree {t + 1}/{a.trees}] {len(env.oranges)} fruit, {len(probs)} problems"
              + (f", {n_cart_fail} approaches dropped (straight-in move infeasible)"
                 if a.mode == "two_stage" else "")
              + f" (elapsed {(time.time() - t_start) / 60:.1f} min)")
        for pi, pr in enumerate(probs):
            wood, fruit = tree_obstacles(env, pr["fruit"])
            jobs = [(pl, tl, rep) for pl in planners for tl in tlims for rep in range(a.repeats)]
            for j in rng.permutation(len(jobs)):            # randomised order: no drift bias
                pl, tl, rep = jobs[j]
                ok, plan_s, traj_s, wps, code = plan_only(env, pr["start"], pr["goal"], pl, tl,
                                                          a.attempts, a.vel)
                collides, clr = False, np.nan
                if ok and wps:
                    collides = any(not env._goal_config_valid(q)
                                   for q in dense_path(wps, a.recheck_step))
                    states = dense_path(wps, a.fk_step)
                    keep = states[:max(1, int(0.9 * len(states)))]   # transit: drop last 10%
                    vals = []
                    for q in keep:
                        f = fk(env, fk_client, q)
                        if f is not None:
                            vals.append(clearance(arm_capsules(f[0], f[1], env.GRIPPER_LEN),
                                                  wood, fruit))
                    clr = min(vals) if vals else np.nan
                rows.append(dict(tree=t, problem=pi, fruit=pr["fruit"], pose=pr["pose"],
                                 planner=pl, time_limit=tl, repeat=rep, success=bool(ok),
                                 error_code=int(code), plan_s=plan_s, traj_s=traj_s,
                                 cart_s=pr["cart_s"], inside=pr["inside"],
                                 traj_real_s=(traj_s + pr["cart_s"]) * real_scale,
                                 path_len=path_length(wps) if ok else np.nan,
                                 collides=bool(collides), clearance=clr))
                tb.log(rows[-1])
    env.close()
    if not rows:
        return

    os.makedirs(a.out_dir, exist_ok=True)
    if a.out_dir == _paths.results_root():
        _paths.log_run()
    raw = os.path.join(a.out_dir, f"planner_benchmark_{tag}_{a.mode}_{a.approach_frame}_"
                                  f"{a.approach_roll}.csv")
    with open(raw, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summ = summarize(rows, a.min_clearance, a.gate_clearance)
    tb.close(summ)
    with open(os.path.join(a.out_dir, f"planner_benchmark_{tag}_summary.json"), "w") as fh:
        json.dump(dict(git=git_hash(), args=vars(a), real_traj_scale=real_scale,
                       summary=summ), fh, indent=1, default=float)

    print_summary(summ, a, n_calls=len(rows), header=f"mode={a.mode}, approach "
                  f"frame={a.approach_frame}, roll={a.approach_roll}, {a.trees} trees, "
                  f"attempts={a.attempts}, vel={a.vel}, real-time scale x{real_scale}, "
                  f"git {git_hash()}")
    if a.mode == "two_stage":
        print(f"approaches dropped because the straight-in Cartesian move was infeasible: "
              f"{n_cart_fail_total} (planner-independent)")
    print_inside_split(rows)
    print(f"raw: {raw}")
    print(f"tensorboard: tensorboard --logdir {os.path.dirname(tb_root)}")
    print(f"figure:      python3 {os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plot_planner_benchmark.py')} {raw}")


if __name__ == "__main__":
    main()
