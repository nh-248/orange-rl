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
try:        # ROS only needed to RUN the benchmark; the pure helpers (summarize, ...) are
            # also imported by plot_planner_benchmark.py, which must work without ROS
    import rclpy
    from moveit_msgs.action import MoveGroup
    from moveit_msgs.msg import Constraints, JointConstraint
    from moveit_msgs.srv import GetPositionFK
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
# capsule radii (m) between consecutive FK_LINKS, then the gripper (tool0 -> tip)
LINK_RADII = [0.060, 0.050, 0.045, 0.045, 0.045]
GRIPPER_RADIUS = 0.045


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


def arm_capsules(link_pos, tool_quat, gripper_len):
    """Capsules (a, b, radius) along the arm from FK link positions + the gripper."""
    caps = [(link_pos[k], link_pos[k + 1], LINK_RADII[k]) for k in range(len(LINK_RADII))]
    tool = np.asarray(link_pos[-1], dtype=float)
    caps.append((tool, tool + quat_z_axis(*tool_quat) * gripper_len, GRIPPER_RADIUS))
    return caps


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


def summarize(rows, min_clearance):
    """Per (planner, time limit): success rate, timing, collisions, clearance, expected
    time per successful move; plus eligibility and ranking."""
    out = []
    for key in sorted({(r["planner"], r["time_limit"]) for r in rows}):
        rs = [r for r in rows if (r["planner"], r["time_limit"]) == key]
        ok = [r for r in rs if r["success"]]
        p = len(ok) / len(rs)
        plan_all = float(np.mean([r["plan_s"] for r in rs]))
        traj = float(np.mean([r["traj_real_s"] for r in ok])) if ok else np.nan
        coll = float(np.mean([r["collides"] for r in ok])) if ok else np.nan
        clr = [r["clearance"] for r in ok if np.isfinite(r["clearance"])]
        s = dict(planner=key[0], time_limit=key[1], calls=len(rs), success=p,
                 plan_s_all=plan_all,
                 plan_s_success=float(np.mean([r["plan_s"] for r in ok])) if ok else np.nan,
                 traj_real_s=traj,
                 path_len=float(np.median([r["path_len"] for r in ok])) if ok else np.nan,
                 collision_rate=coll,
                 clear_med=float(np.median(clr)) if clr else np.nan,
                 clear_p10=float(np.percentile(clr, 10)) if clr else np.nan,
                 expected_s=(plan_all / p + traj) if p > 0 else np.inf)
        s["eligible"] = bool(p > 0 and coll == 0.0 and np.isfinite(s["clear_p10"])
                             and s["clear_p10"] >= min_clearance)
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
    o = res.pose_stamped[-1].pose.orientation
    return pos, (o.x, o.y, o.z, o.w)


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


def make_problems(env, rng, per_fruit, max_per_tree):
    """Accessible approaches to reachable fruit, goal joints solved from the deposit pose."""
    start = env._deposit_joints
    probs = []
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
            goal = env._solve_ik_seeded(pose, *q, timeout_sec=0.6, log_debug=False,
                                        seed_joints=start)
            if goal is not None and env._goal_config_valid(goal):
                cands.append((k, list(goal)))
        for j in rng.permutation(len(cands))[:per_fruit]:
            probs.append(dict(fruit=i, pose=cands[j][0], start=list(start), goal=cands[j][1]))
    env.target_idx = env.orange_position = None
    rng.shuffle(probs)
    return probs[:max_per_tree]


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
    ap.add_argument("--out-dir", default=os.path.expanduser("~/agri_ws/experiment_results"))
    ap.add_argument("--quick", action="store_true", help="3 trees, shortlist planners, 1 repeat")
    a = ap.parse_args()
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
    fk_client = env._node.create_client(GetPositionFK, "/compute_fk")
    if not fk_client.wait_for_service(timeout_sec=5.0):
        print("WARNING: /compute_fk unavailable -> clearance will be NaN")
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
        probs = make_problems(env, rng, a.per_fruit, a.max_problems_per_tree)
        print(f"[tree {t + 1}/{a.trees}] {len(env.oranges)} fruit, {len(probs)} problems "
              f"(elapsed {(time.time() - t_start) / 60:.1f} min)")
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
                                 traj_real_s=traj_s * real_scale,
                                 path_len=path_length(wps) if ok else np.nan,
                                 collides=bool(collides), clearance=clr))
                tb.log(rows[-1])
    env.close()
    if not rows:
        return

    os.makedirs(a.out_dir, exist_ok=True)
    raw = os.path.join(a.out_dir, f"planner_benchmark_{tag}.csv")
    with open(raw, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summ = summarize(rows, a.min_clearance)
    tb.close(summ)
    with open(os.path.join(a.out_dir, f"planner_benchmark_{tag}_summary.json"), "w") as fh:
        json.dump(dict(git=git_hash(), args=vars(a), real_traj_scale=real_scale,
                       summary=summ), fh, indent=1, default=float)

    print("\n" + "=" * 118)
    print(f"PLANNER BENCHMARK  ({len(rows)} calls, {a.trees} trees, attempts={a.attempts}, "
          f"vel={a.vel}, real-time scale x{real_scale}, git {git_hash()})")
    print(f"{'planner':<26}{'limit':>6}{'success':>9}{'plan s':>8}{'(ok)':>7}{'traj s*':>9}"
          f"{'E[s]/pick':>11}{'collide':>9}{'clr med':>9}{'clr p10':>9}{'path rad':>10}  eligible")
    for s in summ:
        print(f"{s['planner'].replace('kConfigDefault', ''):<26}{s['time_limit']:>6.1f}"
              f"{100 * s['success']:>8.0f}%{s['plan_s_all']:>8.2f}{s['plan_s_success']:>7.2f}"
              f"{s['traj_real_s']:>9.1f}{s['expected_s']:>11.1f}{100 * s['collision_rate']:>8.0f}%"
              f"{100 * s['clear_med']:>8.1f}c{100 * s['clear_p10']:>8.1f}c{s['path_len']:>10.2f}"
              f"  {'YES' if s['eligible'] else 'no'}")
    print("=" * 118)
    print("traj s* = planned duration rescaled to real speed; E[s]/pick = mean planning time over "
          "all calls / success + traj s*;\nclr = transit clearance to wood/other fruit (cm, last "
          "10% of path excluded); eligible = 0% collisions and clr p10 >= "
          f"{100 * a.min_clearance:.0f} cm. Top eligible row = recommended PLANNER_ID.")
    print(f"raw: {raw}")
    print(f"tensorboard: tensorboard --logdir {os.path.dirname(tb_root)}")
    print(f"figure:      python3 {os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plot_planner_benchmark.py')} {raw}")


if __name__ == "__main__":
    main()
