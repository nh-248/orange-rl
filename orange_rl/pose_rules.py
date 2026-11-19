#!/usr/bin/env python3
"""
pose_rules.py -- rule-based pose choices for the low level (2026-11-10, user: "it's not a strong
study if we're only comparing against randomness"; ROBUSTNESS_PLAN L1-RQ1h / L1-RQ1o).

A pose rule answers the same question as the learned pose selector: for the CURRENT target fruit,
which legal approach pose (0-11) to try, or skip (12) when none is legal. Every rule sees the same
mask as the selector, so the comparison isolates the choice among legal poses.

  learned   the frozen pose selector (the default everywhere; not built here)
  random    a uniformly random legal pose (the RQ1 floor)
  shortest  the legal pose whose IK goal is closest to the arm's current posture (sum of joint
            changes after the full-turn normalisation the approach itself uses). R64 found that the
            selector's gain over random is shorter joint moves; this rule targets that directly.
  fixed     a fixed preference order: the legal pose with the highest success rate in the
            random-pose evaluation of the same condition (Laplace-smoothed (picked+1)/(tried+2)).
            The order is fitted on the validation trees, which favours the rule (conservative
            for the learned selector); test-tree runs reuse the same order.

  oracle    NOT a deployable rule (N9, user 2026-11-18: "add it to the queue"): the headroom
            bound. At every decision it PLANS (MoveIt plan_only, the arm does not move) the
            free-space stand-off move of EVERY legal pose from the current posture, with the same
            planner settings and speed as the real approach, scores each as planning time +
            planned trajectory time (the clock model of ClusterFullTreeEnv._primitive_dt), and
            takes the cheapest. The probes run before env.step, so they are NOT charged to the
            tree's time (tree time = sum of info["dt"]); the chosen pose is then executed as usual
            (a fresh plan, so the executed time does not inherit the probe's luck). No probe
            succeeds -> the shortest rule's choice (logged as a fallback). The straight-in
            (Cartesian) second stage is not probed. Every decision is logged (legal poses, each
            probe's cost, the oracle's and the shortest rule's choice) in info['decisions'], so the
            other rules' choices can be scored against the best at the same decision.

Skip (drop the fruit) is chosen by a rule only when no pose is legal; the learned selector may
also drop voluntarily. PASSIVE for the environment: a rule only reads the state (the shortest
rule asks MoveIt for IK solutions, which changes nothing), so no environment revision is needed.

Used by run_fulltree_diagnostic.py (--baseline <rule>) and, through the hierarchical env's
_ll_predict, by run_hier_eval_only.py (--pose-rule <rule>).
"""
import json
import os

import numpy as np

POSE_RULES = ('learned', 'random', 'shortest', 'fixed')
HEURISTIC_RULES = ('random', 'shortest', 'fixed')
ORACLE_RULES = ('oracle',)          # eval-only bounds (run_fulltree_diagnostic.py --baseline), not --pose-rule


def goal_distance(u, i):
    """Sum |q_goal - q_now| (rad) of pose i's IK goal from the current posture, after the
    full-turn normalisation of the approach (ClusterFullTreeEnv._nearest_equivalent); inf when
    IK finds no valid goal now. u = the unwrapped env, with its target fruit set."""
    pose = u._get_candidate_pose(i)
    qx, qy, qz, qw = u._get_approach_orientation(pose)
    sol = u._solve_ik_seeded(pose, qx, qy, qz, qw, timeout_sec=0.6, log_debug=False)
    if sol is None:
        return np.inf
    if hasattr(u, '_goal_config_valid') and not u._goal_config_valid(sol):
        return np.inf
    q_now = np.asarray(u._joint_positions, dtype=float)
    q = np.asarray(sol, dtype=float)
    if hasattr(u, '_nearest_equivalent'):
        q = u._nearest_equivalent(q, q_now)
    return float(np.abs(q - q_now).sum())


def plan_only_cost(u, i):
    """(cost_s, plan_s, traj_s, ok) of pose i's free-space stand-off move, PLANNED from the
    current posture and NOT executed (MoveIt plan_only), with the settings of
    ClusterFullTreeEnv._move_to_joints at the approach speed. cost = plan_s + traj_s x
    REAL_TRAJ_SCALE (the clock model); inf when IK finds no valid stand-off goal or the plan
    fails. Changes nothing in the world."""
    from moveit_msgs.action import MoveGroup
    from moveit_msgs.msg import Constraints, JointConstraint
    import time
    pose = u._get_candidate_pose(i)
    qx, qy, qz, qw = u._get_approach_orientation(pose)
    stand = u._standoff_point(pose) if getattr(u, 'TWO_STAGE', False) else pose
    sol = u._solve_ik_seeded(stand, qx, qy, qz, qw, timeout_sec=0.6, log_debug=False)
    if sol is None or (hasattr(u, '_goal_config_valid') and not u._goal_config_valid(sol)):
        return np.inf, 0.0, 0.0, False
    vel = float(getattr(u, 'APPROACH_VEL', 1.0))
    goal = MoveGroup.Goal()
    goal.request.group_name = 'ur_manipulator'
    goal.request.planner_id = u.PLANNER_ID
    goal.request.num_planning_attempts = u.PLANNING_ATTEMPTS
    goal.request.allowed_planning_time = u.PLANNING_TIME
    goal.request.max_velocity_scaling_factor = vel
    goal.request.max_acceleration_scaling_factor = vel
    goal.planning_options.plan_only = True
    cs = Constraints()
    for name, q in zip(u.JOINT_NAMES, sol):
        jc = JointConstraint()
        jc.joint_name, jc.position = name, float(q)
        jc.tolerance_above = jc.tolerance_below = 0.05
        jc.weight = 1.0
        cs.joint_constraints.append(jc)
    goal.request.goal_constraints.append(cs)
    t0 = time.time()
    result, _ = u._move_group_result(goal)
    if result is None or int(result.error_code.val) != 1:
        return np.inf, (time.time() - t0), 0.0, False
    plan_s = float(getattr(result, 'planning_time', 0.0) or (time.time() - t0))
    traj_s = 0.0
    pts = result.planned_trajectory.joint_trajectory.points
    if pts:
        tfs = pts[-1].time_from_start
        traj_s = float(tfs.sec) + 1e-9 * float(tfs.nanosec)
    return plan_s + traj_s * float(getattr(u, 'REAL_TRAJ_SCALE', 1.0)), plan_s, traj_s, True


def preference_order(topology, results_root=None):
    """(order, table) for the fixed rule: pose indices sorted by smoothed success in the
    random-pose evaluation of this condition (results_lowlevel_baselines.json in the current
    revision folder, validation trees). Raises when that evaluation does not exist."""
    if results_root is None:
        from orange_rl.paths import results_root as _rr
        results_root = _rr()
    path = os.path.join(results_root, 'results_lowlevel_baselines.json')
    want = 'random_legal_pose' + ('_direct' if topology == 'direct' else '') + '_v4env'
    rows = json.load(open(path)) if os.path.exists(path) else []
    rows = [r for r in rows if r.get('model') == want]
    if not rows:
        raise SystemExit(f'[pose rule fixed] needs the random-pose evaluation "{want}" in {path} '
                         f'(run --baseline random{" --direct" if topology == "direct" else ""} first)')
    r = rows[-1]
    tried = np.asarray(r['pose_chosen'][:12], float)
    picked = np.asarray(r['pose_picked'][:12], float)
    rate = (picked + 1.0) / (tried + 2.0)
    order = [int(k) for k in sorted(range(12), key=lambda k: (-rate[k], -tried[k], k))]
    table = {f'p{k}': dict(tried=int(tried[k]), picked=int(picked[k]), rate=round(float(rate[k]), 3))
             for k in range(12)}
    return order, dict(source=want, file=path, order=order, table=table)


def make_pose_rule(name, env, topology=None, seed=12345, order=None):
    """act(obs, mask) -> pose index for rule `name` (not 'learned'). env = the env (any wrapper
    level; the rule reads env.unwrapped). For 'fixed', `order` overrides the fitted order.
    Returns (act, info) where info describes the rule (stored with the results)."""
    u = getattr(env, 'unwrapped', env)
    topology = topology or getattr(u, 'TOPOLOGY', 'basket')
    rng = np.random.default_rng(seed)

    def legal(mask):
        m = np.asarray(mask, dtype=bool)
        return m, np.flatnonzero(m[:-1])

    if name == 'random':
        def act(obs, mask):
            m, poses = legal(mask)
            return int(rng.choice(poses)) if len(poses) else int(len(m) - 1)
        return act, dict(rule='random', seed=seed)

    if name == 'shortest':
        def act(obs, mask):
            m, poses = legal(mask)
            if not len(poses):
                return int(len(m) - 1)
            d = [goal_distance(u, int(i)) for i in poses]
            return int(poses[int(np.argmin(d))])      # ties / all inf -> the lowest legal index
        return act, dict(rule='shortest')

    if name == 'fixed':
        info = None
        if order is None:
            order, info = preference_order(topology)
        rank = {p: k for k, p in enumerate(order)}

        def act(obs, mask):
            m, poses = legal(mask)
            if not len(poses):
                return int(len(m) - 1)
            return int(min(poses, key=lambda p: rank.get(int(p), 99)))
        return act, (info or dict(order=list(order))) | dict(rule='fixed')

    if name == 'oracle':
        decisions = []

        def act(obs, mask):
            m, poses = legal(mask)
            if not len(poses):
                return int(len(m) - 1)
            costs = [plan_only_cost(u, int(i)) for i in poses]
            c = np.array([x[0] for x in costs], dtype=float)
            d = [goal_distance(u, int(i)) for i in poses]
            short = int(poses[int(np.argmin(d))])
            fallback = not np.isfinite(c).any()
            choice = short if fallback else int(poses[int(np.argmin(c))])
            decisions.append(dict(
                target=None if getattr(u, 'target_idx', None) is None else int(u.target_idx),
                legal=[int(i) for i in poses], cost_s=[None if not np.isfinite(x) else round(float(x), 3) for x in c],
                plan_s=[round(float(x[1]), 3) for x in costs], traj_s=[round(float(x[2]), 3) for x in costs],
                goal_dist=[None if not np.isfinite(x) else round(float(x), 3) for x in d],
                oracle=choice, shortest=short, fallback=bool(fallback)))
            return choice
        return act, dict(rule='oracle', probe='plan_only stand-off move, cost = plan_s + traj_s',
                         decisions=decisions)

    raise SystemExit(f'unknown pose rule {name!r}; choose from {", ".join(HEURISTIC_RULES + ORACLE_RULES)}')
