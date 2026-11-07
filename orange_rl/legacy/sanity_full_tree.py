#!/usr/bin/env python3
"""
sanity_full_tree.py  (updated for ClusterFullTreeEnv v2)

Validate ClusterFullTreeEnv BEFORE committing any real training run.
Steps the env with masked-random actions (no training) across several
episodes and reports, per episode:
  - reset time
  - trunk height / radius / base position
  - primary branch count (target range 2-4)
  - feeder branch count (should equal primary count, v2: 1 feeder/primary)
  - orange count this episode (DERIVED now -- expect roughly 4-12,
    varying with primary count x 2-3 fruit/feeder; NOT independently set)
  - feasible poses (reduced vs open cluster, but > 0 wanted)
  - oranges cleared (must still clear most; NOT walled off)
  - collisions (should be none)

GREEN LIGHT to build a real harness around this env if: orange count
varies episode to episode in the ~4-12 range, trunk/primary/feeder
placement succeeds most episodes (occasional warnings fine, constant
failures are not), feasible count is reduced but > 0, clusters still
clear reasonably, resets are not pathologically slow, no collisions.

IMPORTANT: also visually inspect this in Gazebo (not just the numbers
below) -- confirm fruit sits at the TIPS of thin feeder branches (not
floating disconnected), trunk starts near/below the robot's own base
level (not floating above everything), and primary branches look
visibly thicker than feeder branches.

Run (Gazebo + MoveIt up, servo off, NO other run using the simulator):
  python3 sanity_full_tree.py
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import time
import numpy as np
import rclpy

from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv

N_EPISODES = 10       # more episodes -> better outcome statistics for the diagnosis
MAX_STEPS  = 60


def main():
    rclpy.init()
    print('Initialising ClusterFullTreeEnv (with_foliage=True)...')
    env = ClusterFullTreeEnv(
        n_oranges=5, cluster_radius=0.12,   # unused in tree mode; only
                                             # matters for the with_foliage=False
                                             # flat-cluster fallback path
        use_ik_mask=True, with_foliage=True,
    )
    print('Env ready.\n')

    orange_counts = []
    primary_counts = []
    cleared_counts = []        # oranges picked per episode (aligned with orange_counts)
    reach_counts = []          # oranges within reach per episode (the gettable set)
    cleared_reach_counts = []  # reachable oranges that were picked
    census_missed = []         # picked although the census said unreachable
    census_rescued = []        # approaches only the 2nd (deposit) IK seed could solve
    reach_r = getattr(env, "REACH_PROXY", 0.85)   # geometric reach proxy (radial <= this)

    # ── per-attempt outcome diagnosis (the mask-vs-execution gap) ──
    # Classify every step by its immediate reward (TERMINAL_SKIP_PENALTY is 0 now,
    # so reward values are unambiguous): +10 success, -0.1 plan-fail, -1.0 infeasible
    # re-check, -10 collision, -0.5 forced skip (only issued when 0 poses feasible).
    n_success = n_planfail = n_infeasible = n_collision = n_forced_skip = n_other = 0
    feasible_hist = []   # number of feasible poses at each step (before acting)
    defer_return_total = 0   # fruit deferred at some point AND ultimately picked
    picked_total = 0         # all picked fruit (denominator for defer-return rate)
    front_total = 0          # fruit on the robot-facing (accessible) 180 deg
    front_cleared = 0        # of those, how many picked

    for ep in range(N_EPISODES):
        t0 = time.time()
        obs, _ = env.reset(seed=3000 + ep)
        reset_t = time.time() - t0

        n_oranges_this_ep = len(env.oranges)
        n_primary = len(env.primary_branches)
        n_feeder = len(env.branches)
        orange_counts.append(n_oranges_this_ep)
        primary_counts.append(n_primary)

        trunk = env.trunk
        masks = env.action_masks()
        feasible = int(np.sum(masks[:env.N_POSES]))

        print(f'=== Episode {ep + 1}/{N_EPISODES} ===')
        print(f'  reset time       : {reset_t:.1f}s')
        if trunk is not None:
            print(f'  trunk            : height={trunk["height"]:.2f}m '
                  f'radius={trunk["radius"]:.3f}m '
                  f'base=({trunk["base"][0]:.2f}, {trunk["base"][1]:.2f}, '
                  f'{trunk["base"][2]:.2f})')
        else:
            print(f'  trunk            : NONE PLACED (fell back to flat cluster -- investigate)')
        print(f'  primary branches : {n_primary}  (target range 2-4)')
        print(f'  feeder branches  : {n_feeder}  (~1-2 per primary now)')
        print(f'  orange count     : {n_oranges_this_ep}  (derived -- expect ~4-12)')
        print(f'  feasible poses   : {feasible}/{env.N_POSES} '
              f'(reduced but >0 wanted)')

        if n_oranges_this_ep == 0:
            cleared_counts.append(0)
            reach_counts.append(0)
            cleared_reach_counts.append(0)
            print('  [WARN] zero oranges this episode -- skipping step loop')
            print()
            continue

        for step in range(MAX_STEPS):
            m = env.action_masks()
            legal = np.flatnonzero(m[:env.N_POSES])
            feasible_hist.append(len(legal))                 # feasible poses THIS step
            action = int(env.np_random.choice(legal)) if len(legal) else env.N_POSES
            obs, reward, term, trunc, info = env.step(action)
            # classify the outcome (see counters above)
            if action == env.N_POSES:
                n_forced_skip += 1
            elif abs(reward - 10.0) < 1e-6:
                n_success += 1
            elif abs(reward + 0.1) < 1e-6:
                n_planfail += 1
            elif abs(reward + 1.0) < 1e-6:
                n_infeasible += 1
            elif abs(reward + 10.0) < 1e-6:
                n_collision += 1
            else:
                n_other += 1
            if term or trunc:
                break

        cleared = sum(1 for o in env.oranges if o["picked"])
        cleared_counts.append(cleared)
        # defer-and-return: fruit deferred at some point AND ultimately picked
        defer_return_total += sum(1 for o in env.oranges
                                  if o["picked"] and o.get("was_deferred", False))
        picked_total += cleared
        # front-180 (robot-facing, accessible side) vs whole tree
        front_total += sum(1 for o in env.oranges if o.get("is_front", True))
        front_cleared += sum(1 for o in env.oranges
                             if o.get("is_front", True) and o["picked"])
        ep_rate = cleared / n_oranges_this_ep
        
        # reachable-clearance: of the fruit the policy actually had a shot at
        # (>=1 legal pose when targeted), how many were picked
        n_reach = sum(1 for o in env.oranges if o["reachable_from_home"])
        cleared_reach = sum(1 for o in env.oranges
                            if o["picked"] and o["reachable_from_home"])
        reach_counts.append(n_reach)
        cleared_reach_counts.append(cleared_reach)
        # picked although the census said unreachable = census FALSE NEGATIVES (e.g. a
        # spurious seeded-IK failure at reset). In the hierarchical env such fruit are
        # never selectable, so this measures fruit the high level would lose.
        census_missed.append(sum(1 for o in env.oranges
                                 if o["picked"] and not o["reachable_from_home"]))
        census_rescued.append(getattr(env, "_census_rescued", 0))
        ep_reach_rate = (cleared_reach / n_reach) if n_reach else 0.0
        print(f'  steps taken      : {step + 1}')
        print(f'  oranges cleared  : {cleared}/{n_oranges_this_ep} overall '
              f'({100 * ep_rate:.0f}%)  |  reachable {cleared_reach}/{n_reach} '
              f'({100 * ep_reach_rate:.0f}%)')
        print()

    # ── aggregate CLUSTER CLEARANCE RATE (the headline harvest metric) ──
    total_oranges = sum(orange_counts)
    total_cleared = sum(cleared_counts)
    overall_rate = (total_cleared / total_oranges) if total_oranges else 0.0
    # mean of per-episode clearance rates, over episodes that actually HAD oranges
    ep_rates = [c / o for c, o in zip(cleared_counts, orange_counts) if o > 0]
    mean_ep_rate = float(np.mean(ep_rates)) if ep_rates else 0.0
    n_with_oranges = sum(1 for o in orange_counts if o > 0)
    fully = sum(1 for c, o in zip(cleared_counts, orange_counts) if o > 0 and c == o)

    total_reach = sum(reach_counts)
    total_cleared_reach = sum(cleared_reach_counts)
    overall_reach_rate = (total_cleared_reach / total_reach) if total_reach else 0.0
    # OCCLUSION LEVEL: fraction of spawned fruit reachable from HOME. Lower = more
    # occluded = more room for sequencing/defer-and-return. Target ~40-60%.
    reachable_from_home_frac = (total_reach / total_oranges) if total_oranges else 0.0
    reach_ep_rates = [cr / r for cr, r in zip(cleared_reach_counts, reach_counts) if r > 0]
    mean_reach_rate = float(np.mean(reach_ep_rates)) if reach_ep_rates else 0.0

    print('=======================================================')
    print('  CLUSTER CLEARANCE RATE')
    print(f'    OVERALL   (picked / spawned)   : {total_cleared}/{total_oranges} '
          f'= {100 * overall_rate:.0f}%   [% of the whole tree]')
    print(f'      mean per-episode             : {100 * mean_ep_rate:.0f}%')
    print(f'    REACHABLE (picked / reachable) : {total_cleared_reach}/{total_reach} '
          f'= {100 * overall_reach_rate:.0f}%   [% of gettable fruit -- policy metric]')
    print(f'      mean per-episode             : {100 * mean_reach_rate:.0f}%')
    print(f'    episodes fully cleared         : {fully}/{n_with_oranges}')
    front_rate = (front_cleared / front_total) if front_total else 0.0
    print(f'    FRONT-180 (accessible, robot-facing): {front_cleared}/{front_total} '
          f'= {100 * front_rate:.0f}%   [the REAL accessible-side metric]')
    print(f'    REACHABLE SHARE (census)       : {total_reach}/{total_oranges} '
          f'= {100 * reachable_from_home_frac:.0f}%   [workspace+IK+wood-clear; the '
          f'per-reachable denominator; offline prediction ~50%]')
    print(f'    census false negatives         : {sum(census_missed)} picked fruit the '
          f'census called unreachable   [should be ~0]')
    print(f'    two-seed census rescues        : {sum(census_rescued)} approaches solved only '
          f'from the deposit seed   [what the 2nd seed recovered]')
    dr_rate = (defer_return_total / picked_total) if picked_total else 0.0
    print(f'    DEFER-AND-RETURN (deferred->picked): {defer_return_total}/{picked_total} '
          f'= {100 * dr_rate:.0f}% of picked fruit   [the REAL foresight metric]')
    print('=======================================================')
    print(f'Orange counts across episodes : {orange_counts}')
    print(f'Oranges cleared per episode   : {cleared_counts}')
    print(f'Primary-branch counts         : {primary_counts}')
    print(f'  (counts should show real variation episode to episode)')

    # ── PICK-OUTCOME BREAKDOWN: mask gap vs reachability gap ──────────
    n_attempts = n_success + n_planfail + n_infeasible + n_collision + n_other
    total_steps = n_attempts + n_forced_skip
    fh = np.array(feasible_hist) if feasible_hist else np.array([0])
    print('=======================================================')
    print('  PICK-OUTCOME BREAKDOWN  (masked-random, no learning)')
    print(f'    total steps                 : {total_steps}')
    print(f'    forced skips (0 feasible)   : {n_forced_skip} '
          f'({100 * n_forced_skip / max(total_steps, 1):.0f}% of steps)')
    print(f'    pose attempts               : {n_attempts}')
    if n_attempts:
        print(f'      success      (+10)        : {n_success:4d}  '
              f'({100 * n_success / n_attempts:.0f}% of attempts)  <-- true masked-in reliability')
        print(f'      plan-fail    (-0.1)       : {n_planfail:4d}  '
              f'({100 * n_planfail / n_attempts:.0f}%)  <-- IK exists but MoveIt could not plan')
        print(f'      infeasible   (-1.0)       : {n_infeasible:4d}  '
              f'({100 * n_infeasible / n_attempts:.0f}%)  <-- failed the cheap geometric re-check')
        print(f'      collision    (-10)        : {n_collision:4d}  '
              f'({100 * n_collision / n_attempts:.0f}%)')
        if n_other:
            print(f'      other                     : {n_other:4d}')
    print(f'    feasible poses/step         : mean {fh.mean():.1f}, '
          f'min {int(fh.min())}, max {int(fh.max())}  (of {env.N_POSES})')
    print(f'    steps with 0 feasible poses : {int(np.sum(fh == 0))}/{len(fh)} '
          f'({100 * np.mean(fh == 0):.0f}%)  <-- reachability gap')
    print('=======================================================')
    print('  READ: high success% + low forced-skip -> picking is reliable, '
          'problem was the learner.')
    print('        low success% (esp. many plan-fails) -> MASK GAP: IK-feasible '
          '!= plannable.')
    print('        many forced skips / 0-feasible steps -> REACHABILITY GAP: '
          'fruit truly unreachable.')
    print('=======================================================')

    env.close()
    rclpy.shutdown()
    print('\nSanity done. Check the numbers above, AND visually inspect a '
          'reset in Gazebo directly -- confirm fruit sits at feeder-branch '
          'tips (not floating), trunk starts near/below robot base level, '
          'and primary branches look thicker than feeder branches.')


if __name__ == '__main__':
    main()
