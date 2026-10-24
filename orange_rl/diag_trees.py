#!/usr/bin/env python3
"""
diag_trees.py -- replay nearest-first on chosen trees and print each tree's health counters
(retreat, carry recovery, failed carries, failed plans by MoveIt code) and picks (2026-10-24).
For diagnosing a specific tree, e.g. the demonstration tree 50106 where the arm got stuck.
Needs Gazebo + MoveIt (run under scripts/supervise.sh). Writes nothing.

    python3 diag_trees.py 50106 50097
"""
import sys

import rclpy

from orange_rl.run_hier_experiments import make_env, load_low_level, LOW_LEVEL_CKPT, _nearest_first


def main():
    seeds = [int(v) for v in sys.argv[1:]] or [50106]
    if not rclpy.ok():
        rclpy.init()
    env = make_env(0, load_low_level(LOW_LEVEL_CKPT))
    u = env.unwrapped
    for s in seeds:
        st0 = dict(getattr(u, "spawn_stats", {}))
        env.reset(seed=s)
        n = picks = 0
        outcomes = []
        while True:
            mask = u.action_masks()
            if not mask.any():
                break
            _o, r, term, trunc, info = env.step(_nearest_first(env, mask))
            n += 1
            picks += int(info.get("outcome") == "picked")
            outcomes.append(info.get("outcome", "?"))
            if term or trunc:
                break
        st1 = dict(getattr(u, "spawn_stats", {}))
        d = {k: st1.get(k, 0) - st0.get(k, 0) for k in st1 if st1.get(k, 0) != st0.get(k, 0)}
        print(f"[diag] tree {s}: {n} decisions, {picks} picks, outcomes {outcomes}\n       health {d}", flush=True)
    env.close()


if __name__ == '__main__':
    main()
