#!/usr/bin/env python3
"""
measure_tau.py

Measure the OPTION-DURATION distribution (tau) on the current hier env, to decide
whether the gamma^tau SMDP correction is worth implementing. Runs the hierarchical
env with the NEAREST-FIRST chooser (no trained sequencer needed -- the saved models
are obs-incompatible after the sight upgrade) and reports tau stats from info["tau"].

  - tau ~ constant (e.g. always 1-2)  -> gamma^tau ~= flat gamma, SKIP it.
  - tau varies a lot (e.g. 1-8)        -> gamma^tau matters, IMPLEMENT it.

Run (Gazebo + MoveIt up):
  python3 measure_tau.py
"""
import numpy as np
import rclpy

from orange_rl.run_hier_experiments import (
    make_env, load_low_level, _nearest_first, LOW_LEVEL_CKPT,
)

N_EPISODES = 8
EVAL_SEED_BASE = 9000


def main():
    if not rclpy.ok():
        rclpy.init()
    ll = load_low_level(LOW_LEVEL_CKPT)
    env = make_env(0, ll)
    u = env.unwrapped

    taus = []
    for ep in range(N_EPISODES):
        obs, _ = env.reset(seed=EVAL_SEED_BASE + ep)
        done = False
        while not done:
            mask = u.action_masks()
            if not np.any(mask):
                break
            a = _nearest_first(env, mask)
            obs, _r, term, trunc, info = env.step(a)
            taus.append(info.get("tau", 1))
            done = term or trunc
    env.close()

    taus = np.array(taus) if taus else np.array([1])
    print("\n==================== TAU (option duration) ====================")
    print(f"  options measured : {len(taus)}")
    print(f"  mean +/- std     : {taus.mean():.2f} +/- {taus.std():.2f}")
    print(f"  min / max        : {int(taus.min())} / {int(taus.max())}")
    # histogram
    vals, counts = np.unique(taus, return_counts=True)
    print("  histogram (tau: count):")
    for v, c in zip(vals, counts):
        print(f"     {int(v):2d}: {'#' * c} ({c})")
    print("===============================================================")
    spread = taus.max() - taus.min()
    if spread <= 1:
        print("  VERDICT: tau ~ constant -> gamma^tau ~= flat gamma. SKIP the SMDP code.")
    else:
        print("  VERDICT: tau VARIES -> gamma^tau matters. Worth implementing the SMDP")
        print("           correction (per-option gamma**tau bootstrap).")


if __name__ == '__main__':
    main()
