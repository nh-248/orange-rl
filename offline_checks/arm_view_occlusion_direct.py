#!/usr/bin/env python3
"""How much of the global camera's view the arm blocks after a fruit-to-fruit pick, and how
that changes on the way back (ledger R45, 2026-11-04). Geometry only, no simulator.

Postures: the arm's joint angles after every successful pick in the direct nearest-first
demonstrations (demos_nearest_v8d.npz, HL obs global block = joints at 283:289) and where
each approach started. Fruit: 25 offline-sampled trees (sample_tree_distribution.make_env).
Hidden = fruit > 50% visible without the arm and <= 50% with it (vision_model.GlobalCamera,
arm = vision_model.ur5e_skeleton, radius 0.07). Paths are straight lines in joint space
(an approximation of the planned paths). First run (R45) used the old skeleton with the upper
arm 13.8 cm off; since the fix (review item b) the skeleton follows the real tubes (R49)."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl/offline_checks')
import numpy as np
from orange_rl import vision_model as vm
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as C
from sample_tree_distribution import make_env

d = np.load('/home/eue/agri_ws/experiment_results/demos_nearest_v8d.npz')
park, cam = np.array(C.DEPOSIT_JOINTS, float), vm.GlobalCamera()
picked = d['rew'] > 0
q_end = d['next_obs'][picked, 283:289].astype(float)
q_start = d['obs'][picked, 283:289].astype(float)
print('post-pick states: %d; approaches that started at park: %.0f%%'
      % (len(q_end), 100 * (np.max(np.abs(q_start - park), 1) < 0.05).mean()))
trees = []
for s in range(60):
    e = make_env(s); e._spawn_cluster(); g = vm.tree_geometry(e)
    if len(g['fruit']):
        trees.append((g, e.ORANGE_RADIUS, cam.visibility(g['fruit'], e.ORANGE_RADIUS, wood=g['wood'])[1]))
trees = trees[:25]


def hidden(q):
    sk, h, v = vm.ur5e_skeleton(q), 0, 0
    for g, r, base in trees:
        _, b = cam.visibility(g['fruit'], r, wood=g['wood'], arm=sk, arm_radius=0.07)
        vis = base > 0.5
        v += vis.sum(); h += (vis & (b <= 0.5)).sum()
    return h / max(v, 1)


idx = np.random.default_rng(0).choice(len(q_end), min(120, len(q_end)), replace=False)
print('arm at park: %.1f%% hidden' % (100 * hidden(park)))
for label, ref in (('back along the approach (retrace)', q_start), ('toward park', None)):
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        vals = [hidden(q_end[i] + f * ((ref[i] if ref is not None else park) - q_end[i])) for i in idx]
        print('%-34s f=%.2f: mean %.1f%%, 75th pct %.1f%%, max %.1f%%'
              % (label, f, 100 * np.mean(vals), 100 * np.percentile(vals, 75), 100 * np.max(vals)))
