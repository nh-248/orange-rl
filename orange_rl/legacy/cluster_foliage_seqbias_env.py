#!/usr/bin/env python3
"""
cluster_foliage_seqbias_env.py

Phase 2a: occlusion-aware target SEQUENCING, as a hand-weighted heuristic
bias on top of the existing nearest-first rule -- NOT a learned decision
yet (that's Phase 2b, a small separate selector network). This script
exists to cheaply test whether biasing "which fruit next" toward less-
occluded fruit changes anything about clearance rate / gamma-sensitivity,
before committing to a second network.

WHY A SUBCLASS, NOT A COPY:
Only ONE method needs to change -- _select_next_target(). It's called
from both reset() and step() (via _advance_after_resolved()), both
inherited unchanged from ClusterFoliageEnv / ClusterOrangeApproachEnv.
Python method dispatch means overriding it here is enough; nothing else
needs to be touched or duplicated. cluster_foliage_env.py, the obstacle
env, and the base env are all left completely untouched.

WHY THIS COSTS ZERO EXTRA IK CALLS:
The occlusion proxy used here is the geometric distance from a candidate
fruit's position to the nearest branch's central axis segment -- pure
geometry, reusing _seg_point_dist(), the exact same helper
_physically_clear() already uses when placing branches. No new
/compute_ik calls are introduced. This is deliberate: it lets us test
the occlusion-biased-sequencing HYPOTHESIS cheaply, before paying the
real IK-sweep-per-candidate-fruit cost that a true feasibility-based
occlusion grade (Phase 2b) would require.

SCORING:
  score(fruit_i) = distance(tool0, fruit_i) - LAMBDA * nearest_branch_dist(fruit_i)

  - distance term: same as the original nearest-first rule (lower = closer = better)
  - nearest_branch_dist: LARGER when fruit_i is further from any branch (more open)
  - subtracting LAMBDA * branch_dist means a more OPEN fruit gets a lower
    (better) score, biasing selection toward it -- but only proportionally
    to LAMBDA, so LAMBDA trades off "go to the nearest fruit" against
    "go to the least-occluded fruit."
  - LAMBDA = 0.0 reduces EXACTLY to the parent class's nearest-first
    behaviour. This is intentional: it gives a free sanity-check cell
    (LAMBDA=0 here should reproduce your existing foliage results almost
    exactly) and makes LAMBDA sweepable as a clean single ablation axis
    from a known, already-validated starting point.

USAGE:
    from orange_rl.legacy.cluster_foliage_seqbias_env import ClusterFoliageSeqBiasEnv
    env = ClusterFoliageSeqBiasEnv(occlusion_lambda=0.05)   # tune LAMBDA per sweep

Everything else (observation space, action space, reward, masking,
corridor checks, abandonment) is inherited unchanged from
ClusterFoliageEnv, so results at LAMBDA=0 should be directly comparable
to your existing masked/foliage results.
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import numpy as np

from orange_rl.cluster_foliage_env import ClusterFoliageEnv


class ClusterFoliageSeqBiasEnv(ClusterFoliageEnv):

    def __init__(self, n_oranges=5, cluster_radius=0.12, use_ik_mask=True,
                 with_foliage=True, n_branches=None, occlusion_lambda=0.0):
        super().__init__(n_oranges=n_oranges, cluster_radius=cluster_radius,
                          use_ik_mask=use_ik_mask, with_foliage=with_foliage,
                          n_branches=n_branches)
        # LAMBDA = 0.0 -> identical behaviour to ClusterFoliageEnv (pure
        # nearest-first). Increase to bias sequencing toward less-occluded
        # fruit. This is the single knob Phase 2a sweeps.
        self.LAMBDA = float(occlusion_lambda)

    # ── cheap, IK-free occlusion proxy ──────────────────────────
    def _nearest_branch_dist(self, pos):
        """Distance from `pos` to the nearest branch's central axis
        segment. No IK calls -- pure geometry, reusing the same
        segment-distance helper _physically_clear() already uses when
        validating branch placement. Smaller value = more occluded
        (fruit sits closer to a branch); np.inf if no branches exist
        (e.g. with_foliage=False), which makes the occlusion term a
        no-op in that case."""
        if not self.branches:
            return np.inf
        half = self.BRANCH_LENGTH / 2.0
        dists = []
        for b in self.branches:
            p0 = b["pos"] - b["axis"] * half
            p1 = b["pos"] + b["axis"] * half
            dists.append(self._seg_point_dist(p0, p1, pos))
        return float(min(dists))

    # ── overridden: nearest-first + occlusion bias ──────────────
    def _select_next_target(self):
        """Overrides the parent's pure nearest-by-distance rule with a
        weighted score: distance to the fruit, minus LAMBDA times the
        fruit's distance from the nearest branch. LAMBDA=0.0 reduces
        exactly to the parent's behaviour (see class docstring)."""
        # TEMPORAL-SKIP FILTERING (must match the base ClusterOrangeApproachEnv
        # rule -- previously MISSING here, which silently disabled the temporary
        # skip and let the agent re-select a just-skipped fruit forever). 'live'
        # = not permanently resolved; 'fresh' additionally excludes fruit
        # deferred at the CURRENT scene version -- those revive only after a pick
        # advances _scene_version.
        live = [i for i, o in enumerate(self.oranges) if not o["resolved"]]
        fresh = [i for i in live
                 if self.oranges[i].get("deferred_at") is None
                 or self.oranges[i].get("deferred_at") < self._scene_version]
        candidates = fresh
        if not candidates:
            self.target_idx = None
            return

        self._spin_once()  # keep TF as fresh as practical, same as parent
        tool0_pos = self._get_tool0_position()

        scores = []
        for i in candidates:
            pos = self.oranges[i]["pos"]
            dist = np.linalg.norm(pos - tool0_pos)
            branch_dist = self._nearest_branch_dist(pos)
            # np.inf * 0.0 = nan, so guard the no-branch / LAMBDA=0 case
            occlusion_term = 0.0 if (self.LAMBDA == 0.0 or not np.isfinite(branch_dist)) \
                else self.LAMBDA * branch_dist
            scores.append(dist - occlusion_term)

        self.target_idx = candidates[int(np.argmin(scores))]
        self.orange_position = self.oranges[self.target_idx]["pos"].astype(np.float32)
        # being retried now -> clear its stale defer stamp (matches base env)
        self.oranges[self.target_idx]["deferred_at"] = None
        if self.use_ik_mask:
            self._cached_ik_mask = self._compute_ik_feasibility_mask()
