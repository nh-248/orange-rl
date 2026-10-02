#!/usr/bin/env python3
"""
cluster_full_tree_seqbias_env.py

Occlusion-aware target SEQUENCING for the FULL-TREE env, as a hand-weighted
heuristic bias on top of nearest-first. This is the full-tree counterpart of
cluster_foliage_seqbias_env.py, and Phase 2a for the tree: a CHEAP heuristic
test of "does biasing which-fruit-next toward less-occluded fruit change
clearance / gamma-sensitivity", BEFORE committing to the learned sequencer
(the hierarchical-DQN layer 1, Phase 2b).

WHY A SUBCLASS, NOT A COPY:
Only _select_next_target() changes. It is inherited unchanged (from
ClusterOrangeApproachEnv) by ClusterFullTreeEnv, and is called from both
reset() and step() (via _advance_after_resolved()). Python dispatch means
overriding it here is sufficient; the base full-tree env is left untouched.

WHY THE OCCLUSION PROXY DIFFERS FROM THE FOLIAGE VERSION:
The foliage seqbias env measures distance to self.branches. In the FULL tree,
self.branches are the FEEDERS, and every orange hangs at its own feeder tip --
so "distance to nearest feeder" is ~identical for all fruit and would NOT
discriminate between them (the bias would do nothing). Here the proxy instead
measures distance to the STRUCTURAL occluders that genuinely vary per fruit:
the TRUNK and the PRIMARY (scaffold) branches. A fruit buried among the
scaffold scores as occluded; one on a feeder reaching out into the open scores
as clear. Still pure geometry (reuses the inherited _seg_point_dist helper),
zero extra /compute_ik calls -- deliberately cheap, exactly like the foliage
version. (To make it richer later, extend _nearest_woody_dist to also fold in
the OTHER un-picked oranges; the fruit's own feeder should stay excluded.)

SCORING (identical FORM to the foliage version):
    score(fruit_i) = distance(tool0, fruit_i) - LAMBDA * nearest_woody_dist(fruit_i)

  - distance term: nearest-first (lower = closer = better)
  - nearest_woody_dist: LARGER when the fruit is further from trunk/primaries
    (more open); subtracting LAMBDA * it makes a more OPEN fruit score lower
    (better), biasing selection toward it -- proportional to LAMBDA.
  - LAMBDA = 0.0 reduces EXACTLY to the base full-tree nearest-first rule: a
    free sanity-check cell and a clean single-axis ablation from a known start.

USAGE:
    from orange_rl.cluster_full_tree_seqbias_env import ClusterFullTreeSeqBiasEnv
    env = ClusterFullTreeSeqBiasEnv(occlusion_lambda=0.05)   # sweep LAMBDA
"""
import numpy as np

from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv


class ClusterFullTreeSeqBiasEnv(ClusterFullTreeEnv):

    def __init__(self, n_oranges=5, cluster_radius=0.12, use_ik_mask=True,
                 with_foliage=True, occlusion_lambda=0.0):
        super().__init__(n_oranges=n_oranges, cluster_radius=cluster_radius,
                          use_ik_mask=use_ik_mask, with_foliage=with_foliage)
        # LAMBDA = 0.0 -> identical behaviour to ClusterFullTreeEnv (pure
        # nearest-first). Increase to bias sequencing toward less-occluded
        # fruit. This is the single knob Phase 2a sweeps.
        self.LAMBDA = float(occlusion_lambda)

    # ── cheap, IK-free occlusion proxy: distance to trunk + primaries ──
    def _nearest_woody_dist(self, pos):
        """Distance from `pos` to the nearest STRUCTURAL occluder -- the trunk
        axis or any primary-branch axis segment. Feeders are EXCLUDED on
        purpose (every fruit hangs at its own feeder tip, so feeder distance
        does not discriminate). Returns np.inf when no structure is present,
        which makes the occlusion term a no-op."""
        dists = []
        if self.trunk is not None:
            dists.append(self._seg_point_dist(
                self.trunk["base"], self.trunk["top"], pos))
        for pb in self.primary_branches:
            half = pb["length"] / 2.0
            p0 = pb["pos"] - pb["axis"] * half
            p1 = pb["pos"] + pb["axis"] * half
            dists.append(self._seg_point_dist(p0, p1, pos))
        return float(min(dists)) if dists else np.inf

    # ── overridden: nearest-first + occlusion bias ──────────────
    def _select_next_target(self):
        """Overrides the base pure nearest-by-distance rule with a weighted
        score: distance to the fruit, minus LAMBDA times the fruit's distance
        from the nearest trunk/primary. LAMBDA=0.0 reduces exactly to the base
        behaviour (see class docstring)."""
        # TEMPORAL-SKIP FILTERING (must match the base ClusterOrangeApproachEnv
        # rule -- previously MISSING here, which silently disabled the temporary
        # skip during training and let the agent re-select a just-skipped fruit
        # forever). 'live' = not permanently resolved; 'fresh' additionally
        # excludes fruit deferred at the CURRENT scene version -- those revive
        # only after a pick advances _scene_version.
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
            woody = self._nearest_woody_dist(pos)
            # np.inf * 0.0 = nan, so guard the no-structure / LAMBDA=0 case
            occlusion_term = 0.0 if (self.LAMBDA == 0.0 or not np.isfinite(woody)) \
                else self.LAMBDA * woody
            scores.append(dist - occlusion_term)

        self.target_idx = candidates[int(np.argmin(scores))]
        self.orange_position = self.oranges[self.target_idx]["pos"].astype(np.float32)
        # being retried now -> clear its stale defer stamp (matches base env)
        self.oranges[self.target_idx]["deferred_at"] = None
        if self.use_ik_mask:
            self._cached_ik_mask = self._compute_ik_feasibility_mask()
