#!/usr/bin/env python3
"""
cluster_full_tree_vis_env.py   [DRAFT FOR REVIEW -- not wired into any runner yet]

PARTIAL-OBSERVABILITY / ACTIVE-PERCEPTION high-level env: the setting where learned
sequencing can structurally BEAT the heuristics (which the fully-observable env could
not -- there, order is ~invariant and lam0.5 ties/wins; see thesis_plan memory).

WHY THIS CAN BREAK THE TIE
The base hierarchical env is FULLY OBSERVABLE: every fruit's position + feasibility is
known at t=0, so nearest / lambda have all the info a sequencer could use, and every
fruit is reachable regardless of order -> order-invariant -> tie. This env removes that
by gating fruit behind VISIBILITY and making actions REVEAL new fruit, so WHERE you go
determines WHAT you discover, and (under a binding budget) revealing SOONER clears MORE.

TWO CAMERAS -> TWO REVEAL SOURCES (models the user's real rig)
  - GLOBAL cam (fixed, aligned with the robot y-axis, a few cm in front): identifies the
    INITIAL targets. A fruit is SEEN at reset iff it has clear line-of-sight from C_GLOBAL
    (no closer live fruit on the ray). REVEAL-ON-PICK: removing an occluder re-exposes the
    fruit behind it from C_GLOBAL.
  - WRIST cam (moves with the EE): "fills the gaps". REVEAL-ON-APPROACH: committing to a
    target brings the wrist near it, resolving UNSEEN fruit within WRIST_REVEAL_RADIUS of
    the target. THIS is the active-perception core -- a heuristic cannot plan to go
    somewhere in order to see more, because it only ranks fruit it ALREADY sees.

THREE FRUIT STATES
  UNSEEN  -> not selectable, no position in obs; only contributes a COARSE per-sector
             count (the global cam sees an occluded "blob", not individuals).
  SEEN    -> full per-slot obs + selectable (masked in as normal).
  resolved-> picked, or abandoned by the inherited DEFER_CAP.

WHY HEURISTICS STRUCTURALLY FAIL HERE
nearest / lambda choose over np.where(action_masks())[0], which now excludes UNSEEN fruit,
and they never read the sector hints -> they are blind to unrevealed fruit and cannot
reason about reveals. The learned policy sees the sector hints and can learn, via the
DISCOUNTED RETURN (more picks within budget), to route toward dense unseen sectors /
keystone occluders -- even though every pick yields the same immediate +PICK_REWARD.

DISCIPLINE: reward is UNCHANGED (+PICK_REWARD/pick, inherited). No explicit reveal bonus
-- paying for reveals would just hand-code the heuristic (circular). Add shaping only as a
fallback if learning is too slow.

KNOBS (tune via a sanity run -- see RISKS):
  C_GLOBAL, GLOBAL_OCCLUDER_RADIUS -> initial SEEN fraction (target ~1/3-1/2).
  WRIST_REVEAL_RADIUS              -> reveals per approach (target incremental, 1-3).
  N_SECTORS                        -> granularity of the coarse hint.
RISKS: too few seen at reset -> degenerate; reveals too generous (one pick reveals all) ->
collapses back to full-observability + tie; budget too large -> heuristics eventually
reveal everything too -> tie returns. The budget (OPTION_BUDGET/HL_MAX_STEPS) MUST bind.

NOTE: this is an OBS/ACTION change only -- the botanical tree geometry is untouched (does
not violate the "don't cheat the tree structure" constraint). Obs dim changes, so a
sequencer trained here must be trained FRESH (not loaded from the full-obs models).
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import numpy as np
import gymnasium as gym

from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv


class ClusterFullTreeVisEnv(ClusterFullTreeHierEnv):

    # ── camera / visibility knobs (tune via sanity; see module docstring) ──
    # Robot base ~origin, tree in +y, front = smaller y. Global cam sits a few cm in
    # front of the base, aligned with the y-axis, at mid-canopy height, looking +y.
    C_GLOBAL = np.array([0.0, 0.10, 0.55], dtype=np.float32)
    # A live fruit j occludes the ray C_GLOBAL->fruit_i if it is CLOSER to the camera
    # than i and within this perpendicular distance of the ray. Inflated past the bare
    # ORANGE_RADIUS (0.04) so initial occlusion is non-trivial (fewer fruit start SEEN).
    GLOBAL_OCCLUDER_RADIUS = 0.06
    # Wrist cam resolves unseen fruit within this radius of the approached target.
    WRIST_REVEAL_RADIUS = 0.13
    # Azimuthal sectors (around the trunk base, in the x-y plane) for the coarse hint.
    N_SECTORS = 4

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # per-slot block (inherited) + N_SECTORS coarse unseen-count features
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.N_MAX_FRUIT * self.HL_FEATURES + self.N_SECTORS,),
            dtype=np.float32)
        self._revealed_total = 0        # fruit revealed this episode (both cameras)
        self._wrist_revealed_total = 0  # fruit the global cam missed, found by the wrist

    # ── lifecycle ────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        # super().reset spawns the tree and returns an obs BEFORE visibility exists;
        # _get_observation treats missing "seen" as unseen (all-zero slots), so that
        # intermediate obs is harmless -- we set visibility and rebuild obs below.
        _obs, info = super().reset(seed=seed, options=options)
        self._init_visibility()
        self._revealed_total = 0
        self._wrist_revealed_total = 0
        return self._get_observation(), info

    def _init_visibility(self):
        """Global cam identifies the initial targets: a fruit is SEEN iff its ray from
        C_GLOBAL is clear of closer live fruit. Everything else starts UNSEEN."""
        for i, o in enumerate(self.oranges):
            o["seen"] = (not o["picked"]) and self._global_los_clear(i)

    # ── visibility geometry (cheap -- no IK, no rendering) ──
    def _global_los_clear(self, i):
        """Line-of-sight from the fixed global camera to fruit i is clear iff no OTHER
        live (un-picked) fruit sits between the camera and i, near the ray."""
        pi = np.asarray(self.oranges[i]["pos"], dtype=np.float32)
        di = float(np.linalg.norm(pi - self.C_GLOBAL))
        for j, o in enumerate(self.oranges):
            if j == i or o["picked"]:
                continue
            pj = np.asarray(o["pos"], dtype=np.float32)
            if float(np.linalg.norm(pj - self.C_GLOBAL)) >= di:
                continue   # j is behind i (farther from cam) -> can't occlude it
            if self._seg_point_dist(self.C_GLOBAL, pi, pj) < self.GLOBAL_OCCLUDER_RADIUS:
                return False
        return True

    def _wrist_reveal(self, target_pos):
        """REVEAL-ON-APPROACH: the wrist cam resolves any UNSEEN live fruit within
        WRIST_REVEAL_RADIUS of the target being approached. Returns #revealed."""
        tp = np.asarray(target_pos, dtype=np.float32)
        n = 0
        for o in self.oranges:
            if o["picked"] or o.get("seen"):
                continue
            if float(np.linalg.norm(np.asarray(o["pos"], dtype=np.float32) - tp)) \
                    < self.WRIST_REVEAL_RADIUS:
                o["seen"] = True
                n += 1
        return n

    def _global_reveal(self):
        """REVEAL-ON-PICK: after a fruit is removed, re-test global LOS for the still
        UNSEEN live fruit; flip the newly-exposed ones to SEEN. Returns #revealed."""
        n = 0
        for i, o in enumerate(self.oranges):
            if o["picked"] or o.get("seen"):
                continue
            if self._global_los_clear(i):
                o["seen"] = True
                n += 1
        return n

    # ── coarse sector hint (what the global cam knows about unseen "blobs") ──
    def _sector_of(self, pos):
        """Azimuthal bin (around the trunk base, x-y plane) of a fruit position."""
        base = self.trunk["base"] if self.trunk is not None else np.zeros(3)
        ang = np.arctan2(float(pos[0] - base[0]), float(pos[1] - base[1]))  # [-pi, pi]
        k = int((ang + np.pi) / (2.0 * np.pi) * self.N_SECTORS)
        return min(max(k, 0), self.N_SECTORS - 1)

    def _sector_unseen_counts(self):
        """Per-sector count of UNSEEN live fruit, normalised by N_MAX_FRUIT. This is the
        ONLY signal the policy gets about unrevealed fruit -- a coarse 'density behind
        here', not positions. Heuristics never read it."""
        counts = np.zeros(self.N_SECTORS, dtype=np.float32)
        for o in self.oranges:
            if o["picked"] or o.get("seen"):
                continue
            counts[self._sector_of(o["pos"])] += 1.0
        return counts / float(self.N_MAX_FRUIT)

    # ── HIGH-LEVEL observation: seen fruit get full slots; unseen slots zeroed;
    #    coarse per-sector unseen counts appended ──
    def _get_observation(self):
        block = super()._get_observation().reshape(self.N_MAX_FRUIT, self.HL_FEATURES)
        for i, o in enumerate(self.oranges[:self.N_MAX_FRUIT]):
            if not o.get("seen"):
                block[i, :] = 0.0   # UNSEEN -> no position / features exposed
        return np.concatenate([block.reshape(-1), self._sector_unseen_counts()])

    # ── HIGH-LEVEL action mask: additionally require the fruit be SEEN ──
    def action_masks(self):
        mask = super().action_masks()
        for i, o in enumerate(self.oranges[:self.N_MAX_FRUIT]):
            if not o.get("seen"):
                mask[i] = False
        return mask

    # ── HIGH-LEVEL step: wrist-reveal on approach, global-reveal on pick ──
    def step(self, action):
        idx = int(action)
        # REVEAL-ON-APPROACH: committing to a seen target brings the wrist near it.
        wr = 0
        if (idx < len(self.oranges) and self.oranges[idx].get("seen")
                and not self.oranges[idx]["picked"] and not self.oranges[idx]["resolved"]):
            wr = self._wrist_reveal(self.oranges[idx]["pos"])

        picked_before = sum(1 for o in self.oranges if o["picked"])
        obs, reward, terminated, truncated, info = super().step(action)

        # REVEAL-ON-PICK: a removed fruit may unblock others from the global cam.
        gr = 0
        if sum(1 for o in self.oranges if o["picked"]) > picked_before:
            gr = self._global_reveal()

        self._wrist_revealed_total += wr
        self._revealed_total += wr + gr
        # Rebuild obs so fruit revealed THIS step are visible to the next decision, and
        # re-evaluate termination (reveals may have added selectable fruit after super()
        # computed terminated on the pre-reveal mask).
        obs = self._get_observation()
        terminated = not np.any(self.action_masks())
        info = {**info, "wrist_revealed": wr, "global_revealed": gr,
                "revealed_total": self._revealed_total,
                "wrist_revealed_total": self._wrist_revealed_total}
        return obs, reward, terminated, truncated, info
