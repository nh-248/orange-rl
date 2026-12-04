#!/usr/bin/env python3
"""
cluster_full_tree_perception_env.py -- the hierarchical harvesting env under PARTIAL
KNOWLEDGE from a fixed global camera (stage 1 of the vision framework, 2026-10-13).

Everything the system decides with comes from the geometric sensor model
(vision_model.py): foliage -> visible share of each fruit -> detection (decided once per
view) -> reported position with error. Replaces the old draft cluster_full_tree_vis_env.py,
which leaked ground truth.

WHAT IS TRUE vs WHAT IS KNOWN
  o["true_pos"]  where the fruit really is. Used ONLY by the simulator side: Gazebo, the
                 sensor model, the grasp/contact outcome, and the scoring.
  o["pos"]       where the system BELIEVES a detected fruit is (reported position). All
                 inherited decision code -- accessibility, blockers, masks, candidate
                 poses, the low level's observation, the planning scene -- reads this.
  o["unknown"]   True until the camera has detected the fruit. Unknown fruit are not
                 selectable, not in any observation, not obstacles for the planner.

SEQUENCE
  reset: tree + census on the truth (for scoring) -> foliage and detector for this tree ->
         first look from the home pose -> planning scene rebuilt from what was detected.
  step:  one option as in the hierarchical env -> another look (after a pick the arm is
         parked at the basket, out of the camera's way) -> newly detected fruit join the
         fruit map and the planning scene; the mask and observation are refreshed.
         FRUIT TO FRUIT (TOPOLOGY "direct"): after a pick the arm stays in the canopy, so that
         look is partly blocked by the arm. If nothing is selectable after it, the arm moves
         to the park pose (time charged, as the escape after a failed attempt) and looks once
         more before the episode can end -- what a real robot would do before giving up on a
         tree (FINAL_LOOK_FROM_PARK, 2026-11-04 review). Basket is unchanged.

OUTCOMES THAT ONLY EXIST HERE
  contact  the executed path came within reach of a fruit the planner did not know about
           -> the attempt ends as a contact (existing penalty and retry cap). A contact on
           the carry to the basket is counted but the pick stands.
           SEVERITY RULE (2026-11-04, user decisions Q17): how deep the arm's path cuts into
           the fruit decides what a contact is. depth = CONTACT_CLEARANCE - (closest distance
           arm centre-line -> fruit centre). A hanging fruit swings away up to about its STEM
           length, so:
             depth <= stem  -> BRUSH: the fruit is pushed aside, the force stays below what the
                               UR5e's flange sensor resolves (+-3.5 N precision, +-4 N accuracy),
                               so nothing stops and nothing is learned: the attempt goes on, the
                               fruit stays unknown. Counted per fruit with its depth (bruising
                               risk): percept brushes / brushed fruit, o["brushes"], o["brush_max"].
             depth >  stem  -> FIRM contact: the fruit is pinned, the force spikes, the robot
                               stops. The attempt fails (motion time charged) AND the contact is
                               felt: the fruit becomes KNOWN at its true position plus a fixed
                               touch error (TOUCH_POS_SIGMA), joins the planning scene at once and
                               becomes selectable; a later camera look refines it.
           CONTACT GEOMETRY (6-R119, user 2026-11-27 "Unify now"): the arm BEHIND the gripper (up to
           tool0) is the centre-line proxy (depth = CONTACT_CLEARANCE - distance); the GRIPPER is the box
           MoveIt attaches to tool0, placed by FK along the motion (depth = fruit radius - distance); the
           held fruit on the retreat / carry is a sphere (depth = 2 radii - centre distance). Scored on the
           stand-off move AND the straight-in, then the grasp envelope (R56). Before 6-R119 the whole
           skeleton incl. tool0 -> tip was the proxy, on the stand-off move only.
           The stem-length threshold is PROVISIONAL until the real-rig contact test (run queue
           Q21). CONTACT_RULE: "severity" (default) | "felt" (every contact is firm) | "old" (a
           contact fails the attempt, the fruit stays unknown; R34-R37 were made with "old").
           DETECTED FRUIT (Q20, user 2026-11-15, part of 6-R79): the same rule at the TRUE surface
           of fruit the planner knows only at their camera estimate; depth = only the part the
           position error causes (DETECTED_CONTACTS, _classify_detected). Firm -> the attempt
           fails; brush -> counted. Separate counters contacts_detected / brushes_detected.
  miss     the gripper went to the reported position, but that is further than GRASP_TOL
           from the fruit -> nothing grasped; the fruit is given up (a second try with the
           same estimate would miss again -- refining it is the wrist camera's job).

STAGE-1 ASSUMPTIONS (stated in docs/FOLIAGE_PROPOSAL.md)
  - Wood (trunk, scaffolds, laterals) is known to the planner. REPLACED 2026-11-27 by N11
    (HIDDEN_WOOD, revision 6-R119): the planner knows only the wood the camera has seen, as 5 cm
    segments; an unseen segment on the executed path is a FIRM contact (wood does not swing aside):
    the attempt fails and the touched segments become known. HIDDEN_WOOD = False restores stage 1.
  - Leaves block the camera, not the arm.
  - Fruit are visual-only in Gazebo here, so an unseen fruit cannot jam the simulated arm;
    contacts are detected geometrically from the executed path.
  - DECISIONS USE ONLY WHAT THE ROBOT KNOWS (2026-10-26, user decision; before: the census
    at the TRUE position fed the high level's accessibility and the "reachable" flag, a
    ground-truth leak that also contradicted the low level's live check at the detected
    position): the sequencer's per-pose IK feasibility and reachable flag are computed at
    the DETECTED position (_refresh_decision_census), when a fruit is first detected and
    whenever its estimate changes. The truth census remains for SCORING only.
  - Scoring is against the TRUE reachable fruit: fruit never detected count as not picked.
"""
import re
import time

import numpy as np

from gazebo_msgs.srv import SpawnEntity
import rclpy
try:                                    # MoveIt messages (absent in some offline checks)
    from moveit_msgs.msg import PlanningScene, CollisionObject
    from moveit_msgs.srv import GetStateValidity
    from geometry_msgs.msg import Pose
    from shape_msgs.msg import SolidPrimitive
except ImportError:                     # pragma: no cover
    PlanningScene = CollisionObject = Pose = SolidPrimitive = GetStateValidity = None

from orange_rl import vision_model as vm
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv


class _VisualOnlySpawn:
    """N11: wraps the Gazebo spawn client so that wood spawned while env._strip_collision is set
    has no <collision> element (visual only, as the fruit here). Without it the simulated arm
    would jam on a branch the planner was not told about; contacts are geometric (_wood_contact)."""

    def __init__(self, client, env):
        self._c, self._env = client, env

    def call_async(self, req):
        if getattr(self._env, "_strip_collision", False):
            req.xml = re.sub(r"<collision\b.*?</collision>", "", req.xml, flags=re.S)
        return self._c.call_async(req)

    def __getattr__(self, k):
        return getattr(self._c, k)


class ClusterFullTreePerceptionEnv(ClusterFullTreeHierEnv):

    _END_STOW_IN_STEP = False      # R52: stows after the post-option look and final look (step)
    FOLIAGE = vm.FoliageParams()        # leaf size / density (PROVISIONAL; see vision_model)
    GRASP_TOL = 0.025                   # m; reported vs true position beyond this = miss
                                        # (PROVISIONAL: measure on the real gripper)
    CONTACT_CLEARANCE = 0.05 + ClusterFullTreeHierEnv.ORANGE_RADIUS   # m; arm centre-line to
                                        # fruit centre: arm ~0.05 + fruit radius (env-v6: 0.0825;
                                        # env-v5: 0.09); same as the corridor's clearance
    ARM_VIEW_RADIUS = 0.07              # arm thickness when it blocks the camera's view
    CAMERA_IN_SCENE = True              # the camera + bracket is a MoveIt obstacle here
    FRUIT_MARGIN = 0.005                # m clearance around DETECTED fruit in MoveIt (2026-10-25,
                                        # decision rule, results ledger R29; user's value)
    CONTACT_RULE = "severity"           # Q17 (2026-11-04): brush vs firm contact, see the docstring
    TOUCH_DISCOVERY = True              # a FIRM contact also discovers the touched fruit
    FIRM_DEPTH_DEFAULT = 0.02           # m; firm-contact depth when a fruit has no stored stem length
    TOUCH_POS_SIGMA = 0.015             # m per axis (RMS ~2.6 cm): touch-localisation error of a
                                        # discovered fruit (PROVISIONAL; user's estimate +-2-3 cm)
    LL_HIDDEN_INPUT = False             # L1p (2026-11-10): the pose selector's observation gets 12 more
                                        # inputs, per pose the share of its corridor the camera cannot see
                                        # (pose_visibility.py). Only for selectors trained with it; off =
                                        # the 28-dim observation every other selector has
    FINAL_LOOK_FROM_PARK = True         # direct only: park + look again before ending (step());
                                        # park, not a retrace: a retrace leaves ~14% hidden (R45)
    # N11 (2026-11-27, revision 6-R119; user 2026-11-19: "yes, def worth fixing before camera runs"):
    # HIDDEN WOOD. The wood is cut into segments of vm.WOOD_SEG_LEN (5 cm); a segment is KNOWN once
    # a look sees at least WOOD_SEEN_FRAC of its rays (GlobalCamera.wood_visibility), or once the arm
    # touches it. Only known segments are in MoveIt's scene, in the corridor check, the decision
    # census and the woody-distance feature. An unseen segment within WOOD_ARM_CLEARANCE + its radius
    # of the arm's centre-line on an executed path is a FIRM contact. PROVISIONAL values (no rig
    # measurement): WOOD_SEEN_FRAC (deterministic, no detection draw), the arm proxy (as the fruit's).
    HIDDEN_WOOD = True
    WOOD_SEEN_FRAC = 0.5
    WOOD_ARM_CLEARANCE = 0.05           # m; arm centre-line half-thickness (as in CONTACT_CLEARANCE)
    WOOD_VISUAL_ONLY = True             # wood has no collision in Gazebo here (see _VisualOnlySpawn)
    # N12 (2026-11-27, thresholds of 2026-11-23, PROVISIONAL estimates, rule (b')): a fruit pushed by
    # depth d is BACKED if true wood is within d behind it along the push, or if a neighbouring fruit
    # is within g1 < d and that neighbour, pushed d - g1 along the centre line, reaches true wood (one
    # level). Backed contacts are always FIRM; free-hanging ones keep the stem rule. Every contact is
    # logged with its depth and gaps (percept contact_log).
    BACKED_FRUIT = True
    # R120 (user 2026-11-29: "Reverse out, then map"; the stop "where it becomes firm"): after a FIRM
    # contact on the approach (unseen wood, hidden fruit, the true surface of a detected fruit, the grasp
    # envelope) the arm stops where the contact becomes firm (the robot's own wrist force limit, below
    # the protective stop: no reset delay), is reversed along its executed path back to the attempt's
    # start, and only THEN does the touched object enter the planner's map. Before, the object entered
    # the scene with the arm against it ("start state in collision", R120). Time: the motion up to the
    # stop, then the same motion back (both at the approach's own timing). See _contact_stop.
    REVERSE_AFTER_CONTACT = True
    # STEP AWAY from a mapped fruit (R134 / R135 stuck arm; user decision 2026-12-03, fixed at gate 1). The
    # planner's fruit map can put the arm's CURRENT state in collision with a fruit: (a) after a touch -- the
    # reverse ends at the attempt's start, which in fruit to fruit is INSIDE the canopy and can itself touch the
    # fruit just mapped (tree 9006; the touch error, TOUCH_POS_SIGMA, can also move it towards the arm); (b) after
    # a look -- a detected fruit is mapped at the camera estimate (+ FRUIT_MARGIN), which can overlap the arm
    # where the true fruit does not (tree 9054: at the first look, against the upper arm; the tree generator's
    # home / park check runs on the TRUE positions). MoveIt then refuses every plan and the arm stays stuck.
    # Now, after every change of the fruit map (a touch, a look, the first look): if MoveIt finds the current
    # state in collision with MAPPED FRUIT, tool0 makes one short straight move directly away from them
    # (_step_away_dir; orientation kept), trying STEP_AWAY_DISTS in turn. Only those fruit are exempt, only along
    # that step: each step waypoint may touch only them, and the END state must be fully valid with nothing
    # exempt. The step is planned and checked BEFORE anything moves; if no distance passes, nothing moves (the
    # old behaviour), *_failed is counted. Wood and every non-fruit object are never exempt (step_away_other).
    # Time charged: planning + the step's trajectory, to the touching motion or to the look's transition (the
    # first look's to the first decision). Not scored for contacts (as the reverse). Distances PROVISIONAL.
    STEP_AWAY = True
    STEP_AWAY_DISTS = (0.02, 0.04, 0.06)       # m, tried in order (the cap is the last)
    # A short tool0 step must also be a short ARM motion: near a singularity (the upright HOME pose every tree
    # starts from) a few cm of tool0 can swing the elbow tens of cm, which no real controller would do to back
    # off a fruit. A step whose path moves any joint more than this from the start is rejected (PROVISIONAL).
    STEP_AWAY_MAX_JOINT = 0.35                 # rad
    # N8 (2026-11-27, user 2026-11-18): the occlusion grade's measure, recorded once per tree at the
    # first look (output only: no decision reads it). green_share = leaf pixels / crown pixels on the
    # D435i colour grid (GlobalCamera.green_share). The grade (light / medium / dense) is assigned in
    # the analysis from the tertiles of green_share over the evaluation's trees (fixed before outcomes).
    GREEN_SHARE = True
    SCENE_TREE_PREFIXES = ClusterFullTreeHierEnv.SCENE_TREE_PREFIXES + ("col_wseg_",)

    # ── lifecycle ────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        self._wseg = None                             # N11: the truth census (below) sees ALL wood
        _obs, info = super().reset(seed=seed, options=options)   # tree, census on the TRUTH
        self._init_perception()
        info["known"] = self.percept["detected"]
        return self._get_observation(), info

    def _hidden_wood_on(self):
        return bool(self.HIDDEN_WOOD) and getattr(self, "_wseg", None) is not None

    def _init_perception(self):
        g = vm.tree_geometry(self)                    # o["pos"] is still the truth here
        truth = g["fruit"]
        self._wood = g["wood"]
        self._wood_names = g.get("wood_names")
        self._wseg = None
        if self.HIDDEN_WOOD:                          # N11: every segment starts unknown
            self._wseg = vm.wood_segments(g["wood"], g["wood_names"], g["wood_kind"])
            self._wseg["known"] = np.zeros(len(self._wseg["r"]), dtype=bool)
            self._wood_whole_removed = False
        # leaves and detector depend only on the tree itself -> same tree, same leaves
        tree_seed = int(np.abs(np.round(truth * 1e4)).sum()) % (2 ** 31 - 1) if len(truth) else 0
        self._foliage = vm.generate_foliage(g["laterals"], g["scaffolds"], truth,
                                            self.ORANGE_RADIUS, tree_seed, self.FOLIAGE)
        self._detector = vm.FruitDetector(len(truth), tree_seed)
        # touch-localisation error per fruit, fixed per tree (same tree -> same errors)
        self._touch_err = (np.random.default_rng(9_000_011 * (tree_seed + 1)).normal(size=(len(truth), 3))
                           * self.TOUCH_POS_SIGMA).astype(np.float32)
        self._show_foliage_in_gazebo()
        if getattr(self, "_camera", None) is None:
            self._camera = vm.GlobalCamera()
        for o in self.oranges:
            o["true_pos"] = np.asarray(o["pos"], dtype=np.float32).copy()
            o["unknown"], o["seen_frac"], o["missed"] = True, 0.0, False
            # truth census kept for the record / scoring; decisions get their own (below)
            o["ik_mask_true"] = o.get("ik_mask")
            o["ik_mask"], o["reachable_dec"], o["dec_stale"] = None, False, True
        # public (readable through gym wrappers): per-episode perception counters
        self.percept = dict(looks=0, detected=0, detected_at_start=0, contacts=0,
                            carry_contacts=0, misses=0, touch_discovered=0, brushes=0,
                            contacts_detected=0, brushes_detected=0, carry_contacts_detected=0,   # Q20
                            brush_depths=[], leaves=len(self._foliage))
        if self._wseg is not None:                    # N11 counters
            self.percept.update(wood_segments=int(len(self._wseg["r"])), wood_known=0, wood_known_at_start=0,
                                wood_contacts=0, carry_wood_contacts=0, wood_touch_discovered=0,
                                known_wood_proxy_hits=0, wood_contact_log=[])
        if self.BACKED_FRUIT:                         # N12 counters
            self.percept.update(backed_contacts=0, contact_log=[])
        for o in self.oranges:
            o["brushes"], o["brush_max"] = 0, 0.0
        self._first_look_green()                      # N8: the first look's view, arm where it is
        self._observe()
        self.percept["detected_at_start"] = self.percept["detected"]
        if self._wseg is not None:
            self.percept["wood_known_at_start"] = int(self._wseg["known"].sum())
        self._update_planning_scene()                 # drop undetected fruit from the scene
        self._access_key = None
        self._step_away_pending_s = self._step_away(charge="return")   # charged to the first decision

    # ── sensing ──────────────────────────────────────────────────
    def _first_look_green(self):
        """N8: how much green the camera sees in front of the tree at the first look (output only)."""
        if not self.GREEN_SHARE or not self.oranges:
            return
        truth = np.array([o["true_pos"] for o in self.oranges], dtype=float)
        arm = vm.ur5e_skeleton(np.asarray(self._joint_positions, dtype=float))
        g = self._camera.green_share(self._wood, self._foliage, truth, self.ORANGE_RADIUS, arm=arm,
                                     arm_radius=self.ARM_VIEW_RADIUS)
        self.percept.update(green_share=(None if not np.isfinite(g["green_share"]) else round(float(g["green_share"]), 4)),
                            green_crown_rays=g["crown_rays"], green_leaf_rays=g["leaf_rays"],
                            green_arm_rays=g["arm_rays"], green_rays=g["rays"])

    def _observe(self):
        """One look from the global camera with the arm where it is now. Fruit detected
        for the first time join the fruit map; a fruit seen better than before gets its
        better position estimate. Returns True if the fruit map changed."""
        if not self.oranges:
            return False
        truth = np.array([o["true_pos"] for o in self.oranges], dtype=float)
        alive = np.array([not o["picked"] for o in self.oranges])
        arm = vm.ur5e_skeleton(np.asarray(self._joint_positions, dtype=float))
        _inv, frac = self._camera.visibility(truth, self.ORANGE_RADIUS, wood=self._wood,
                                             foliage=self._foliage, arm=arm,
                                             arm_radius=self.ARM_VIEW_RADIUS, alive=alive)
        det = self._detector.detected(frac)
        rep = self._detector.position(truth, frac)
        changed = False
        for i, o in enumerate(self.oranges):
            if o["picked"] or not det[i]:
                continue
            if o["unknown"] or frac[i] > o["seen_frac"] + 1e-9:
                o["unknown"] = False
                o["pos"] = rep[i].astype(np.float32)
                o["seen_frac"] = float(frac[i])
                o["dec_stale"] = True                 # re-check accessibility at the new estimate
                changed = True
        self.percept["looks"] += 1
        self.percept["detected"] = sum(1 for o in self.oranges if not o["unknown"])
        if self._hidden_wood_on():                    # N11: which wood does this look show?
            w = self._wseg
            seen = self._camera.wood_visibility(w, self._wood, foliage=self._foliage, fruit=truth,
                                                fruit_radius=self.ORANGE_RADIUS, alive=alive, arm=arm,
                                                arm_radius=self.ARM_VIEW_RADIUS) >= self.WOOD_SEEN_FRAC
            new = seen & ~w["known"]
            if new.any():
                w["known"] |= new
                self._wood_changed()
                changed = True
            self.percept["wood_known"] = int(w["known"].sum())
        if changed:
            self._scene_version += 1                  # the planning problem changed
            self._access_key = None
        return changed

    # ── N11: what the robot knows about the wood ────────────────
    def _wood_changed(self):
        """New wood became known: every detected fruit's decision-side accessibility (IK against
        the scene + the wood-clear corridor) is re-checked, and the masks recompute."""
        for o in self.oranges:
            if not o.get("unknown") and not o["picked"]:
                o["dec_stale"] = True
        self._access_key = None
        self._mask_config = None

    def _known_segs(self, kinds=None):
        w = self._wseg
        m = w["known"].copy()
        if kinds is not None:
            m &= np.isin(w["kind"], kinds)
        return np.where(m)[0]

    def _corridor_clear(self, pose, include_fruit=True):
        """N11: as ClusterFullTreeEnv._corridor_clear, against the KNOWN wood segments only (the
        truth census at reset, before _init_perception, still sees all wood). Same corridor, same
        sampled distance, same clearances (WRIST_RADIUS + the cylinder's radius), same fruit part."""
        if not self._hidden_wood_on():
            return super()._corridor_clear(pose, include_fruit)
        if self.orange_position is None:
            return True
        a = (self._standoff_point(pose) if self.TWO_STAGE
             else np.asarray(pose[:3], dtype=np.float32))
        b = np.asarray(self.orange_position, dtype=np.float32)
        k = self._known_segs()
        if self.CORRIDOR_SKIP_OWN_BRANCHES and self.target_idx is not None \
                and 0 <= self.target_idx < len(self.oranges):
            own = {self.oranges[self.target_idx].get("parent_primary"),
                   self.oranges[self.target_idx].get("parent_feeder")} - {None}
            k = np.array([j for j in k if self._wseg["name"][j] not in own], dtype=int)
        if len(k):
            # the parent's metric (_seg_seg_dist): 8 points along the corridor, each to the wood axis;
            # a point's distance to a cut cylinder is its distance to the nearest piece, so with all
            # wood known this is the parent's check exactly
            pts = a[None] + np.linspace(0.0, 1.0, 8)[:, None] * (b - a)[None]
            d = vm.segs_dist(pts, pts, self._wseg["p0"][k], self._wseg["p1"][k]).min(0)
            if np.any(d < self.WRIST_RADIUS + self._wseg["r"][k]):
                return False
        if not include_fruit:
            return True
        cur = self._current_orange()
        others = [o["pos"] for o in self.oranges
                  if not (o["picked"] or o is cur or o.get("unknown"))]
        return not np.any(self._fruit_blocks(pose, b, others))

    def _nearest_woody_dist(self, pos):
        """N11: distance to the nearest KNOWN trunk / scaffold segment (as the seqbias feature)."""
        if not self._hidden_wood_on():
            return super()._nearest_woody_dist(pos)
        k = self._known_segs(kinds=(0, 1))
        if not len(k):
            return np.inf
        p = np.asarray(pos, float)
        return float(vm.segs_dist([p], [p], self._wseg["p0"][k], self._wseg["p1"][k])[0].min())

    # MoveIt: the whole-cylinder wood objects are replaced by the KNOWN segments, one diff
    def _add_branch_to_scene(self, *a, **k):
        if getattr(self, "_scene_wood_off", False):
            return None
        return super()._add_branch_to_scene(*a, **k)

    def _add_primary_to_scene(self, *a, **k):
        if getattr(self, "_scene_wood_off", False):
            return None
        return super()._add_primary_to_scene(*a, **k)

    def _add_trunk_to_scene(self, *a, **k):
        if getattr(self, "_scene_wood_off", False):
            return None
        return super()._add_trunk_to_scene(*a, **k)

    def _update_planning_scene(self):
        if not self._hidden_wood_on():
            return super()._update_planning_scene()
        self._scene_wood_off = True
        try:
            super()._update_planning_scene()          # fruit, gripper, ground, basket, net, camera
        finally:
            self._scene_wood_off = False
        self._publish_known_wood()

    def _publish_known_wood(self):
        """One PlanningScene diff: the whole wood cylinders are removed (once per tree) and every
        known segment is added (radius + WOOD_MARGIN, length + 2 WOOD_MARGIN, as the cylinders)."""
        if PlanningScene is None or getattr(self, "_scene_pub", None) is None:
            return
        scene = PlanningScene()
        scene.is_diff = True
        if not getattr(self, "_wood_whole_removed", False):
            ids = ([f"col_{b['name']}" for b in self.branches if "base" in b]
                   + [f"col_{p['name']}" for p in self.primary_branches]
                   + (["col_trunk"] if self.trunk is not None else []))
            for i in ids:
                obj = CollisionObject()
                obj.header.frame_id = "base_link"
                obj.id = i
                obj.operation = CollisionObject.REMOVE
                scene.world.collision_objects.append(obj)
            self._wood_whole_removed = True
        w, m = self._wseg, float(self.WOOD_MARGIN)
        for j in self._known_segs():
            a, b = w["p0"][j], w["p1"][j]
            axis = b - a
            L = float(np.linalg.norm(axis))
            obj = CollisionObject()
            obj.header.frame_id = "base_link"
            obj.id = f"col_wseg_{j}"
            shape = SolidPrimitive()
            shape.type = SolidPrimitive.CYLINDER
            shape.dimensions = [L + 2 * m, float(w["r"][j]) + m]
            p = Pose()
            p.position.x, p.position.y, p.position.z = map(float, (a + b) / 2)
            p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = \
                map(float, self._quat_for_axis(axis / max(L, 1e-9)))
            obj.primitives.append(shape)
            obj.primitive_poses.append(p)
            obj.operation = CollisionObject.ADD
            scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        time.sleep(0.15)

    # Gazebo: wood without collision here (see _VisualOnlySpawn)
    def _visual_only(self, fn, *a, **k):
        if not (self.HIDDEN_WOOD and self.WOOD_VISUAL_ONLY) or getattr(self, "_spawn_client", None) is None:
            return fn(*a, **k)
        if not isinstance(self._spawn_client, _VisualOnlySpawn):
            self._spawn_client = _VisualOnlySpawn(self._spawn_client, self)
        self._strip_collision = True
        try:
            return fn(*a, **k)
        finally:
            self._strip_collision = False

    def _spawn_trunk(self, *a, **k):
        return self._visual_only(super()._spawn_trunk, *a, **k)

    def _spawn_primary(self, *a, **k):
        return self._visual_only(super()._spawn_primary, *a, **k)

    def _spawn_branch(self, *a, **k):
        return self._visual_only(super()._spawn_branch, *a, **k)

    def _wood_hits(self, path, held=False):
        """N11, PURE: per wood segment, how deep the executed `path` reaches into it under the unified
        contact rule (6-R119): the arm behind the gripper as the centre-line proxy (WOOD_ARM_CLEARANCE +
        radius), the gripper as its box (radius). Returns depth (S,) (> 0 = contact)."""
        w = self._wseg
        d_arm, d_box = vm.arm_scan_segs(path, w["p0"], w["p1"])
        dep = np.maximum(self.WOOD_ARM_CLEARANCE + w["r"] - d_arm, w["r"] - d_box)
        if held:                                       # the fruit in the gripper (retreat / carry)
            dep = np.maximum(dep, self.ORANGE_RADIUS + w["r"] - vm.held_scan_segs(path, w["p0"], w["p1"], self._held_offset(path)))
        return dep

    def _wood_envelope_hits(self, pose):
        """N11, PURE: depth of each wood segment in the grasp ENVELOPE (R56 body + fingers swept along
        the straight-in), the wood sampled every <= 1 cm as spheres of its radius. (S,) (> 0 = contact)."""
        from orange_rl.gripper_model import envelope_distance
        w = self._wseg
        out = np.full(len(w["r"]), -np.inf)
        if pose is None or getattr(self, "orange_position", None) is None:
            return out
        target = np.asarray(self.orange_position, dtype=float)
        u = target - np.asarray(pose[:3], dtype=float)
        if np.linalg.norm(u) < 1e-9:
            return out
        u = u / np.linalg.norm(u)
        reach = self.ORANGE_RADIUS + self.GRASP_INSET + self.GRIPPER_LEN + \
            (self.STANDOFF_DIST if self.TWO_STAGE else 0.0) + 0.1
        near = vm.segs_dist([target], [target], w["p0"], w["p1"])[0] < reach
        kw = dict(tip_offset=self.ORANGE_RADIUS + self.GRASP_INSET, length=self.GRIPPER_LEN,
                  standoff=(self.STANDOFF_DIST if self.TWO_STAGE else 0.0))
        for j in np.where(near)[0]:
            n = max(2, int(np.ceil(np.linalg.norm(w["p1"][j] - w["p0"][j]) / 0.01)) + 1)
            pts = w["p0"][j][None] + (w["p1"][j] - w["p0"][j])[None] * np.linspace(0, 1, n)[:, None]
            d = np.asarray(envelope_distance(target, u, pts, self.ORANGE_RADIUS, **kw), float)
            out[j] = float(w["r"][j] - d.min())
        return out

    def _wood_contact(self, path, where, pose=None, held=False):
        """N11: unseen wood segments the executed `path` (and, with `pose`, the grasp envelope) touch.
        Logs the contact; also counts KNOWN segments inside the same rule (MoveIt kept clear of those: a
        check of the contact geometry against MoveIt's)."""
        if not self._hidden_wood_on() or (not path and pose is None):
            return []
        w = self._wseg
        depth = self._wood_hits(path, held=held) if path else np.full(len(w["r"]), -np.inf)
        if pose is not None and getattr(self, "GRIPPER_ENVELOPE", False):
            depth = np.maximum(depth, self._wood_envelope_hits(pose))
        inside = depth > 0
        known_hits = inside & w["known"]
        if known_hits.any():
            self.percept["known_wood_proxy_hits"] = self.percept.get("known_wood_proxy_hits", 0) + int(known_hits.sum())
        hit = np.where(inside & ~w["known"])[0]
        if len(hit):
            self.percept.setdefault("wood_contact_log", []).append(dict(
                where=where, segments=int(len(hit)), kinds=sorted({int(x) for x in w["kind"][hit]}),
                depth_max=round(float(depth[hit].max()), 4)))
        return [int(j) for j in hit]

    def _discover_wood(self, segs, charge="approach"):
        """N11: touched wood is felt -> known, into the scene at once (as _discover_by_touch). Then the step-away
        check: wood is never exempt, so an arm left in collision with the new wood is only COUNTED
        (step_away_other), unless a mapped fruit is in contact too (charge: as _discover_by_touch)."""
        if not segs:
            return 0
        w = self._wseg
        new = [j for j in segs if not w["known"][j]]
        if not new:
            return 0
        w["known"][new] = True
        self.percept["wood_touch_discovered"] = self.percept.get("wood_touch_discovered", 0) + len(new)
        self.percept["wood_known"] = int(w["known"].sum())
        self._wood_changed()
        self._scene_version += 1
        self._update_planning_scene()
        self._step_away(charge)
        return len(new)

    # ── decision-side accessibility: only from what the robot knows ──
    def _refresh_decision_census(self):
        """For every detected fruit whose estimate is new or changed: per-pose IK
        feasibility (same two-seed IK as the census) at the DETECTED position, against the
        planning scene the robot has (detected fruit, wood, camera); then the same workspace
        and wood-clear corridor test as the census -> o["ik_mask"] (read by _access) and
        o["reachable_dec"] (read by _reachable). Returns True if anything was recomputed."""
        stale = [i for i in self._known_fruit() if self.oranges[i].get("dec_stale")]
        if not stale:
            return False
        saved_t, saved_p = self.target_idx, self.orange_position
        for i in stale:
            o = self.oranges[i]
            self.target_idx, self.orange_position = i, np.asarray(o["pos"], dtype=np.float32)
            if self.use_ik_mask:
                mask, _ = self._census_ik_mask()
                ik = np.array(mask[:self.N_POSES], dtype=bool)
            else:
                ik = np.ones(self.N_POSES, dtype=bool)
            o["ik_mask"] = ik.copy()
            ok = [bool(ik[k]) and self._pose_in_workspace(self._get_candidate_pose(k))
                  and self._corridor_clear(self._get_candidate_pose(k), include_fruit=False)
                  for k in range(self.N_POSES)]
            o["reachable_dec"], o["dec_stale"] = bool(any(ok)), False
        self.target_idx, self.orange_position = saved_t, saved_p
        self._mask_config = None                      # the live low-level mask recomputes
        self._access_key = None
        return True

    def _access(self):
        self._refresh_decision_census()
        return super()._access()

    def _reachable(self, o):
        """Decision-side reachability: from the DETECTED position (see the docstring). The
        truth flag o["reachable_from_home"] is for scoring only."""
        if o.get("unknown"):
            return False
        if o.get("dec_stale"):
            self._refresh_decision_census()
        return bool(o.get("reachable_dec", False))

    def _known_fruit(self):
        """Un-picked fruit the camera has detected (the fruit map)."""
        return [i for i, o in enumerate(self.oranges[:self.N_MAX_FRUIT])
                if not o["picked"] and not o.get("unknown")]

    # ── one high-level decision, then look again ─────────────────
    def step(self, action):
        idx = int(action)
        obs, reward, terminated, truncated, info = super().step(action)
        if info.get("outcome") == "leave":             # LEAVE (R51): the tree is over, no more looks
            info["final_look"] = False
            reward -= self._time_cost(self._charge_transition(info, float(getattr(self, "_step_away_pending_s", 0.0))))
            self._step_away_pending_s = 0.0
            return obs, reward, terminated, truncated, self._percept_info(info)
        if 0 <= idx < len(self.oranges) and self.oranges[idx].get("missed"):
            self.oranges[idx]["resolved"] = True       # given up: estimate not good enough
        extra = float(getattr(self, "_step_away_pending_s", 0.0))   # a step away at the first look
        self._step_away_pending_s = 0.0
        if self._observe():
            self._update_planning_scene()
            extra += self._step_away(charge="return")
        reward -= self._time_cost(self._charge_transition(info, extra))
        dt0 = float(info.get("dt", 0.0))
        info["final_look"] = self._final_look_from_park(info)
        if info["final_look"]:
            reward -= self._time_cost(float(info["dt"]) - dt0)   # average reward: the move's time
        if info["final_look"] and self.TIME_BUDGET is not None and self._ep_time >= self.TIME_BUDGET:
            truncated = True                           # the park move used up the budget
        # the fruit map may have grown: refresh what the sequencer sees and may choose
        obs = self._get_observation()
        info["action_mask"] = self.action_masks().copy()
        terminated = self._hl_cleared()
        if terminated:                                 # R52: the tree is over -> arm to park (if
            reward -= self._time_cost(self._stow_at_end(info))   # the final look did not already)
        return obs, reward, terminated, truncated, self._percept_info(info)

    def _percept_info(self, info):
        """The camera's counters after a decision (option log, evaluation)."""
        reach = [o for o in self.oranges if o.get("reachable_from_home", False)]
        info.update(known=self.percept["detected"], contacts=self.percept["contacts"],
                    carry_contacts=self.percept["carry_contacts"], misses=self.percept["misses"],
                    touch_discovered=self.percept.get("touch_discovered", 0),
                    brushes=self.percept.get("brushes", 0),
                    contacts_detected=self.percept.get("contacts_detected", 0),          # Q20
                    brushes_detected=self.percept.get("brushes_detected", 0),
                    carry_contacts_detected=self.percept.get("carry_contacts_detected", 0),
                    brushed_fruit=sum(1 for o in self.oranges if o.get("brushes", 0) > 0),
                    brushed_then_picked=sum(1 for o in self.oranges
                                            if o.get("brushes", 0) > 0 and o["picked"]),
                    undetected_reachable=sum(1 for o in reach if o["unknown"] and not o["picked"]))
        return info

    def _final_look_from_park(self, info):
        """Fruit to fruit only: if nothing is selectable while the arm is still in the canopy
        (where it blocks part of the camera's view), move to the park pose and look again.
        The move's time is added to this transition (dt, ep_time, discount) and to the
        option log's escape time; the pick times already logged are unchanged. Returns True
        if the move was made. Basket: never (the arm is parked at the basket after a pick)."""
        if not self.FINAL_LOOK_FROM_PARK or self.TOPOLOGY != "direct" or self._at_park() \
                or self.action_masks().any():
            return False
        extra = float(self._escape_to_park(stat="final_look"))
        self._ep_time += extra
        dt = float(info.get("dt", 0.0)) + extra
        info.update(dt=dt, ep_time=self._ep_time, discount=self._transition_discount(dt))
        self._option_escape_dt = float(getattr(self, "_option_escape_dt", 0.0)) + extra
        if self._observe():
            self._update_planning_scene()
            self._spawn_stat("final_look_new_fruit")
            self._charge_transition(info, self._step_away(charge="return"))   # in dt - dt0 (step())
        return True

    # ── L1p: the hidden-corridor input of a camera-trained pose selector ──
    def _ll_obs_now(self):
        obs = super()._ll_obs_now()
        if not self.LL_HIDDEN_INPUT:
            return obs
        from orange_rl.pose_visibility import hidden_corridor_share
        return np.concatenate([obs, hidden_corridor_share(self, self.target_idx)]).astype(np.float32)

    def _ll_obs_for(self, i, pose_mask):
        obs = super()._ll_obs_for(i, pose_mask)
        if not self.LL_HIDDEN_INPUT:
            return obs
        from orange_rl.pose_visibility import hidden_corridor_share
        return np.concatenate([obs, hidden_corridor_share(self, i)]).astype(np.float32)

    # ── low level: a fruit that was missed is not tried again ────
    def _pose_masks(self, apply_failed=True):
        if self.target_idx is not None and self.oranges[self.target_idx].get("missed"):
            m = np.zeros(self.N_POSES + 1, dtype=bool)
            m[self.N_POSES] = True                     # only 'skip' -> the option ends
            return m
        return super()._pose_masks(apply_failed=apply_failed)

    # ── what really happens when the arm moves ───────────────────
    def _unknown_fruit(self):
        return [(i, o) for i, o in enumerate(self.oranges) if not o["picked"] and o.get("unknown")]

    def _held_offset(self, path):
        """The held fruit's centre in tool0's frame: its TRUE centre at the grasp config (the first config of
        the retreat / carry path; agri-ws-e1 review). The tool went to the REPORTED position, 4-12 mm off,
        but the fingers close on the real fruit. Falls back to the nominal centre (GRIPPER_LEN + radius +
        GRASP_INSET along tool z) when the held fruit is not known."""
        nominal = np.array([0.0, 0.0, float(self.GRIPPER_LEN + self.ORANGE_RADIUS + self.GRASP_INSET)])
        i = getattr(self, "_held_idx", None)
        if not path or i is None or not (0 <= i < len(self.oranges)):
            return nominal
        o_g, R_g = vm.ur5e_tool0(np.asarray(path[0], float))
        return R_g.T @ (np.asarray(self.oranges[i]["true_pos"], float) - o_g)

    def _fruit_depths(self, path, centres, held=False):
        """6-R119 unified contact rule, PURE: how deep a joint path reaches into fruit at `centres`:
        max(CONTACT_CLEARANCE - distance to the arm's centre-line behind the gripper, fruit radius -
        distance to the gripper box). Returns (depth (K,), near (K, 3)): near = the arm / box point of the
        part that gives that depth (the push origin for N12)."""
        sc = vm.arm_scan(path, centres)
        da = self.CONTACT_CLEARANCE - sc["d_arm"]
        db = self.ORANGE_RADIUS - sc["d_box"]
        use = db > da
        dep, near = np.where(use, db, da), np.where(use[:, None], sc["near_box"], sc["near_arm"])
        if held:                                       # the fruit in the gripper (retreat / carry)
            dh, nh = vm.held_scan(path, centres, self._held_offset(path))
            hh = 2 * self.ORANGE_RADIUS - dh
            use = hh > dep
            dep, near = np.where(use, hh, dep), np.where(use[:, None], nh, near)
        return dep, near

    def _classify_contacts(self, path, unk, held=False):
        """Q17 severity rule. unk = [(index, orange)] of undetected fruit; path = executed joint
        path. Returns (firm, brush): indices of firm contacts and of brushes. Brushes are
        counted here (bruising risk); firm contacts are left to the caller."""
        if not unk or not path:
            return [], []
        dep, near = self._fruit_depths(path, [o["true_pos"] for _, o in unk], held=held)
        firm, brush = [], []
        for k, ((i, o), dk) in enumerate(zip(unk, dep)):
            if not dk > 0:
                continue
            depth = float(dk)
            stem = float(o.get("stem", self.FIRM_DEPTH_DEFAULT))
            backed = self._backed(i, o, None if near is None else near[k], depth, "path", detected=False)
            if self.CONTACT_RULE != "severity" or depth > stem or backed:
                firm.append(i)
            else:
                brush.append(i)
                o["brushes"] = o.get("brushes", 0) + 1
                o["brush_max"] = max(float(o.get("brush_max", 0.0)), depth)
                self.percept["brushes"] = self.percept.get("brushes", 0) + 1
                self.percept.setdefault("brush_depths", []).append(depth)
        return firm, brush

    # ── Q20 (user, 2026-11-15: "i need to penalize contact with fruit surface") ──
    # A DETECTED fruit is planned around at its REPORTED position (error 4-12 mm, MoveIt margin
    # FRUIT_MARGIN), so the arm can still reach its TRUE surface. The severity rule (brush / firm)
    # now applies to detected fruit too, with depth = the part of the contact the position error
    # causes: max(0, C - d_true) - max(0, C - d_reported), C = CONTACT_CLEARANCE, d = closest
    # arm centre-line distance along the path. A perfectly detected fruit therefore never counts
    # (the planner kept the arm clear of it); where the reported position was already clear by the
    # proxy, depth is the same as for a hidden fruit. Firm -> the attempt fails (contact, motion
    # time charged); the fruit stays at its camera estimate (the touch error, TOUCH_POS_SIGMA, is
    # larger than the camera's). Brush -> counted (bruising), no effect. Counted in the totals and
    # separately: percept contacts_detected / brushes_detected. The target itself is excluded.
    DETECTED_CONTACTS = True

    def _detected_fruit(self, exclude=None):
        return [(i, o) for i, o in enumerate(self.oranges)
                if not o["picked"] and not o.get("unknown") and i != exclude]

    def _severity(self, items, depths, near=None, src="path"):
        """(firm, brush) from [(i, o)] and their contact depths (<= 0: no contact); brushes counted.
        near: (K, 3) the arm point each fruit is pushed from (N12; None = no backing test)."""
        firm, brush = [], []
        for k, ((i, o), depth) in enumerate(zip(items, depths)):
            if not depth > 0:
                continue
            stem = float(o.get("stem", self.FIRM_DEPTH_DEFAULT))
            backed = self._backed(i, o, None if near is None else near[k], float(depth), src, detected=True)
            if self.CONTACT_RULE != "severity" or depth > stem or backed:
                firm.append(i)
            else:
                brush.append(i)
                o["brushes"] = o.get("brushes", 0) + 1
                o["brush_max"] = max(float(o.get("brush_max", 0.0)), float(depth))
                self.percept["brushes"] = self.percept.get("brushes", 0) + 1
                self.percept["brushes_detected"] = self.percept.get("brushes_detected", 0) + 1
                self.percept.setdefault("brush_depths", []).append(float(depth))
        return firm, brush

    def _classify_detected(self, path, det, held=False):
        """Q20 along an executed joint path: (firm, brush) among detected fruit `det`."""
        if not det or not path or not self.DETECTED_CONTACTS:
            return [], []
        dep_t, near = self._fruit_depths(path, [o["true_pos"] for _, o in det], held=held)
        dep_r, _ = self._fruit_depths(path, [o["pos"] for _, o in det], held=held)
        return self._severity(det, np.maximum(0.0, dep_t) - np.maximum(0.0, dep_r), near, "path")

    def _classify_envelope_detected(self, pose, det):
        """Q20 for the GRASP: the gripper envelope around the reported target against detected
        neighbours, true vs reported position (same depth rule, threshold = fruit radius)."""
        from orange_rl.gripper_model import envelope_distance
        if not det or not self.DETECTED_CONTACTS or pose is None or getattr(self, "orange_position", None) is None:
            return [], []
        target = np.asarray(self.orange_position, dtype=float)
        u = target - np.asarray(pose[:3], dtype=float)
        if np.linalg.norm(u) < 1e-9:
            return [], []
        kw = dict(tip_offset=self.ORANGE_RADIUS + self.GRASP_INSET, length=self.GRIPPER_LEN,
                  standoff=(self.STANDOFF_DIST if self.TWO_STAGE else 0.0))
        R = self.ORANGE_RADIUS
        d_true = np.asarray(envelope_distance(target, u / np.linalg.norm(u), [o["true_pos"] for _, o in det], R, **kw), float)
        d_rep = np.asarray(envelope_distance(target, u / np.linalg.norm(u), [o["pos"] for _, o in det], R, **kw), float)
        near = (self._envelope_push_from(target, u / np.linalg.norm(u), [o["true_pos"] for _, o in det])
                if self.BACKED_FRUIT else None)
        return self._severity(det, np.maximum(0.0, R - d_true) - np.maximum(0.0, R - d_rep), near, "envelope")

    def _count_detected_contact(self, firm):
        self.percept["contacts_detected"] = self.percept.get("contacts_detected", 0) + 1
        self._last_contact = firm

    def _classify_envelope(self, pose, unk):
        """R56: as _classify_contacts, for the GRASP: the gripper envelope (gripper_model) around
        the REPORTED target against the true positions of undetected fruit. depth = how far the
        envelope reaches into the fruit (its radius minus the centre's distance to the envelope);
        brush if depth <= the fruit's stem (it swings aside), else firm (Q17 severity rule)."""
        from orange_rl.gripper_model import envelope_distance
        if pose is None or getattr(self, "orange_position", None) is None:
            return [], []                              # no grasp geometry (stubbed calls)
        target = np.asarray(self.orange_position, dtype=float)
        u = target - np.asarray(pose[:3], dtype=float)
        if np.linalg.norm(u) < 1e-9:
            return [], []
        d = envelope_distance(target, u / np.linalg.norm(u), [o["true_pos"] for _, o in unk],
                              self.ORANGE_RADIUS, tip_offset=self.ORANGE_RADIUS + self.GRASP_INSET,
                              length=self.GRIPPER_LEN, standoff=(self.STANDOFF_DIST if self.TWO_STAGE else 0.0))
        near = (self._envelope_push_from(target, u / np.linalg.norm(u), [o["true_pos"] for _, o in unk])
                if self.BACKED_FRUIT else None)
        firm, brush = [], []
        for k, ((i, o), di) in enumerate(zip(unk, d)):
            if not di < self.ORANGE_RADIUS:
                continue
            depth = float(self.ORANGE_RADIUS - di)
            stem = float(o.get("stem", self.FIRM_DEPTH_DEFAULT))
            backed = self._backed(i, o, None if near is None else near[k], depth, "envelope", detected=False)
            if self.CONTACT_RULE != "severity" or depth > stem or backed:
                firm.append(i)
            else:
                brush.append(i)
                o["brushes"] = o.get("brushes", 0) + 1
                o["brush_max"] = max(float(o.get("brush_max", 0.0)), depth)
                self.percept["brushes"] = self.percept.get("brushes", 0) + 1
                self.percept.setdefault("brush_depths", []).append(depth)
        return firm, brush

    # ── N12: backed fruit (rule (b'), PROVISIONAL thresholds of 2026-11-23) ──
    def _envelope_push_from(self, target, u, centres):
        """For a grasp-envelope contact: the point each fruit is pushed from, taken on the gripper's
        axis (the straight-in line through the target along u, from the stand-off to the fingertips)."""
        L = self.ORANGE_RADIUS + self.GRASP_INSET + self.GRIPPER_LEN + (self.STANDOFF_DIST if self.TWO_STAGE else 0.0)
        a0 = np.asarray(target, float) - u * L
        c = np.asarray(centres, float).reshape(-1, 3)
        t = np.clip((c - a0) @ u, 0.0, L)
        return a0[None] + t[:, None] * u[None]

    def _backing(self, i, o, near, depth):
        """N12 (b'), PURE (no counters, no log): is fruit i (dict o), pushed by `depth` away from the arm point
        `near`, BACKED?
          - true wood (all of it, incl. wood the planner does not know) within `depth` behind it along
            the push (the fruit, a sphere, swept along the push touches a wood cylinder), or
          - another un-picked fruit B (true position) within g1 < depth: B is pushed depth - g1 along the
            centre line at contact, and A is backed only if B, swept that far, touches true wood.
        One level only, no margin. Returns dict(backed, via, gap_wood, gap_fruit, neighbour, gap_chain)."""
        out = dict(backed=False, via=None, gap_wood=np.inf, gap_fruit=np.inf, neighbour=None, gap_chain=np.inf)
        if not self.BACKED_FRUIT or near is None or not np.all(np.isfinite(near)):
            return out
        cA = np.asarray(o["true_pos"], float)
        u = cA - np.asarray(near, float)
        n = np.linalg.norm(u)
        if n < 1e-9:
            return out
        u = u / n
        R = float(self.ORANGE_RADIUS)
        wood = getattr(self, "_wood", None)
        out["gap_wood"], _kw = vm.first_hit_along(cA, u, depth, wood, R)
        fl = getattr(self, "oranges", None) or []
        others = [j for j, p in enumerate(fl) if j != i and p is not o and not p.get("picked")]
        g_f, jj = vm.first_hit_sphere(cA, u, depth, [fl[j]["true_pos"] for j in others], R)
        out["gap_fruit"] = g_f
        if out["gap_wood"] < depth:
            out["via"] = "wood"
        elif g_f < depth:
            nb = others[jj]
            out["neighbour"] = int(nb)
            cB = np.asarray(fl[nb]["true_pos"], float)
            v = cB - (cA + g_f * u)
            v = v / max(np.linalg.norm(v), 1e-9)
            out["gap_chain"], _ = vm.first_hit_along(cB, v, depth - g_f, wood, R)
            if out["gap_chain"] < depth - g_f:
                out["via"] = "fruit"
        out["backed"] = out["via"] is not None
        return out

    def _backed(self, i, o, near, depth, src, detected):
        """N12: _backing for a contact that HAPPENED: logged (percept contact_log: depth, stem, gaps,
        via, firm) and counted (backed_contacts). Returns bool."""
        if not self.BACKED_FRUIT:
            return False
        b = self._backing(i, o, near, depth)
        stem = float(o.get("stem", self.FIRM_DEPTH_DEFAULT))
        fin = lambda x: None if not np.isfinite(x) else round(float(x), 4)
        self.percept.setdefault("contact_log", []).append(dict(
            src=src, fruit=int(i), detected=bool(detected), depth=round(float(depth), 4), stem=round(stem, 4),
            backed=bool(b["backed"]), via=b["via"], gap_wood=fin(b["gap_wood"]), gap_fruit=fin(b["gap_fruit"]),
            neighbour=b["neighbour"], gap_chain=fin(b["gap_chain"]),
            firm=bool(b["backed"] or depth > stem or self.CONTACT_RULE != "severity")))
        if b["backed"]:
            self.percept["backed_contacts"] = self.percept.get("backed_contacts", 0) + 1
        return bool(b["backed"])

    # ── N9p: score a PROBED (not executed) approach against the truth, without side effects ──
    def probe_contacts(self, path, straight, pose):
        """What the env's contact checks would say if the arm took `path` (planned stand-off move) and
        `straight` (the straight-in; None = not available) and then grasped at `pose`. EXACTLY the
        executed checks of _execute_approach (6-R119 unified geometry: the arm behind the gripper as the
        proxy, the gripper box along stand-off + straight-in, then the grasp envelope; hidden fruit, Q20
        detected fruit, N11 unseen wood, N12 backing), through the same pure helpers, but counts nothing
        and changes nothing. Returns dict(firm=[[check, kind, index, depth]], brush=[...])."""
        firm, brush = [], []

        def sev(check, kind, i, o, depth, near):
            stem = float(o.get("stem", self.FIRM_DEPTH_DEFAULT))
            b = self._backing(i, o, near, float(depth)) if self.BACKED_FRUIT else dict(backed=False)
            rec = [check, kind + ("_backed" if b["backed"] else ""), int(i), round(float(depth), 4)]
            (firm if (self.CONTACT_RULE != "severity" or depth > stem or b["backed"]) else brush).append(rec)

        full = list(path or []) + list(straight or [])
        unk = self._unknown_fruit()
        det = self._detected_fruit(exclude=self.target_idx)
        if self._hidden_wood_on():
            w = self._wseg
            dep = self._wood_hits(full) if full else np.full(len(w["r"]), -np.inf)
            env_dep = (self._wood_envelope_hits(pose) if getattr(self, "GRIPPER_ENVELOPE", False)
                       else np.full(len(w["r"]), -np.inf))
            for j in np.where(((dep > 0) | (env_dep > 0)) & ~w["known"])[0]:
                firm.append(["path" if dep[j] >= env_dep[j] else "envelope", "unseen_wood", int(j),
                             round(float(max(dep[j], env_dep[j])), 4)])
        if full and unk:
            dk, near = self._fruit_depths(full, [o["true_pos"] for _, o in unk])
            for k, ((i, o), d) in enumerate(zip(unk, dk)):
                if d > 0:
                    sev("path", "hidden_fruit", i, o, d, near[k])
        if full and det and self.DETECTED_CONTACTS:
            dt, near = self._fruit_depths(full, [o["true_pos"] for _, o in det])
            dr, _ = self._fruit_depths(full, [o["pos"] for _, o in det])
            for k, ((i, o), d) in enumerate(zip(det, np.maximum(0.0, dt) - np.maximum(0.0, dr))):
                if d > 0:
                    sev("path", "detected_fruit", i, o, d, near[k])
        if getattr(self, "GRIPPER_ENVELOPE", False) and pose is not None and getattr(self, "orange_position", None) is not None:
            from orange_rl.gripper_model import envelope_distance
            target = np.asarray(self.orange_position, dtype=float)
            u = target - np.asarray(pose[:3], dtype=float)
            if np.linalg.norm(u) > 1e-9:
                u = u / np.linalg.norm(u)
                R = float(self.ORANGE_RADIUS)
                kw = dict(tip_offset=R + self.GRASP_INSET, length=self.GRIPPER_LEN,
                          standoff=(self.STANDOFF_DIST if self.TWO_STAGE else 0.0))
                if unk:
                    d = np.asarray(envelope_distance(target, u, [o["true_pos"] for _, o in unk], R, **kw), float)
                    near = self._envelope_push_from(target, u, [o["true_pos"] for _, o in unk])
                    for k, ((i, o), di) in enumerate(zip(unk, d)):
                        if di < R:
                            sev("envelope", "hidden_fruit", i, o, R - di, near[k])
                if det and self.DETECTED_CONTACTS:
                    d_t = np.asarray(envelope_distance(target, u, [o["true_pos"] for _, o in det], R, **kw), float)
                    d_r = np.asarray(envelope_distance(target, u, [o["pos"] for _, o in det], R, **kw), float)
                    near = self._envelope_push_from(target, u, [o["true_pos"] for _, o in det])
                    for k, ((i, o), dk_) in enumerate(zip(det, np.maximum(0.0, R - d_t) - np.maximum(0.0, R - d_r))):
                        if dk_ > 0:
                            sev("envelope", "detected_fruit", i, o, dk_, near[k])
        return dict(firm=firm, brush=brush)

    def _discover_by_touch(self, idxs, charge="approach"):
        """Q17: fruit the arm touched are now known (true position + the fixed touch error),
        go into the planning scene at once and become selectable. Called from inside the
        motion (_execute_approach / _after_pick), so it happens BEFORE step()'s post-option
        look and final look. A later camera detection with any visible share refines the
        estimate (seen_frac 0). Then the step away if the arm is now in collision with a mapped fruit
        (STEP_AWAY; its time goes to `charge`: "approach" = the attempt, "deposit" = the carry).
        Returns the number of newly known fruit."""
        if not self.TOUCH_DISCOVERY or self.CONTACT_RULE == "old":
            return 0
        new, mapped = 0, []
        for i in idxs:
            o = self.oranges[i]
            if o["picked"] or not o.get("unknown"):
                continue
            o["unknown"] = False
            err = getattr(self, "_touch_err", None)
            err = err[i] if err is not None and i < len(err) else np.zeros(3, np.float32)
            o["pos"] = (np.asarray(o["true_pos"], dtype=np.float32) + err).astype(np.float32)
            o["seen_frac"] = 0.0
            o["dec_stale"] = True                     # decision-side IK at the touch estimate
            o["touch_discovered"] = True
            new += 1
            mapped.append(int(i))
        if new:
            self.percept["touch_discovered"] = self.percept.get("touch_discovered", 0) + new
            self.percept["detected"] = sum(1 for o in self.oranges if not o["unknown"])
            self._scene_version += 1                  # the planning problem changed
            self._access_key = None
            self._mask_config = None
            self._update_planning_scene()             # the next attempt plans around them
            self._step_away(charge, touched=mapped)
        return new

    # ── step away from a mapped fruit (see STEP_AWAY) ──
    def _state_contacts(self, q):
        """MoveIt /check_state_validity at joint state q (attached gripper kept, is_diff). Returns
        (valid, contacts): contacts = [(body_1, body_2, position (3,))]. valid is None when the service
        is unavailable or the call failed (the caller then does nothing)."""
        if not self._state_validity_client.wait_for_service(timeout_sec=1.0):
            return None, []
        req = GetStateValidity.Request()
        req.group_name = "ur_manipulator"
        req.robot_state.joint_state.name = list(self.JOINT_NAMES)
        req.robot_state.joint_state.position = [float(v) for v in q]
        req.robot_state.is_diff = True
        fut = self._state_validity_client.call_async(req)
        rclpy.spin_until_future_complete(self._node, fut, timeout_sec=2.0)
        res = fut.result()
        if res is None:
            return None, []
        return bool(res.valid), [(c.contact_body_1, c.contact_body_2,
                                  np.array([c.position.x, c.position.y, c.position.z], float)) for c in res.contacts]

    @staticmethod
    def _quat_from_R(R):
        """(x, y, z, w) of a rotation matrix (Shepperd)."""
        R = np.asarray(R, float)
        t = np.trace(R)
        if t > 0:
            s = 2.0 * np.sqrt(t + 1.0)
            return np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s])
        k = int(np.argmax(np.diag(R)))
        i, j, m = k, (k + 1) % 3, (k + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[m, m])
        q = np.zeros(4)
        q[i] = 0.25 * s
        q[j] = (R[j, i] + R[i, j]) / s
        q[m] = (R[m, i] + R[i, m]) / s
        q[3] = (R[m, j] - R[j, m]) / s
        return q

    def _step_away(self, charge="approach", touched=()):
        """See STEP_AWAY. Called after the planner's fruit map changed (a touch, a look, the first look).
        If MoveIt finds the CURRENT state in collision with one or more MAPPED FRUIT, step away from them
        (they alone are exempt along the step; the end must be fully valid). `touched` = the fruit this
        touch just mapped (counter split only). charge: "approach" / "deposit" -> the time is added to
        that motion; "return" -> the modelled seconds are returned for the caller to charge.
        Counters step_away_<touch|detected>_ok / _failed (no step passed: nothing moved), step_away_other
        (in collision, but with no mapped fruit: left as before). Logged in percept step_away_log."""
        from rclpy.node import Node
        if not self.STEP_AWAY or not isinstance(getattr(self, "_node", None), Node):
            return 0.0                                 # off, or offline (stub node): no simulator, no MoveIt
        if getattr(self, "_joint_positions", None) is None or getattr(self, "_state_validity_client", None) is None:
            return 0.0                                 # no joint record / validity service (offline stubs)
        q0 = np.asarray(self._joint_positions, dtype=float)
        valid, contacts = self._state_contacts(q0)
        if valid is None or valid:
            return 0.0                                 # not in collision (the usual case), or no service
        ids = {f"col_{o['name']}": i for i, o in enumerate(self.oranges) if not o["picked"] and not o.get("unknown")}
        mine = [(b1, b2, p) for b1, b2, p in contacts if b1 in ids or b2 in ids]
        fruit = sorted({ids[b] for b1, b2, _ in mine for b in (b1, b2) if b in ids})
        kind = "touch" if set(fruit) & {int(i) for i in touched} else "detected"
        rec = dict(kind=kind, fruit=fruit, links=sorted({b for b1, b2, _ in mine for b in (b1, b2) if b not in ids}),
                   others=sorted({f"{b1}|{b2}" for b1, b2, _ in contacts if not (b1 in ids or b2 in ids)}),
                   dist=None, ok=False, plan_s=0.0, traj_s=0.0, max_joint=None)
        log = self.percept.setdefault("step_away_log", [])
        if not mine:                                   # in collision, but not with a mapped fruit: not this case
            rec.update(kind=None, ok=None)
            log.append(rec)
            self._spawn_stat("step_away_other")
            return 0.0
        o_t, R_t = vm.ur5e_tool0(q0)
        us = []
        for k in fruit:                                # one direction per fruit in contact, averaged
            pts = [p for b1, b2, p in mine if ids.get(b1) == k or ids.get(b2) == k]
            lk = {b for b1, b2, _ in mine for b in (b1, b2) if b not in ids and (ids.get(b1) == k or ids.get(b2) == k)}
            us.append(self._step_away_dir(q0, np.asarray(self.oranges[k]["pos"], float), pts, "gripper" in lk))
        u = np.mean(us, axis=0)
        u = u / max(np.linalg.norm(u), 1e-9)
        quat = self._quat_from_R(R_t)
        exempt = {f"col_{self.oranges[k]['name']}" for k in fruit}
        plan_tot = 0.0
        for d in self.STEP_AWAY_DISTS:
            res, plan_s, traj_s, path = self._cartesian_plan(o_t + u * float(d), quat, self.APPROACH_VEL,
                                                             avoid_collisions=False)
            plan_tot += float(plan_s)
            if res is None or not path:
                continue
            jmax = float(np.max(np.abs(np.asarray(path, float) - q0[None])))
            rec["max_joint"] = round(max(float(rec.get("max_joint") or 0.0), jmax), 3)
            if jmax > self.STEP_AWAY_MAX_JOINT:
                continue                               # not a short arm motion (near a singularity)
            good = True
            for j, qw in enumerate(path[1:], start=1):
                v, cs = self._state_contacts(qw)
                if v is None:
                    good = False
                    break
                if j == len(path) - 1:                 # the END: fully valid, nothing exempt
                    good = bool(v)
                elif not v and any(not (b1 in exempt or b2 in exempt) for b1, b2, _ in cs):
                    good = False                       # on the way: only those fruit may be touched
                if not good:
                    break
            if not good:
                continue
            ok = self._cartesian_execute(res, traj_s)
            if ok:
                rec.update(dist=float(d), ok=True, plan_s=round(plan_tot, 3), traj_s=round(float(traj_s), 3))
                log.append(rec)
                self._spawn_stat(f"step_away_{kind}_ok")
                return self._charge_step_away(plan_tot, float(traj_s), charge)
            break                                      # execution failed: do not try a longer step
        rec.update(plan_s=round(plan_tot, 3))
        log.append(rec)
        self._spawn_stat(f"step_away_{kind}_failed")
        self._node.get_logger().warn(f"[step away] fruit {fruit} vs {rec['links']}: no step of "
                                     f"{self.STEP_AWAY_DISTS} m cleared it -> arm stays")
        return self._charge_step_away(plan_tot, 0.0, charge)

    @staticmethod
    def _step_away_dir(q, centre, points, gripper):
        """Unit direction tool0 steps in, away from the fruit at `centre` (PURE). Against the GRIPPER the
        planner's own box (vision_model, = the MoveIt box): outside it, from the centre to the box's closest
        point; centre inside it, out through the nearest face (the gripper moves the other way). Against
        another link: from the centre to MoveIt's mean contact point (tool0's side if that is the centre)."""
        o, R = vm.ur5e_tool0(np.asarray(q, float))
        c = np.asarray(centre, float)
        if gripper:
            p, d = vm._box_closest(c[None], o, R)
            if d[0] > 1e-6:
                u = p[0] - c
            else:
                loc = (c - o) @ R
                lo, hi = loc - vm.GRIPPER_BOX_LO, vm.GRIPPER_BOX_HI - loc
                ax = int(np.argmin(np.minimum(lo, hi)))
                u = R[:, ax] * (1.0 if lo[ax] < hi[ax] else -1.0)   # fruit leaves through that face
        else:
            u = np.mean(np.asarray(points, float), axis=0) - c if len(points) else o - c
            if np.linalg.norm(u) < 1e-3:
                u = o - c
        return u / max(np.linalg.norm(u), 1e-9)

    def _charge_step_away(self, plan_s, traj_s, charge):
        """The step's modelled time: planning + trajectory at the approach timing. "approach" / "deposit":
        added to the motion that made the contact (the attempt's _last_exec / the carry's _last_deposit),
        returns 0; "return": returns the seconds (the caller adds them to the transition)."""
        if charge == "deposit":
            dep = getattr(self, "_last_deposit", None)
            if dep is not None:
                dep["plan_s"] = float(dep.get("plan_s", 0.0)) + plan_s
                dep["retreat_s"] = float(dep.get("retreat_s", 0.0)) + traj_s
            return 0.0
        if charge == "approach":
            ex = getattr(self, "_last_exec", None)
            if ex is not None:
                ex["plan_s"] = float(ex.get("plan_s", 0.0)) + plan_s
                ex["exec_s"] = float(ex.get("exec_s", 0.0)) + traj_s
            return 0.0
        return float(plan_s) + float(traj_s) * float(self.REAL_TRAJ_SCALE)

    def _charge_transition(self, info, extra):
        """Add `extra` modelled seconds (a step away after a look) to this transition, as the final look
        does: dt, ep_time, discount and the option log's escape time. The caller charges the reward."""
        if extra <= 0.0:
            return 0.0
        self._ep_time += extra
        dt = float(info.get("dt", 0.0)) + extra
        info.update(dt=dt, ep_time=self._ep_time, discount=self._transition_discount(dt))
        self._option_escape_dt = float(getattr(self, "_option_escape_dt", 0.0)) + extra
        return extra

    def _path_times(self, ex, n_standoff, n_cart):
        """Times (s from the attempt's start, approach-speed sim seconds) of the executed waypoints:
        the stand-off move's own times (ex['path_t']), then the straight-in spread evenly over the rest
        of traj_s. Without recorded times, everything is spread evenly over traj_s."""
        total = float(ex.get("traj_s", 0.0))
        pt = list(ex.get("path_t") or [])
        if n_standoff and len(pt) == n_standoff:
            t0 = float(pt[-1])
            cart = list(np.linspace(t0, max(total, t0), n_cart + 1)[1:]) if n_cart else []
            return [float(x) for x in pt] + [float(x) for x in cart]
        n = n_standoff + n_cart
        return list(np.linspace(0.0, total, n)) if n > 1 else [total] * n

    def _first_time(self, path, times, pred, max_step=0.025):
        """The time of the FIRST configuration along the executed path (re-sampled every <= max_step rad,
        the contact scans' own step) at which pred(q) is true; None if never."""
        if not path:
            return None
        for k in range(len(path)):
            if k == 0:
                cands = [(np.asarray(path[0], float), float(times[0]))]
            else:
                q0, q1 = np.asarray(path[k - 1], float), np.asarray(path[k], float)
                n = max(1, int(np.ceil(np.max(np.abs(q1 - q0)) / max_step)))
                cands = [(q0 + (q1 - q0) * j / n, float(times[k - 1] + (times[k] - times[k - 1]) * j / n))
                         for j in range(1, n + 1)]
            for q, t in cands:
                if pred(q.tolist()):
                    return t
        return None

    def _fruit_firm_at(self, items, q, detected):
        """At one configuration q: (touched, firm) for fruit `items` [(i, o)] under the contact rule (the
        same test as the executed checks: depth > stem, or backed (N12); Q20 detected fruit: the depth the
        position error causes)."""
        cs = [o["true_pos"] for _, o in items]
        dep, near = self._fruit_depths([q, q], cs)
        if detected:
            dr, _ = self._fruit_depths([q, q], [o["pos"] for _, o in items])
            dep = np.maximum(0.0, dep) - np.maximum(0.0, dr)
        touched = firm = False
        for k, ((i, o), d) in enumerate(zip(items, dep)):
            if not d > 0:
                continue
            touched = True
            stem = float(o.get("stem", self.FIRM_DEPTH_DEFAULT))
            if self.CONTACT_RULE != "severity" or d > stem or (
                    self.BACKED_FRUIT and self._backing(i, o, near[k], float(d))["backed"]):
                firm = True
                break
        return touched, firm

    def _contact_stop(self, ex, path, n_standoff, kind, items=None, segs=None, t_touch=None, t_stop=None):
        """R120 / 6-R121 (user 2026-11-29: "Reverse out, then map", stopping "where it becomes firm"): the
        attempt ended in a FIRM contact. The arm stops at the first configuration where the contact BECOMES
        FIRM -- wood: the first touch; fruit: where the depth first exceeds the stem, or the backing gap
        (the same firm test as the contact rule); the grasp envelope: the end of the straight-in. Charged:
        the motion to that point plus the same motion back (exec_s, approach timing). The simulated arm
        (which ran the whole path: fruit and wood are visual-only here) is reversed along the executed path
        to the attempt's start BEFORE the caller maps the touched object. The reverse is not scored.
        Logged per contact (percept contact_stop_log): t_first_touch, t_stop, traj_s, charged and simulated
        reverse time. Stopping distance and protective-stop recovery are left out (PROVISIONAL)."""
        times = self._path_times(ex, n_standoff, len(path) - n_standoff)
        end = float(times[-1]) if times else float(ex.get("traj_s", 0.0))
        if not self.REVERSE_AFTER_CONTACT:
            ex["exec_s"] = ex.get("traj_s", 0.0)
            return
        if t_stop is not None:                         # precomputed by _scan_first_firm (the path)
            pass
        elif kind == "wood":
            touch = lambda q: bool((self._wood_hits([q, q])[segs] > 0).any())
            t_touch = self._first_time(path, times, touch)
            t_stop = t_touch
        elif kind in ("fruit", "detected"):
            det = kind == "detected"
            t_touch = self._first_time(path, times, lambda q: self._fruit_firm_at(items, q, det)[0])
            t_stop = self._first_time(path, times, lambda q: self._fruit_firm_at(items, q, det)[1])
        else:                                          # grasp envelope: at the end of the straight-in
            t_touch = t_stop = end
        t_stop = end if t_stop is None else float(t_stop)
        ex["exec_s"] = 2.0 * t_stop
        ex["contact_t"] = t_stop
        rec = dict(kind=kind, t_first_touch=None if t_touch is None else round(float(t_touch), 3),
                   t_stop=round(t_stop, 3), traj_s=round(float(ex.get("traj_s", 0.0)), 3),
                   charged_s=round(2.0 * t_stop, 3), sim_reverse_s=None, reverse_ok=None)
        self.percept.setdefault("contact_stop_log", []).append(rec)
        from rclpy.node import Node
        if not isinstance(getattr(self, "_node", None), Node) or len(path) < 2:
            return                                     # offline checks (stub node): no simulator to move
        ok_r, t_r, reached = self._retrace_once(path, times, partial=False)
        rec.update(sim_reverse_s=round(float(t_r or 0.0), 3), reverse_ok=bool(ok_r and reached))
        key = "contact_reverse_ok" if (ok_r and reached) else "contact_reverse_failed"
        self.percept[key] = self.percept.get(key, 0) + 1
        self._spawn_stat(key)

    def _scan_first_firm(self, path, times, unk, det, max_step=0.025):
        """R120, PURE: along the executed path (re-sampled every <= max_step rad), the first configuration
        at which ANY contact becomes FIRM -- unseen wood touched, a hidden fruit or a detected fruit (Q20)
        firm by the contact rule. Returns None if none, else dict(t_stop, t_first_touch, cut (the path up to
        and including the stop configuration), wood (segments touched there), fruit / detected (indices firm
        there)). The arm stops at the EARLIEST of them; nothing after it happens."""
        if not path:
            return None
        wood_on = self._hidden_wood_on()
        t_touch = None
        # Q20 depth is defined over the path so far: max(0, C - min d_true) - max(0, C - min d_reported) ->
        # running maxima of the per-configuration depths (true and reported), not their per-configuration difference
        run_t = np.full(len(det), -np.inf); run_r = np.full(len(det), -np.inf)
        for k in range(len(path)):
            if k == 0:
                cands = [(0, np.asarray(path[0], float), float(times[0]))]
            else:
                q0, q1 = np.asarray(path[k - 1], float), np.asarray(path[k], float)
                n = max(1, int(np.ceil(np.max(np.abs(q1 - q0)) / max_step)))
                cands = [(j, q0 + (q1 - q0) * j / n, float(times[k - 1] + (times[k] - times[k - 1]) * j / n))
                         for j in range(1, n + 1)]
            for j, q, t in cands:
                ql = q.tolist()
                wood = []
                if wood_on:
                    wood = [int(x) for x in np.where((self._wood_hits([ql, ql]) > 0) & ~self._wseg["known"])[0]]
                fr = [i for i, o in unk if self._fruit_firm_at([(i, o)], ql, False)[1]] if unk else []
                dt, det_touch = [], False
                if det:
                    d_t, near = self._fruit_depths([ql, ql], [o["true_pos"] for _, o in det])
                    d_r, _ = self._fruit_depths([ql, ql], [o["pos"] for _, o in det])
                    run_t, run_r = np.maximum(run_t, d_t), np.maximum(run_r, d_r)
                    dep = np.maximum(0.0, run_t) - np.maximum(0.0, run_r)
                    for m_, ((i, o), d) in enumerate(zip(det, dep)):
                        if not d > 0:
                            continue
                        det_touch = True
                        stem = float(o.get("stem", self.FIRM_DEPTH_DEFAULT))
                        if self.CONTACT_RULE != "severity" or d > stem or (
                                self.BACKED_FRUIT and self._backing(i, o, near[m_], float(d))["backed"]):
                            dt.append(i)
                if t_touch is None and (wood or (unk and self._fruit_firm_at(unk, ql, False)[0]) or det_touch):
                    t_touch = t
                if wood or fr or dt:
                    cut = [list(map(float, p)) for p in path[:k]] + [ql] if k else [ql, ql]
                    return dict(t_stop=t, t_first_touch=t if t_touch is None else t_touch, cut=cut,
                                wood=wood, fruit=fr, detected=dt)
        return None

    def _execute_approach(self, pose):
        self._last_cart_path = None                    # N11: this attempt's straight-in path only
        ok, collision = super()._execute_approach(pose)
        ex = self._last_exec or {}
        if ex.get("error_code") != 1:                  # nothing was executed
            return ok, collision
        # 0-1a. R120 / 6-R121: the executed path (stand-off move + straight-in) against what the planner did
        #    not know -- unseen wood (N11, always firm), hidden fruit (Q17), the TRUE surface of detected fruit
        #    (Q20). The arm stops at the EARLIEST configuration where any contact becomes firm (nothing after it
        #    happens: brushes and touches are counted only up to there), reverses out, and only then are the
        #    touched objects mapped.
        path = list(ex.get("path") or []) + list(getattr(self, "_last_cart_path", None) or [])
        n_so = len(ex.get("path") or [])
        unk = self._unknown_fruit()
        det = self._detected_fruit(exclude=self.target_idx) if self.DETECTED_CONTACTS else []
        times = self._path_times(ex, n_so, len(path) - n_so)
        st = self._scan_first_firm(path, times, unk, det) if path else None
        if st is not None:
            cut = st["cut"]
            hit = self._wood_contact(cut, "approach") if self._hidden_wood_on() else []   # touched up to the stop
            firm_f, _b = self._classify_contacts(cut, unk) if unk else ([], [])           # brushes up to the stop
            firm_d, _b = self._classify_detected(cut, det) if det else ([], [])
            hit = sorted(set(hit) | set(st["wood"]))
            firm_f = sorted(set(firm_f) | set(st["fruit"]))
            firm_d = sorted(set(firm_d) | set(st["detected"]))
            self.percept["contacts"] += 1
            if hit:
                self.percept["wood_contacts"] = self.percept.get("wood_contacts", 0) + 1
            if firm_f:
                self._last_contact = firm_f
            if firm_d:
                self._count_detected_contact(firm_d)
            kind = "wood" if st["wood"] else ("fruit" if st["fruit"] else "detected")
            self._contact_stop(ex, path, n_so, kind, t_touch=st["t_first_touch"], t_stop=st["t_stop"])
            if hit:
                self._discover_wood(hit)               # mapped AFTER reversing out (R120)
            if firm_f:
                self._discover_by_touch(firm_f)        # felt (Q17); mapped AFTER reversing out
            return False, True                         # the attempt ends as a CONTACT
        # no firm contact on the path: brushes along the whole path count (bruising), as before
        if unk and path:
            self._classify_contacts(path, unk)
        if det and path:
            self._classify_detected(path, det)
        if self._hidden_wood_on() and path:
            self._wood_contact(path, "approach")       # nothing unseen touched; known-wood proxy check only
        # 0b. N11: the grasp envelope (fingers) against unseen wood, at the end of the straight-in
        if ok and self._hidden_wood_on() and getattr(self, "GRIPPER_ENVELOPE", False):
            hit = self._wood_contact(None, "envelope", pose=pose)
            if hit:
                self.percept["contacts"] += 1
                self.percept["wood_contacts"] = self.percept.get("wood_contacts", 0) + 1
                self.percept["grasp_contacts"] = self.percept.get("grasp_contacts", 0) + 1
                self._contact_stop(ex, path, n_so, "envelope")
                self._discover_wood(hit)
                return False, True
        # 1b. R56: the grasp itself -- the gripper envelope (body + fingers closing around the
        #     target) against fruit the camera has not seen, e.g. the hidden half of a cluster
        unk = self._unknown_fruit()
        if ok and unk and getattr(self, "GRIPPER_ENVELOPE", False):
            firm, _brush = self._classify_envelope(pose, unk)
            if firm:
                self.percept["contacts"] += 1
                self.percept["grasp_contacts"] = self.percept.get("grasp_contacts", 0) + 1
                self._last_contact = firm
                self._contact_stop(ex, path, n_so, "envelope")   # the grasp: at the end of the straight-in
                self._discover_by_touch(firm)
                return False, True
        det = self._detected_fruit(exclude=self.target_idx)          # Q20, the grasp envelope
        if ok and det and getattr(self, "GRIPPER_ENVELOPE", False):
            firm, _brush = self._classify_envelope_detected(pose, det)
            if firm:
                self.percept["contacts"] += 1
                self.percept["grasp_contacts"] = self.percept.get("grasp_contacts", 0) + 1
                self._count_detected_contact(firm)
                self._contact_stop(ex, path, n_so, "envelope")   # the grasp: at the end of the straight-in
                return False, True
        # 2. the gripper is at the REPORTED position: is the fruit actually there?
        if ok and self.target_idx is not None:
            o = self.oranges[self.target_idx]
            if np.linalg.norm(np.asarray(o["pos"], float) - np.asarray(o["true_pos"], float)) > self.GRASP_TOL:
                self.percept["misses"] += 1
                o["missed"] = True
                ex["exec_s"] = ex.get("traj_s", 0.0)
                ex["missed"] = True
                return False, False
        return ok, collision

    def _after_pick(self):
        self._held_idx = self.target_idx               # the fruit now in the gripper (held-fruit contacts)
        self._last_move_path = None
        self._last_cart_path = None
        super()._after_pick()                          # retreat + carry to the basket
        unk = self._unknown_fruit()
        path = (getattr(self, "_last_cart_path", None) or []) + (getattr(self, "_last_move_path", None) or [])
        if unk and path:                               # 6-R119: the held fruit counts too
            firm, _brush = self._classify_contacts(path, unk, held=True)   # brushes: counted, no effect
            if firm:
                self.percept["carry_contacts"] += 1    # counted; the pick stands
                self._discover_by_touch(firm, charge="deposit")   # felt -> known (Q17)
        det = self._detected_fruit()                   # Q20: detected fruit on the way out
        if det and path:
            firm, _brush = self._classify_detected(path, det, held=True)
            if firm:
                self.percept["carry_contacts"] += 1    # counted; the pick stands
                self.percept["carry_contacts_detected"] = self.percept.get("carry_contacts_detected", 0) + 1
        if path and self._hidden_wood_on():            # N11: unseen wood on the way out
            hit = self._wood_contact(path, "carry", held=True)
            if hit:
                self.percept["carry_contacts"] += 1    # counted; the pick stands (as for fruit)
                self.percept["carry_wood_contacts"] = self.percept.get("carry_wood_contacts", 0) + 1
                self._discover_wood(hit, charge="deposit")

    def _primitive_dt(self, picked):
        dt = super()._primitive_dt(picked)
        if (self._last_exec or {}).get("missed"):
            dt += self.T_GRASP_RELEASE                 # the gripper closed on nothing
        return dt

    # ── Gazebo: the leaves, VISUAL ONLY (2026-11-03, user request) ──
    # The camera model's leaves (self._foliage) are drawn in Gazebo as one static model, so the
    # simulated scene contains the leaves the real tree has. No collision: they never touch the
    # arm and are not in MoveIt's planning scene. Visibility is still computed from the SAME
    # leaf geometry by vision_model.GlobalCamera.visibility -- drawing them changes no result.
    SHOW_LEAVES_IN_GAZEBO = True
    FOLIAGE_MODEL = "foliage"

    def _show_foliage_in_gazebo(self):
        if not self.SHOW_LEAVES_IN_GAZEBO or getattr(self, "_spawn_client", None) is None \
                or getattr(self, "_delete_client", None) is None:
            return                                       # offline checks: no Gazebo
        self._delete_entity(self.FOLIAGE_MODEL)          # previous tree's leaves (or a leftover)
        if self._foliage is None or len(self._foliage) == 0:
            return
        if not self._spawn_service_ready():
            self._node.get_logger().error('spawn_entity unavailable (foliage)')
            return
        req = SpawnEntity.Request()
        req.name, req.xml = self.FOLIAGE_MODEL, vm.foliage_sdf(self._foliage, self.FOLIAGE_MODEL)
        req.initial_pose.orientation.w = 1.0
        future = self._spawn_client.call_async(req)
        res = self._spawn_reply(future)                  # counts toward the Gazebo guard
        if res is None or not res.success:
            self._node.get_logger().warn(
                f'foliage spawn failed: {None if res is None else res.status_message} '
                f'(visual only; perception results are unaffected)')

    # ── Gazebo: fruit are visual-only here (see module docstring) ──
    def _spawn_orange(self, name, pos):
        sdf = ("<sdf version='1.6'><model name='%s'><static>true</static><link name='link'>"
               "<visual name='visual'><geometry><sphere><radius>%.4f</radius></sphere></geometry>"
               "<material><ambient>1 0.5 0 1</ambient><diffuse>1 0.5 0 1</diffuse></material>"
               "</visual></link></model></sdf>" % (name, float(self.ORANGE_RADIUS)))
        if not self._spawn_service_ready():
            self._node.get_logger().error('spawn_entity service unavailable')
            return False
        req = SpawnEntity.Request()
        req.name, req.xml = name, sdf
        (req.initial_pose.position.x, req.initial_pose.position.y,
         req.initial_pose.position.z) = (float(v) for v in pos)
        req.initial_pose.orientation.w = 1.0
        future = self._spawn_client.call_async(req)
        res = self._spawn_reply(future)
        if res is None or not res.success:
            self._node.get_logger().error(
                f'spawn failed for {name}: {None if res is None else res.status_message}')
            return False
        return True
