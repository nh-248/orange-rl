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
  - Wood (trunk, scaffolds, laterals) is known to the planner. Next step: only the wood
    the camera has seen.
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
import numpy as np

from gazebo_msgs.srv import SpawnEntity
import rclpy

from orange_rl import vision_model as vm
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv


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

    # ── lifecycle ────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        _obs, info = super().reset(seed=seed, options=options)   # tree, census on the TRUTH
        self._init_perception()
        info["known"] = self.percept["detected"]
        return self._get_observation(), info

    def _init_perception(self):
        g = vm.tree_geometry(self)                    # o["pos"] is still the truth here
        truth = g["fruit"]
        self._wood = g["wood"]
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
        for o in self.oranges:
            o["brushes"], o["brush_max"] = 0, 0.0
        self._observe()
        self.percept["detected_at_start"] = self.percept["detected"]
        self._update_planning_scene()                 # drop undetected fruit from the scene
        self._access_key = None

    # ── sensing ──────────────────────────────────────────────────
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
        if changed:
            self._scene_version += 1                  # the planning problem changed
            self._access_key = None
        return changed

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
            return obs, reward, terminated, truncated, self._percept_info(info)
        if 0 <= idx < len(self.oranges) and self.oranges[idx].get("missed"):
            self.oranges[idx]["resolved"] = True       # given up: estimate not good enough
        if self._observe():
            self._update_planning_scene()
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

    def _classify_contacts(self, path, unk):
        """Q17 severity rule. unk = [(index, orange)] of undetected fruit; path = executed joint
        path. Returns (firm, brush): indices of firm contacts and of brushes. Brushes are
        counted here (bruising risk); firm contacts are left to the caller."""
        if not unk or not path:
            return [], []
        d = vm.path_min_dist(path, [o["true_pos"] for _, o in unk])
        firm, brush = [], []
        for (i, o), di in zip(unk, d):
            if not di < self.CONTACT_CLEARANCE:
                continue
            depth = float(self.CONTACT_CLEARANCE - di)
            stem = float(o.get("stem", self.FIRM_DEPTH_DEFAULT))
            if self.CONTACT_RULE != "severity" or depth > stem:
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

    def _severity(self, items, depths):
        """(firm, brush) from [(i, o)] and their contact depths (<= 0: no contact); brushes counted."""
        firm, brush = [], []
        for (i, o), depth in zip(items, depths):
            if not depth > 0:
                continue
            stem = float(o.get("stem", self.FIRM_DEPTH_DEFAULT))
            if self.CONTACT_RULE != "severity" or depth > stem:
                firm.append(i)
            else:
                brush.append(i)
                o["brushes"] = o.get("brushes", 0) + 1
                o["brush_max"] = max(float(o.get("brush_max", 0.0)), float(depth))
                self.percept["brushes"] = self.percept.get("brushes", 0) + 1
                self.percept["brushes_detected"] = self.percept.get("brushes_detected", 0) + 1
                self.percept.setdefault("brush_depths", []).append(float(depth))
        return firm, brush

    def _classify_detected(self, path, det):
        """Q20 along an executed joint path: (firm, brush) among detected fruit `det`."""
        if not det or not path or not self.DETECTED_CONTACTS:
            return [], []
        C = self.CONTACT_CLEARANCE
        d_true = vm.path_min_dist(path, [o["true_pos"] for _, o in det])
        d_rep = vm.path_min_dist(path, [o["pos"] for _, o in det])
        return self._severity(det, np.maximum(0.0, C - d_true) - np.maximum(0.0, C - d_rep))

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
        return self._severity(det, np.maximum(0.0, R - d_true) - np.maximum(0.0, R - d_rep))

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
        firm, brush = [], []
        for (i, o), di in zip(unk, d):
            if not di < self.ORANGE_RADIUS:
                continue
            depth = float(self.ORANGE_RADIUS - di)
            stem = float(o.get("stem", self.FIRM_DEPTH_DEFAULT))
            if self.CONTACT_RULE != "severity" or depth > stem:
                firm.append(i)
            else:
                brush.append(i)
                o["brushes"] = o.get("brushes", 0) + 1
                o["brush_max"] = max(float(o.get("brush_max", 0.0)), depth)
                self.percept["brushes"] = self.percept.get("brushes", 0) + 1
                self.percept.setdefault("brush_depths", []).append(depth)
        return firm, brush

    def _discover_by_touch(self, idxs):
        """Q17: fruit the arm touched are now known (true position + the fixed touch error),
        go into the planning scene at once and become selectable. Called from inside the
        motion (_execute_approach / _after_pick), so it happens BEFORE step()'s post-option
        look and final look. A later camera detection with any visible share refines the
        estimate (seen_frac 0). Returns the number of newly known fruit."""
        if not self.TOUCH_DISCOVERY or self.CONTACT_RULE == "old":
            return 0
        new = 0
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
        if new:
            self.percept["touch_discovered"] = self.percept.get("touch_discovered", 0) + new
            self.percept["detected"] = sum(1 for o in self.oranges if not o["unknown"])
            self._scene_version += 1                  # the planning problem changed
            self._access_key = None
            self._mask_config = None
            self._update_planning_scene()             # the next attempt plans around them
        return new

    def _execute_approach(self, pose):
        ok, collision = super()._execute_approach(pose)
        ex = self._last_exec or {}
        if ex.get("error_code") != 1:                  # nothing was executed
            return ok, collision
        # 1. did the executed path touch a fruit the planner did not know about?
        unk = self._unknown_fruit()
        if unk and ex.get("path"):
            firm, _brush = self._classify_contacts(ex["path"], unk)   # brushes: counted, no effect
            if firm:
                self.percept["contacts"] += 1
                self._last_contact = firm
                ex["exec_s"] = ex.get("traj_s", 0.0)   # the motion happened: charge its time
                self._discover_by_touch(firm)          # ...and the contact was felt (Q17)
                return False, True                     # the attempt ends as a CONTACT
        # 1a. Q20: ...or the TRUE surface of a fruit the planner knew only at its camera estimate?
        det = self._detected_fruit(exclude=self.target_idx)
        if det and ex.get("path"):
            firm, _brush = self._classify_detected(ex["path"], det)
            if firm:
                self.percept["contacts"] += 1
                self._count_detected_contact(firm)
                ex["exec_s"] = ex.get("traj_s", 0.0)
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
                ex["exec_s"] = ex.get("traj_s", 0.0)
                self._discover_by_touch(firm)
                return False, True
        det = self._detected_fruit(exclude=self.target_idx)          # Q20, the grasp envelope
        if ok and det and getattr(self, "GRIPPER_ENVELOPE", False):
            firm, _brush = self._classify_envelope_detected(pose, det)
            if firm:
                self.percept["contacts"] += 1
                self.percept["grasp_contacts"] = self.percept.get("grasp_contacts", 0) + 1
                self._count_detected_contact(firm)
                ex["exec_s"] = ex.get("traj_s", 0.0)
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
        self._last_move_path = None
        self._last_cart_path = None
        super()._after_pick()                          # retreat + carry to the basket
        unk = self._unknown_fruit()
        path = (getattr(self, "_last_cart_path", None) or []) + (getattr(self, "_last_move_path", None) or [])
        if unk and path:
            firm, _brush = self._classify_contacts(path, unk)       # brushes: counted, no effect
            if firm:
                self.percept["carry_contacts"] += 1    # counted; the pick stands
                self._discover_by_touch(firm)          # felt -> known (Q17)
        det = self._detected_fruit()                   # Q20: detected fruit on the way out
        if det and path:
            firm, _brush = self._classify_detected(path, det)
            if firm:
                self.percept["carry_contacts"] += 1    # counted; the pick stands
                self.percept["carry_contacts_detected"] = self.percept.get("carry_contacts_detected", 0) + 1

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
