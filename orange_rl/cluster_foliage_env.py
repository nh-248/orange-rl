#!/usr/bin/env python3
"""
cluster_foliage_env.py  (v2 — honest occlusion design)

Realistic-foliage cluster env. Subclasses ClusterOrangeApproachEnv so all
validated MDP logic is inherited unchanged. BASE and OBSTACLE envs untouched.

DESIGN (citrus botany + methodological honesty):
- 5 oranges, TWO shared feeder branches over the cluster CENTROID (one
  spanning ~3 oranges, one ~2). Real citrus fruit hang from a few shared
  bearing branches, NOT one branch per fruit.
- Branches TILTED (modest angle) with genuine 3D extent.
- VALIDATION IS PHYSICAL-OVERLAP ONLY: a branch may not intersect a fruit
  or the other branch. We do NOT reject placements that make a fruit hard/
  impossible to reach -- in reality some fruit ARE unreachable behind
  foliage, and the agent must LEARN to skip them (where masking helps).
  This keeps clearing rates honest and transferable.
- Leaves NOT modelled as collisions (thin/deformable; occlude vision, not
  manipulation).
- ALL 12 candidate poses kept; NO approach-direction reward bias (keeps the
  gamma-sweep clean). Pose selection is LOGGED (ring-mapped + timed) so any
  bottom-up preference is an emergent, measured result.

Collision flags (_get_collision_map, Option 2): the 6 previously-zero dims
encode displacement vectors (branch_pos - target_pos) to the two nearest
branches -- direction + distance. Observation stays 15-dim.
"""
import time
import numpy as np
import rclpy
from gazebo_msgs.srv import SpawnEntity
from moveit_msgs.msg import PlanningScene, CollisionObject
from geometry_msgs.msg import Pose
from shape_msgs.msg import SolidPrimitive

from orange_rl.cluster_orange_approach_env import ClusterOrangeApproachEnv

# Ring mapping from base env _get_candidate_pose:
#   idx 0-3 = equatorial, 4-7 = upper, 8-11 = lower
RING_OF = (['equatorial'] * 4) + (['upper'] * 4) + (['lower'] * 4)


class ClusterFoliageEnv(ClusterOrangeApproachEnv):

    BRANCH_RADIUS  = 0.010
    BRANCH_LENGTH  = 0.26          # spans several oranges
    BRANCH_OVER    = 0.11          # above the centroid
    TILT_MIN_DEG   = 20.0
    TILT_MAX_DEG   = 45.0
    N_BRANCHES     = 2
    # env-v6 (2026-11-04, user): small sweet oranges, 65 mm (50-60 mm on the user's species,
    # 65 mm to be safe); the OnRobot 2FG7 grips at most 73 mm externally with the supplied
    # fingers (datasheet v2.0). env-v1..v5 used 0.04 (80 mm); never mix the two.
    ORANGE_RADIUS  = 0.0325
    OVERLAP_MARGIN = 0.01

    def __init__(self, n_oranges=5, cluster_radius=0.12, use_ik_mask=True,
             with_foliage=True, n_branches=None):
        super().__init__(n_oranges=n_oranges, cluster_radius=cluster_radius,
                         use_ik_mask=use_ik_mask)
        self.N_BRANCHES = n_branches if n_branches is not None else self.N_BRANCHES
        self.with_foliage = with_foliage
        self.branches = []
        self._pose_counts    = np.zeros(self.N_POSES + 1, dtype=np.int64)
        self._pose_success   = np.zeros(self.N_POSES + 1, dtype=np.int64)
        self._pose_steps_sum = np.zeros(self.N_POSES + 1, dtype=np.float64)
        # expanded observation: 15 base + 6 nearest-2-orange + 1 remaining-count
        import gymnasium as gym
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.OBS_DIM,), dtype=np.float32)

    # ── lifecycle ────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        if not self.with_foliage:
            return obs, info
        self._delete_branches()
        if self._place_branches():
            self._update_planning_scene()
            if self.use_ik_mask:
                self._cached_ik_mask = self._compute_ik_feasibility_mask()
            self._spin_once()
            obs = self._get_observation()
        return obs, info

    # ── pose logging ─────────────────────────────────────────────
    def get_pose_selection_counts(self):
        mean_steps = np.zeros_like(self._pose_steps_sum)
        nz = self._pose_success > 0
        mean_steps[nz] = self._pose_steps_sum[nz] / self._pose_success[nz]
        return self._pose_counts.copy(), self._pose_success.copy(), mean_steps

    def get_ring_summary(self):
        counts, succ, _ = self.get_pose_selection_counts()
        rings = {'equatorial': [0, 0], 'upper': [0, 0], 'lower': [0, 0]}
        for i in range(self.N_POSES):
            rings[RING_OF[i]][0] += int(counts[i])
            rings[RING_OF[i]][1] += int(succ[i])
        return rings

    def reset_pose_counts(self):
        self._pose_counts[:] = 0
        self._pose_success[:] = 0
        self._pose_steps_sum[:] = 0.0

    # ── placement: 2 shared branches over centroid ───────────────
    def _place_branches(self):
        self.branches = []
        if not self.oranges:
            return False
        centroid = np.mean([o["pos"] for o in self.oranges], axis=0).astype(np.float32)
        for k in range(self.N_BRANCHES):
            placed = False
            for attempt in range(40):
                pos, quat, axis = self._sample_branch(centroid, k)
                if pos is None:
                    continue
                if not self._physically_clear(pos, axis):
                    continue
                name = f"branch_{k}"
                if not self._spawn_branch(name, pos, quat):
                    continue
                self._add_branch_to_scene(name, pos, quat)
                self._spin_once()
                self.branches.append({"name": name, "pos": pos, "quat": quat, "axis": axis})
                placed = True
                break
            if not placed:
                self._node.get_logger().warn(
                    f'branch_{k}: no non-overlapping placement in 40 tries')
        return len(self.branches) > 0

    def _sample_branch(self, centroid, k):
        side = self.np_random.uniform(0.02, 0.06) * (1 if k == 0 else -1)
        ang0 = self.np_random.uniform(0, 2 * np.pi)
        pos = np.array([
            centroid[0] + side * np.cos(ang0),
            centroid[1] + side * np.sin(ang0),
            centroid[2] + self.BRANCH_OVER,
        ], dtype=np.float32)
        if not self._is_in_workspace(pos):
            return None, None, None
        tilt = np.deg2rad(self.np_random.uniform(self.TILT_MIN_DEG, self.TILT_MAX_DEG))
        azim = self.np_random.uniform(0, 2 * np.pi)
        quat = self._tilt_quat(tilt, azim)
        axis = np.array([np.sin(tilt) * np.cos(azim),
                         np.sin(tilt) * np.sin(azim),
                         np.cos(tilt)], dtype=np.float32)
        return pos, quat, axis

    @staticmethod
    def _tilt_quat(tilt, azim):
        kx, ky, kz = -np.sin(azim), np.cos(azim), 0.0
        s = np.sin(tilt / 2.0)
        return (kx * s, ky * s, kz * s, np.cos(tilt / 2.0))

    def _physically_clear(self, pos, axis):
        half = self.BRANCH_LENGTH / 2.0
        p0 = pos - axis * half
        p1 = pos + axis * half
        for o in self.oranges:
            if self._seg_point_dist(p0, p1, o["pos"]) < (
                    self.BRANCH_RADIUS + self.ORANGE_RADIUS + self.OVERLAP_MARGIN):
                return False
        for b in self.branches:
            if np.linalg.norm(pos - b["pos"]) < (2 * self.BRANCH_RADIUS + 0.03):
                return False
        return True

    @staticmethod
    def _seg_point_dist(a, b, p):
        ab = b - a
        t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9), 0.0, 1.0)
        proj = a + t * ab
        return float(np.linalg.norm(p - proj))

    # ── Option-2 collision flags ─────────────────────────────────
    def _get_collision_map(self):
        out = np.zeros(6, dtype=np.float32)
        if not self.branches or self.orange_position is None:
            return out
        tgt = np.asarray(self.orange_position, dtype=np.float32)
        disps = sorted((b["pos"] - tgt for b in self.branches),
                       key=lambda d: np.linalg.norm(d))
        for i, d in enumerate(disps[:2]):
            out[i * 3:(i + 1) * 3] = d
        return out

    # ── Gazebo + scene ───────────────────────────────────────────
    def _add_branch_to_scene(self, name, pos, quat, length=None, radius=None):
        # length/radius: the branch's OWN size (2026-10-18 fix). Before, every branch went to
        # MoveIt at the class BRANCH_LENGTH (0.26 m) while the full tree spawns its laterals
        # in Gazebo at random lengths 0.15-0.30 m: MoveIt had phantom wood beyond the short
        # laterals and missed up to 2 cm of the long ones (results ledger R20).
        scene = PlanningScene(); scene.is_diff = True
        obj = CollisionObject()
        obj.header.frame_id = "base_link"
        obj.id = f"col_{name}"
        shape = SolidPrimitive()
        shape.type = SolidPrimitive.CYLINDER
        shape.dimensions = [float(self.BRANCH_LENGTH if length is None else length),
                            float(self.BRANCH_RADIUS if radius is None else radius)]
        p = Pose()
        p.position.x, p.position.y, p.position.z = map(float, pos)
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = map(float, quat)
        obj.primitives.append(shape)
        obj.primitive_poses.append(p)
        obj.operation = CollisionObject.ADD
        scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        time.sleep(0.15)

    def _remove_branch_from_scene(self, name):
        scene = PlanningScene(); scene.is_diff = True
        obj = CollisionObject()
        obj.header.frame_id = "base_link"
        obj.id = f"col_{name}"
        obj.operation = CollisionObject.REMOVE
        scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        time.sleep(0.1)

    def _spawn_branch(self, name, pos, quat):
        sdf = f"""
        <sdf version='1.6'>
          <model name='{name}'>
            <static>true</static>
            <link name='link'>
              <visual name='visual'>
                <geometry><cylinder>
                  <radius>{self.BRANCH_RADIUS}</radius>
                  <length>{self.BRANCH_LENGTH}</length>
                </cylinder></geometry>
                <material>
                  <ambient>0.33 0.22 0.12 1</ambient>
                  <diffuse>0.33 0.22 0.12 1</diffuse>
                </material>
              </visual>
              <collision name='collision'>
                <geometry><cylinder>
                  <radius>{self.BRANCH_RADIUS}</radius>
                  <length>{self.BRANCH_LENGTH}</length>
                </cylinder></geometry>
              </collision>
            </link>
          </model>
        </sdf>"""
        if not self._spawn_service_ready():
            self._node.get_logger().error('spawn_entity service unavailable')
            return False
        req = SpawnEntity.Request()
        req.name = name
        req.xml = sdf
        req.initial_pose.position.x = float(pos[0])
        req.initial_pose.position.y = float(pos[1])
        req.initial_pose.position.z = float(pos[2])
        req.initial_pose.orientation.x = float(quat[0])
        req.initial_pose.orientation.y = float(quat[1])
        req.initial_pose.orientation.z = float(quat[2])
        req.initial_pose.orientation.w = float(quat[3])
        future = self._spawn_client.call_async(req)
        res = self._spawn_reply(future)
        if res is None:
            self._node.get_logger().error(
                f'spawn call timed out / returned no result for {name}')
            return False
        if not res.success:
            self._node.get_logger().error(
                f'spawn of {name} rejected by Gazebo: {res.status_message}')
            return False
        return True

    def _delete_branches(self):
        for b in self.branches:
            self._delete_entity(b["name"])
            self._remove_branch_from_scene(b["name"])
        self.branches = []

    def close(self):
        self._delete_branches()
        super().close()

    # ═══════════════════════════════════════════════════════════════
    # OBSERVATION EXPANSION (15 -> 22) + CORRIDOR-AWARE MASKING
    # Added for the foliage study. Base/obstacle envs are unaffected.
    #
    #   dims  0-2   current target xyz          (inherited)
    #   dims  3-8   joint angles                (inherited)
    #   dims  9-14  branch vectors (2 nearest)  (foliage _get_collision_map)
    #   dims 15-17  displacement to 1st nearest remaining orange
    #   dims 18-20  displacement to 2nd nearest remaining orange
    #   dim  21     number of remaining (un-picked) oranges
    # ═══════════════════════════════════════════════════════════════
    OBS_DIM      = 22
    WRIST_RADIUS = 0.05        # clearance for the pre-grasp->fruit corridor (relaxed
                               # from 0.05 -- the corridor mask was over-rejecting poses;
                               # MoveIt's real planner still guards actual collisions)

    # ── 22-dim observation ───────────────────────────────────────
    def _get_observation(self):
        base = super()._get_observation()          # 15-dim (incl. branch flags)
        neigh = np.zeros(6, dtype=np.float32)       # nearest-2 remaining oranges
        if self.orange_position is not None:
            tgt = np.asarray(self.orange_position, dtype=np.float32)
            others = [o for o in self.oranges
                      if not o["picked"] and o is not self._current_orange()]
            others.sort(key=lambda o: np.linalg.norm(o["pos"] - tgt))
            for i, o in enumerate(others[:2]):
                neigh[i * 3:(i + 1) * 3] = (o["pos"] - tgt).astype(np.float32)
        n_remaining = np.float32(sum(1 for o in self.oranges if not o["picked"]))
        return np.concatenate([base, neigh, [n_remaining]]).astype(np.float32)

    def _current_orange(self):
        if self.target_idx is not None and 0 <= self.target_idx < len(self.oranges):
            return self.oranges[self.target_idx]
        return None

    # ── corridor clearance: pre-grasp -> fruit must be clear ─────
    def _corridor_clear(self, pose):
        """The straight segment from the pre-grasp pose to the current
        orange centre must clear all branches and all OTHER un-picked
        oranges by WRIST_RADIUS + obstacle radius. This enforces that the
        wrist+gripper can actually reach the fruit along the approach axis
        (not just that the standoff configuration is IK-feasible)."""
        if self.orange_position is None:
            return True
        a = np.asarray(pose[:3], dtype=np.float32)
        b = np.asarray(self.orange_position, dtype=np.float32)
        # vs branches (segment-to-segment via sampled points on the corridor)
        for br in self.branches:
            half = self.BRANCH_LENGTH / 2.0
            p0 = br["pos"] - br["axis"] * half
            p1 = br["pos"] + br["axis"] * half
            if self._seg_seg_dist(a, b, p0, p1) < (self.WRIST_RADIUS + self.BRANCH_RADIUS):
                return False
        # vs other un-picked oranges
        cur = self._current_orange()
        for o in self.oranges:
            if o["picked"] or o is cur:
                continue
            if self._seg_point_dist(a, b, o["pos"]) < (self.WRIST_RADIUS + self.ORANGE_RADIUS):
                return False
        return True

    @staticmethod
    def _seg_seg_dist(p1, p2, p3, p4):
        """Minimum distance between segments p1p2 and p3p4 (sampled)."""
        ts = np.linspace(0.0, 1.0, 8)
        best = np.inf
        seg1 = [p1 + t * (p2 - p1) for t in ts]
        for s in seg1:
            d = ClusterFoliageEnv._seg_point_dist(p3, p4, s)
            if d < best:
                best = d
        return best

    # ── corridor-aware mask + feasibility ───────────────────────
    def _is_pose_feasible(self, pose):
        if not super()._is_pose_feasible(pose):
            return False
        return self._corridor_clear(pose)


    # ═══════════════════════════════════════════════════════════════
    # SMARTER ABANDONMENT (foliage only) — full step() override.
    #
    # The base env abandons an orange after 4 consecutive failures. Under
    # dense foliage a greedy/random agent can burn failures on a REACHABLE
    # orange and give up too early. Here an orange is abandoned only when it
    # is GENUINELY stuck:
    #     zero legal poses remain (truly unreachable, principled), OR
    #     FAIL_BUDGET consecutive failures (safety valve vs. a legal-but-
    #     always-failing pose).
    # This mirrors the base step() exactly EXCEPT the two abandonment gates
    # (was `>= 4`), so honest unreachable-fruit skipping is preserved while
    # the agent exhausts real options first. Base/obstacle envs untouched.
    # Pose logging is handled here (parent's step is NOT called).
    # ═══════════════════════════════════════════════════════════════
    FAIL_BUDGET = 6

    def _should_abandon(self):
        """Abandon iff genuinely stuck: no legal pose OR failure budget hit."""
        if self._consecutive_failures >= self.FAIL_BUDGET:
            return True
        # _pose_masks, NOT action_masks: in the hierarchical env action_masks() is the
        # HIGH-level fruit mask (bug until 2026-10-02: this checked fruit slots 0-11).
        m = self._pose_masks()
        return not np.any(m[:self.N_POSES])

    def _after_pick(self):
        """Hook run after every successful pick. No-op here; the full-tree env
        overrides it to carry the fruit to the collection basket."""
        pass

    # ── outcome + failed-pose bookkeeping (2026-10-02) ──
    def _record_failure(self, a, kind):
        """FAILED-POSE MEMORY: a pose that just failed for this target is masked for it
        until the planning problem changes -- the ARM MOVES or a pick changes the SCENE
        (with the basket, every attempt starts from the same deposit pose, so arm motion
        alone is not enough). Without this the deterministic low level sees an identical
        observation after a plan failure and re-picks the same pose until FAIL_BUDGET.
        kind: 'plan_fail' (infeasible/plan failure) or 'contact'."""
        if self.target_idx is None:
            return
        o = self.oranges[self.target_idx]
        o.setdefault("failed_poses", set()).add(int(a))
        o["failed_cfg"] = np.array(self._joint_positions, dtype=np.float32).copy()
        o["failed_version"] = self._scene_version
        o["last_failure"] = kind

    def _defer_target(self, outcome):
        """Defer the current target and record WHY the attempt ended, so the high level
        can apply the right revival rule: 'blocked' (no feasible pose -> wait for a
        nearby occluder to go), 'plan_fail' (retry after the arm moves, other poses),
        'contact' (as plan_fail, stricter cap)."""
        if self.target_idx is None:
            return
        o = self.oranges[self.target_idx]
        o["deferred_at"] = self._scene_version
        o["was_deferred"] = True            # for defer-and-return metric
        o["last_outcome"] = outcome
        o["n_defer"] = int(o.get("n_defer", 0)) + 1    # attempt-end marker (R54; read-only elsewhere)

    def step(self, action):
        a = int(action)
        # pose-selection logging
        if 0 <= a <= self.N_POSES:
            self._pose_counts[a] += 1

        self.step_count += 1
        truncated = self.step_count >= self.max_steps

        # ── skip ─────────────────────────────────────────────────
        if a == self.N_POSES:
            reward = -0.5
            self._consecutive_skips += 1                              # NEW
            self._consecutive_failures = 0
            if self.target_idx is not None:
                # 'blocked' only if NO pose is geometrically feasible; if poses are
                # merely masked by earlier plan failures, it's a plan_fail deferral.
                raw = self._pose_masks(apply_failed=False)
                if not np.any(raw[:self.N_POSES]):
                    why = "blocked"                  # no pose is geometrically feasible
                elif getattr(self, "LL_FREE_SKIP", False) and np.any(self._pose_masks()[:self.N_POSES]):
                    why = "dropped"                  # R58: a v4 pose selector CHOSE not to try (a pose
                                                     # was available): not worth its time at rho
                else:
                    why = "plan_fail"                # poses masked by earlier failures here
                self._defer_target(why)
            self._advance_after_resolved()
            terminated = self._cluster_cleared()
            if terminated or truncated:                          # NEW
                reward -= self._terminal_unpicked_penalty()      # NEW
            self._spin_once()
            return self._get_observation(), reward, terminated, truncated, {"skipped": True}

        target_pose = self._get_candidate_pose(a)

        # ── pre-motion feasibility (incl. corridor via our override) ─
        if not self._is_pose_feasible(target_pose):
            reward = -1.0
            self._consecutive_failures += 1
            self._record_failure(a, "plan_fail")
            terminated = False
            if self._should_abandon():
                # DEFER (was permanent resolve): a plan/feasibility failure is often
                # TRANSIENT (crowded planning space, bad arm config) -> defer and retry
                # later; the high level's per-type caps abandon the persistently-stuck.
                self._defer_target("plan_fail")
                self._advance_after_resolved()
                self._consecutive_failures = 0
                terminated = self._cluster_cleared()
            if terminated or truncated:                          # NEW
                reward -= self._terminal_unpicked_penalty()      # NEW
            self._spin_once()
            return self._get_observation(), reward, terminated, truncated, {}

        # ── execute ──────────────────────────────────────────────
        success, collision = self._execute_approach(target_pose)
        if collision:
            # PENALISE, DON'T TERMINATE (2026-10-02): a contact is a costly failed
            # attempt, not the end of the harvest. Kept at -10 so sanity/diagnostic
            # counters (which key on reward == -10) still count it. Handled like a
            # plan failure: counts toward FAIL_BUDGET and defers the fruit if stuck.
            # NOTE: currently near-dead code -- IK is collision-aware, so in-collision
            # goals return None -> plan-fail. Becomes live for contacts with UNSEEN
            # fruit in the perception env.
            reward = -10.0
            self._consecutive_failures += 1
            self._record_failure(a, "contact")
            terminated = False
            if self._should_abandon():
                self._defer_target("contact")
                self._advance_after_resolved()
                self._consecutive_failures = 0
                terminated = self._cluster_cleared()
            if terminated or truncated:
                reward -= self._terminal_unpicked_penalty()
            self._spin_once()
            return self._get_observation(), reward, terminated, truncated, {"collision": True}

        if success:
            reward = 10.0
            self._consecutive_failures = 0
            self._consecutive_skips = 0        # NEW: a pick breaks the skip streak-aug26
            self._pose_success[a] += 1
            self._pose_steps_sum[a] += self.step_count
            self._remove_current_orange()
            self._advance_after_resolved()
            terminated = self._cluster_cleared()
            self._update_planning_scene()
            self._after_pick()                 # e.g. carry to the basket (full-tree env)
            if terminated or truncated:                          # NEW
                reward -= self._terminal_unpicked_penalty()      # NEW
            self._spin_once()
            return self._get_observation(), reward, terminated, truncated, {}

        # ── planning failure (no motion) ─────────────────────────
        reward = -0.1
        self._consecutive_failures += 1
        self._record_failure(a, "plan_fail")
        terminated = False
        if self._should_abandon():
            # DEFER (was permanent resolve): plan failure is usually transient -> retry
            # later (arm moved -> failed poses cleared); per-type caps abandon the stuck.
            self._defer_target("plan_fail")
            self._advance_after_resolved()
            self._consecutive_failures = 0
            terminated = self._cluster_cleared()
        if terminated or truncated:                          # NEW
            reward -= self._terminal_unpicked_penalty()      # NEW
        self._spin_once()
        return self._get_observation(), reward, terminated, truncated, {}

    # ═══════════════════════════════════════════════════════════════
    # PHYSICS/REACH FIXES (foliage only) — ground collision object,
    # wider reach bounds, higher cluster. Base/obstacle envs unaffected.
    #
    #  - Ground: base env does NOT model the floor, so motion planning can
    #    drive links through z=0 (heavy glitching / joint separation). We
    #    add a large static ground box at z=0 so IK + planning avoid it.
    #  - Reach: the base per-axis mask box (x,z max 0.85) is a crude under-
    #    approximation of the arm's true reach. We widen to 0.95, closer to
    #    the radial reach limit already used in _is_in_workspace.
    #  - Cluster height: raised to 0.40-0.90 (was 0.40-0.70) so fruit sit
    #    nearer chest height, distributing poses better and reducing low/
    #    near-ground approaches.
    # ═══════════════════════════════════════════════════════════════
    GROUND_Z       = 0.0
    GROUND_SIZE    = 2.0       # large flat box side length (m)
    GROUND_THICK   = 0.02
    REACH_MAX      = 0.85      # flange reach radius from the shoulder (workspace pre-filter)
    SHOULDER_POS   = np.array([0.0, 0.0, 0.163], dtype=np.float32)   # UR5e shoulder in base_link
    POSE_MIN_Z     = 0.27      # flange floor margin above the platform surface
    POSE_MIN_RADIAL = 0.10     # flange must not be inside the robot's own column

    # ── TWO-STAGE APPROACH (2026-10-05) ──
    # Free-space planning straight to a grasp pose INSIDE the canopy failed for ~half of
    # the approaches (planner benchmark --quick: no path in 4 s for any planner). Instead:
    # plan in free space to a STAND-OFF pose STANDOFF_DIST back along the approach line
    # (outside the canopy), then move straight in (Cartesian) along the corridor that the
    # mask has already checked. The corridor therefore starts at the stand-off point, and
    # the stand-off must itself be inside the workspace.
    # PARKED 2026-10-05 (False): in Gazebo it did not raise planning success (benchmark 40%
    # both ways), lowered sanity pose-attempt success (51% -> 38%) and cost ~+27% motion
    # time per pick (two stops + slow straight-line move). Its one benefit -- ~11-12 cm
    # median clearance vs ~2 cm -- may matter on the REAL tree; revisit there.
    TWO_STAGE     = False
    STANDOFF_DIST = 0.15       # m, stand-off -> pre-grasp distance along the approach line

    def _standoff_point(self, pose):
        """Flange position STANDOFF_DIST back from `pose` along the approach line (away
        from the current target fruit). Returns `pose` itself if there is no target."""
        p = np.asarray(pose[:3], dtype=np.float32)
        if self.orange_position is None:
            return p
        d = np.asarray(self.orange_position, dtype=np.float32) - p
        n = float(np.linalg.norm(d))
        return p if n < 1e-6 else (p - d / n * self.STANDOFF_DIST).astype(np.float32)

    def _pose_in_workspace(self, pose):
        """Cheap SYMMETRIC workspace pre-filter before IK (2026-10-04). Replaces an
        axis-aligned box (x in (0.1, 0.85), |y| < 0.6, z in (0.27, 0.85)) inherited
        from the old foliage layout, whose cluster sat along +x: with the full tree
        along +y it made every pose for fruit left of x ~ -0.12 infeasible, i.e. the
        whole left half of the canopy was unreachable before IK was even asked.
        With TWO_STAGE, the stand-off point must pass the same test."""
        pts = [np.asarray(pose[:3], dtype=np.float32)]
        if self.TWO_STAGE and self.orange_position is not None:
            pts.append(self._standoff_point(pose))
        return all(p[2] >= self.POSE_MIN_Z
                   and float(np.linalg.norm(p - self.SHOULDER_POS)) <= self.REACH_MAX
                   and float(np.hypot(p[0], p[1])) >= self.POSE_MIN_RADIAL
                   for p in pts)

    def _sample_cluster_centre(self):
        for _ in range(200):
            c = np.array([
                self.np_random.uniform(0.42, 0.66),
                self.np_random.uniform(-0.25, 0.25),
                self.np_random.uniform(0.40, 0.82),     # raised from 0.70
            ], dtype=np.float32)
            if self._is_in_workspace(c):
                return c
        # fallback: a safe central point
        return np.array([0.5, 0.0, 0.6], dtype=np.float32)

    def action_masks(self):
        # LOW-LEVEL mask (12 poses + skip). Low-level code must call _pose_masks()
        # EXPLICITLY: the hierarchical env overrides action_masks() with its
        # HIGH-level fruit mask, and SB3 needs that name for the sequencer.
        return self._pose_masks()

    def _pose_masks(self, apply_failed=True):
        # workspace pre-filter (symmetric reach sphere), then IK, then corridor
        masks = np.ones(self.N_POSES + 1, dtype=bool)
        for i in range(self.N_POSES):
            if not self._pose_in_workspace(self._get_candidate_pose(i)):
                masks[i] = False
        if self.use_ik_mask:
            if (self._mask_config is None or
                    not np.allclose(self._joint_positions, self._mask_config, atol=1e-4)):
                self._cached_ik_mask = self._compute_ik_feasibility_mask()
            masks[:self.N_POSES] = masks[:self.N_POSES] & self._cached_ik_mask
        # corridor check (foliage)
        for i in range(self.N_POSES):
            if masks[i] and not self._corridor_clear(self._get_candidate_pose(i)):
                masks[i] = False
        # FAILED-POSE MASKING (see _record_failure): poses that already failed for this
        # target in the SAME planning problem (same arm configuration AND same scene)
        # are masked; once either changes, the memory is cleared.
        if apply_failed and self.target_idx is not None:
            o = self.oranges[self.target_idx]
            fcfg = o.get("failed_cfg")
            if fcfg is not None:
                if (np.allclose(self._joint_positions, fcfg, atol=1e-3)
                        and o.get("failed_version") == self._scene_version):
                    for k in o.get("failed_poses", ()):
                        masks[k] = False
                else:
                    o["failed_poses"], o["failed_cfg"] = set(), None
        # Skip is legal ONLY when the current target has NO feasible pose right now:
        # you may defer a fruit you genuinely can't reach this step, but NOT one you
        # could pick. This removes skip as an escape hatch whenever picking is possible,
        # which kills the self-reinforcing skip-attractor (the agent can no longer flood
        # the buffer with cheap skips). Truly-unreachable fruit still get deferred, and
        # there is always >=1 legal action (skip becomes legal exactly when no pose is).
        any_pose_feasible = bool(np.any(masks[:self.N_POSES]))
        # LL_FREE_SKIP (low level v4, R54): skip = "drop this fruit now" is ALWAYS legal. Under the
        # shared reward 10*(pick - rho*dt) skipping is no longer a cheap escape (it earns nothing and
        # costs its decision time), so the restriction above is not needed; the pose selector drops
        # a fruit exactly when its expected pick is not worth its time at the orchard rate.
        masks[self.N_POSES] = True if getattr(self, "LL_FREE_SKIP", False) else not any_pose_feasible
        return masks

    def _add_ground_to_scene(self):
        scene = PlanningScene(); scene.is_diff = True
        obj = CollisionObject()
        obj.header.frame_id = "base_link"
        obj.id = "ground_plane"
        shape = SolidPrimitive()
        shape.type = SolidPrimitive.BOX
        shape.dimensions = [self.GROUND_SIZE, self.GROUND_SIZE, self.GROUND_THICK]
        p = Pose()
        p.position.x = 0.0
        p.position.y = 0.0
        p.position.z = self.GROUND_Z - self.GROUND_THICK / 2.0   # top face at z=0
        p.orientation.w = 1.0
        obj.primitives.append(shape)
        obj.primitive_poses.append(p)
        obj.operation = CollisionObject.ADD
        scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        time.sleep(0.1)

    def _update_planning_scene(self):
        super()._update_planning_scene()      # base env: oranges + gripper
        for b in self.branches:               # foliage: feeder branches, at their own size
            self._add_branch_to_scene(b["name"], b["pos"], b["quat"],
                                      length=b.get("length"), radius=b.get("radius"))
        self._add_ground_to_scene()           # foliage: ground plane at z=0

    # ═══════════════════════════════════════════════════════════════
    # GRASP-REACHABILITY TARGETING (foliage only)
    #
    # Base env: candidate pose = FLANGE (tool0) at a 22cm radial standoff.
    # IK then only verifies the flange can reach the standoff -- it never
    # checks that the GRIPPER can actually reach the fruit to grasp it.
    #
    # Foliage reformulation: candidate pose = the FLANGE position such that
    # the GRIPPER TIP (which extends GRIPPER_LEN along tool0's +z, and z
    # points at the orange per _get_approach_orientation) lands at the GRASP
    # POINT on the orange. IK-feasible therefore means "the arm can place the
    # gripper to GRASP this orange" -- graspability, not just standoff reach.
    #
    # Geometry: keep the ring/azimuth DIRECTION from the base candidate, but
    # set the flange position along that approach direction so the gripper
    # tip reaches (orange_surface + small grasp inset). This is orientation-
    # aware: the direction (and thus the gripper's z-axis) rotates per pose,
    # so the offset is applied along the true approach axis, not a fixed axis.
    #
    # NOTE: foliage-only. Base/obstacle envs keep flange-standoff targeting,
    # so their results stay valid. The paper frames this as a progression:
    # pre-grasp reachability (baseline/obstacle) -> grasp reachability (foliage).
    # ═══════════════════════════════════════════════════════════════
    GRIPPER_LEN   = 0.144      # flange -> gripper tip along tool0 +z (m)
    GRASP_INSET   = 0.02       # gripper tip stops this far into/at fruit surface

    def _get_candidate_pose(self, action_index):
        # 1. get the base candidate (flange at 22cm standoff) to reuse its
        #    ring/azimuth geometry and hence the APPROACH DIRECTION.
        base_pose = super()._get_candidate_pose(action_index)
        direction = self.orange_position - base_pose      # points standoff -> orange
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            return base_pose
        direction = direction / norm                      # unit approach axis
        # 2. we want the GRIPPER TIP at (orange_surface + inset) along the
        #    approach axis. Gripper tip = flange + GRIPPER_LEN*direction
        #    (tool0 +z points along `direction` per _get_approach_orientation).
        #    So flange = grip_point - GRIPPER_LEN*direction.
        orange_r = self.ORANGE_RADIUS
        grip_point = self.orange_position - direction * (orange_r + self.GRASP_INSET)
        flange = grip_point - direction * self.GRIPPER_LEN
        return flange.astype(np.float32)
