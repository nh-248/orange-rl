#!/usr/bin/env python3
"""
cluster_orange_approach_env.py

MDP version of OrangeApproachEnv.

WHAT CHANGED vs orange_approach_env.py, and WHY
-----------------------------------------------
1. One episode = one CLUSTER of N oranges (not a single orange).
   -> spawns a small cluster; the agent must clear it.

2. SUCCESS IS NO LONGER TERMINAL.  (this is the single lever)
   On a successful pick we remove that orange, LEAVE THE ARM WHERE IT
   ENDED, advance to the next orange, and CONTINUE the same episode.
   -> the pose chosen for orange i sets the arm config from which
      orange i+1 must be reached, so choices now have in-episode
      downstream consequences. That is what makes this a genuine MDP
      rather than a (contextual) bandit, and what justifies a value-
      based RL method (Double DQN) over a one-shot classifier.

3. Hard-reset-to-home happens ONCE PER EPISODE (cluster start) only.
   Within an episode the arm carries over between picks naturally,
   because step() never resets it.

4. IK is now SEEDED from the current joint state via /compute_ik, and
   the goal is sent in JOINT space (nearest solution) instead of as a
   raw Cartesian pose. This removes 360-degree base spins, keeps
   motions short/deterministic, and stops IK noise from corrupting the
   carried-over joint observation. (See note on collision scoring below.)

5. Next-target selection is NEAREST-BY-DISTANCE from the current tool0
   position (via TF), not spawn order. This is what makes "the pose I
   chose for orange i" actually determine which orange is easiest to
   reach next.

6. Reward is FLAT (+10 per pick, no step-count decay) and kept flat
   DELIBERATELY. The headline experiment is a gamma-sweep
   (gamma = 0, 0.5, 0.9, 0.99, 1.0): with gamma < 1, a +10 collected
   sooner is worth more than the same +10 collected later, so the
   discount factor alone already creates pressure to clear the cluster
   efficiently -- with no hand-tuned shaping term. Adding a per-step
   penalty would inject a SECOND, gamma-independent pressure toward
   speed, contaminating the sweep: you'd no longer be able to attribute
   any efficiency gain purely to foresight. At gamma = 1 the agent is
   genuinely indifferent between a fast and a slow clear (both net the
   same total reward) -- that is the correct, predicted behaviour at
   that corner, not a bug, and it's included in the sweep deliberately
   as the "indifferent to speed" reference point.

The observation shape (15) and action space (13) are UNCHANGED, so the
existing MaskedDQN / training / masking code works without modification.
The 3 "orange" dims now hold the CURRENT TARGET orange.

Launch order:
  T1: ros2 launch orange_rl ur5e_gazebo.launch.py
  T2: ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true
  T3: python3 train_*.py   (pointing at this env)
"""

import gymnasium as gym
import numpy as np
import rclpy
from sensor_msgs.msg import JointState
from gazebo_msgs.srv import SpawnEntity, DeleteEntity
from moveit_msgs.action import MoveGroup
from moveit_msgs.srv import GetPositionIK
from moveit_msgs.msg import (
    Constraints, JointConstraint, PlanningScene, CollisionObject,
    AttachedCollisionObject, PositionIKRequest, RobotState
)
from geometry_msgs.msg import PoseStamped, Pose
from shape_msgs.msg import SolidPrimitive
from rclpy.action import ActionClient
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from tf2_ros import Buffer, TransformListener

import time
import sys
import os
import json


class GazeboLinkLost(RuntimeError):
    """Gazebo's spawn service stayed unreachable several times in a row: the ROS graph is
    broken (seen 2026-10-14: a Wi-Fi change stalled CycloneDDS). Raised so a training or
    evaluation run STOPS instead of limping on with broken episodes -- the exception leaves
    model.learn() before the next checkpoint, so nothing broken is ever saved, and a rerun
    resumes from the last good checkpoint / per-arm results."""


class ClusterOrangeApproachEnv(gym.Env):

    JOINT_NAMES = [
        "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
        "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
    ]

    # ── motion planning (shared by approach + deposit moves; the planner benchmark
    #    picks these, then the SAME values go on the real picker) ──
    # RRTConnect (2026-10-05, planner benchmark): all planners solved the same problems; it
    # had the fastest successful plans (0.07 s) and the best expected time per pick in both
    # modes. RRT* always spends the full limit. Use the same on the real picker.
    PLANNER_ID        = "RRTConnectkConfigDefault"
    PLANNING_ATTEMPTS = 3
    PLANNING_TIME     = 4.0      # s (allowed_planning_time)

    def __init__(self, n_oranges=4, cluster_radius=0.18, use_ik_mask=True):
        super().__init__()
        self.use_ik_mask = use_ik_mask

        # ── Cluster config ───────────────────────────────────────
        self.N_ORANGES = n_oranges          # oranges per episode (cluster)
        self.CLUSTER_RADIUS = cluster_radius  # spread of oranges around centre (m)

        # ── Action space (unchanged) ─────────────────────────────
        self.N_POSES = 12
        self.TERMINAL_SKIP_PENALTY = 0.0   # DIAGNOSTIC: terminal cliff OFF to isolate whether
                                           # the (now-working) learner can learn to pick under a
                                           # clean reward. Per-step -0.5 skip cost + gamma=0.95
                                           # still discourage skipping. Was 2.0.
        self.action_space = gym.spaces.Discrete(self.N_POSES + 1)  # +1 skip

        # ── Observation space (unchanged shape) ──────────────────
        # 3 (CURRENT TARGET xyz) + 6 (joint angles) + 6 (collision flags)
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32
        )

        # ── Cluster state ────────────────────────────────────────
        self.oranges = []          # list of dicts: {name, pos, picked}
        self.target_idx = None     # index of current target in self.oranges
        self.orange_position = None  # current target xyz (kept for compatibility
                                     # with _get_candidate_pose / action_masks)

        self.step_count = 0
        self._scene_version = 0 #newline_aug20th
        self.max_steps = 60
        self._consecutive_failures = 0
        self._consecutive_skips = 0        # NEW: escalating skip penalty counter
        self._has_initialized = False
        
         # IK-aware masking cache + timing instrumentation
        self._cached_ik_mask = np.ones(self.N_POSES, dtype=bool)
        self._mask_config = None   # joint config the cached mask was computed from
        self._ik_mask_timings = []   # seconds spent per masking sweep
        self._episode_masking_overhead = 0.0

        # ── ROS2 ─────────────────────────────────────────────────
        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node('cluster_orange_approach_env')

        self._joint_positions = np.zeros(6, dtype=np.float32)
        self._joint_sub = self._node.create_subscription(
            JointState, '/joint_states', self._joint_callback, 10)

        self._move_client = ActionClient(self._node, MoveGroup, '/move_action')
        self._scene_pub = self._node.create_publisher(PlanningScene, '/planning_scene', 10)
        self._spawn_client = self._node.create_client(SpawnEntity, '/spawn_entity')
        self._delete_client = self._node.create_client(DeleteEntity, '/delete_entity')
        self._ik_client = self._node.create_client(GetPositionIK, '/compute_ik')
        self._joint_traj_pub = self._node.create_publisher(
            JointTrajectory, '/joint_trajectory_controller/joint_trajectory', 10)

        # ── TF (used for nearest-orange selection) ───────────────
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self._node)

        self._node.get_logger().info('Waiting for MoveIt2...')
        self._move_client.wait_for_server()
        self._node.get_logger().info('MoveIt2 connected. ClusterOrangeApproachEnv ready')

    # ── ROS plumbing ─────────────────────────────────────────────
    def _joint_callback(self, msg):
        for i, name in enumerate(self.JOINT_NAMES):
            if name in msg.name:
                self._joint_positions[i] = msg.position[msg.name.index(name)]
        # R122 safety net: a short history of the arm's joint states (wall time, positions)
        h = getattr(self, "_jhist", None)
        if h is None:
            from collections import deque
            h = self._jhist = deque(maxlen=400)
        h.append((time.time(), np.asarray(self._joint_positions, dtype=float).copy()))
        self._n_js = getattr(self, "_n_js", 0) + 1
        if self.SHAKE_DIAG and self._n_js % 10 == 0:
            self._shake_onset_check()

    def _spin_once(self):
        rclpy.spin_once(self._node, timeout_sec=0.1)

    def _get_joint_angles(self):
        return self._joint_positions.copy()

    def _get_tool0_position(self):
        """Current tool0 xyz in base_link frame, via TF. Falls back to
        the active target's own position (or a workspace-centre guess)
        if TF isn't ready yet, e.g. on the very first call before any
        transform has been published."""
        try:
            t = self._tf_buffer.lookup_transform(
                'base_link', 'tool0', rclpy.time.Time())
            return np.array([
                t.transform.translation.x,
                t.transform.translation.y,
                t.transform.translation.z,
            ], dtype=np.float32)
        except Exception:
            if self.orange_position is not None:
                return self.orange_position
            return np.array([0.5, 0.0, 0.5], dtype=np.float32)

    # ── Episode lifecycle ────────────────────────────────────────
    def reset(self, seed=None, options=None):
        """Start a new episode = a new cluster."""
        super().reset(seed=seed)
        self.step_count = 0
        self._consecutive_failures = 0
        self._consecutive_skips = 0        # NEW: zero the skip streak each episode aug26
        self._episode_masking_overhead = 0.0
        self._delete_cluster()              # clear any previous cluster

        # Home at every cluster start. The sequential dependency we care
        # about is WITHIN a cluster, between picks -- not across clusters.
        # Resetting per cluster keeps episodes i.i.d.
        self._hard_reset_to_home()
        self._has_initialized = True

        self._spawn_cluster()
        self._select_next_target()          # sets self.target_idx / orange_position
        self._update_planning_scene()
        time.sleep(0.4)                     # let Gazebo settle
        self._spin_once()
        return self._get_observation(), {}

    def step(self, action):
        """
        action 0-11: approach pose for the CURRENT target orange
        action 12:   skip the current target
        """
        self.step_count += 1
        truncated = self.step_count >= self.max_steps

        # ── Skip current orange ──────────────────────────────────
        if action == self.N_POSES:
            reward = -0.5
            self._consecutive_failures = 0
            if self.target_idx is not None:
                self.oranges[self.target_idx]["deferred_at"] = self._scene_version   # skip → defer-aug24
                self.oranges[self.target_idx]["was_deferred"] = True   # for defer-and-return metric
            self._advance_after_resolved()
            terminated = self._cluster_cleared()
            self._spin_once()
            return self._get_observation(), reward, terminated, truncated, {"skipped": True}

        target_pose = self._get_candidate_pose(action)

        # ── Pre-motion feasibility (own cheap check) ─────────────
        if not self._is_pose_feasible(target_pose):
            reward = -1.0
            self._consecutive_failures += 1
            terminated = False
            if self._consecutive_failures >= 4:
                # stuck on this orange — give up on it, move on
                if self.target_idx is not None:
                    self.oranges[self.target_idx]["resolved"] = True #aug24
                    #self.oranges[self.target_idx]["deferred_at"] = self._scene_version # new line_aug20th
                self._advance_after_resolved()
                self._consecutive_failures = 0
                terminated = self._cluster_cleared()
            self._spin_once()
            return self._get_observation(), reward, terminated, truncated, {}

        # ── Execute (seeded-IK joint goal) ───────────────────────
        success, collision = self._execute_approach(target_pose)

        if collision:
            # Unrecoverable safety failure -> end the episode.
            reward = -10.0
            terminated = True
            self._spin_once()
            return self._get_observation(), reward, terminated, truncated, {}

        if success:
            # KEY CHANGE: do NOT terminate. Remove orange, keep arm pose,
            # advance to the next target, continue the episode.
            reward = 10.0
            self._consecutive_failures = 0
            self._remove_current_orange()            # delete from Gazebo + scene
            self._advance_after_resolved()
            terminated = self._cluster_cleared()
            self._update_planning_scene()            # remaining oranges only
            self._spin_once()
            return self._get_observation(), reward, terminated, truncated, {}

        # ── Planning failure (no motion) ─────────────────────────
        reward = -0.1
        self._consecutive_failures += 1
        terminated = False
        if self._consecutive_failures >= 4:
            if self.target_idx is not None:
                self.oranges[self.target_idx]["resolved"] = True    # abandon → permanent
            self._advance_after_resolved()
            self._consecutive_failures = 0
            terminated = self._cluster_cleared()
        self._spin_once()
        return self._get_observation(), reward, terminated, truncated, {}

    # ── Cluster bookkeeping ──────────────────────────────────────
   
    '''    def _cluster_cleared(self):
        """True when no resolved-pending oranges remain to target."""
        return all(o["resolved"] for o in self.oranges) or self.target_idx is None
    '''
    def _cluster_cleared(self):#newfn_aug20th
        """Episode ends when nothing is permanently unpicked-reachable AND nothing
        revivable remains: i.e. the selector, run now, finds no eligible fruit.
        Note self.target_idx is set by the _advance_after_resolved() that always
        runs just before this is called."""
        return self.target_idx is None    
        

    def _terminal_unpicked_penalty(self):
        """Penalty applied at EPISODE END for every fruit that was reachable
        (reachable_from_home) but never picked. Makes indiscriminate skipping
        costly WITHOUT penalizing the moment-to-moment skip decision, so
        strategic defer-then-pick stays free but defer-forever is punished.
        Genuinely-unreachable fruit cost nothing (correct behavior)."""
        n_left = sum(
            1 for o in self.oranges
            if o.get("reachable_from_home", False) and not o["picked"]
        )
        return self.TERMINAL_SKIP_PENALTY * n_left
    
        
        '''

    def _select_next_target(self):
        """Point target_idx / orange_position at the NEAREST not-yet-resolved
        orange to the current tool0 position (via TF). 'Resolved' covers
        both successfully picked oranges and abandoned ones, so a stuck
        orange can never be re-selected and deadlock the episode."""
        candidates = [i for i, o in enumerate(self.oranges) if not o["resolved"]]
        if not candidates:
            self.target_idx = None
            return
        self._spin_once()  # ensure TF is as fresh as practical
        tool0_pos = self._get_tool0_position()
        dists = [np.linalg.norm(self.oranges[i]["pos"] - tool0_pos) for i in candidates]
        self.target_idx = candidates[int(np.argmin(dists))]
        self.orange_position = self.oranges[self.target_idx]["pos"].astype(np.float32)
        if self.use_ik_mask:
            self._cached_ik_mask = self._compute_ik_feasibility_mask()
            '''
    def _select_next_target(self):
        # Permanently-done fruit (picked or proven unreachable) are never candidates.
        live = [i for i, o in enumerate(self.oranges) if not o["resolved"]]
        # Prefer fruit not deferred at the CURRENT scene version — i.e. either
        # never deferred, or deferred before the last pick changed the scene.
        fresh = [i for i in live
                if self.oranges[i].get("deferred_at") is None
                or self.oranges[i].get("deferred_at") < self._scene_version]
        candidates = fresh if fresh else []   # only fresh fruit are eligible now
        if not candidates:
            self.target_idx = None
            return
        self._spin_once()
        tool0_pos = self._get_tool0_position()
        dists = [np.linalg.norm(self.oranges[i]["pos"] - tool0_pos) for i in candidates]
        self.target_idx = candidates[int(np.argmin(dists))]
        self.orange_position = self.oranges[self.target_idx]["pos"].astype(np.float32)
        # A fruit chosen as target is being retried now — clear its stale stamp so
        # that if it's picked, great; if it fails/skips again it re-stamps fresh.
        self.oranges[self.target_idx]["deferred_at"] = None
        if self.use_ik_mask:
            self._cached_ik_mask = self._compute_ik_feasibility_mask()
            # mark this fruit reachable if it has >=1 IK-feasible pose right now
            if np.any(self._cached_ik_mask[:self.N_POSES]):
                self.oranges[self.target_idx]["was_ever_reachable"] = True        

    def _advance_after_resolved(self):
        """Called after a skip / give-up / pick: choose the next target."""
        self._select_next_target()

    def _remove_current_orange(self):
        """Mark current orange picked + resolved and delete it from Gazebo."""
        if self.target_idx is None:
            return
        o = self.oranges[self.target_idx]
        o["picked"] = True
        o["resolved"] = True
        self._scene_version += 1        # ← scene changed; deferred fruit may revive
        self._delete_entity(o["name"])

    # ── Observation ──────────────────────────────────────────────
    def _get_observation(self):
        """[current_target_xyz(3), joints(6), collision_flags(6)] = 15."""
        if self.orange_position is None:
            target_xyz = np.zeros(3, dtype=np.float32)
        else:
            target_xyz = self.orange_position
        return np.concatenate([
            target_xyz,
            self._get_joint_angles(),
            self._get_collision_map(),
        ]).astype(np.float32)

    # ── Geometry (unchanged) ─────────────────────────────────────
    def _approach_azimuths(self):
        """The 4 horizontal approach directions (rad) for the current target, in the
        order of poses 0-3 (repeated for the +0.10 m and -0.10 m rings). Base: FIXED in
        the robot frame (0, 90, 180, 270 deg). The full-tree env can override this with
        tree-relative directions (APPROACH_FRAME)."""
        return [k * np.pi / 2 for k in range(4)]

    def _get_candidate_pose(self, action_index):
        approach_dist = 0.22
        az = self._approach_azimuths()
        if action_index < 4:
            angle = az[action_index]
            pose_z = self.orange_position[2]
        elif action_index < 8:
            angle = az[action_index - 4]
            pose_z = self.orange_position[2] + 0.10
        else:
            angle = az[action_index - 8]
            pose_z = self.orange_position[2] - 0.10
        pose_x = self.orange_position[0] + approach_dist * np.cos(angle)
        pose_y = self.orange_position[1] + approach_dist * np.sin(angle)
        return np.array([pose_x, pose_y, pose_z])

    def _get_approach_orientation(self, pose):
        direction = self.orange_position - pose
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            return 0.0, 0.0, 0.0, 1.0
        direction = direction / norm
        z_axis = np.array([0.0, 0.0, 1.0])
        axis = np.cross(z_axis, direction)
        axis_norm = np.linalg.norm(axis)
        if axis_norm < 1e-6:
            return (0.0, 0.0, 0.0, 1.0) if np.dot(z_axis, direction) > 0 else (1.0, 0.0, 0.0, 0.0)
        axis = axis / axis_norm
        angle = np.arccos(np.clip(np.dot(z_axis, direction), -1.0, 1.0))
        s = np.sin(angle / 2)
        return (float(axis[0]*s), float(axis[1]*s), float(axis[2]*s), float(np.cos(angle/2)))

    # ── Cluster spawning ─────────────────────────────────────────
    def _spawn_cluster(self):
        """Spawn N oranges around a random in-workspace cluster centre."""
        self.oranges = []
        centre = self._sample_cluster_centre()
        placed = 0
        attempts = 0
        while placed < self.N_ORANGES and attempts < 200:
            attempts += 1
            offset = self.np_random.uniform(-self.CLUSTER_RADIUS, self.CLUSTER_RADIUS, size=3)
            pos = (centre + offset).astype(np.float32)
            if not self._is_in_workspace(pos) or pos[2] < 0.3: #changed from 0.25
                continue
            # avoid two oranges overlapping
            if any(np.linalg.norm(pos - o["pos"]) < 2 * self.ORANGE_RADIUS for o in self.oranges):
                continue
            name = f"orange_{placed}"
            if self._spawn_orange(name, pos):
                self.oranges.append({"name": name, "pos": pos, "picked": False,
                     "resolved": False, "deferred_at": None,
                     "was_deferred": False,   # ever skipped/deferred -> for defer-and-return metric
                     "last_true_feasibility": -1.0,   # low->high feedback (-1 = never tried)
                     "reachable_from_home": False})
                placed += 1

    def _sample_cluster_centre(self):
        for _ in range(200):
            c = np.array([
                self.np_random.uniform(0.42, 0.66),
                self.np_random.uniform(-0.25, 0.25),
                self.np_random.uniform(0.40, 0.82),#0.7 to 0.82
            ], dtype=np.float32)
            if self._is_in_workspace(c):
                return c
        return np.array([0.55, 0.0, 0.55], dtype=np.float32)

    def _spawn_orange(self, name, pos):
        sdf = """
        <sdf version='1.6'>
          <model name='%s'>
            <static>true</static>
            <link name='link'>
              <visual name='visual'>
                <geometry><sphere><radius>RADIUS</radius></sphere></geometry>
                <material><ambient>1 0.5 0 1</ambient><diffuse>1 0.5 0 1</diffuse></material>
              </visual>
              <collision name='collision'>
                <geometry><sphere><radius>RADIUS</radius></sphere></geometry>
              </collision>
            </link>
          </model>
        </sdf>""" % name
        sdf = sdf.replace("RADIUS", f"{float(self.ORANGE_RADIUS):.4f}")   # env-v6: no hard-coded size

        if not self._spawn_service_ready():
            self._node.get_logger().error('spawn_entity service unavailable')
            return False
        req = SpawnEntity.Request()
        req.name = name
        req.xml = sdf
        req.initial_pose.position.x = float(pos[0])
        req.initial_pose.position.y = float(pos[1])
        req.initial_pose.position.z = float(pos[2])
        req.initial_pose.orientation.w = 1.0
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

    # ── Gazebo link guard ──
    # Patience first: a busy Gazebo can take a while to answer, so every spawn waits up to
    # SPAWN_WAIT_S for the service and SPAWN_REPLY_S for the reply (both return at once
    # when Gazebo is healthy, so normal runs lose no time). Only SPAWN_LOST_AFTER failures
    # IN A ROW (no successful reply in between) count as a broken link -> GazeboLinkLost.
    SPAWN_WAIT_S = 30.0
    SPAWN_REPLY_S = 15.0
    SPAWN_LOST_AFTER = 3

    def _spawn_link_failure(self, what):
        self._spawn_failures_in_row = getattr(self, "_spawn_failures_in_row", 0) + 1
        n = self._spawn_failures_in_row
        self._node.get_logger().error(
            f'Gazebo spawn: {what} ({n}/{self.SPAWN_LOST_AFTER} in a row)')
        if n >= self.SPAWN_LOST_AFTER:
            raise GazeboLinkLost(
                f'Gazebo spawn service unreachable {n} times in a row ({what}); stopping so '
                f'no broken episode is trained on or saved. Restart Gazebo/MoveIt and rerun '
                f'the same command: it resumes from the last checkpoint / saved results.')

    def _spawn_service_ready(self):
        if self._spawn_client.wait_for_service(timeout_sec=self.SPAWN_WAIT_S):
            return True
        self._spawn_link_failure(f'service not available after {self.SPAWN_WAIT_S:.0f} s')
        return False

    def _spawn_reply(self, future):
        """Wait for a spawn reply. Counts toward the guard: no reply in SPAWN_REPLY_S, AND a
        reply saying Gazebo itself timed out ("Entity pushed to spawn queue, but spawn service
        timed out waiting for entity to appear"): the service answers but the simulation has
        stopped processing -- the Gazebo wedge (2026-10-15, v6r seed 0 limped from 00:30 to
        10:40 with every spawn rejected this way). Any other reply -- accepted, or a genuine
        rejection such as 'already exists' -- proves Gazebo works and resets the count."""
        self._journal("spawn")
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=self.SPAWN_REPLY_S)
        res = future.result()
        if res is None:
            self._spawn_link_failure(f'no reply within {self.SPAWN_REPLY_S:.0f} s')
        elif not res.success and 'timed out' in (res.status_message or '').lower():
            self._spawn_link_failure('Gazebo did not create the entity (simulation not processing)')
        else:
            self._spawn_failures_in_row = 0
        return res

    # ── start-state rejection retry (2026-10-18, results ledger R20) ──
    # MoveIt executes a planned trajectory only if the arm is within 0.01 rad of its first
    # point. In Gazebo the arm sometimes has not settled from the previous motion, and MoveIt
    # rejects the trajectory AT ONCE ("start point deviates from current robot state",
    # CONTROL_FAILED). That is a simulator artefact (0.8-20% of executions depending on the
    # session), not a property of the task or the policy. So: wait for the arm to settle and
    # send the same goal again, up to EXEC_START_RETRIES times. A rejection is recognised as
    # CONTROL_FAILED with less than EXEC_START_REJECT_S between the end of planning and the
    # result (a real execution failure happens partway through a motion, seconds later).
    # The retries cost wall-clock time only: the modelled time uses the successful attempt.
    EXEC_START_RETRIES = 2
    EXEC_SETTLE_S = 0.5
    EXEC_START_REJECT_S = 0.75
    CONTROL_FAILED = -4

    # ── R122 SAFETY NET (user 2026-11-29 "Yes, add it"; ledger R121 / R122): the SIMULATED arm sometimes
    # oscillates while it should hold still (a simulator artefact: up to 17.9 rad/s, 3-17 s episodes;
    # suspected trigger Gazebo spawn / delete), and then MoveIt rejects the start ("start point deviates
    # more than 0.01") or finds the start in collision. Before every plan / execution the arm must be
    # STILL: if the latest SETTLE_WIN_S of joint states moved less than SETTLE_V * SETTLE_WIN_S on every
    # joint it goes at once (no fixed wait); else wait up to SETTLE_MAX_S, re-send a hold at the recent
    # median position, wait again. WALL TIME ONLY: nothing is added to the modelled time (a real UR5e
    # does not shake). Counters settle_checks / settle_waits / settle_wait_ms / settle_rehold /
    # settle_failed (spawn stats, per run).
    SETTLE_NET = True
    SETTLE_V = 0.01            # rad/s
    SETTLE_WIN_S = 0.1
    SETTLE_MAX_S = 3.0

    # ── R124 DIAGNOSTIC (user 2026-11-29: "can we add a diagnostic ... to try and find out what it is"): catch the
    # ONSET of the oscillation and record what the simulation was sent just before. A journal of every command to the
    # simulator (MoveIt goals and results, executed trajectories, hold / reset commands, spawns, deletes, planning-scene
    # updates) is kept; while the arm should be HOLDING (no motion running, >= SHAKE_IDLE_S after the last one ended),
    # the joint-state callback checks the last 0.1 s; motion above SHAKE_PTP on any joint = an onset -> one JSON line
    # in <results>/shake_onsets.jsonl: the journal of the last SHAKE_JOURNAL_S, per-joint motion over 0.1 s / 1 s, the
    # pose, the time since the last motion ended, the process. Recording only: behaviour and modelled time unchanged.
    SHAKE_DIAG = True
    SHAKE_IDLE_S = 0.5
    SHAKE_PTP = 0.005          # rad within 0.1 s (~0.05 rad/s): clearly moving
    SHAKE_JOURNAL_S = 10.0
    SHAKE_COOLDOWN_S = 5.0

    def _journal(self, kind, **detail):
        j = getattr(self, "_jrnl", None)
        if j is None:
            from collections import deque
            j = self._jrnl = deque(maxlen=400)
        j.append((time.time(), str(kind), {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                                            for k, v in detail.items()}))

    def _motion(self, busy):
        """Mark a commanded motion as running (busy True) or ended (busy False) for the onset detector."""
        self._moving = bool(busy)
        if not busy:
            self._last_motion_end = time.time()

    def _shake_onset_check(self):
        h = self._jhist
        if getattr(self, "_moving", False) or len(h) < 20:
            return
        t_now = h[-1][0]
        if t_now - getattr(self, "_last_motion_end", 0.0) < self.SHAKE_IDLE_S:
            return
        if t_now - getattr(self, "_last_onset", -1e9) < self.SHAKE_COOLDOWN_S:
            return
        Q = np.asarray([q for t, q in h if t >= t_now - 0.1], dtype=float)
        if len(Q) < 2:
            return
        ptp = Q.max(0) - Q.min(0)
        if not np.max(ptp) > self.SHAKE_PTP:
            return
        self._last_onset = t_now
        Q1 = np.asarray([q for t, q in h if t >= t_now - 1.0], dtype=float)
        jr = [dict(dt=round(t - t_now, 3), kind=k, **d) for t, k, d in list(getattr(self, "_jrnl", []) or [])
              if t >= t_now - self.SHAKE_JOURNAL_S]
        rec = dict(t=round(t_now, 3), pid=os.getpid(), argv=" ".join(sys.argv[1:])[:300],
                   topology=getattr(self, "TOPOLOGY", None), target=getattr(self, "target_idx", None),
                   since_motion_end=round(t_now - getattr(self, "_last_motion_end", 0.0), 3),
                   ptp_100ms=[round(float(x), 4) for x in ptp], ptp_1s=[round(float(x), 4) for x in (Q1.max(0) - Q1.min(0))],
                   q=[round(float(x), 4) for x in Q[-1]], journal=jr)
        stat = getattr(self, "_spawn_stat", None)
        if stat:
            stat("shake_onsets")
        try:
            from orange_rl import paths as _paths
            with open(os.path.join(_paths.results_root(), "shake_onsets.jsonl"), "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except Exception:
            pass

    def _arm_still(self):
        """True if the joint-state history of the last SETTLE_WIN_S shows less than SETTLE_V motion."""
        h = getattr(self, "_jhist", None)
        if not h:
            return True                                # no history (offline / no stream): do not block
        t_now = h[-1][0]
        rec = [q for t, q in h if t >= t_now - self.SETTLE_WIN_S]
        if len(rec) < 2 or (t_now - min(t for t, _ in h if t >= t_now - self.SETTLE_WIN_S)) < 0.5 * self.SETTLE_WIN_S:
            return True                                # too few samples to judge
        Q = np.asarray(rec, dtype=float)
        return bool(np.max(Q.max(0) - Q.min(0)) < self.SETTLE_V * self.SETTLE_WIN_S)

    def _hold_here(self):
        """Re-send a hold at the median of the recent joint states (the controller's reference while
        it oscillates around it), 0.5 s."""
        h = getattr(self, "_jhist", None)
        if not h:
            return
        Q = np.asarray([q for _, q in list(h)[-200:]], dtype=float)
        msg = JointTrajectory()
        msg.joint_names = list(self.JOINT_NAMES)
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in np.median(Q, axis=0)]
        pt.time_from_start = Duration(sec=0, nanosec=500_000_000)
        msg.points.append(pt)
        self._journal("rehold")
        self._joint_traj_pub.publish(msg)

    def _ensure_still(self):
        """The R122 safety net (see above). Returns the wall seconds waited."""
        if not self.SETTLE_NET or not getattr(self, "_jhist", None):
            return 0.0                                 # no joint-state stream (offline stubs): nothing to wait for
        stat = getattr(self, "_spawn_stat", None)
        from rclpy.node import Node
        if isinstance(getattr(self, "_node", None), Node):
            rclpy.spin_once(self._node, timeout_sec=0.0)
        if stat:
            stat("settle_checks")
        if self._arm_still():
            return 0.0
        if stat:
            stat("settle_waits")
        t0 = time.time()
        for rehold in (False, True):
            if rehold:
                if stat:
                    stat("settle_rehold")
                self._hold_here()
            t_end = time.time() + self.SETTLE_MAX_S
            while time.time() < t_end:
                rclpy.spin_once(self._node, timeout_sec=0.02)
                if self._arm_still():
                    w = time.time() - t0
                    if stat:
                        stat("settle_wait_ms", int(round(1000 * w)))
                    return w
        w = time.time() - t0
        if stat:
            stat("settle_failed")
            stat("settle_wait_ms", int(round(1000 * w)))
        self._log_start_state("arm not still after the settle wait and a re-hold (R122)")
        return w

    def _settle(self, seconds):
        t_end = time.time() + seconds
        while time.time() < t_end:
            rclpy.spin_once(self._node, timeout_sec=0.05)

    def _log_start_state(self, why):
        """R85 / R83 diagnostic: log the arm's joint state whenever MoveIt rejects a start state
        (MoveIt's own log already names the colliding bodies). One line, grep 'START STATE'."""
        try:
            q = np.round(np.asarray(getattr(self, "_joint_positions", []), dtype=float), 4).tolist()
            self._node.get_logger().warn(f"START STATE rejected: {why}; joints {q}")
        except Exception:
            pass

    def _move_group_result(self, goal, send_timeout=15.0, result_timeout=20.0):
        """Send a MoveGroup goal; returns (result or None, retries). None = not accepted or no
        result in time (as before). Start-state rejections are retried (see above)."""
        retries = 0
        while True:
            self._ensure_still()                       # R122 safety net (wall time only)
            t0 = time.time()
            plan_only = bool(getattr(getattr(goal, "planning_options", None), "plan_only", False))
            self._journal("movegroup_send", plan_only=plan_only, retry=retries)
            if not plan_only:
                self._motion(True)
            future = self._move_client.send_goal_async(goal)
            rclpy.spin_until_future_complete(self._node, future, timeout_sec=send_timeout)
            gh = future.result()
            if gh is None or not gh.accepted:
                self._motion(False)
                self._journal("movegroup_result", code=None, note="not accepted")
                return None, retries
            rf = gh.get_result_async()
            rclpy.spin_until_future_complete(self._node, rf, timeout_sec=result_timeout)
            if rf.result() is None:
                self._motion(False)
                self._journal("movegroup_result", code=None, note="no result in time")
                return None, retries
            result = rf.result().result
            self._motion(False)
            self._journal("movegroup_result", code=int(result.error_code.val), wall_s=round(time.time() - t0, 3))
            after_plan = (time.time() - t0) - float(getattr(result, "planning_time", 0.0) or 0.0)
            rejected_at_start = (int(result.error_code.val) == self.CONTROL_FAILED
                                 and after_plan < self.EXEC_START_REJECT_S)
            stat = getattr(self, "_spawn_stat", None)
            if not rejected_at_start:
                if retries and stat:
                    stat("exec_start_retry_ok" if int(result.error_code.val) == 1
                         else "exec_start_retry_other")
                return result, retries
            if stat:
                stat("exec_start_rejected")
            self._log_start_state("execution rejected at start (MoveIt -4)")
            if retries >= self.EXEC_START_RETRIES:
                if stat:
                    stat("exec_start_retry_gave_up")
                return result, retries
            retries += 1
            if not self.SETTLE_NET:
                self._settle(self.EXEC_SETTLE_S)       # with the net, the next loop pass waits until still

    def _delete_entity(self, name):
        self._journal("delete", name=name)
        if not self._delete_client.wait_for_service(timeout_sec=3.0):
            return False
        req = DeleteEntity.Request()
        req.name = name
        future = self._delete_client.call_async(req)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=3.0)
        return True

    def _delete_cluster(self):
        for o in self.oranges:
            self._delete_entity(o["name"])
        self.oranges = []

    # ── Planning scene: ALL remaining oranges + gripper ──────────
    def _update_planning_scene(self):
        self._journal("scene_update")
        time.sleep(0.1)
        scene = PlanningScene()
        scene.is_diff = True

        # remaining (unpicked) oranges as collision objects
        for o in self.oranges:
            obj = CollisionObject()
            obj.header.frame_id = "base_link"
            obj.id = f"col_{o['name']}"
            # 'unknown' = not yet detected (perception env): the planner must not know it
            if o["picked"] or o.get("unknown"):
                obj.operation = CollisionObject.REMOVE
            else:
                shape = SolidPrimitive()
                shape.type = SolidPrimitive.SPHERE
                # FRUIT_MARGIN (2026-10-25): clearance around fruit in MoveIt only (0 = as before)
                shape.dimensions = [float(self.ORANGE_RADIUS) + float(getattr(self, "FRUIT_MARGIN", 0.0))]
                p = Pose()
                p.position.x, p.position.y, p.position.z = map(float, o["pos"])
                p.orientation.w = 1.0
                obj.primitives.append(shape)
                obj.primitive_poses.append(p)
                obj.operation = CollisionObject.ADD
            scene.world.collision_objects.append(obj)

        # gripper attached collision object
        g = AttachedCollisionObject()
        g.link_name = "tool0"
        g.object.header.frame_id = "tool0"
        g.object.id = "gripper"
        gs = SolidPrimitive()
        gs.type = SolidPrimitive.BOX
        gs.dimensions = [0.09, 0.071, 0.144]
        gp = Pose()
        gp.position.z = 0.072
        gp.orientation.w = 1.0
        g.object.primitives.append(gs)
        g.object.primitive_poses.append(gp)
        g.object.operation = CollisionObject.ADD
        g.touch_links = ["wrist_3_link", "flange", "tool0"]
        scene.robot_state.attached_collision_objects.append(g)

        self._scene_pub.publish(scene)
        time.sleep(0.25)

    # ── Motion: SEEDED IK -> joint-space goal ────────────────────
    
    def _solve_ik_seeded(self, pose, qx, qy, qz, qw, timeout_sec=1.0, log_debug=True,
                         seed_joints=None):
        """
        Query /compute_ik seeded from the CURRENT joint state so the
        returned solution is the one nearest to where the arm already is.
        Returns 6 joint positions (JOINT_NAMES order) or None.

        timeout_sec: IK solver timeout. Use the default (1.0s) for the
        real commanded motion; use a shorter value (e.g. 0.3s) for the
        masking-feasibility sweep, where only a yes/no answer is needed.
        log_debug: suppress per-call logging during the 12-candidate
        masking sweep to avoid log spam; keep it on for the real move.
        """
        if not self._ik_client.wait_for_service(timeout_sec=2.0):
            if log_debug:
                self._node.get_logger().error('DEBUG: /compute_ik service NOT FOUND')
            return None
        if log_debug:
            self._node.get_logger().info('DEBUG: /compute_ik service found, sending request')

        sec = int(timeout_sec)
        nanosec = int((timeout_sec - sec) * 1e9)

        req = GetPositionIK.Request()
        ik = PositionIKRequest()
        ik.group_name = "ur_manipulator"
        ik.ik_link_name = "tool0"
        ik.avoid_collisions = True
        ik.timeout = Duration(sec=sec, nanosec=nanosec)

        seed = RobotState()
        seed.joint_state.name = list(self.JOINT_NAMES)
        # seed = current joints unless an explicit seed is given (two-seed census)
        seed_src = self._joint_positions if seed_joints is None else seed_joints
        seed.joint_state.position = [float(v) for v in seed_src]
        ik.robot_state = seed

        ps = PoseStamped()
        ps.header.frame_id = "base_link"
        ps.header.stamp = self._node.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = map(float, pose)
        ps.pose.orientation.x = qx
        ps.pose.orientation.y = qy
        ps.pose.orientation.z = qz
        ps.pose.orientation.w = qw
        ik.pose_stamped = ps

        req.ik_request = ik
        future = self._ik_client.call_async(req)
        rclpy.spin_until_future_complete(
            self._node, future, timeout_sec=max(3.0, timeout_sec + 1.0))
        res = future.result()
        if res is None:
            if log_debug:
                self._node.get_logger().error('DEBUG: IK future.result() is None (timed out)')
            return None
        if res.error_code.val != 1:
            if log_debug:
                self._node.get_logger().error(
                    f'DEBUG: IK error_code={res.error_code.val} (-31=NO_IK_SOLUTION, 1=SUCCESS)')
            return None
        if log_debug:
            self._node.get_logger().info('DEBUG: IK solution found successfully')

        name_to_pos = dict(zip(res.solution.joint_state.name,
                               res.solution.joint_state.position))
        try:
            return [float(name_to_pos[n]) for n in self.JOINT_NAMES]
        except KeyError:
            return None
            
    def _compute_ik_feasibility_mask(self):
        """
        For the CURRENT target orange, sweep all 12 candidate poses and
        check IK feasibility from the CURRENT joint configuration. This
        is what makes masking aware of IK/collision infeasibility, not
        just workspace bounds. Cached by _select_next_target() so this
        expensive sweep runs once per target orange, not once per step.
        Uses a shorter IK timeout (0.3s) than the real commanded motion,
        since this only needs a yes/no feasibility answer.
        """
        self._mask_config = self._joint_positions.copy() #to record the config at the moment of the sweep. 
        sweep_start = time.time()
        feasible = np.ones(self.N_POSES, dtype=bool)

        for i in range(self.N_POSES):
            pose = self._get_candidate_pose(i)
            qx, qy, qz, qw = self._get_approach_orientation(pose)
            solution = self._solve_ik_seeded(
                pose, qx, qy, qz, qw, timeout_sec=0.6, log_debug=False
            )
            ok = solution is not None
            if ok and hasattr(self, "_goal_config_valid"):
                ok = self._goal_config_valid(solution)
            feasible[i] = ok

        elapsed = time.time() - sweep_start
        self._ik_mask_timings.append(elapsed)
        self._episode_masking_overhead += elapsed
        self._node.get_logger().info(
            f'IK feasibility mask computed in {elapsed:.3f}s '
            f'({np.sum(feasible)}/{self.N_POSES} feasible)')
        return feasible   
    
    def _census_reachable_from_home(self):
        """Evaluation-only: with the arm at HOME (as it is at end of reset),
        mark each fruit reachable iff it has >=1 IK-feasible pose from this
        fixed configuration. Policy-independent denominator for the reachable-
        clearance metric. Does NOT affect training or the live action mask."""
        if not self.use_ik_mask:
            for o in self.oranges:
                o["reachable_from_home"] = True   # can't assess; don't penalize
            return
        saved_target = self.target_idx
        saved_pos = self.orange_position
        for i, o in enumerate(self.oranges):
            self.target_idx = i
            self.orange_position = o["pos"].astype(np.float32)
            mask = self._compute_ik_feasibility_mask()
            #feasible_count = int(np.sum(mask[:self.N_POSES]))
            o["reachable_from_home"] = bool(np.any(mask[:self.N_POSES]))

        # restore whatever the real target was, and invalidate the cache so the
        # next real action_masks() recomputes for the true target, not the census
        self.target_idx = saved_target
        self.orange_position = saved_pos
        self._mask_config = None         

    def _solve_approach_ik(self, pose, qx, qy, qz, qw):
        """IK goal for an approach: ONE seeded solve here. ClusterFullTreeEnv overrides it
        to pick the solution closest to the current posture (see there)."""
        return self._solve_ik_seeded(pose, qx, qy, qz, qw, timeout_sec=0.6)

    def _execute_approach(self, pose):
        """Plan+execute to the seeded-IK joint solution for `pose`."""
        qx, qy, qz, qw = self._get_approach_orientation(pose)
        self._last_approach_quat = (qx, qy, qz, qw)     # for the post-grasp retreat
        # TIMING for the SMDP time-discount (read by the hierarchical env, ignored by
        # the low level): planned = MoveIt was asked to plan; plan_s = MoveIt-reported
        # planning time; traj_s = duration of the PLANNED trajectory (independent of
        # whether/how fast Gazebo executes it).
        self._last_exec = {"planned": False, "plan_s": 0.0, "traj_s": 0.0}
        self._approach_path = None             # set only when this approach succeeds
        _t_ik0 = time.time()
        joint_solution = self._solve_approach_ik(pose, qx, qy, qz, qw)
        _t_ik = time.time() - _t_ik0

        # NOTE on collision scoring: avoid_collisions=True means an in-collision
        # goal returns None here, which we treat as a planning failure (-0.1),
        # NOT as the -10 collision branch. If you want collisions to keep their
        # own -10 signal, run IK with avoid_collisions=False and let MoveIt's
        # planner return GOAL_IN_COLLISION (-12) at plan time instead.
        if joint_solution is None:
            return False, False
        # IK-GOAL DIAGNOSTIC (2026-10-07): how far the IK goal posture is from where the arm
        # is (= the IK seed). MoveIt's IK restarts from random guesses when it does not
        # converge, so the goal can land on a distant arm branch -> long/failed plans.
        q_now = np.asarray(self._joint_positions, dtype=float)
        q_goal = np.asarray(joint_solution, dtype=float)
        self._last_exec.update(goal_dist=float(np.abs(q_goal - q_now).sum()),
                               goal_maxjoint=float(np.abs(q_goal - q_now).max()),
                               error_code=None)

        goal = MoveGroup.Goal()
        goal.request.group_name = "ur_manipulator"
        goal.request.planner_id = self.PLANNER_ID
        goal.request.num_planning_attempts = self.PLANNING_ATTEMPTS
        goal.request.allowed_planning_time = self.PLANNING_TIME
        # full-tree envs: APPROACH_VEL (= the real picker's scaling, env-v6); older envs: 0.5
        goal.request.max_velocity_scaling_factor = float(getattr(self, "APPROACH_VEL", 0.5))
        goal.request.max_acceleration_scaling_factor = float(getattr(self, "APPROACH_VEL", 0.5))

        jc_set = Constraints()
        for name, q in zip(self.JOINT_NAMES, joint_solution):
            jc = JointConstraint()
            jc.joint_name = name
            jc.position = q
            jc.tolerance_above = 0.05
            jc.tolerance_below = 0.05
            jc.weight = 1.0
            jc_set.joint_constraints.append(jc)
        goal.request.goal_constraints.append(jc_set)

        self._last_exec["planned"] = True
        _t_plan0 = time.time()
        result, retries = self._move_group_result(goal)    # retries start-state rejections
        self._last_exec["exec_start_retries"] = retries
        if result is None:
            self._node.get_logger().warn('MoveGroup goal not accepted / no result -> planning failure')
            self._last_exec["plan_s"] = time.time() - _t_plan0
            return False, False

        # MoveIt-reported planning time (fallback: wall clock) + planned duration
        self._last_exec["plan_s"] = float(getattr(result, "planning_time", 0.0)
                                          or (time.time() - _t_plan0))
        try:
            jt = result.planned_trajectory.joint_trajectory
            pts = jt.points
            if pts:
                tfs = pts[-1].time_from_start
                self._last_exec["traj_s"] = float(tfs.sec) + 1e-9 * float(tfs.nanosec)
                # planned joint path in JOINT_NAMES order (for the perception env's check
                # of contact with fruit the planner did not know about)
                order = [list(jt.joint_names).index(n) for n in self.JOINT_NAMES]
                self._last_exec["path"] = [[float(p.positions[k]) for k in order] for p in pts]
                # waypoint times (s), so the path can be RETRACED with its own timing
                self._last_exec["path_t"] = [float(p.time_from_start.sec) + 1e-9 * float(p.time_from_start.nanosec)
                                             for p in pts]
        except (AttributeError, ValueError):
            pass

        self._last_exec["error_code"] = int(result.error_code.val)
        _verdict = ("success" if result.error_code.val == 1
                    else "collision" if result.error_code.val == -12
                    else "plan-fail")
        self._node.get_logger().info(
            f"[PROFILE] IK={_t_ik:.2f}s TOTAL_EXEC={time.time()-_t_ik0:.2f}s "
            f"IK-feasible->{_verdict}")
        if result.error_code.val == 1:
            # the executed approach, kept for the carry recovery (partial retrace, full-tree env)
            self._approach_path = (self._last_exec.get("path"), self._last_exec.get("path_t"))
            return True, False     # success
        elif result.error_code.val == -12:
            return False, True     # collision (only if avoid_collisions=False)
        else:
            return False, False    # planning failed

    def _hard_reset_to_home(self):
        self._journal("hard_reset_home")
        self._motion(True)
        time.sleep(0.3)
        msg = JointTrajectory()
        msg.joint_names = list(self.JOINT_NAMES)
        pt = JointTrajectoryPoint()
        pt.positions = [0.0, -1.5707, 0.0, -1.5707, 0.0, 0.0]
        pt.time_from_start = Duration(sec=2)
        msg.points.append(pt)
        self._joint_traj_pub.publish(msg)
        time.sleep(2.3)
        self._motion(False)

    # ── Workspace / masking (unchanged logic) ────────────────────
    def _is_in_workspace(self, pos):
        d = np.sqrt(pos[0]**2 + pos[1]**2 + pos[2]**2)
        return 0.15 < d < 0.95

    def _get_collision_map(self):
        # TODO: real planning-scene queries. With a cluster, the remaining
        # oranges are now obstacles, so this is where their proximity would
        # eventually be encoded.
        return np.zeros(6, dtype=np.float32)

    def action_masks(self) -> np.ndarray:
        """Combines workspace-bounds masking (always available) with the
        cached IK-feasibility sweep computed once per target orange in
        _select_next_target(). This is what makes masking aware of the
        actual reachability constraint, not just gross workspace bounds."""
        masks = np.ones(self.N_POSES + 1, dtype=bool)
        for i in range(self.N_POSES):
            pose = self._get_candidate_pose(i)
            if pose[0] < 0.1 or pose[0] > 0.85:
                masks[i] = False
            if pose[1] < -0.6 or pose[1] > 0.6:
                masks[i] = False
            if pose[2] < 0.27 or pose[2] > 0.85:
                masks[i] = False

        # (b) recompute-on-motion: the cached IK mask is only valid for the
        # configuration it was swept from. If the arm has moved since, re-sweep.
        # No movement -> no re-sweep, so this is free in the common case.
        if self.use_ik_mask:
            if (self._mask_config is None or
                    not np.allclose(self._joint_positions, self._mask_config, atol=1e-4)):
                self._cached_ik_mask = self._compute_ik_feasibility_mask()
            masks[:self.N_POSES] = masks[:self.N_POSES] & self._cached_ik_mask
        # if use_ik_mask is False: workspace-bounds mask only, no IK sweep
        masks[self.N_POSES] = True  # skip always legal
        return masks

    def _is_pose_feasible(self, pose):
        d = np.sqrt(pose[0]**2 + pose[1]**2 + pose[2]**2)
        if not (0.15 < d < 0.95):
            return False
        if pose[2] < 0.27:
            return False
        return True
        
    def get_episode_masking_overhead(self):
        """Total wall-clock seconds this episode spent computing IK
        feasibility masks, for reporting masking's deployment-time cost
        separately from motion/planning time."""
        return self._episode_masking_overhead    

    def close(self):
        self._delete_cluster()
        self._node.destroy_node()
