#!/usr/bin/env python3
"""
cluster_full_tree_env.py  (v2 -- botanically-structured rewrite)

Full-tree environment with a genuine bottom-up hierarchy:

    trunk -> 2-4 PRIMARY branches -> 1 FEEDER branch per primary -> 2-3
    fruit spawned directly at each feeder branch's tip

This replaces the v1 design, which spawned oranges independently of
branch geometry and floated branches near them -- producing visibly
disconnected fruit (see project history). Here, fruit placement is a
DIRECT CONSEQUENCE of feeder-branch tip position, not a separate random
process, which structurally guarantees every orange is attached to
something.

PLATFORM / COORDINATE OFFSET:
The physical UR5e sits on a 0.6m platform. This is NOT modelled as a
physical object in Gazebo -- it is purely a coordinate offset: the real
tree's true ground sits at z = -0.6 relative to the robot base frame
(z=0), not z=0. TRUNK_HEIGHT_RANGE is specified in REAL, ground-measured
metres (capped at the user's stated 1.5m real tree height), then placed
starting at that offset. All existing reach/workspace logic
(_is_in_workspace, REACH_MAX, etc.) is UNCHANGED and correct as-is,
since those are already relative to the robot's own base.

WHY ORANGE COUNT IS DERIVED, NOT SET:
Total oranges = sum of (2 or 3) fruit per feeder branch, and feeder
branch count = number of primary branches that placed successfully
(v1: exactly one feeder per primary). This is a deliberate simplification
of "several secondary branches per primary" from the target hierarchy --
collapsing the secondary/feeder distinction into one level keeps total
collision-object count bounded (roughly 2x n_primary branches + trunk,
not 15-25+), which matters directly for reset time and per-step corridor-
check cost. Extend to multiple feeders per primary later once this
version is validated, if denser clusters are wanted.

WHY THE OBSERVATION VECTOR IS UNCHANGED (still 22-dim):
Nearest-2 branch vectors in _get_collision_map() consider FEEDER
branches only (the ones locally relevant to a fruit's immediate
approach), not primary branches or the trunk -- consistent with the
project's existing philosophy that reachability is handled through
MASKING (both the IK-feasibility sweep and _corridor_clear, both
extended below to include primary branches and the trunk), not raw
observed state. This is a deliberate choice, not an oversight; revisit
only if found empirically insufficient.

KNOWN SIMPLIFICATIONS (flagged, not hidden):
  - Primary branches are not checked against each other for mutual
    overlap. Rare visual overlap is possible; low priority given the
    focus is reachability, not visual fidelity.
  - Exactly one feeder branch per primary in this version (see above).
  - Trunk is perfectly vertical, no lean.
  - All ranges below are estimates -- verify against your real tree
    before trusting results that depend on them.
"""
import json
import time
import numpy as np
import rclpy
from gazebo_msgs.srv import SpawnEntity, GetModelList
from moveit_msgs.msg import PlanningScene, CollisionObject, Constraints, JointConstraint
from moveit_msgs.action import MoveGroup, ExecuteTrajectory
from moveit_msgs.srv import GetCartesianPath
from rclpy.action import ActionClient
from geometry_msgs.msg import Pose
from shape_msgs.msg import SolidPrimitive

from orange_rl.cluster_foliage_env import ClusterFoliageEnv
from orange_rl.cluster_orange_approach_env import ClusterOrangeApproachEnv
from moveit_msgs.srv import GetStateValidity
from moveit_msgs.srv import GetPlanningScene
from moveit_msgs.msg import PlanningSceneComponents


class ClusterFullTreeEnv(ClusterFoliageEnv):

    # ── observation (overrides foliage's 22) ────────────────────────
    # Replaces foliage's 6 always-zero "collision flags" with the REAL 12-pose
    # IK/corridor feasibility of the current target, so the Q-net can SEE which
    # candidate poses actually work instead of reconstructing IK from
    # target_xyz+joints. Layout: target_xyz(3) + joints(6) + pose_feasibility(12)
    # + nearest-2 offsets(6) + remaining(1) = 28. Foliage env is untouched.
    OBS_DIM = 28

    # ── platform / trunk (VERIFY against your real tree) ────────────
    # IMPORTANT: Gazebo's own physics ground_plane sits at the SAME z=0
    # as the robot's base_link -- no platform gap is actually modelled
    # in this simulated world. So the trunk base must stay at z=0 (same
    # floor as everything else in this codebase), NOT offset downward --
    # an earlier version offset it to -0.6 to represent the real-world
    # platform gap, which caused the trunk to spawn PARTIALLY BELOW
    # Gazebo's actual physics floor (visibly punching through the
    # ground). Fixed by keeping the trunk at z=0 and instead treating
    # TRUNK_HEIGHT_RANGE as ONLY the above-platform portion of a real
    # tree -- nothing below the platform surface is reachable by the
    # arm or relevant to the task anyway.
    TRUNK_GROUND_OFFSET = 0.0
    # User requires trunk height >= 0.9m in sim (a genuine FLOOR, not a
    # ceiling). Combined with the 0.6m platform, this implies real tree
    # heights of at least 0.9+0.6=1.5m -- i.e. this now assumes real
    # trees run close to the stated 1.5m ceiling, relaxing the earlier
    # 1.0-1.5m range assumption. Revisit if real trees purchased end up
    # shorter than ~1.5m.
    # ══ TREE DISTRIBUTION (revised 2026-10-04) ══════════════════════
    # Every tree dimension is a RANGE sampled per episode (domain randomisation):
    # the framework must transfer across different dwarf/mini citrus trees that
    # share one botanical structure but differ in their distributions. Set the
    # ranges so EVERY tree you will test on (artificial rig tree, then real dwarf
    # citrus) lies INSIDE them -- measure the tree, then bracket it.
    # Structure: trunk -> 3-5 scaffolds evenly around the trunk -> 2-3 woody
    # laterals per scaffold -> 1-3 fruit hanging below each lateral on short stems.
    # Rigid (collision) = trunk, scaffolds, laterals. Thin fruiting twigs and
    # leaves flex in reality -> not rigid obstacles (twig folded into the stem
    # offset; leaves belong to the perception model).
    TRUNK_HEIGHT_RANGE  = (1.2, 1.4)      # full trunk height above the platform (original
                                          # range; a 1.0-1.3 m trunk cut at the top scaffold
                                          # looked like a stump -- reverted 2026-10-04).
                                          # Independent of the canopy height: scaffolds use
                                          # the ABSOLUTE PRIMARY_INSERTION_Z_RANGE below.
    TRUNK_RADIUS_RANGE  = (0.03, 0.05)    # narrowed -- 0.04-0.08 looked too thick in practice
    # Tree stands DIRECTLY IN FRONT of the robot along +y (the robot's own
    # forward/reach axis in this sim -- confirmed against Gazebo). x is a small
    # LATERAL jitter that keeps the trunk centred ahead of the base; y is the
    # FORWARD distance (~0.70-0.80 m; the real rig tree is placed at ~0.75 m to
    # match), so the robot-facing half of the canopy falls inside the reach sphere
    # and the far half does not -- as with a real tree in front of a fixed arm.
    TRUNK_BASE_X_RANGE  = (-0.08, 0.08)    # lateral jitter, centred ahead of base
    TRUNK_BASE_Y_RANGE  = (0.70, 0.80)     # forward distance along +y -- a small tree in
                                           # front of the arm. Moved ~5cm closer (was 0.75-0.85)
                                           # so more of the natural all-around canopy falls in
                                           # reach -> more reachable branches/fruit -> heavier
                                           # occlusion, WITHOUT narrowing the branch fan. Small
                                           # move to keep IK re-positioning comfortable.
                                           # Occlusion (branches in the way), not reach, is
                                           # the intended challenge.

    # ── robot self-collision exclusion (CRITICAL) ────────────────
    # No part of the tree (trunk, primary, or feeder) may be placed
    # closer than this to the robot's own base/reach column -- without
    # this, nothing prevented a branch from spawning directly through
    # the arm itself (the exact bug reported). This is a STATIC,
    # generous conservative cylinder around the robot's base (x=0,y=0),
    # NOT a substitute for MoveIt's own real-time collision-aware
    # planning (which still governs actual motion safety) -- it exists
    # purely to stop obviously-bad STATIC placements at spawn time,
    # before any motion is even attempted.
    ROBOT_COLUMN_RADIUS = 0.15
    ROBOT_COLUMN_BASE   = np.array([0.0, 0.0, -0.1], dtype=np.float32)
    ROBOT_COLUMN_TOP    = np.array([0.0, 0.0, 1.2], dtype=np.float32)

    # ── collection basket + deposit (2026-10-02) ─────────────────
    # Mirrors the real rig: the 2FG7 holds one fruit, so every pick ends with a
    # carry to the basket, and the NEXT attempt starts from the deposit pose.
    # Placement: on the platform at the robot's side, BEHIND the global camera's
    # plane (camera at y=0.30 looks +y) -> basket and arm-at-deposit stay out of
    # view; ~0.5 m from the shoulder. Mirror x if the other side is free.
    # Size: 0.32 x 0.26 floor holds 4x3 fruit (8 cm) per layer, 2 layers in 0.20 m
    # -> ~24 laid flat, 20+ dropped randomly (>= MAX_TOTAL_FRUIT; ~8.4 L of fruit at
    # 64% random packing vs 16.6 L volume). In sim picked fruit are deleted, so the
    # basket is geometry + deposit target; capacity matters on the real rig.
    BASKET_CENTER    = np.array([0.45, 0.15, 0.10], dtype=np.float32)   # box centre
    BASKET_SIZE      = np.array([0.32, 0.26, 0.20], dtype=np.float32)   # x, y, height
    BASKET_CLEARANCE = 0.05     # no tree part may spawn within this of the basket
    # CATCH NET (env revision 6-R79, 2026-11-15; user: "yes add the catch net, need a fully
    # realistic system"; ledger R76 measured it, R79 adopts it). Fruit to fruit releases each fruit
    # in place, so a net under the canopy catches it; the same rig serves both cycles. R73: the
    # elbow folds down to 4 cm above the desk in front of the robot, so the net MUST be an obstacle
    # for MoveIt: a solid box from the desk top (z 0) up to CATCH_NET_TOP + CATCH_NET_MARGIN, over
    # the footprint below (in front of the robot base, through the trunk). R76: up to 25 cm it costs
    # no reachable fruit and no plan success; the real net's top is at 20 cm (drops 0.18-0.80 m,
    # median 0.43), modelled 5 cm higher for sag / mounting tolerance. The camera model does not
    # treat the net as an occluder (at 20 cm it is in the line of sight of 1.3% of all fruit, 0% of
    # reachable fruit; V2b measures it).
    CATCH_NET        = True
    CATCH_NET_X      = (-0.75, 0.75)    # m, footprint across the robot's front
    CATCH_NET_Y      = (0.25, 1.25)     # m, from 0.25 m in front of the base to behind the trunk
    CATCH_NET_TOP    = 0.20             # m above the desk top: the REAL net's top surface
    CATCH_NET_MARGIN = 0.05             # m: MoveIt's box reaches CATCH_NET_TOP + this
    # LOW APRON (2026-11-15, user decision: "the stepped padded net", ledger R82 / R84 -> R85): 23-26%
    # of fruit-to-fruit releases fell between the robot and the main net's near edge (y < 0.25, R82).
    # The net cannot reach there at its height (the shoulder knuckle at z 0.163 and the upper-arm
    # root sweep through it: 74-91% of logged postures, R84), so a LOW padded apron fills the gap:
    # y 0.10-0.25, real top 0.05 m (MoveIt 0.10 m with the same margin: 3% of postures touch it,
    # R84). It is cut out around the basket's footprint (the basket stands there; a release over it
    # lands in the basket). y 0.10 leaves ~2.6% of releases off every surface (R82).
    CATCH_APRON      = True
    CATCH_APRON_Y    = (0.10, 0.25)     # m
    CATCH_APRON_TOP  = 0.05             # m above the desk top: the REAL apron's top surface
    CATCH_APRON_GAP  = 0.02             # m kept clear around the basket footprint
    # tool0 above the basket centre, gripper pointing DOWN (180 deg about x). Height:
    # rim 0.20 + ~0.14 gripper (real picker offset) + 0.04 held-fruit radius + ~0.07
    # margin. VERIFY against the real gripper length.
    DEPOSIT_TOOL0    = np.array([0.45, 0.15, 0.45], dtype=np.float32)
    # HOME joint configuration (= _hard_reset_to_home). Explicit IK SEED for the deposit pose
    # and the reachability census (2026-10-07): seeding from the joint RECORD was unsafe --
    # right after start-up it can still be the initial all-zeros, and the deposit IK then
    # returned a contorted reach-around solution (pan -2.53, lift 4.32) that blocked every
    # tree and failed every carry -> v2 seed 0 trained on flat-cluster fallbacks.
    HOME_JOINTS      = np.array([0.0, -1.5707, 0.0, -1.5707, 0.0, 0.0], dtype=np.float64)
    # FIXED deposit configuration (a "taught" drop-off pose, as on the real robot), instead of
    # solving IK at start-up: MoveIt's IK for the deposit pose returned the reach-around
    # branch for 10 of 12 calls EVEN SEEDED FROM HOME (it restarts from random guesses when it
    # does not converge). This one = elbow up, wrist down, near UR's 'ready' posture; live FK
    # 2026-10-07: tool0 at (0.450, 0.150, 0.450), quat (1, 0, 0, 0) = DEPOSIT_TOOL0/DEPOSIT_QUAT;
    # collision-free. Moving the basket/DEPOSIT_TOOL0 requires re-deriving it.
    DEPOSIT_JOINTS   = np.array([0.0369, -1.6532, 1.7463, -1.6639, -1.5708, -1.5339],
                                dtype=np.float64)
    DEPOSIT_QUAT     = (1.0, 0.0, 0.0, 0.0)
    DEPOSIT_ENABLED  = True
    # ── TOPOLOGY (2026-10-31, docs/FRUIT_TO_FRUIT_PLAN.md; ledger R38) ──
    # "basket": every pick is carried to the deposit pose and the next attempt starts there
    #           (star topology; the order only decides which picks fit in the budget).
    # "direct": after the validated retreat the fruit is RELEASED in place (catch net / tube
    #           under the canopy; nothing carried, no payload change) and the next approach
    #           starts from where the arm is (fruit-to-fruit travel depends on the order).
    #           After a FAILED option the arm returns to the park (= deposit) pose
    #           (_escape_to_park, time charged), so failures cannot cascade from folded
    #           in-canopy postures. The census does not depend on the topology.
    TOPOLOGY         = "basket"
    # ENVIRONMENT VERSION (2026-11-04): 6 = 65 mm fruit (ORANGE_RADIUS 0.0325). Results, models,
    # demos, census caches and option logs of different versions are never mixed (names carry it).
    ENV_VERSION      = 6
    # ENV_REVISION (2026-11-07, R59; provenance.py): the exact env-v6 DEFINITION. Bump it with ANY change
    # to the trees, geometry, blocking rules, time model, observation / action layout or reward meaning,
    # BEFORE any run: every reused artefact (census, partial evaluations, done-markers, checkpoints,
    # models, demos, pose-selector meta, option logs) carries it, and loaders refuse another revision.
    # History: 6-R46 (65 mm) -> R50 (spacing) -> R56 (clusters) -> R58 (obs 329) -> R59 (no escape after a drop).
    from orange_rl.env_revision import ENV_REVISION   # "6-R88"; one place (env_revision.py, R60)
    ESCAPE_TOL       = 0.05     # rad; arm counts as parked if every joint is this close
    # ── ARM SPEED (env-v6, 2026-11-04; user: 10% too slow -> 60%) ──
    # The real picker runs MoveIt with velocity AND acceleration scaling REAL_VEL_SCALE. The sim
    # plans (and Gazebo executes) every motion at that same scaling, so MoveIt's own time
    # parameterisation gives the real duration and REAL_TRAJ_SCALE = 1 (no rescaling). env-v5
    # planned at 0.5 (approach) / 1.0 (carry) and rescaled linearly to 0.1 (x5 / x10), which
    # misstates acceleration-limited moves. The real picker node must use the same 0.6 (RQ4).
    REAL_VEL_SCALE   = 0.6      # real picker's max_velocity_ and max_acceleration_scaling_factor
    APPROACH_VEL     = REAL_VEL_SCALE   # approach, retreat, retrace / back-out recoveries
    DEPOSIT_VEL      = REAL_VEL_SCALE   # carry to the basket, escape / final look to park
                                        # (env-v5: 1.0 as a sim-only speed-up, rescaled)

    # ── APPROACH DIRECTION FRAME (2026-10-05) ──
    # 'world'  : the 4 approach azimuths fixed in the robot frame (+x, +y, -x, -y) for every
    #            fruit -> ~45% of candidates come from the TRUNK side (gripper between fruit
    #            and trunk), which planned at 52% vs 81% from outside (15-tree benchmark).
    # 'outward': a fan centred on the direction from the trunk axis through the fruit.
    # 'outbot' : a fan centred halfway between 'outward' and 'from the fruit toward the
    #            robot' (best offline: most usable candidates, 13% trunk-side).
    # Fan offsets APPROACH_FAN_DEG around the centre; same 3 heights as before. Changing the
    # frame changes what the low level's 12 actions MEAN -> retrain the low level with it.
    # Needs the trunk position (real robot: measure the pot centre, or estimate from depth).
    APPROACH_FRAME   = "world"      # default unchanged until the Gazebo benchmark decides
    APPROACH_FAN_DEG = (-67.5, -22.5, 22.5, 67.5)
    # ── GRIPPER ROLL about the approach axis (2026-10-05) ──
    # 'min_rotation'      : shortest rotation from +z onto the approach line (current) -> the
    #                       roll depends on the azimuth: 2FG7 fingers (close along tool x)
    #                       sideways for +-y approaches, up/down for +-x, tilted for diagonals.
    # 'fingers_horizontal': tool x kept horizontal for EVERY approach (fingers close sideways),
    #                       as for the robot-side approach and the real picker's frontal
    #                       orientation (-0.7071, 0, 0, 0.7071) -- identical for that case.
    # DECIDED 2026-10-06 (15-tree benchmarks, RRTConnect): world + fingers_horizontal 77% success
    # vs world + min_rotation 69%; it also closed the trunk-side gap (76% vs 78% solvable).
    APPROACH_ROLL    = "fingers_horizontal"
    CART_MAX_STEP    = 0.01     # m between Cartesian waypoints (collision-checked each)
    CART_MIN_FRACTION = 0.99    # Cartesian move counts only if (almost) all of it is feasible
    # POST-GRASP RETREAT (2026-10-20, results ledger R25): after a pick, back the gripper straight
    # out along the approach line by RETREAT_DIST before planning the carry -- as a real
    # harvester detaches and backs out. At the grasp pose the gripper can rest a millimetre into
    # a NEIGHBOURING fruit's collision sphere (fruit have no clearance margin) or inside the 1 cm
    # wood margin; MoveIt then "fixes" the start state by jumping up to ~0.9 rad and the carry is
    # rejected. The retreat path is planned WITHOUT collision checking (it starts where MoveIt
    # would refuse to start) but EXECUTED ONLY IF MoveIt confirms that the whole arm is
    # collision-free at every waypoint after the first RETREAT_FREE (2026-10-23, after the first
    # env-v5 run: the unchecked straight back-out dragged the WRIST links into laterals and the
    # basket, the carry then failed and the arm stayed stuck for the rest of the tree).
    # Otherwise the retreat is skipped and the carry starts at the grasp pose, as in env-v4, so
    # the retreat can never make a state worse. Its time is charged (retreat_s) when it runs.
    # 0 = off. 6 cm = several times the 1 cm wood margin plus the few cm a finger can overlap a
    # neighbouring fruit (centres >= 9 cm apart).
    # env-v5 (switched on 2026-10-23, with EVAL_VERSION 5): v7i and v7 were trained and evaluated
    # in env-v4 with 0; nothing trained in env-v4 is resumed after this switch.
    RETREAT_DIST     = 0.06     # m
    RETREAT_FREE     = 0.02     # m of back-out not validated (the gripper may touch its own fruit)
    # CARRY RECOVERY (2026-10-23): if the carry to the basket fails (start state in collision),
    #  1. PARTIAL RETRACE: drive back along the recorded approach path only until MoveIt finds
    #     RETRACE_MARGIN consecutive collision-free waypoints, then plan the carry normally;
    #  2. if that carry fails too: FULL RETRACE to the start of the approach (the deposit pose
    #     after an earlier pick -- the retrace then IS the carry), else plan the carry from there;
    #  3. no recorded path: back out along the approach line by the first of RECOVERY_DISTS that
    #     MoveIt validates, then retry the carry once.
    # The stuck arms of R28 were SELF-collisions in folded postures (gripper against the forearm
    # or upper arm), which only undoing the approach's joint motion unfolds. The approach path
    # was collision-free on the way in (planned by MoveIt; the picked fruit is now gone).
    # () = recovery off.
    RECOVERY_DISTS   = (0.04, 0.08, 0.12)   # m
    RETRACE_MARGIN   = 2                    # consecutive valid waypoints = clear of the fold
    RETRACE_MAX_JUMP = 1.0                  # rad (sum over joints) from the path: farther -> no retrace
    # ESCAPE BACK-OUT (2026-11-07, user decision, ledger R61). Fruit to fruit, a move to the park pose
    # (escape after a failed attempt, end-of-tree stow, final look) planned straight from a folded
    # in-canopy posture failed 23/88 times in the first direct smoke run, leaving the arm stuck in
    # the canopy. A real arm would back out the way it came in: the approach paths it EXECUTED since
    # it last left the park pose (the trail) were collision-free on the way in. If the direct move to
    # park fails, retrace the trail newest first, trying park after each; then the validated
    # straight back-out (RECOVERY_DISTS); otherwise the arm stays. All motion and planning time is
    # charged. Basket never escapes (its carry has its own recovery).
    ESCAPE_BACKOUT   = True
    ESCAPE_TRAIL_MAX = 8                    # executed approach paths kept since the arm left park

    # ── SMDP TIME MODEL (2026-10-02 in the high level; moved here 2026-10-06 so the LOW
    #    level is trained on the same clock) ──
    # Bellman target: R + gamma^(dt/T0) * max Q(s',.), dt = duration of the transition in
    # modelled real-robot SECONDS (Sutton, Precup & Singh 1999, continuous-time form).
    # Every primitive step() reports info["dt"], info["discount"] and the next state's
    # low-level mask info["action_mask"] (consumed by SMDPMaskedReplayBuffer). The high
    # level sums dt over an option. A slow plan, a long carry or a failed plan therefore
    # costs future value; a fast pick costs less -> the low level learns WHICH POSE is
    # quickest, not just which one works. Rewards themselves are unchanged.
    SMDP_GAMMA      = 0.95  # discount per SMDP_T0 seconds -> value halves after ~135 s
    SMDP_T0         = 10.0  # seconds
    T_DECISION      = 0.5   # per low-level decision: feasibility sweep / compute
                            # (measured masking overhead ~0.42 s)
    REAL_TRAJ_SCALE = APPROACH_VEL / REAL_VEL_SCALE   # = 1: the sim plans at the real speed
                            # (env-v5: 0.5 / 0.1 = 5, a velocity-limited approximation)
    T_GRASP_RELEASE = 4.0   # gripper close + open around a pick (real picker's sleeps alone
                            # = 3.5 s). CALIBRATE on the real rig.
    T_DEPOSIT_FALLBACK = 4.0  # carry-to-basket time if no deposit move was recorded
                              # (deposit disabled); otherwise the MEASURED carry move is
                              # used: planning time + planned duration rescaled to the
                              # real velocity scaling (DEPOSIT_VEL / REAL_VEL_SCALE)

    # ── primary (scaffold) branches ──────────────────────────────
    N_PRIMARY_RANGE        = (3, 5)         # citrus is trained to ~3-5 scaffold limbs
                                            # (was 2-3, taken from web images, robot-facing fan)
    PRIMARY_AZIM_JITTER_DEG = 20.0          # scaffolds EVENLY spaced around 360 deg
                                            # (random phase per tree) +/- this jitter
    PRIMARY_INSERTION_Z_RANGE = (0.40, 0.88)  # ABSOLUTE height (m above the platform) where
                                            # scaffolds leave the trunk = the canopy-height knob.
                                            # Absolute (was a fraction of trunk height) so trunk
                                            # height and canopy height vary independently, and
                                            # it is directly measurable on a real tree (lowest /
                                            # highest scaffold). 0.40-0.88 = where scaffolds sat
                                            # in the verified 2026-10-04 geometry.
    PRIMARY_LENGTH_RANGE   = (0.38, 0.55)
    PRIMARY_RADIUS         = 0.020          # thicker than feeder branches
    PRIMARY_TILT_RANGE_DEG = (50.0, 72.0)   # from vertical -- reach back toward the robot
                                            # without shooting the fruit-bearing tips up
                                            # out of the reach sphere

    # ── lateral branches (fruit-bearing; code name "feeder") ──────
    # Woody secondary branches off each scaffold (were short downward twigs with
    # fruit balled at the tip). Fruit now HANG below them (see fruit block).
    FEEDERS_PER_PRIMARY_RANGE = (2, 3)      # laterals per scaffold
    FEEDER_ATTACH_FRAC_RANGE = (0.35, 0.95) # where along the scaffold a lateral emerges
    FEEDER_LENGTH_RANGE      = (0.15, 0.30) # laterals clearly shorter than scaffolds
    FEEDER_RADIUS            = 0.010        # woody (>~1 cm diameter -> rigid obstacle)
    FEEDER_TILT_RANGE_DEG    = (75.0, 105.0) # from vertical: outward, roughly horizontal,
                                            # slight rise or droop (load-bearing)
    FEEDER_AZIM_SPREAD_DEG   = 40.0         # lateral heading vs its scaffold's heading

    # ── reachability guarantee (NOT a spawn filter) ──────────────
    # The feeder reach GATE was REMOVED: it confined fruit to the single most-
    # forward branch (unrealistic -- fruit dangling in open space, no occlusion).
    # Feeders now place on ALL front branches (subject only to the robot-column
    # + above-ground checks), so fruit is distributed with real branch occlusion.
    # To keep every episode clearable we instead require at least ONE orange
    # within this practical reach radius (see the retry in _spawn_cluster); with
    # the close, low canopy ~97% of trees already qualify, so it rarely triggers.
    REACH_PROXY = 0.85

    # ── fruit ─────────────────────────────────────────────────────
    FRUIT_PER_FEEDER_RANGE  = (1, 3)        # fruit per lateral (small groups; was 3-4 balls
                                            # at a twig tip for the heavy-occlusion study)
    FRUIT_ALONG_RANGE       = (0.5, 1.0)    # hang point along the lateral (outer half --
                                            # citrus bears on the outer canopy shell)
    FRUIT_PEDICEL_RANGE     = (0.01, 0.05)  # stem length, branch SURFACE -> fruit top; fruit
                                            # centre sits FEEDER_RADIUS + stem + ORANGE_RADIUS
                                            # below the hang point on the lateral's axis
    FRUIT_JITTER_XY         = 0.02          # small horizontal sway of a hanging fruit
    # centre-to-centre fruit spacing. MUST be >= WRIST_RADIUS + ORANGE_RADIUS (the corridor's fruit
    # term, measured to the target's CENTRE): two fruit closer than that block each other's every
    # approach and can never be picked (2026-11-05, R50: "fruit + 1 cm" = 7.5 cm deadlocked 27% of
    # fruit on 89% of trees in the first env-v6 run). env-v5: 0.09 = 0.05 + 0.04, the same rule.
    FRUIT_MIN_SEP           = 0.05 + 0.0325   # = WRIST_RADIUS + ORANGE_RADIUS = 0.0825 (env-v6, R50;
                                              # used only with GRIPPER_ENVELOPE False)
    # ── FRUIT CLUSTERS + GRIPPER ENVELOPE (2026-11-05, user decision; ledger R56) ──
    # Real citrus bears much of its fruit in TOUCHING clusters of 2-4 -- and clusters are where the
    # picking order matters (the outer fruit first; under partial knowledge the inner one is often
    # hidden). The 5 cm tube to the target's centre made touching fruit block each other from every
    # direction (R50), so fruit had to be >= 8.25 cm apart. With GRIPPER_ENVELOPE, fruit-fruit
    # blocking uses gripper_model.py instead (MoveIt's body box + two finger slabs closing sideways
    # around the target): a touching neighbour blocks only from the front or along the closing
    # axis. Wood keeps the tube rule. Fruit may then touch (FRUIT_TOUCH_SEP = 2r + 2 mm), and every
    # placement is checked so that the fruit can still all be picked in SOME order (no set of fruit
    # whose every wood-clear approach is blocked by the others: _creates_deadlock).
    GRIPPER_ENVELOPE        = True
    FRUIT_TOUCH_SEP         = 2 * 0.0325 + 0.002   # m, centre-to-centre minimum (no interpenetration)
    CLUSTER_PROB            = 0.5     # PROVISIONAL: a hang point with >= 2 fruit still to place bears a
                                      # cluster with this probability (measure on the lab tree)
    CLUSTER_SIZES           = ((2, 0.7), (3, 0.3))   # cluster size distribution (PROVISIONAL)
    CLUSTER_GAP_RANGE       = (0.002, 0.010)   # m between the surfaces of neighbouring cluster fruit
    CLUSTER_TILT_RANGE      = (0.0, 50.0)      # deg below horizontal of a neighbour's offset (they hang)
    MAX_TOTAL_FRUIT         = 20            # dwarf/mini citrus scope: <= 20 per tree (must
                                           # match N_MAX_FRUIT obs/action slots). If a tree
                                           # draws more, fruit are removed at random but
                                           # every lateral keeps >= 1 where possible.

    def __init__(self, n_oranges=5, cluster_radius=0.12, use_ik_mask=True,
                 with_foliage=True):
        # n_oranges/cluster_radius kept only for the with_foliage=False
        # fallback path (plain scattered cluster, no tree at all).
        super().__init__(n_oranges=n_oranges, cluster_radius=cluster_radius,
                          use_ik_mask=use_ik_mask, with_foliage=with_foliage,
                          n_branches=None)
        self.trunk = None
        self.primary_branches = []
        self._basket_spawned = False   # Gazebo basket model: spawned ONCE per process
        self._deposit_joints = None    # cached IK solution for the deposit pose
        self._last_deposit = None      # timing of the last carry-to-basket move
        # Monotonic counter for UNIQUE tree-entity names. Trunk/primary/feeder
        # names never repeat across the whole process, so a respawn can never
        # collide with a not-yet-deleted leftover -- this eliminates the
        # orphaned floating-branch race regardless of delete/spawn timing or
        # whether /get_model_list is loaded. (Oranges keep simple stable names:
        # they're deleted with a long natural settle before respawn and their
        # planning-scene objects self-heal by stable ID.)
        self._branch_uid = 0
        # self.branches (inherited attribute) holds FEEDER branches here --
        # reused deliberately so _get_collision_map / _corridor_clear /
        # _add_branch_to_scene / _spawn_branch all work unchanged.

        # Real MoveIt collision check for the robot's HOME pose against
        # whatever tree layout gets placed -- see _home_state_valid().
        # The ROBOT_COLUMN_RADIUS cylinder check (used during individual
        # branch placement) is a cheap geometric pre-filter, but it only
        # protects a column near the BASE -- it does not know where the
        # arm's home-pose elbow/wrist actually sit (offset from the
        # base), which is what this service call catches instead.
        self._state_validity_client = self._node.create_client(
            GetStateValidity, '/check_state_validity')

        # Verified-teardown support: /get_model_list (from libgazebo_ros_state.so)
        # lets us BLOCK until Gazebo has actually removed the previous episode's
        # entities before respawning -- see _wait_until_deleted. Availability is
        # probed once, lazily, and cached; if the state plugin isn't loaded we
        # fall back to a fixed settle instead of polling.
        self._model_list_client = self._node.create_client(
            GetModelList, '/get_model_list')
        self._model_list_available = None

        # Clear any tree/fruit entities left behind by a PREVIOUS run (e.g. a
        # Ctrl-C'd sanity test that never reached close()), so you don't have
        # to restart Gazebo between runs to get a clean world.
        self._sweep_orphan_tree_entities()

    # ── lifecycle ────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        # Deliberately do NOT null self.trunk / self.primary_branches here.
        # The previous episode's trunk + primaries must survive into
        # _spawn_cluster(), whose delete-before-rebuild block removes the real
        # Gazebo entities and planning-scene objects using each tracker's
        # CURRENT contents. Clearing them here made _delete_trunk() /
        # _delete_primaries() no-ops, leaking stale geometry every episode --
        # the name-colliding respawns then failed silently, producing the
        # detached branches / floating fruit. (First episode is safe: __init__
        # already sets both to None/[].)
        # Runs the normal ClusterOrangeApproachEnv reset chain, which itself
        # calls our OVERRIDDEN _spawn_cluster() at the right point, then
        # _select_next_target(), then _update_planning_scene().
        self._reset_seed = seed            # for the census cache (evaluation trees)
        self._park_trail = []              # R61: executed approach paths since the arm left park
        obs, info = ClusterOrangeApproachEnv.reset(self, seed=seed, options=options)
        self._park_trail = []
        self._ensure_basket()
        self._ensure_camera_marker()
        if self.DEPOSIT_ENABLED and self._deposit_joints is None:
            self._solve_deposit_joints()
            if self._deposit_joints is None:
                self._node.get_logger().error(
                    'deposit pose IK FAILED -> deposit DISABLED (arm will stay at pick '
                    'poses). Check DEPOSIT_TOOL0 / basket placement.')
                self.DEPOSIT_ENABLED = False
        # census AFTER the deposit pose is known: it seeds IK from home AND deposit
        self._census_reachable_from_home()
        info["tree_fallback"] = bool(getattr(self, "tree_fallback", False))
        info["tree_attempts"] = int(getattr(self, "tree_attempts", 0))
        return obs, info

    def _approach_azimuths(self):
        """Approach directions for the current target per APPROACH_FRAME (see constants)."""
        if (self.APPROACH_FRAME == "world" or self.trunk is None
                or self.orange_position is None):
            return super()._approach_azimuths()
        f = np.asarray(self.orange_position, dtype=float)
        t = np.asarray(self.trunk["base"], dtype=float)
        centre = np.arctan2(f[1] - t[1], f[0] - t[0])            # outward from the trunk
        if self.APPROACH_FRAME == "outbot":
            to_robot = np.arctan2(-f[1], -f[0])                    # robot base at the origin
            centre = np.arctan2(np.sin(centre) + np.sin(to_robot),
                                np.cos(centre) + np.cos(to_robot))
        elif self.APPROACH_FRAME != "outward":
            raise ValueError(f"unknown APPROACH_FRAME {self.APPROACH_FRAME!r}")
        return [centre + np.deg2rad(d) for d in self.APPROACH_FAN_DEG]

    def _get_approach_orientation(self, pose):
        """Gripper orientation (tool z along the approach line toward the fruit) with the
        roll set by APPROACH_ROLL. Used by every IK call (mask sweep, census, execution)."""
        if self.APPROACH_ROLL == "min_rotation":
            return super()._get_approach_orientation(pose)
        if self.APPROACH_ROLL != "fingers_horizontal":
            raise ValueError(f"unknown APPROACH_ROLL {self.APPROACH_ROLL!r}")
        z = np.asarray(self.orange_position, dtype=float) - np.asarray(pose[:3], dtype=float)
        n = np.linalg.norm(z)
        if n < 1e-6:
            return 0.0, 0.0, 0.0, 1.0
        z /= n
        x = np.cross(z, [0.0, 0.0, 1.0])               # horizontal, perpendicular to approach
        if np.linalg.norm(x) < 1e-6:                   # (near-vertical approach: any roll)
            return super()._get_approach_orientation(pose)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        return self._quat_from_axes(x, y, z)

    @staticmethod
    def _quat_from_axes(x, y, z):
        """Quaternion (x, y, z, w) of the rotation whose columns are the axes x, y, z."""
        m = np.column_stack([x, y, z])
        t = np.trace(m)
        if t > 0:
            s = 2.0 * np.sqrt(t + 1.0)
            w, qx, qy, qz = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
            w, qx, qy, qz = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
            w, qx, qy, qz = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
            w, qx, qy, qz = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
        return float(qx), float(qy), float(qz), float(w)

    def _solve_deposit_joints(self):
        """Deposit configuration = the FIXED DEPOSIT_JOINTS (no IK; see there), checked once
        per process against the scene (no tree yet). Sanity: it must stay close to home and
        be collision-free; otherwise the deposit is DISABLED loudly rather than silently
        rejecting every tree. Logs the configuration once."""
        sol = np.asarray(self.DEPOSIT_JOINTS, dtype=np.float64).copy()
        log = self._node.get_logger()
        dev = float(np.max(np.abs(sol[:3] - self.HOME_JOINTS[:3])))   # pan/lift/elbow
        if dev > self.DEPOSIT_MAX_DEV or not self._goal_config_valid(sol):
            log.error(f'deposit configuration {np.round(sol, 2)} unusable (max pan/lift/elbow '
                      f'deviation from home {dev:.2f} rad, limit {self.DEPOSIT_MAX_DEV}, or in '
                      f'collision) -> deposit DISABLED. Check DEPOSIT_JOINTS / basket.')
            self._deposit_joints = None
            self.DEPOSIT_ENABLED = False
            return
        self._deposit_joints = sol
        log.info(f'deposit configuration (fixed DEPOSIT_JOINTS): {np.round(sol, 3)}')

    DEPOSIT_MAX_DEV = 2.0   # rad; DEPOSIT_JOINTS deviates 1.75 rad (elbow) from home

    CORRIDOR_SKIP_OWN_BRANCHES = False   # see _corridor_clear (True = pre-2026-10-11 rule)

    # ── CLOSEST IK GOAL (2026-10-11) ──
    # MoveIt's IK restarts from random guesses when it does not converge from the seed, so
    # ONE call often returns a distant arm posture, or the same posture with a joint one
    # full turn away. Diagnostic (random legal poses, 15 trees, 128 planned approaches): 48%
    # of goals were > 10 rad from the current posture; those planned at 45% (vs 95% nearer)
    # and took twice as long; 92% of all plan failures had such a goal. So the approach goal
    # is now chosen as: (1) each solution's joints shifted by +-2 pi where that is closer to
    # the current posture and within limits (the SAME physical posture, exact, free);
    # (2) up to IK_GOAL_SAMPLES IK calls, keep the closest, stop early once one is within
    # IK_GOAL_NEAR; total time capped by IK_GOAL_BUDGET_S. An IK call takes milliseconds;
    # a failed plan ~4 s and a long swing ~15 s of real time.
    IK_GOAL_SAMPLES  = 12
    IK_GOAL_NEAR     = 6.0     # rad (sum over joints): goals nearer than this planned at 95%
    IK_GOAL_BUDGET_S = 1.0     # wall-clock cap on the extra IK calls of one approach
    JOINT_LIMITS     = np.array([2 * np.pi, 2 * np.pi, np.pi, 2 * np.pi, 2 * np.pi, 2 * np.pi])
                               # UR5e +-limits (elbow +-pi; ur_description joint_limits.yaml)

    def _nearest_equivalent(self, q, q_ref):
        """The same physical posture as q, with each joint shifted by a full turn where
        that brings it closer to q_ref and stays within the joint's limits."""
        q = np.asarray(q, dtype=float).copy()
        for j in range(len(q)):
            for k in (-1.0, 1.0):
                c = q[j] + 2.0 * np.pi * k
                if (abs(c) <= self.JOINT_LIMITS[j] + 1e-6
                        and abs(c - q_ref[j]) < abs(q[j] - q_ref[j])):
                    q[j] = c
        return q

    def _solve_approach_ik(self, pose, qx, qy, qz, qw):
        """Approach goal = the IK solution CLOSEST to the current posture (see CLOSEST IK
        GOAL above). Records self._last_ik: calls, solutions, first_dist (what the single
        call used before would have given) and best_dist (what is used)."""
        self._last_ik = None
        first = self._solve_ik_seeded(pose, qx, qy, qz, qw, timeout_sec=0.6)
        if first is None:
            return None
        q_now = np.asarray(self._joint_positions, dtype=float)
        first = np.asarray(first, dtype=float)
        best = self._nearest_equivalent(first, q_now)
        best_d = float(np.abs(best - q_now).sum())
        calls = sols = 1
        t_end = time.time() + self.IK_GOAL_BUDGET_S
        while (calls < self.IK_GOAL_SAMPLES and best_d > self.IK_GOAL_NEAR
               and time.time() < t_end):
            sol = self._solve_ik_seeded(pose, qx, qy, qz, qw, timeout_sec=0.1, log_debug=False)
            calls += 1
            if sol is None:
                continue
            sols += 1
            cand = self._nearest_equivalent(sol, q_now)
            d = float(np.abs(cand - q_now).sum())
            if d < best_d:
                best, best_d = cand, d
        self._last_ik = dict(calls=calls, solutions=sols, best_dist=best_d,
                             first_dist=float(np.abs(first - q_now).sum()))
        return [float(v) for v in best]

    def _hard_reset_to_home(self):
        """Base homing (publish + sleep), then PROCESS the joint states until the record
        matches home -- the base never spins here, so right after start-up the record
        could still be the initial zeros, and anything seeded or cached from it (IK
        masks, the mask cache key) would be wrong for the first episode."""
        super()._hard_reset_to_home()
        t_end = time.time() + 3.0
        while time.time() < t_end:
            self._spin_once()
            if np.allclose(self._joint_positions, self.HOME_JOINTS, atol=0.02):
                return
        self._node.get_logger().warn(
            f'joint record not at home after homing: {np.round(self._joint_positions, 2)}')

    def _census_ik_mask(self):
        """TWO-SEED IK for the current target (census only). Per approach: skip IK if
        the pose is outside the workspace sphere (cheap reject); otherwise try IK seeded
        from HOME (HOME_JOINTS), and if that fails, seeded from the
        DEPOSIT pose -- where every attempt after the first actually starts. Feasible if
        either finds a valid solution. A single seeded solve with a 0.6 s limit can miss
        a solution that exists (1 false 'unreachable' per sanity run), and since
        unreachable fruit are never selectable, a miss would cost a real fruit.
        Returns (mask, rescued) -- rescued = approaches only the deposit seed solved."""
        seeds = [self.HOME_JOINTS]          # explicit, not the joint record (see HOME_JOINTS)
        if getattr(self, "_deposit_joints", None) is not None:
            seeds.append(self._deposit_joints)
        mask = np.zeros(self.N_POSES, dtype=bool)
        rescued = 0
        for k in range(self.N_POSES):
            pose = self._get_candidate_pose(k)
            if not self._pose_in_workspace(pose):
                continue
            q = self._get_approach_orientation(pose)
            for s_idx, seed in enumerate(seeds):
                sol = self._solve_ik_seeded(pose, *q, timeout_sec=0.6, log_debug=False,
                                            seed_joints=seed)
                if sol is not None and (not hasattr(self, "_goal_config_valid")
                                        or self._goal_config_valid(sol)):
                    mask[k] = True
                    rescued += int(s_idx > 0)
                    break
        return mask, rescued

    # ── collection basket + deposit ───────────────────────────────
    def _ensure_basket(self):
        """Spawn the static basket model in Gazebo once (it survives episode
        cleanup: the sweep only deletes trunk_/primary_/feeder_/orange_ names).
        Visual = open-top box (floor + 4 walls); collision = solid box."""
        if self._basket_spawned:
            return
        sx, sy, sz = (float(v) for v in self.BASKET_SIZE)
        t = 0.01                                           # wall thickness
        panels = [  # (x, y, z offset from centre, size x, y, z)
            (0, 0, -sz / 2 + t / 2, sx, sy, t),
            (sx / 2 - t / 2, 0, 0, t, sy, sz), (-sx / 2 + t / 2, 0, 0, t, sy, sz),
            (0, sy / 2 - t / 2, 0, sx, t, sz), (0, -sy / 2 + t / 2, 0, sx, t, sz)]
        visuals = "".join(
            f"<visual name='v{k}'><pose>{x} {y} {z} 0 0 0</pose>"
            f"<geometry><box><size>{a} {b} {c}</size></box></geometry>"
            f"<material><ambient>0.55 0.40 0.20 1</ambient>"
            f"<diffuse>0.55 0.40 0.20 1</diffuse></material></visual>"
            for k, (x, y, z, a, b, c) in enumerate(panels))
        sdf = (f"<sdf version='1.6'><model name='deposit_basket'><static>true</static>"
               f"<link name='link'>{visuals}<collision name='collision'><geometry><box>"
               f"<size>{sx} {sy} {sz}</size></box></geometry></collision></link>"
               f"</model></sdf>")
        if not self._spawn_service_ready():
            self._node.get_logger().error('spawn_entity unavailable (basket)')
            return
        req = SpawnEntity.Request()
        req.name, req.xml = 'deposit_basket', sdf
        (req.initial_pose.position.x, req.initial_pose.position.y,
         req.initial_pose.position.z) = (float(v) for v in self.BASKET_CENTER)
        req.initial_pose.orientation.w = 1.0
        future = self._spawn_client.call_async(req)
        res = self._spawn_reply(future)
        # 'already exists' = left over from an earlier run on the same Gazebo -> fine
        if res is not None and (res.success or 'exist' in res.status_message.lower()):
            self._basket_spawned = True
        else:
            self._node.get_logger().error(
                f'basket spawn failed: {None if res is None else res.status_message}')

    # ── global camera: a VISUAL marker only (2026-10-13) ──
    # The camera is simulated by the geometric sensor model (vision_model.GlobalCamera), not
    # by Gazebo. This box (D435i body, 90 x 25 x 25 mm) with a thin stick along the viewing
    # direction just shows where the mount is. No collision, not in the planning scene: the
    # mount is outside the arm's reach.
    SHOW_CAMERA_MARKER = True

    def _ensure_camera_marker(self):
        if not self.SHOW_CAMERA_MARKER or getattr(self, "_camera_spawned", False):
            return
        from orange_rl.vision_model import GlobalCamera
        cam = GlobalCamera()
        # model axes: x = viewing direction, y = image left, z = image up
        qx, qy, qz, qw = self._quat_from_axes(cam.forward, -cam.right, -cam.down)
        sdf = ("<sdf version='1.6'><model name='global_camera'><static>true</static><link name='link'>"
               "<visual name='body'><geometry><box><size>0.025 0.090 0.025</size></box></geometry>"
               "<material><ambient>0.15 0.15 0.17 1</ambient><diffuse>0.15 0.15 0.17 1</diffuse>"
               "</material></visual>"
               "<visual name='view'><pose>0.10 0 0 0 0 0</pose><geometry><box>"
               "<size>0.18 0.004 0.004</size></box></geometry>"
               "<material><ambient>0.1 0.5 0.9 1</ambient><diffuse>0.1 0.5 0.9 1</diffuse>"
               "</material></visual></link></model></sdf>")
        if not self._spawn_service_ready():
            return
        req = SpawnEntity.Request()
        req.name, req.xml = 'global_camera', sdf
        (req.initial_pose.position.x, req.initial_pose.position.y,
         req.initial_pose.position.z) = (float(v) for v in cam.c)
        (req.initial_pose.orientation.x, req.initial_pose.orientation.y,
         req.initial_pose.orientation.z, req.initial_pose.orientation.w) = qx, qy, qz, qw
        future = self._spawn_client.call_async(req)
        res = self._spawn_reply(future)
        if res is not None and (res.success or 'exist' in res.status_message.lower()):
            self._camera_spawned = True

    def catch_net_box(self):
        """(centre xyz, size xyz) of the catch net's MoveIt box (desk top up to top + margin)."""
        h = float(self.CATCH_NET_TOP + self.CATCH_NET_MARGIN)
        (x0, x1), (y0, y1) = self.CATCH_NET_X, self.CATCH_NET_Y
        return (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * h), (x1 - x0, y1 - y0, h)

    def catch_apron_boxes(self):
        """[(centre xyz, size xyz)] of the apron's MoveIt boxes (desk top up to apron top + margin),
        the x range split around the basket footprint."""
        if not self.CATCH_APRON:
            return []
        h = float(self.CATCH_APRON_TOP + self.CATCH_NET_MARGIN)
        (y0, y1), (x0, x1) = self.CATCH_APRON_Y, self.CATCH_NET_X
        bx0 = float(self.BASKET_CENTER[0] - self.BASKET_SIZE[0] / 2 - self.CATCH_APRON_GAP)
        bx1 = float(self.BASKET_CENTER[0] + self.BASKET_SIZE[0] / 2 + self.CATCH_APRON_GAP)
        by1 = float(self.BASKET_CENTER[1] + self.BASKET_SIZE[1] / 2 + self.CATCH_APRON_GAP)
        segs = [(x0, x1)]
        if by1 > y0:                                   # the basket reaches into the apron's strip
            segs = [(a, b) for a, b in ((x0, min(x1, bx0)), (max(x0, bx1), x1)) if b - a > 1e-3]
        return [((0.5 * (a + b), 0.5 * (y0 + y1), 0.5 * h), (b - a, y1 - y0, h)) for a, b in segs]

    def catch_surface(self, x, y):
        """Where a fruit released above (x, y) lands: ('net', real top z), ('apron', z),
        ('basket', floor z) or None (off every catching surface = a miss). REAL tops (no planning
        margin); used by the release logic (drop height, R85) and the release check."""
        bc, bs = self.BASKET_CENTER, self.BASKET_SIZE
        if abs(x - bc[0]) <= bs[0] / 2 and abs(y - bc[1]) <= bs[1] / 2:
            return ("basket", float(bc[2] - bs[2] / 2))
        (nx0, nx1), (ny0, ny1) = self.CATCH_NET_X, self.CATCH_NET_Y
        if self.CATCH_NET and nx0 <= x <= nx1 and ny0 <= y <= ny1:
            return ("net", float(self.CATCH_NET_TOP))
        for (cx, cy, _), (sx, sy, _) in self.catch_apron_boxes():
            if abs(x - cx) <= sx / 2 and abs(y - cy) <= sy / 2:
                return ("apron", float(self.CATCH_APRON_TOP))
        return None

    def _publish_box(self, obj_id, centre, size):
        scene = PlanningScene(); scene.is_diff = True
        obj = CollisionObject()
        obj.header.frame_id = "base_link"
        obj.id = obj_id
        shape = SolidPrimitive()
        shape.type = SolidPrimitive.BOX
        shape.dimensions = [float(v) for v in size]
        p = Pose()
        p.position.x, p.position.y, p.position.z = (float(v) for v in centre)
        p.orientation.w = 1.0
        obj.primitives.append(shape)
        obj.primitive_poses.append(p)
        obj.operation = CollisionObject.ADD
        scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        time.sleep(0.05)

    def _add_catch_net_to_scene(self):
        """The catch net (R79) and its low apron (R85) as static MoveIt obstacles."""
        self._publish_box("catch_net", *self.catch_net_box())
        for k, (c, sz) in enumerate(self.catch_apron_boxes()):
            self._publish_box(f"catch_net_apron_{k}", c, sz)

    def _add_basket_to_scene(self):
        scene = PlanningScene(); scene.is_diff = True
        obj = CollisionObject()
        obj.header.frame_id = "base_link"
        obj.id = "col_basket"
        shape = SolidPrimitive()
        shape.type = SolidPrimitive.BOX
        shape.dimensions = [float(v) for v in self.BASKET_SIZE]
        p = Pose()
        p.position.x, p.position.y, p.position.z = (float(v) for v in self.BASKET_CENTER)
        p.orientation.w = 1.0
        obj.primitives.append(shape)
        obj.primitive_poses.append(p)
        obj.operation = CollisionObject.ADD
        scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        time.sleep(0.05)

    # The global camera and its bracket as a MoveIt obstacle (2026-10-15: the camera now sits
    # 0.6 m from the base, inside the arm's reach). On in the perception env; off here so the
    # full-knowledge env stays exactly as v5/v6r were trained (the box is at floor level, well
    # away from every approach and carry).
    CAMERA_IN_SCENE = False
    # WOOD_MARGIN (2026-10-19, results ledger R21/R23; USER DECISION: 1 cm): a clearance
    # around the WOOD only (trunk, scaffolds, laterals) in MoveIt's planning scene, so planned
    # motions keep >= 1 cm from rigid wood (the real arm would follow a grazing plan into the
    # branch). Fruit and Gazebo geometry are unchanged. Cost (R23): ~1 of 194 reachable fruit,
    # ~3% of approach poses. Evaluation v3 ran with 0; from evaluation v4 / training v7: 0.01.
    WOOD_MARGIN = 0.01
    # FRUIT CLEARANCE (2026-10-25, user decision via the agreed rule, results ledger R29): extra
    # radius around every fruit the planner knows, in MoveIt and in the corridor check, so plans
    # keep a gap from neighbouring fruit (settling error no longer ends in contact; on the real
    # robot fruit positions are never exact). 0 in the full-knowledge env-v5 (unchanged);
    # 0.005 m in the perception env.
    FRUIT_MARGIN = 0.0
    CAMERA_BOX = (0.12, 0.12, 0.09)    # m, axis-aligned, covers the 9 cm D435i at any pan
                                       # plus the bracket down to the floor

    def _add_camera_to_scene(self):
        from orange_rl.vision_model import camera_mount
        MOUNT_POSITION = camera_mount()['position']          # the current rig file
        scene = PlanningScene(); scene.is_diff = True
        obj = CollisionObject()
        obj.header.frame_id = "base_link"
        obj.id = "col_camera"
        shape = SolidPrimitive()
        shape.type = SolidPrimitive.BOX
        # box from the desk top up past the camera body (D435i 25 mm tall + margin), so a raised
        # mount (6-R79, R80: z 0.15) is still covered; at least CAMERA_BOX[2] (the low mount)
        height = max(float(self.CAMERA_BOX[2]), float(MOUNT_POSITION[2]) + 0.045)
        shape.dimensions = [float(self.CAMERA_BOX[0]), float(self.CAMERA_BOX[1]), height]
        p = Pose()
        p.position.x, p.position.y = float(MOUNT_POSITION[0]), float(MOUNT_POSITION[1])
        p.position.z = height / 2.0
        p.orientation.w = 1.0
        obj.primitives.append(shape)
        obj.primitive_poses.append(p)
        obj.operation = CollisionObject.ADD
        scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        time.sleep(0.05)

    def _clears_basket(self, p0, p1, obstacle_radius):
        """True if segment p0-p1 stays >= obstacle_radius + BASKET_CLEARANCE from the
        basket box (sampled along the segment; exact enough for spawn gating)."""
        half = self.BASKET_SIZE / 2.0
        p0, p1 = np.asarray(p0, np.float32), np.asarray(p1, np.float32)
        for s in np.linspace(0.0, 1.0, 11):
            q = p0 + s * (p1 - p0)
            d = float(np.linalg.norm(np.maximum(np.abs(q - self.BASKET_CENTER) - half, 0.0)))
            if d < obstacle_radius + self.BASKET_CLEARANCE:
                return False
        return True

    def _after_pick(self):
        """Carry the fruit to the basket: (TWO_STAGE) retreat straight back out to the
        stand-off pose, then move to the cached deposit configuration, so the next
        attempt starts there (as on the real rig). Timing is recorded in
        self._last_deposit for the high-level SMDP time model."""
        self._last_deposit = None
        self._cart_paths = None            # executed back-out paths of THIS pick (perception contacts)
        self._last_cart_path = None
        if not self.DEPOSIT_ENABLED or getattr(self, "_deposit_joints", None) is None:
            return
        r_plan, r_traj = 0.0, 0.0
        stand = getattr(self, "_last_standoff", None)
        if self.TWO_STAGE and stand is not None:
            ok_r, r_plan, r_traj = self._cartesian_move(stand[0], stand[1], self.APPROACH_VEL)
            if not ok_r:
                r_traj = 0.0
                self._node.get_logger().warn('retreat to stand-off failed -> planning '
                                             'to the basket directly')
        elif self.RETREAT_DIST:
            ok_r, r_plan, r_traj = self._post_grasp_retreat()   # counts retreat_ok/_skipped/_failed
            if not ok_r:
                r_traj = 0.0
        self._last_standoff = None
        if self.TOPOLOGY == "direct":
            # release in place: no carry, no carry recovery; the retreat is charged in
            # _primitive_dt, the deposit move is not (and T_DEPOSIT_FALLBACK is not added).
            # R85: the drop onto the catching surface below must be <= MAX_DROP; carry down first
            # if needed; with no catching surface below, carry the fruit to the basket.
            d_plan, d_traj, rel = self._release_direct()
            if rel.get("to_basket") is not None:
                ok = rel["to_basket"]
                self._last_deposit = {"ok": ok, "plan_s": r_plan + d_plan + rel["c_plan"],
                                      "traj_s": rel["c_traj"], "vel": self.DEPOSIT_VEL,
                                      "retreat_s": r_traj + d_traj, "release": rel}
                if not ok:
                    self._node.get_logger().warn('release: no catching surface below and the carry '
                                                 'to the basket failed -> released where it is')
                return
            self._last_deposit = {"ok": True, "plan_s": r_plan + d_plan, "traj_s": 0.0,
                                  "vel": self.DEPOSIT_VEL, "retreat_s": r_traj + d_traj, "release": rel}
            self._spawn_stat("release_in_place")
            return
        ok, plan_s, traj_s = self._move_to_joints(self._deposit_joints, vel=self.DEPOSIT_VEL)
        if not ok and self.RECOVERY_DISTS:
            ok, plan_s, traj_s, r_traj = self._recover_carry(plan_s, traj_s, r_traj)
        self._last_deposit = {"ok": ok, "plan_s": plan_s + r_plan, "traj_s": traj_s,
                              "vel": self.DEPOSIT_VEL, "retreat_s": r_traj}
        self._spawn_stat("deposit_ok" if ok else "deposit_failed")   # carry counter
        if not ok:
            self._node.get_logger().warn('deposit move failed -> arm stays at pick pose')

    # ── R85: releasing the fruit (fruit to fruit) ──
    # Rule (both cycles): padded catching surface, drop <= MAX_DROP from the fruit's bottom to the
    # surface's REAL top (catch_surface). Basket: the deposit pose already releases ~2 cm above the
    # rim (~22 cm onto the empty floor). Fruit to fruit: after the retreat the gripper moves straight
    # down (tool0 Cartesian, every waypoint MoveIt-validated, time charged) until the drop is
    # <= MAX_DROP; if the full descent is not valid, half of it; else it releases from where it is
    # (counted release_high_drop). No catching surface below (off net, apron and basket): carry the
    # fruit to the basket (deposit pose, as the basket cycle; release_to_basket / _failed).
    MAX_DROP = 0.30          # m, fruit bottom -> catching surface (R85: literature justification)
    DESCENT_MARGIN = 0.01    # m, aim this far inside the limit
    # S1 (user, 2026-11-17): sensitivity of the drop rule. False = release from where the retreat
    # ends, straight onto the surface below, with no descent (high drops are still counted). Set
    # only by run_hier_eval_only.py --no-carry-down (own folder, META carry_down False); never trained on.
    CARRY_DOWN = True

    def _held_fruit_centre(self):
        """Centre of the held fruit: tool0 + tool z * (GRIPPER_LEN + radius + GRASP_INSET), the
        grasp geometry of _get_candidate_pose. None if the approach orientation is unknown."""
        q = getattr(self, "_last_approach_quat", None)
        if q is None:
            return None, None
        x, y, z, w = (float(v) for v in q)
        tool_z = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        off = float(self.GRIPPER_LEN) + float(self.ORANGE_RADIUS) + float(self.GRASP_INSET)
        return np.asarray(self._get_tool0_position(), dtype=float) + tool_z * off, q

    def _validated_descent(self, dz, q):
        """Straight tool0 move DOWN by dz (same orientation), planned without collision checking,
        then the WHOLE ARM checked with MoveIt at every waypoint; executed only if all are valid.
        Returns (success, planning_s, trajectory_s)."""
        target = np.asarray(self._get_tool0_position(), dtype=float) - np.array([0.0, 0.0, float(dz)])
        res, plan_s, traj_s, path = self._cartesian_plan(target, q, self.APPROACH_VEL, avoid_collisions=False)
        if res is None or not path:
            return False, plan_s, 0.0
        if not all(self._goal_config_valid(s) for s in path[1:]):
            return False, plan_s, 0.0
        ok = self._cartesian_execute(res, traj_s)
        if ok:
            self._last_cart_path = (getattr(self, "_cart_paths", None) or []) + path
            self._cart_paths = self._last_cart_path
        return ok, plan_s, (traj_s if ok else 0.0)

    def _release_direct(self):
        """R85 release for fruit to fruit. Returns (plan_s, traj_s of the descent, info dict)."""
        rel = {"surface": None, "drop": None, "descent": 0.0, "to_basket": None, "c_plan": 0.0, "c_traj": 0.0}
        c, q = self._held_fruit_centre()
        if c is None:
            return 0.0, 0.0, rel
        surf = self.catch_surface(float(c[0]), float(c[1]))
        if surf is None:                                  # nothing below: carry it to the basket
            ok, c_plan, c_traj = self._move_to_joints(self._deposit_joints, vel=self.DEPOSIT_VEL)
            rel.update(to_basket=bool(ok), c_plan=c_plan, c_traj=c_traj if ok else 0.0, surface="basket (carried)")
            self._spawn_stat("release_to_basket" if ok else "release_to_basket_failed")
            return 0.0, 0.0, rel
        name, z_top = surf
        rel["surface"] = name
        drop = float(c[2]) - float(self.ORANGE_RADIUS) - float(z_top)
        d_plan, d_traj = 0.0, 0.0
        if drop > self.MAX_DROP and self.CARRY_DOWN:
            need = drop - self.MAX_DROP + self.DESCENT_MARGIN
            for dz in (need, 0.5 * need):
                ok, p_s, t_s = self._validated_descent(dz, q)
                d_plan += p_s
                if ok:
                    d_traj += t_s
                    drop -= dz
                    rel["descent"] = float(dz)
                    break
            self._spawn_stat("release_carry_down" if rel["descent"] > 0 else "release_carry_down_failed")
        if drop > self.MAX_DROP + 1e-6:
            self._spawn_stat("release_high_drop")
        self._spawn_stat(f"release_on_{name}")
        rel["drop"] = float(drop)
        self.release_drops = (getattr(self, "release_drops", None) or []) + [float(drop)]
        return d_plan, d_traj, rel

    def _at_park(self):
        """True if the arm is at the park (= deposit) configuration."""
        q_dep = getattr(self, "_deposit_joints", None)
        if q_dep is None:
            return True
        q = np.asarray(self._joint_positions, dtype=float)
        return bool(np.max(np.abs(q - np.asarray(q_dep, dtype=float))) <= self.ESCAPE_TOL)

    def _escape_to_park(self, stat="escape"):
        """TOPOLOGY "direct" only: after a FAILED option, move back to the park (= deposit)
        pose, so the next attempt plans from a clear posture. Returns its modelled real-robot
        seconds (planning + trajectory rescaled to REAL_VEL_SCALE, as the carry). Counts
        <stat>_ok / <stat>_failed (escape_* by default; the perception env's final look from
        park uses final_look_*); nothing happens if the arm is already parked."""
        if self.TOPOLOGY != "direct" or getattr(self, "_deposit_joints", None) is None \
                or self._at_park():
            self._park_trail = []
            return 0.0
        q0 = [float(v) for v in np.asarray(self._joint_positions, dtype=float)]
        ok, plan_s, traj_s = self._move_to_joints(self._deposit_joints, vel=self.DEPOSIT_VEL)
        retrace_s, n_back = 0.0, 0
        if not ok and self.ESCAPE_BACKOUT:                    # R61: back out the way it came in
            ok, p2, traj_s, retrace_s, n_back = self._escape_backout()
            plan_s = float(plan_s) + p2
            if ok:
                self._spawn_stat(f"{stat}_backout_ok")
        self._spawn_stat(f"{stat}_ok" if ok else f"{stat}_failed")
        if ok:
            self._park_trail = []
        else:
            self._node.get_logger().warn(f'[direct] {stat}: move to the park pose failed'
                                         f'{" (also after backing out)" if self.ESCAPE_BACKOUT else ""}'
                                         f' -> arm stays')
        sec = (float(plan_s) + float(traj_s) * float(self.DEPOSIT_VEL) / self.REAL_VEL_SCALE
               + float(retrace_s) * float(self.APPROACH_VEL) / self.REAL_VEL_SCALE)
        # every move to park of this tree, with its start posture and modelled seconds (R52): the
        # evaluation fits stow time vs posture from them, to charge the rules' offline early leaves
        moves = getattr(self, "_park_moves", None)
        if moves is not None:
            moves.append(dict(q=q0, s=sec, ok=bool(ok), stat=str(stat), backout=int(n_back)))
        return sec

    def _escape_backout(self):
        """R61: after a failed direct move to park, retrace the executed approach paths since the arm
        left park (newest first), trying park after each; then the validated straight back-out along
        the last approach line. Returns (ok, planning_s, park_traj_s, retrace_traj_s, n_backouts)."""
        plan_tot, retr, n = 0.0, 0.0, 0
        log = self._node.get_logger()
        for path, times in reversed(list(getattr(self, "_park_trail", None) or [])):
            if len(path) < 2 or len(path) != len(times):
                continue
            ok_r, t_r, _reached = self._retrace_once(path, times, partial=False)
            if t_r is None:                                  # not near this path: try the older one
                continue
            if not ok_r:
                break
            retr += float(t_r); n += 1
            ok, p, t = self._move_to_joints(self._deposit_joints, vel=self.DEPOSIT_VEL)
            plan_tot += float(p)
            log.warn(f'[direct] back-out {n}: retraced {t_r:.1f} s, move to park {"ok" if ok else "failed"}')
            if ok:
                return True, plan_tot, float(t), retr, n
        if getattr(self, "_last_approach_quat", None) is not None:
            for d in self.RECOVERY_DISTS:
                ok_b, b_plan, b_traj, _p = self._validated_back_out(d)
                plan_tot += float(b_plan)
                if ok_b:
                    retr += float(b_traj); n += 1
                    ok, p, t = self._move_to_joints(self._deposit_joints, vel=self.DEPOSIT_VEL)
                    plan_tot += float(p)
                    log.warn(f'[direct] straight back-out {d:.2f} m, move to park {"ok" if ok else "failed"}')
                    if ok:
                        return True, plan_tot, float(t), retr, n
                    break
        return False, plan_tot, 0.0, retr, n

    # ── primitive step + SMDP time model ──
    def step(self, action):
        """One LOW-LEVEL decision (ClusterFoliageEnv.step), plus the SMDP time info:
        info["dt"] (modelled real-robot seconds), info["discount"] = gamma^(dt/T0) and
        info["action_mask"] (the NEXT state's 13-dim pose mask, for the masked DDQN
        target). The hierarchical env calls this per primitive and sums dt."""
        self._last_exec = None                   # set by _execute_approach
        self._last_deposit = None                # set by _after_pick
        self._last_ik = None                     # set by _solve_approach_ik
        n_before = sum(1 for o in self.oranges if o["picked"])
        t_before = self.target_idx
        d_before = (int(self.oranges[t_before].get("n_defer", 0))
                    if t_before is not None and t_before < len(self.oranges) else None)
        obs, reward, terminated, truncated, info = super().step(action)
        picked = sum(1 for o in self.oranges if o["picked"]) > n_before
        dt = self._primitive_dt(picked)
        info["dt"] = dt
        # R54: did this primitive END the attempt on its target (picked, skipped/dropped,
        # deferred or abandoned)? The v4 pose selector's return is per attempt (its option).
        info["picked"] = int(picked)
        # R59: the pose selector DROPPED the target (v4 free skip with a pose available): no attempt
        # was made, so fruit to fruit the arm stays where it is (no escape to park)
        info["dropped"] = bool(info.get("skipped") and t_before is not None and t_before < len(self.oranges)
                               and self.oranges[t_before].get("last_outcome") == "dropped")
        _ex = self._last_exec or {}
        # R61: keep the executed approach path (the arm really moved along it) for the escape back-out
        if (self.TOPOLOGY == "direct" and _ex.get("error_code") == 1 and _ex.get("path")
                and _ex.get("path_t") and len(_ex["path"]) == len(_ex["path_t"])):
            trail = getattr(self, "_park_trail", None)
            if trail is None:
                trail = self._park_trail = []
            trail.append(([list(q) for q in _ex["path"]], list(_ex["path_t"])))
            del trail[:-self.ESCAPE_TRAIL_MAX]
        info["moved"] = bool(picked or float(_ex.get("exec_s", _ex.get("traj_s", 0.0)) or 0.0) > 0.0)
        info["attempt_end"] = bool(picked or terminated or (t_before is not None and (
            self.target_idx != t_before or (t_before < len(self.oranges) and
                                            int(self.oranges[t_before].get("n_defer", 0)) != d_before))))
        info["discount"] = float(self.SMDP_GAMMA ** (dt / self.SMDP_T0))
        info["tree_fallback"] = bool(getattr(self, "tree_fallback", False))
        ex = self._last_exec or {}
        if ex.get("planned") and "goal_dist" in ex:      # IK-goal diagnostic (base env)
            info["ik_goal_dist"] = ex["goal_dist"]          # sum |q_goal - q_now| (rad)
            info["ik_goal_maxjoint"] = ex["goal_maxjoint"]  # largest single-joint change
            info["plan_ok"] = ex.get("error_code") == 1
            info["plan_s"] = float(ex.get("plan_s", 0.0))
            info["traj_s"] = float(ex.get("traj_s", 0.0))
            info["plan_code"] = ex.get("error_code")        # MoveItErrorCodes value (1 = ok)
            if not info["plan_ok"]:
                # WHY plans fail (2026-10-13): 33 of 38 failures in the low-level evals
                # returned in < 1 s, i.e. MoveIt refused before searching. Count by
                # MoveIt error code and by instant (< 1 s) vs slow, shown in the env stats.
                self._spawn_stat(f"plan_fail_code_{ex.get('error_code')}")
                if ex.get('error_code') == -10:              # R85 / R83: START_STATE_IN_COLLISION
                    self._log_start_state("planning: start state in collision (MoveIt -10)")
                self._spawn_stat("plan_fail_instant" if info["plan_s"] < 1.0
                                 else "plan_fail_slow")
            ikd = getattr(self, "_last_ik", None)
            if ikd is not None:                             # closest-IK-goal bookkeeping
                info["ik_first_dist"] = ikd["first_dist"]   # what ONE call would have given
                info["ik_calls"] = ikd["calls"]
        elif self._last_exec is not None and not ex.get("planned"):
            info["ik_failed"] = True                        # live IK found no goal at all
        if self.target_idx is not None and self.orange_position is not None:
            info["action_mask"] = self._pose_masks().copy()    # cached; cheap
        else:
            info["action_mask"] = np.ones(self.N_POSES + 1, dtype=bool)
        return obs, reward, terminated, truncated, info

    def _primitive_dt(self, picked):
        """Modelled real-robot seconds for ONE low-level step, from the timing that
        _execute_approach recorded in self._last_exec (None if no plan was attempted,
        e.g. a masked skip or a pre-motion infeasible pose)."""
        dt = self.T_DECISION
        ex = getattr(self, "_last_exec", None)
        if ex is not None and ex.get("planned"):
            dt += float(ex.get("plan_s", 0.0))
            # motion actually EXECUTED (two-stage: includes the stand-off move even if
            # the straight-in move then failed); single-stage: only on success
            moved = ex.get("exec_s", ex.get("traj_s", 0.0) if picked else 0.0)
            dt += float(moved) * self.REAL_TRAJ_SCALE
        if picked:
            dep = getattr(self, "_last_deposit", None)       # set by _after_pick
            if dep is not None:
                dt += float(dep["plan_s"]) + \
                    float(dep["traj_s"]) * float(dep["vel"]) / self.REAL_VEL_SCALE + \
                    float(dep.get("retreat_s", 0.0)) * self.REAL_TRAJ_SCALE
            else:
                dt += self.T_DEPOSIT_FALLBACK
            dt += self.T_GRASP_RELEASE
        return dt

    # ── two-stage approach (see ClusterFoliageEnv.TWO_STAGE) ──
    def _execute_approach(self, pose):
        """TWO_STAGE: (1) IK for the stand-off pose (same orientation, STANDOFF_DIST back
        along the approach line), free-space plan + execute to it; (2) straight Cartesian
        move into the pre-grasp pose along the already-checked corridor. Records timing in
        self._last_exec: plan_s (both planning steps), traj_s/exec_s (motion actually
        executed, including the stand-off move when stage 2 then fails)."""
        if not self.TWO_STAGE:
            return super()._execute_approach(pose)
        qx, qy, qz, qw = self._get_approach_orientation(pose)
        self._last_exec = {"planned": False, "plan_s": 0.0, "traj_s": 0.0, "exec_s": 0.0}
        stand = self._standoff_point(pose)
        j_stand = self._solve_ik_seeded(stand, qx, qy, qz, qw, timeout_sec=0.6)
        if j_stand is None or not self._goal_config_valid(j_stand):
            return False, False                       # stand-off unreachable -> plan fail
        self._last_exec["planned"] = True
        ok1, p1, t1 = self._move_to_joints(j_stand, vel=self.APPROACH_VEL)
        self._last_exec["plan_s"] += p1
        if not ok1:
            return False, False
        self._last_exec["exec_s"] += t1
        self._last_exec["traj_s"] += t1
        self._last_standoff = (stand, (qx, qy, qz, qw))
        ok2, p2, t2 = self._cartesian_move(pose, (qx, qy, qz, qw), self.APPROACH_VEL)
        self._last_exec["plan_s"] += p2
        if ok2:
            self._last_exec["exec_s"] += t2
            self._last_exec["traj_s"] += t2
        return ok2, False

    def _recover_carry(self, plan_s, traj_s, r_traj):
        """Carry recovery after a failed carry (see RECOVERY_DISTS). Planning time of every
        carry attempt is summed; retrace / back-out motion (approach speed) is charged as
        retreat time. A retrace that ends at the deposit pose completes the carry by itself.
        Counts recovery_retrace, recovery_full_retrace, recovery_backout or recovery_failed.
        Returns (ok, plan_s, carry_traj_s, retreat_s)."""
        def carry(p_before):
            ok_c, p, t = self._move_to_joints(self._deposit_joints, vel=self.DEPOSIT_VEL)
            return ok_c, p + p_before, t

        def at_deposit():
            return np.max(np.abs(np.asarray(self._joint_positions, dtype=float)
                                 - np.asarray(self._deposit_joints, dtype=float))) < 0.05

        path, times = getattr(self, "_approach_path", None) or (None, None)
        log = self._node.get_logger()
        log.warn(f'[recovery] carry failed; approach path: '
                 f'{len(path) if path else None} waypoints, times {len(times) if times else None}')
        if path and times and len(path) == len(times) and len(path) >= 2:
            for partial in (True, False):
                ok_r, t_r, reached_start = self._retrace_approach(partial=partial)
                log.warn(f'[recovery] {"partial" if partial else "full"} retrace: ok={ok_r} '
                         f'time={t_r:.2f}s reached_start={reached_start}')
                if not ok_r:
                    break
                r_traj += t_r
                name = "recovery_retrace" if (partial and not reached_start) else "recovery_full_retrace"
                if reached_start and at_deposit():
                    self._spawn_stat(name)               # the retrace was the carry
                    return True, plan_s, 0.0, r_traj
                ok, plan_s, traj_s = carry(plan_s)
                if ok:
                    self._spawn_stat(name)
                    return ok, plan_s, traj_s, r_traj
                if reached_start:
                    break
        if getattr(self, "_last_approach_quat", None) is not None:
            for d in self.RECOVERY_DISTS:
                ok_b, b_plan, b_traj, _p = self._validated_back_out(d)
                plan_s += b_plan
                if ok_b:
                    r_traj += b_traj
                    ok, plan_s, traj_s = carry(plan_s)
                    if ok:
                        self._spawn_stat("recovery_backout")
                        return ok, plan_s, traj_s, r_traj
                    break
        self._spawn_stat("recovery_failed")
        return False, plan_s, traj_s, r_traj

    def _retrace_approach(self, partial=True):
        """Drive back along the recorded approach path (self._approach_path: joint waypoints and
        their times) from the waypoint nearest the current state. partial=True stops at the
        first point after which RETRACE_MARGIN consecutive waypoints are collision-free for
        MoveIt (whole arm); partial=False goes back to the start of the approach. Uses the
        approach's own timing, reversed. Returns (ok, trajectory_s, reached_start)."""
        path, times = self._approach_path
        for attempt in range(2):
            ok, t, reached = self._retrace_once(path, times, partial)
            if ok or t is None:                        # t None: nothing to retrace
                return ok, (t or 0.0), reached
        return False, 0.0, reached

    def _moveit_joint_state(self):
        """The arm's joint positions as MoveIt currently sees them (/get_planning_scene,
        ROBOT_STATE), in JOINT_NAMES order -- the state a trajectory's first point is checked
        against (allowed_start_tolerance 0.01 rad). Falls back to /joint_states."""
        if getattr(self, "_get_scene_client", None) is None:
            self._get_scene_client = self._node.create_client(GetPlanningScene, '/get_planning_scene')
        if self._get_scene_client.wait_for_service(timeout_sec=2.0):
            req = GetPlanningScene.Request()
            req.components.components = PlanningSceneComponents.ROBOT_STATE
            fut = self._get_scene_client.call_async(req)
            rclpy.spin_until_future_complete(self._node, fut, timeout_sec=3.0)
            res = fut.result()
            if res is not None:
                js = res.scene.robot_state.joint_state
                try:
                    return np.array([js.position[list(js.name).index(n)] for n in self.JOINT_NAMES], dtype=float)
                except ValueError:
                    pass
        return np.asarray(self._joint_positions, dtype=float)

    def _retrace_once(self, path, times, partial):
        """One retrace attempt (see _retrace_approach). Lets the arm settle, starts the
        trajectory at MoveIt's current state and gives the first step (current state -> nearest
        waypoint) time in proportion to its size. Returns (ok, trajectory_s or None if there is
        nothing to retrace, reached_start)."""
        self._settle(self.EXEC_SETTLE_S)
        self._ensure_still()                           # R122 safety net (wall time only)
        q = self._moveit_joint_state()
        P = np.asarray(path, dtype=float)
        j = int(np.argmin(np.abs(P - q).sum(axis=1)))          # nearest waypoint
        stop = 0
        if partial:
            run = 0
            for k in range(j - 1, -1, -1):
                run = run + 1 if self._goal_config_valid(path[k]) else 0
                if run >= self.RETRACE_MARGIN:
                    stop = k
                    break
        idx = list(range(j, stop - 1, -1))
        # the collision checks above take time: read MoveIt's state again right before sending
        q = self._moveit_joint_state()
        dist = float(np.abs(P[j] - q).sum())
        self._node.get_logger().warn(
            f'[recovery] retrace from waypoint {j}/{len(path) - 1} (joint distance '
            f'{dist:.3f} rad) back to {stop}')
        if dist > self.RETRACE_MAX_JUMP:
            # not near the approach path any more (e.g. a carry aborted part-way): the first
            # step would be a long unchecked joint move -> no retrace
            self._node.get_logger().warn('[recovery] arm too far from the approach path -> no retrace')
            return False, None, False
        if len(idx) < 1 or (len(idx) == 1 and np.abs(P[idx[0]] - q).sum() < 1e-4):
            return False, None, stop == 0
        pts_q = [q.tolist()] + [path[k] for k in idx]
        # reversed timing: the step k+1 -> k takes as long as k -> k+1 did; the first step
        # (current state -> nearest waypoint) at most 0.5 rad/s on any joint, at least 0.5 s
        steps = [max(0.5, float(np.abs(P[j] - q).max()) / 0.5)]
        steps += [max(times[a] - times[b], 1e-3) for a, b in zip(idx[:-1], idx[1:])]
        t_cum = np.cumsum([0.0] + steps).tolist()
        ok = self._execute_joint_path(pts_q, t_cum)
        return ok, (t_cum[-1] if ok else 0.0), stop == 0

    def _execute_joint_path(self, points, t_from_start):
        """Execute a joint-space path (JOINT_NAMES order) with the given times through
        /execute_trajectory. Returns success."""
        from moveit_msgs.msg import RobotTrajectory
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        from builtin_interfaces.msg import Duration
        if getattr(self, "_exec_client", None) is None:
            self._exec_client = ActionClient(self._node, ExecuteTrajectory, '/execute_trajectory')
        if not self._exec_client.wait_for_server(timeout_sec=3.0):
            self._node.get_logger().error('/execute_trajectory unavailable')
            return False
        jt = JointTrajectory()
        jt.joint_names = list(self.JOINT_NAMES)
        for qs, t in zip(points, t_from_start):
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in qs]
            pt.time_from_start = Duration(sec=int(t), nanosec=int((t - int(t)) * 1e9))
            jt.points.append(pt)
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = RobotTrajectory(joint_trajectory=jt)
        self._journal("joint_path_exec", points=len(points))
        self._motion(True)
        try:
            gf = self._exec_client.send_goal_async(goal)
            rclpy.spin_until_future_complete(self._node, gf, timeout_sec=10.0)
            gh = gf.result()
            if gh is None or not gh.accepted:
                self._node.get_logger().warn('[recovery] retrace trajectory not accepted')
                return False
            rf = gh.get_result_async()
            rclpy.spin_until_future_complete(self._node, rf, timeout_sec=float(t_from_start[-1]) + 15.0)
            code = rf.result().result.error_code.val if rf.result() is not None else None
            if code != 1:
                self._node.get_logger().warn(f'[recovery] retrace execution failed, MoveIt code {code}')
            self._journal("joint_path_exec_end", code=code)
            return code == 1
        finally:
            self._motion(False)

    def _post_grasp_retreat(self):
        """Straight back out along the last approach line by RETREAT_DIST, executed only if
        MoveIt validates the arm along it (see RETREAT_DIST). Counts retreat_ok, retreat_skipped
        (path not collision-free -> carry from the grasp pose) or retreat_failed (no path or
        execution failed). Returns (success, planning_s, trajectory_s)."""
        ok, plan_s, traj_s, path = self._validated_back_out(self.RETREAT_DIST)
        self._spawn_stat("retreat_ok" if ok else
                         ("retreat_skipped" if path == "invalid" else "retreat_failed"))
        return ok, plan_s, traj_s

    def _validated_back_out(self, dist):
        """Plan a straight tool0 move of `dist` back along the last approach line WITHOUT
        collision checking, check the WHOLE ARM with MoveIt (/check_state_validity) at every
        waypoint after the first RETREAT_FREE, and execute it only if all are valid.
        Returns (success, planning_s, trajectory_s, path); path = "invalid" when the check
        rejected it (nothing executed), None when no path was found."""
        q = getattr(self, "_last_approach_quat", None)
        if q is None:
            return False, 0.0, 0.0, None
        x, y, z, w = (float(v) for v in q)
        tool_z = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        target = np.asarray(self._get_tool0_position(), dtype=float) - tool_z * float(dist)
        res, plan_s, traj_s, path = self._cartesian_plan(target, q, self.APPROACH_VEL, avoid_collisions=False)
        if res is None or not path:
            return False, plan_s, 0.0, None
        n_free = int(round(self.RETREAT_FREE / max(self.CART_MAX_STEP, 1e-6)))
        check = path[min(n_free + 1, len(path) - 1):]
        if not all(self._goal_config_valid(s) for s in check):
            return False, plan_s, 0.0, "invalid"
        ok = self._cartesian_execute(res, traj_s)
        if ok:
            self._last_cart_path = (getattr(self, "_cart_paths", None) or []) + path
            self._cart_paths = self._last_cart_path
        return ok, plan_s, (traj_s if ok else 0.0), path

    def _cartesian_move(self, xyz, quat, vel, avoid_collisions=True):
        """Straight-line tool0 move from the CURRENT state to (xyz, quat) via MoveIt's
        /compute_cartesian_path (collision-checked every CART_MAX_STEP unless
        avoid_collisions=False), executed with /execute_trajectory. Records the joint path in
        self._last_cart_path. Returns (success, planning_s, trajectory_s)."""
        self._last_cart_path = None
        res, plan_s, traj_s, path = self._cartesian_plan(xyz, quat, vel, avoid_collisions)
        if res is None:
            return False, plan_s, 0.0
        self._last_cart_path = path
        return self._cartesian_execute(res, traj_s), plan_s, traj_s

    def _cartesian_plan(self, xyz, quat, vel, avoid_collisions=True):
        """Plan (not execute) the straight-line tool0 move. Returns (response or None if no
        (near-)complete path, planning_s, trajectory_s, joint path in JOINT_NAMES order)."""
        if getattr(self, "_cart_client", None) is None:
            self._cart_client = self._node.create_client(GetCartesianPath, '/compute_cartesian_path')
            self._exec_client = ActionClient(self._node, ExecuteTrajectory, '/execute_trajectory')
        if not self._cart_client.wait_for_service(timeout_sec=3.0):
            self._node.get_logger().error('/compute_cartesian_path unavailable')
            return None, 0.0, 0.0, None
        self._ensure_still()                           # R122 safety net (wall time only)
        req = GetCartesianPath.Request()
        req.header.frame_id = "base_link"
        req.header.stamp = self._node.get_clock().now().to_msg()
        req.group_name, req.link_name = "ur_manipulator", "tool0"
        # R122: plan from the arm's ACTUAL state (before: empty start state = the planning scene's, which
        # execution then compared with the latest joint states). is_diff keeps the attached gripper (R88).
        req.start_state.joint_state.name = list(self.JOINT_NAMES)
        req.start_state.joint_state.position = [float(v) for v in np.asarray(self._joint_positions, dtype=float)]
        req.start_state.is_diff = True
        p = Pose()
        p.position.x, p.position.y, p.position.z = (float(v) for v in xyz[:3])
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = (float(v) for v in quat)
        req.waypoints = [p]
        req.max_step = float(self.CART_MAX_STEP)
        req.jump_threshold = 0.0
        req.avoid_collisions = bool(avoid_collisions)
        req.max_velocity_scaling_factor = req.max_acceleration_scaling_factor = float(vel)
        t0 = time.time()
        fut = self._cart_client.call_async(req)
        rclpy.spin_until_future_complete(self._node, fut, timeout_sec=5.0)
        plan_s = time.time() - t0
        res = fut.result()
        if res is None or res.fraction < self.CART_MIN_FRACTION:
            return None, plan_s, 0.0, None
        jt = res.solution.joint_trajectory
        pts = jt.points
        traj_s = (float(pts[-1].time_from_start.sec) + 1e-9 * float(pts[-1].time_from_start.nanosec)
                  if pts else 0.0)
        path = None
        try:
            order = [list(jt.joint_names).index(n) for n in self.JOINT_NAMES]
            path = [[float(p.positions[k]) for k in order] for p in pts]
        except ValueError:
            pass
        return res, plan_s, traj_s, path

    def _cartesian_execute(self, res, traj_s):
        """Execute a planned Cartesian path (response of _cartesian_plan). Returns success."""
        if not self._exec_client.wait_for_server(timeout_sec=3.0):
            self._node.get_logger().error('/execute_trajectory unavailable')
            return False
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = res.solution
        self._journal("cartesian_exec")
        self._motion(True)
        try:
            gf = self._exec_client.send_goal_async(goal)
            rclpy.spin_until_future_complete(self._node, gf, timeout_sec=10.0)
            gh = gf.result()
            if gh is None or not gh.accepted:
                return False
            rf = gh.get_result_async()
            rclpy.spin_until_future_complete(self._node, rf, timeout_sec=traj_s + 15.0)
            ok = rf.result() is not None and rf.result().result.error_code.val == 1
            self._journal("cartesian_exec_end", ok=bool(ok))
            return ok
        finally:
            self._motion(False)

    def _move_to_joints(self, joints, vel=1.0):
        """Plan + execute a joint-space goal with the shared planner settings.
        Returns (success, planning_time_s, planned_trajectory_duration_s)."""
        goal = MoveGroup.Goal()
        goal.request.group_name = "ur_manipulator"
        goal.request.planner_id = self.PLANNER_ID
        goal.request.num_planning_attempts = self.PLANNING_ATTEMPTS
        goal.request.allowed_planning_time = self.PLANNING_TIME
        goal.request.max_velocity_scaling_factor = float(vel)
        goal.request.max_acceleration_scaling_factor = float(vel)
        cs = Constraints()
        for name, q in zip(self.JOINT_NAMES, joints):
            jc = JointConstraint()
            jc.joint_name, jc.position = name, float(q)
            jc.tolerance_above = jc.tolerance_below = 0.05
            jc.weight = 1.0
            cs.joint_constraints.append(jc)
        goal.request.goal_constraints.append(cs)
        self._ensure_still()                           # R122 safety net, BEFORE the planning clock starts
        t0 = time.time()
        result, _retries = self._move_group_result(goal)   # retries start-state rejections
        if result is None:
            return False, time.time() - t0, 0.0
        plan_s = float(getattr(result, "planning_time", 0.0) or (time.time() - t0))
        traj_s = 0.0
        self._last_move_path = None
        try:
            jt = result.planned_trajectory.joint_trajectory
            pts = jt.points
            if pts:
                tfs = pts[-1].time_from_start
                traj_s = float(tfs.sec) + 1e-9 * float(tfs.nanosec)
                order = [list(jt.joint_names).index(n) for n in self.JOINT_NAMES]
                self._last_move_path = [[float(p.positions[k]) for k in order] for p in pts]
        except (AttributeError, ValueError):
            pass
        return result.error_code.val == 1, plan_s, traj_s

    # ── observation (28-dim; see OBS_DIM note above) ─────────────────
    def _get_observation(self):
        """Full-tree observation. Identical to foliage EXCEPT the 6 always-zero
        'collision flags' are replaced by the 12-dim per-pose feasibility of the
        CURRENT target -- self._cached_ik_mask, already computed by the live
        action mask, so this is free. 1.0 = that candidate pose is IK+corridor
        feasible right now, 0.0 = not. Because the 12 poses are 4 azimuths x 3
        heights, this directly tells the agent which SIDES/HEIGHTS of the fruit
        are blocked -- real spatial awareness grounded in IK, not a stub.
          [target_xyz(3), joints(6), pose_feasibility(12), nearest-2 offsets(6),
           remaining fraction(1) = un-picked / MAX_TOTAL_FRUIT]
        """
        tgt = (np.asarray(self.orange_position, dtype=np.float32)
               if self.orange_position is not None else np.zeros(3, dtype=np.float32))
        joints = self._get_joint_angles()

        # per-pose feasibility of the current target (poses only, not the skip bit)
        if self.target_idx is not None and self.use_ik_mask:
            # _pose_masks, NOT action_masks: inside the hierarchical env action_masks()
            # is the HIGH-level fruit mask (bug until 2026-10-02: the frozen low level
            # received fruit-slot legality here instead of per-pose feasibility).
            feas = self._pose_masks()[:self.N_POSES].astype(np.float32)
        else:
            feas = np.zeros(self.N_POSES, dtype=np.float32)

        # nearest-2 remaining oranges as relative offsets (as in foliage)
        neigh = np.zeros(6, dtype=np.float32)
        if self.orange_position is not None:
            others = [o for o in self.oranges
                      if not o["picked"] and not o.get("unknown")
                      and o is not self._current_orange()]
            others.sort(key=lambda o: np.linalg.norm(o["pos"] - tgt))
            for i, o in enumerate(others[:2]):
                neigh[i * 3:(i + 1) * 3] = (o["pos"] - tgt).astype(np.float32)

        # fraction of the tree's capacity still hanging, in [0, 1] (was the raw count 0-20,
        # ~20x the scale of every other input; 2026-10-06, low-level v2)
        n_remaining = np.float32(sum(1 for o in self.oranges
                                     if not o["picked"] and not o.get("unknown"))
                                 / float(self.MAX_TOTAL_FRUIT))
        return np.concatenate(
            [tgt, joints, feas, neigh, [n_remaining]]).astype(np.float32)

    def close(self):
        # Full reverse-order teardown so NOTHING is left in the world when the
        # process ends. Previously only the trunk was deleted here (primaries
        # never were), so stray primary branches survived into the NEXT run --
        # a fresh env has no Python record of the old process's entities, so it
        # could never clean them up. That was the residual-branches-across-runs
        # bug. _teardown_previous also removes feeders + fruit; the subsequent
        # super().close() calls are then harmless no-ops.
        self._teardown_previous()
        super().close()

    # ── authoritative teardown (kills the delete/respawn race) ────
    def _teardown_previous(self):
        """Delete the previous episode's/attempt's geometry in strict
        reverse-dependency order -- fruit -> feeders -> primaries -> trunk --
        then AUTHORITATIVELY sweep the world and BLOCK until it is genuinely
        clear before any respawn.

        The tracked deletes (below) also clear the planning-scene objects. But
        tracked deletes alone are NOT enough: entity names are STABLE across
        episodes, so if a respawn ever races a not-yet-finished delete, the
        colliding spawn is rejected and its old entity is left behind -- and
        because the Python trackers were already cleared, that entity is now
        UNTRACKED and nothing would ever delete it (the trunk-churn / floating-
        branch glitch). The /get_model_list sweep fixes that class of bug for
        good: it removes ANY trunk/primary_*/feeder_*/orange_* still present,
        tracked or not, then the barrier waits until none remain. First-episode
        trackers are empty and the world is clean, so this is cheap then."""
        tracked = ([o["name"] for o in self.oranges]
                   + [b["name"] for b in self.branches]
                   + [pb["name"] for pb in self.primary_branches]
                   + ([self.trunk["name"]] if self.trunk is not None else []))
        self._delete_cluster()     # fruit   (Gazebo only -- scene: see _purge_scene_objects)
        self._delete_branches()    # feeders (Gazebo + planning scene)
        self._delete_primaries()   # primaries (Gazebo + planning scene)
        self._delete_trunk()       # trunk   (Gazebo + planning scene)
        self._purge_scene_objects()  # fruit + any leftover tree parts (planning scene)
        stray = self._list_present_tree_entities()   # untracked orphans, if any
        for name in stray:
            self._delete_entity(name)
        if stray:
            self._node.get_logger().warn(
                f'teardown: swept {len(stray)} untracked orphan entities '
                f'(raced respawn?): {stray}')
        # Barrier on the union. If /get_model_list is unavailable, `stray` is []
        # and the barrier falls back to a fixed settle on the tracked names.
        self._wait_until_deleted(list(set(tracked) | set(stray)))

    SCENE_TREE_PREFIXES = ("col_orange_", "col_feeder_", "col_primary_")

    def _purge_scene_objects(self):
        """Remove EVERY fruit / lateral / scaffold collision object from MoveIt's planning
        scene before a new tree is built (2026-10-11).

        Bug this fixes: fruit objects are named by index (col_orange_<i>) and were assumed
        to 'self-heal by stable ID' -- the next tree's fruit <i> overwrites it. True only
        while the fruit count never shrinks: when a tree with FEWER fruit follows, the
        un-picked higher-index fruit of the old tree were never removed and stayed in
        MoveIt as INVISIBLE obstacles (found live: tree with 13 fruit, col_orange_13..16
        from an earlier 17-fruit tree, one of them inside the working volume) -> IK goals
        and plans failed there, more so as bigger trees came and went.

        Asks MoveIt which objects exist (so leftovers from an earlier PROCESS or a missed
        removal are caught too); if that service is unavailable, removes the tracked fruit
        and every possible fruit index blindly."""
        ids = self._scene_object_ids()
        if ids is None:
            ids = ([f"col_{o['name']}" for o in self.oranges]
                   + [f"col_orange_{i}" for i in range(2 * self.MAX_TOTAL_FRUIT)])
        stale = sorted({i for i in ids if i.startswith(self.SCENE_TREE_PREFIXES)})
        if not stale:
            return 0
        scene = PlanningScene()
        scene.is_diff = True
        for obj_id in stale:
            obj = CollisionObject()
            obj.header.frame_id = "base_link"
            obj.id = obj_id
            obj.operation = CollisionObject.REMOVE
            scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        self._spawn_stat("scene_objects_purged", len(stale))
        return len(stale)

    def _scene_object_ids(self):
        """IDs of all world collision objects MoveIt currently holds (None if the
        /get_planning_scene service is unavailable)."""
        if getattr(self, "_get_scene_client", None) is None:
            self._get_scene_client = self._node.create_client(
                GetPlanningScene, '/get_planning_scene')
        if not self._get_scene_client.wait_for_service(timeout_sec=2.0):
            return None
        req = GetPlanningScene.Request()
        req.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
        future = self._get_scene_client.call_async(req)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=3.0)
        res = future.result()
        if res is None:
            return None
        return [o.id for o in res.scene.world.collision_objects]

    def _wait_until_deleted(self, names, timeout=2.0):
        """Block until Gazebo reports none of `names` remain in the world.
        Uses /get_model_list (from libgazebo_ros_state.so) when available,
        polling briefly and returning the instant everything is gone. If the
        state plugin isn't loaded, falls back to a SINGLE short fixed settle
        (never a timeout-wait), so resets don't stall. The hard `timeout`
        ceiling is only ever reached when something is genuinely still stuck --
        exactly when waiting beats building on top of stale geometry."""
        names = [n for n in names if n]
        if not names:
            return
        if self._model_list_available is None:   # one-time capability probe
            self._model_list_available = self._model_list_client.wait_for_service(
                timeout_sec=2.0)
            if not self._model_list_available:
                self._node.get_logger().warn(
                    '/get_model_list unavailable -- load libgazebo_ros_state.so '
                    'for verified teardown; using fixed-settle fallback')
        if not self._model_list_available:
            time.sleep(0.6)
            return
        deadline = time.time() + timeout
        remaining = set(names)
        while time.time() < deadline:
            req = GetModelList.Request()
            future = self._model_list_client.call_async(req)
            rclpy.spin_until_future_complete(self._node, future, timeout_sec=1.0)
            res = future.result()
            if res is not None and res.success:
                present = set(res.model_names)
                remaining = {n for n in names if n in present}
                if not remaining:
                    return
            time.sleep(0.1)
        self._node.get_logger().warn(
            f'teardown barrier: {sorted(remaining)} still present after '
            f'{timeout:.1f}s -- proceeding anyway')

    def _list_present_tree_entities(self):
        """Names of all tree/fruit models CURRENTLY in Gazebo (trunk,
        primary_*, feeder_*, orange_*) via /get_model_list; the robot + ground
        never match. Returns [] if the state plugin isn't loaded (probed once,
        cached) -- callers then fall back to tracked-only behaviour."""
        if self._model_list_available is None:   # one-time capability probe
            self._model_list_available = self._model_list_client.wait_for_service(
                timeout_sec=2.0)
            if not self._model_list_available:
                self._node.get_logger().warn(
                    '/get_model_list unavailable -- load libgazebo_ros_state.so '
                    'for authoritative teardown; using tracked-only deletes')
        if not self._model_list_available:
            return []
        req = GetModelList.Request()
        future = self._model_list_client.call_async(req)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=3.0)
        res = future.result()
        if res is None or not res.success:
            return []
        return [m for m in res.model_names
                if m == "trunk" or m.startswith("trunk_")
                or m.startswith("primary_") or m.startswith("feeder_")
                or m.startswith("orange_")]

    def _sweep_orphan_tree_entities(self):
        """Startup sweep: delete tree/fruit entities left in Gazebo by a
        PREVIOUS process (a fresh env has no Python record of them, so without
        this they linger until Gazebo is restarted). Same machinery as the
        per-episode teardown sweep."""
        stray = self._list_present_tree_entities()
        for name in stray:
            self._delete_entity(name)
        if stray:
            self._node.get_logger().warn(
                f'startup sweep: removed {len(stray)} orphan tree entities '
                f'from a previous run: {stray}')
            self._wait_until_deleted(stray)

    # ── FULL OVERRIDE: bottom-up tree + fruit generation ──────────
    def _spawn_cluster(self):
        if not self.with_foliage:
            self._teardown_previous()
            ClusterOrangeApproachEnv._spawn_cluster(self)
            return

        MAX_TREE_ATTEMPTS = 8
        # FALLBACK TRACKING (2026-10-07): tree_fallback marks an episode that got the flat
        # cluster instead of a tree (reported per episode in step info and by the trainer's
        # eval); spawn_stats counts trees, fallbacks and WHY layouts were rejected.
        self.tree_fallback = False
        self._spawn_stat("episodes")
        for tree_attempt in range(MAX_TREE_ATTEMPTS):
            self.tree_attempts = tree_attempt + 1
            # Tear down everything from the PREVIOUS attempt (or previous
            # episode, on the first iteration) in strict reverse-dependency
            # order, and BLOCK until Gazebo confirms it is all gone, before
            # building anything new. See _teardown_previous -- this is what
            # stops a same-named respawn from landing on top of a not-yet-
            # removed entity, the race that produced the orphaned, floating
            # branches reported.
            self._teardown_previous()

            # Deposit-pose IK solved ONCE, here, while NO tree is in the planning scene
            # (arm at home, just reset) -- so a tree can never make it fail and disable the
            # deposit for the whole run. Each tree is then checked against it below.
            if self.DEPOSIT_ENABLED and getattr(self, "_deposit_joints", None) is None:
                self._solve_deposit_joints()

            # parent before child: trunk -> each scaffold then its laterals -> fruit
            if not self._place_trunk():
                self._spawn_stat("reject_trunk")
                continue   # trunk itself failed placement -- retry whole tree

            n_primary = int(self.np_random.integers(
                self.N_PRIMARY_RANGE[0], self.N_PRIMARY_RANGE[1] + 1))
            phase = float(self.np_random.uniform(0.0, 2.0 * np.pi))   # tree orientation

            # 1) WOOD: scaffolds evenly around the trunk, then laterals on each.
            #    A part that can't be placed (column/basket gates) is just skipped.
            for p in range(n_primary):
                primary = self._place_primary_branch(p, n_primary, phase)
                if primary is None:
                    continue
                self.primary_branches.append(primary)
                n_feeders = int(self.np_random.integers(
                    self.FEEDERS_PER_PRIMARY_RANGE[0],
                    self.FEEDERS_PER_PRIMARY_RANGE[1] + 1))
                for _f in range(n_feeders):
                    feeder = self._place_feeder_branch(primary, len(self.branches))
                    if feeder is not None:
                        self.branches.append(feeder)

            # 2) FRUIT: draw a count per lateral; if the tree exceeds MAX_TOTAL_FRUIT,
            #    remove fruit at random, keeping >= 1 per lateral where possible (so
            #    the cap never strips one side of the tree); spawn in random order.
            counts = [int(self.np_random.integers(self.FRUIT_PER_FEEDER_RANGE[0],
                                                  self.FRUIT_PER_FEEDER_RANGE[1] + 1))
                      for _ in self.branches]
            while sum(counts) > self.MAX_TOTAL_FRUIT:
                multi = [k for k, c in enumerate(counts) if c > 1]
                pool = multi if multi else [k for k, c in enumerate(counts) if c > 0]
                counts[int(self.np_random.choice(pool))] -= 1
            for k in self.np_random.permutation(len(self.branches)):
                if counts[k] > 0:
                    self._spawn_feeder_fruit(self.branches[k], counts[k])

            self._update_planning_scene()

            if not self._home_state_valid():
                self._node.get_logger().warn(
                    f'tree attempt {tree_attempt + 1}/{MAX_TREE_ATTEMPTS}: home pose '
                    f'in collision with the placed tree -- regenerating whole layout')
                self._spawn_stat("reject_home_collision")
                continue

            # DEPOSIT POSE must be free too: every attempt after the first starts there, so
            # a branch through the arm's deposit configuration made EVERY plan from it fail
            # (planner benchmark 2026-10-05: one tree 0/9 solvable in both modes). The basket
            # keep-out box protects the basket, not the arm above it.
            if (self.DEPOSIT_ENABLED and getattr(self, "_deposit_joints", None) is not None
                    and not self._goal_config_valid(self._deposit_joints)):
                self._deposit_blocked = getattr(self, "_deposit_blocked", 0) + 1
                self._spawn_stat("reject_deposit_blocked")
                self._node.get_logger().warn(
                    f'tree attempt {tree_attempt + 1}/{MAX_TREE_ATTEMPTS}: tree blocks the '
                    f'arm at the DEPOSIT pose -- regenerating whole layout')
                continue

            # RETRY-ON-ZERO: a home-safe layout that nonetheless bore no fruit
            # (every feeder failed its column/reach placement) is treated as a
            # failed attempt and regenerated, not returned as an empty episode.
            # Together with the guaranteed fruit-at-tip in _spawn_feeder_fruit,
            # this drives the zero-orange rate to near zero.
            if len(self.oranges) == 0:
                self._node.get_logger().warn(
                    f'tree attempt {tree_attempt + 1}/{MAX_TREE_ATTEMPTS}: layout '
                    f'bore ZERO oranges -- regenerating whole layout')
                self._spawn_stat("reject_zero_fruit")
                continue

            # GUARANTEE >=1 REACHABLE orange: with the reach gate removed, fruit
            # can spawn anywhere on the front branches, including out of reach.
            # Require at least one orange within REACH_PROXY so the episode is
            # clearable (else the arm can only skip). Cheap geometric proxy; the
            # close+low canopy means this rarely rejects.
            n_reachable = sum(1 for o in self.oranges
                              if np.linalg.norm(o["pos"]) <= self.REACH_PROXY)
            if n_reachable == 0:
                self._node.get_logger().warn(
                    f'tree attempt {tree_attempt + 1}/{MAX_TREE_ATTEMPTS}: no orange '
                    f'within reach ({self.REACH_PROXY:.2f} m) -- regenerating layout')
                self._spawn_stat("reject_no_reach")
                continue

            self.N_ORANGES = len(self.oranges)   # bookkeeping only -- DERIVED
            self._spawn_stat("trees")
            return

        # All attempts exhausted -- tear down the last attempt's geometry
        # (verified) before falling back.
        self._node.get_logger().warn(
            f'full-tree spawn: no home-pose-safe layout found in '
            f'{MAX_TREE_ATTEMPTS} attempts -- falling back to flat cluster this episode')
        self.tree_fallback = True
        self._spawn_stat("fallbacks")
        self._teardown_previous()
        ClusterOrangeApproachEnv._spawn_cluster(self)

    def _spawn_stat(self, key, n=1):
        """Cumulative spawn counters (public: readable through gym wrappers)."""
        if not hasattr(self, "spawn_stats"):
            self.spawn_stats = {}
        self.spawn_stats[key] = self.spawn_stats.get(key, 0) + n

    def _home_state_valid(self):
        """Ask MoveIt directly (via /check_state_validity) whether the
        robot's HOME joint configuration -- where every episode starts
        and returns to -- is in collision with whatever is CURRENTLY in
        the planning scene. This uses MoveIt's own real collision
        geometry for the robot, rather than approximating where its
        links are, which is what the earlier ROBOT_COLUMN_RADIUS cylinder
        check could not do correctly for a home pose offset from the
        base."""
        if not self._state_validity_client.wait_for_service(timeout_sec=3.0):
            self._node.get_logger().warn(
                '/check_state_validity unavailable -- skipping home-pose '
                'validity check this attempt (relying on the geometric '
                'ROBOT_COLUMN_RADIUS check only)')
            return True
        req = GetStateValidity.Request()
        req.group_name = "ur_manipulator"
        req.robot_state.joint_state.name = list(self.JOINT_NAMES)
        req.robot_state.joint_state.position = [0.0, -1.5707, 0.0, -1.5707, 0.0, 0.0]
        req.robot_state.is_diff = True   # R88: keep the scene's attached gripper (see _goal_config_valid)
        future = self._state_validity_client.call_async(req)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=5.0)
        res = future.result()
        if res is None:
            self._node.get_logger().warn(
                '/check_state_validity call failed -- assuming valid this attempt')
            return True
        return bool(res.valid)
        
    def _goal_config_valid(self, joint_solution):
        """Ask MoveIt (via /check_state_validity) whether the WHOLE ARM,
        placed at `joint_solution` (a candidate pose's IK solution), is
        collision-free against the current planning scene. Catches goal
        configurations where the gripper reaches the fruit but the elbow/
        forearm/wrist intersects a branch or the trunk -- exactly the
        goal-in-collision plan-fails the straight-line corridor check
        cannot see. Returns True if valid (safe to attempt)."""
        if not self._state_validity_client.wait_for_service(timeout_sec=1.0):
            return True   # service down -> don't reject; fall back to planner
        req = GetStateValidity.Request()
        req.group_name = "ur_manipulator"
        req.robot_state.joint_state.name = list(self.JOINT_NAMES)
        req.robot_state.joint_state.position = [float(q) for q in joint_solution]
        # R88 (2026-11-16, ledger R87 / R88): is_diff True keeps the planning scene's ATTACHED gripper
        # and overrides only the joints. With is_diff False MoveIt clears the attached bodies and adds only
        # those in the message, so every check before 6-R88 was blind to the gripper (arm vs gripper and
        # gripper vs fruit / wood / net / basket); the planner itself always saw it.
        req.robot_state.is_diff = True
        future = self._state_validity_client.call_async(req)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=2.0)
        res = future.result()
        if res is None:
            return True   # call failed -> don't reject; let the planner decide
        return bool(res.valid)    

    # ── trunk ─────────────────────────────────────────────────────
    def _place_trunk(self, spawn=True):
        """Choose the trunk's base/radius/height. spawn=False only PLANS it (the tree
        build spawns it after the scaffolds, once its visible height is known)."""
        height = float(self.np_random.uniform(*self.TRUNK_HEIGHT_RANGE))
        radius = float(self.np_random.uniform(*self.TRUNK_RADIUS_RANGE))

        for attempt in range(40):
            base_x = float(self.np_random.uniform(*self.TRUNK_BASE_X_RANGE))
            base_y = float(self.np_random.uniform(*self.TRUNK_BASE_Y_RANGE))
            base = np.array([base_x, base_y, self.TRUNK_GROUND_OFFSET], dtype=np.float32)
            top = base + np.array([0.0, 0.0, height], dtype=np.float32)

            if not self._clears_robot_column(base, top, radius):
                continue

            name = f"trunk_{self._branch_uid}"
            self._branch_uid += 1
            if not spawn:
                self.trunk = dict(base=base, top=top, radius=radius,
                                  height=height, name=name, spawned=False)
                return True
            if self._spawn_trunk(name, base, height, radius):
                self.trunk = dict(base=base, top=top, radius=radius,
                                  height=height, name=name, spawned=True)
                return True
            return False   # spawn service itself failed -- not a placement issue

        self._node.get_logger().warn(
            'trunk: no placement clearing the robot column in 40 tries')
        return False

    def _spawn_trunk(self, name, base, height, radius):
        sdf = f"""
        <sdf version='1.6'>
          <model name='{name}'>
            <static>true</static>
            <link name='link'>
              <visual name='visual'>
                <geometry><cylinder>
                  <radius>{radius}</radius><length>{height}</length>
                </cylinder></geometry>
                <material>
                  <ambient>0.25 0.15 0.08 1</ambient>
                  <diffuse>0.25 0.15 0.08 1</diffuse>
                </material>
              </visual>
              <collision name='collision'>
                <geometry><cylinder>
                  <radius>{radius}</radius><length>{height}</length>
                </cylinder></geometry>
              </collision>
            </link>
          </model>
        </sdf>"""
        if not self._spawn_service_ready():
            self._node.get_logger().error('spawn_entity service unavailable (trunk)')
            return False
        req = SpawnEntity.Request()
        req.name = name
        req.xml = sdf
        req.initial_pose.position.x = float(base[0])
        req.initial_pose.position.y = float(base[1])
        req.initial_pose.position.z = float(base[2] + height / 2.0)  # SDF cylinder centered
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

    def _delete_trunk(self):
        if self.trunk is not None and self.trunk.get("spawned", True):
            self._delete_entity(self.trunk["name"])
            self._remove_trunk_from_scene()
        self.trunk = None

    def _add_trunk_to_scene(self):
        scene = PlanningScene(); scene.is_diff = True
        obj = CollisionObject()
        obj.header.frame_id = "base_link"
        obj.id = "col_trunk"
        shape = SolidPrimitive()
        shape.type = SolidPrimitive.CYLINDER
        m = self.WOOD_MARGIN
        shape.dimensions = [self.trunk["height"] + 2 * m, self.trunk["radius"] + m]
        p = Pose()
        p.position.x = float(self.trunk["base"][0])
        p.position.y = float(self.trunk["base"][1])
        p.position.z = float(self.trunk["base"][2] + self.trunk["height"] / 2.0)
        p.orientation.w = 1.0
        obj.primitives.append(shape)
        obj.primitive_poses.append(p)
        obj.operation = CollisionObject.ADD
        scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        time.sleep(0.15)

    def _remove_trunk_from_scene(self):
        scene = PlanningScene(); scene.is_diff = True
        obj = CollisionObject()
        obj.header.frame_id = "base_link"
        obj.id = "col_trunk"
        obj.operation = CollisionObject.REMOVE
        scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        time.sleep(0.1)

    @staticmethod
    def _quat_for_axis(axis):
        """Quaternion rotating local +Z (a cylinder's default long axis)
        to point along the given (normalized) direction vector. Used
        instead of hand-deriving tilt/azimuth quaternions separately from
        position math -- guarantees the RENDERED cylinder always points
        exactly where the position/tip calculations assume it does. This
        fixes a real bug: feeder branches previously used a position
        computed from a downward-pointing axis, but an orientation
        (_tilt_quat) that always pointed upward regardless -- the two
        disagreed, so the rendered branch appeared disconnected/floating."""
        z = np.array([0.0, 0.0, 1.0])
        axis = axis / (np.linalg.norm(axis) + 1e-9)
        dot = float(np.dot(z, axis))
        if dot > 0.999999:
            return (0.0, 0.0, 0.0, 1.0)
        if dot < -0.999999:
            return (1.0, 0.0, 0.0, 0.0)   # 180 degrees, arbitrary perpendicular axis
        cross = np.cross(z, axis)
        s = np.sqrt((1.0 + dot) * 2.0)
        invs = 1.0 / s
        return (float(cross[0] * invs), float(cross[1] * invs),
                float(cross[2] * invs), float(s * 0.5))

    def _clears_robot_column(self, p0, p1, obstacle_radius):
        """True if segment p0-p1 (a candidate trunk/primary/feeder span)
        stays clear of the robot's own base/reach column by at least
        ROBOT_COLUMN_RADIUS + the obstacle's own radius. p0==p1 works
        too (degenerate segment = a point, e.g. for fruit)."""
        d = self._seg_seg_dist(p0, p1, self.ROBOT_COLUMN_BASE, self.ROBOT_COLUMN_TOP)
        if d < (self.ROBOT_COLUMN_RADIUS + obstacle_radius):
            return False
        # ...and of the collection basket (same spawn-time gate, 2026-10-02)
        return self._clears_basket(p0, p1, obstacle_radius)

    # ── primary (scaffold) branches ──────────────────────────────
    def _place_primary_branch(self, idx, n_primary, phase):
        trunk = self.trunk
        length = float(self.np_random.uniform(*self.PRIMARY_LENGTH_RANGE))

        for attempt in range(40):
            insertion_z = trunk["base"][2] + min(
                float(self.np_random.uniform(*self.PRIMARY_INSERTION_Z_RANGE)),
                trunk["height"] - 0.05)              # never above the trunk top

            # Scaffolds EVENLY spaced around the full 360 deg (as trees grow and
            # citrus is trained), with a random per-tree phase and small jitter --
            # no robot-facing bias (the old fan pointed every scaffold back toward
            # the robot). Roughly half the canopy therefore faces away from the arm
            # and is unreachable, as on a real tree: that is what separates
            # clearance-per-REACHABLE (the system's efficiency) from
            # clearance-per-TOTAL. Jitter is re-sampled each retry.
            azim = phase + 2.0 * np.pi * idx / max(n_primary, 1) + \
                self.np_random.uniform(-np.deg2rad(self.PRIMARY_AZIM_JITTER_DEG),
                                       np.deg2rad(self.PRIMARY_AZIM_JITTER_DEG))

            insertion_xy = trunk["base"][:2] + trunk["radius"] * np.array(
                [np.cos(azim), np.sin(azim)])
            insertion = np.array([insertion_xy[0], insertion_xy[1], insertion_z],
                                  dtype=np.float32)

            tilt = np.deg2rad(self.np_random.uniform(*self.PRIMARY_TILT_RANGE_DEG))
            axis = np.array([np.sin(tilt) * np.cos(azim),
                              np.sin(tilt) * np.sin(azim),
                              np.cos(tilt)], dtype=np.float32)   # upward/outward reach
            axis = axis / (np.linalg.norm(axis) + 1e-9)
            pos = insertion + axis * (length / 2.0)   # cylinder CENTRE
            tip = insertion + axis * length

            if not self._clears_robot_column(insertion, tip, self.PRIMARY_RADIUS):
                continue

            quat = self._quat_for_axis(axis)   # orientation derived directly from axis
            name = f"primary_{self._branch_uid}"
            self._branch_uid += 1
            if not self._spawn_primary(name, pos, quat, length):
                return None
            self._spin_once()
            return dict(name=name, pos=pos, quat=quat, axis=axis,
                        insertion=insertion, length=length)

        self._node.get_logger().warn(
            f'primary_{idx}: no placement clearing the robot column in 40 tries')
        return None

    def _spawn_primary(self, name, pos, quat, length):
        sdf = f"""
        <sdf version='1.6'>
          <model name='{name}'>
            <static>true</static>
            <link name='link'>
              <visual name='visual'>
                <geometry><cylinder>
                  <radius>{self.PRIMARY_RADIUS}</radius><length>{length}</length>
                </cylinder></geometry>
                <material>
                  <ambient>0.30 0.19 0.10 1</ambient>
                  <diffuse>0.30 0.19 0.10 1</diffuse>
                </material>
              </visual>
              <collision name='collision'>
                <geometry><cylinder>
                  <radius>{self.PRIMARY_RADIUS}</radius><length>{length}</length>
                </cylinder></geometry>
              </collision>
            </link>
          </model>
        </sdf>"""
        if not self._spawn_service_ready():
            self._node.get_logger().error('spawn_entity service unavailable (primary)')
            return False
        req = SpawnEntity.Request()
        req.name = name
        req.xml = sdf
        req.initial_pose.position.x, req.initial_pose.position.y, \
            req.initial_pose.position.z = map(float, pos)
        req.initial_pose.orientation.x, req.initial_pose.orientation.y, \
            req.initial_pose.orientation.z, req.initial_pose.orientation.w = map(float, quat)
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

    def _add_primary_to_scene(self, primary):
        scene = PlanningScene(); scene.is_diff = True
        obj = CollisionObject()
        obj.header.frame_id = "base_link"
        obj.id = f"col_{primary['name']}"
        shape = SolidPrimitive()
        shape.type = SolidPrimitive.CYLINDER
        m = self.WOOD_MARGIN
        shape.dimensions = [primary["length"] + 2 * m, self.PRIMARY_RADIUS + m]
        p = Pose()
        p.position.x, p.position.y, p.position.z = map(float, primary["pos"])
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = \
            map(float, primary["quat"])
        obj.primitives.append(shape)
        obj.primitive_poses.append(p)
        obj.operation = CollisionObject.ADD
        scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        time.sleep(0.15)

    def _remove_primary_from_scene(self, primary):
        scene = PlanningScene(); scene.is_diff = True
        obj = CollisionObject()
        obj.header.frame_id = "base_link"
        obj.id = f"col_{primary['name']}"
        obj.operation = CollisionObject.REMOVE
        scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        time.sleep(0.1)

    def _delete_primaries(self):
        """Delete all currently-tracked primary branches from Gazebo AND
        the planning scene, using their CURRENT names/entries -- must be
        called BEFORE self.primary_branches is overwritten, or these
        entities become permanently orphaned (never deleted, but also no
        longer tracked in Python), which is the root cause of the
        floating/disconnected geometry reported: primaries and feeders
        were previously never deleted between resets or retries at all,
        only the Python list was reset, silently leaving every prior
        episode's/attempt's branches behind in the simulation."""
        for pb in self.primary_branches:
            self._delete_entity(pb["name"])
            self._remove_primary_from_scene(pb)
        self.primary_branches = []

    # ── feeder branches (reuse existing branch machinery: same
    #    _spawn_branch/_add_branch_to_scene helpers, temporarily
    #    pointed at feeder-scale dimensions) ──────────────────────
    def _place_feeder_branch(self, primary, idx):
        length = float(self.np_random.uniform(*self.FEEDER_LENGTH_RANGE))

        for attempt in range(40):
            frac = self.np_random.uniform(*self.FEEDER_ATTACH_FRAC_RANGE)
            attach = primary["insertion"] + primary["axis"] * (primary["length"] * frac)

            # quat is derived DIRECTLY from axis via _quat_for_axis (same
            # general-purpose helper used for primary branches) --
            # guarantees the rendered cylinder and the position/tip math
            # can never disagree, regardless of tilt angle.
            # LATERAL: outward from the scaffold, roughly horizontal (tilt from
            # vertical in FEEDER_TILT_RANGE_DEG), heading within +/- spread of the
            # scaffold's own heading. Fruit hang BELOW it (_spawn_feeder_fruit).
            feeder_tilt = np.deg2rad(self.np_random.uniform(*self.FEEDER_TILT_RANGE_DEG))
            azim = np.arctan2(primary["axis"][1], primary["axis"][0])
            azim += self.np_random.uniform(-np.deg2rad(self.FEEDER_AZIM_SPREAD_DEG),
                                           np.deg2rad(self.FEEDER_AZIM_SPREAD_DEG))

            axis = np.array([np.sin(feeder_tilt) * np.cos(azim),
                              np.sin(feeder_tilt) * np.sin(azim),
                              np.cos(feeder_tilt)], dtype=np.float32)  # cos(>90) < 0 naturally
            axis = axis / (np.linalg.norm(axis) + 1e-9)
            pos = attach + axis * (length / 2.0)
            tip = attach + axis * length

            if not self._clears_robot_column(attach, tip, self.FEEDER_RADIUS):
                continue

            # (Reach gate REMOVED. Feeders place on ALL front branches so fruit
            # is distributed with real branch occlusion, not confined to the one
            # most-forward branch. The feeder tip only needs to clear the robot
            # column; whether the resulting fruit is reachable is left to the IK
            # mask at action time, and the _spawn_cluster retry guarantees >=1
            # orange lands within REACH_PROXY so the episode is still clearable.)

            quat = self._quat_for_axis(axis)
            name = f"feeder_{self._branch_uid}"
            self._branch_uid += 1
            # Temporarily point BRANCH_LENGTH/BRANCH_RADIUS at feeder sizing
            # so the INHERITED _spawn_branch/_add_branch_to_scene (foliage-
            # era helpers) produce a correctly-sized feeder cylinder without
            # duplicating that spawn code a third time.
            orig_len, orig_rad = self.BRANCH_LENGTH, self.BRANCH_RADIUS
            self.BRANCH_LENGTH, self.BRANCH_RADIUS = length, self.FEEDER_RADIUS
            try:
                spawned = self._spawn_branch(name, pos, quat)
            finally:
                self.BRANCH_LENGTH, self.BRANCH_RADIUS = orig_len, orig_rad
            if not spawned:
                return None
            self._spin_once()
            return dict(name=name, pos=pos, quat=quat, axis=axis, tip=tip,
                        base=attach, length=length, radius=self.FEEDER_RADIUS,
                        primary_name=primary["name"])

        self._node.get_logger().warn(
            f'feeder_{idx}: no placement clearing the robot column in 40 tries')
        return None

    # ── fruit: HANGING below the lateral on short stems ─────────
    def _spawn_feeder_fruit(self, feeder, n_fruit):
        placed = 0
        attempts = 0
        base = np.asarray(feeder.get("base", feeder["tip"] - feeder["axis"] * feeder["length"]),
                          dtype=np.float32)
        while placed < n_fruit and attempts < 100:
            attempts += 1
            # hang point on the lateral's OUTER part (first attempt: the tip, so a
            # placed lateral almost always bears >= 1 fruit), then a stem straight
            # down (gravity) plus a little horizontal sway.
            u = 1.0 if attempts == 1 else float(self.np_random.uniform(*self.FRUIT_ALONG_RANGE))
            hang = base + (np.asarray(feeder["tip"], dtype=np.float32) - base) * u
            sway = self.np_random.uniform(-self.FRUIT_JITTER_XY, self.FRUIT_JITTER_XY, size=2)
            stem = float(self.np_random.uniform(*self.FRUIT_PEDICEL_RANGE))   # same draw as before
            drop = self.FEEDER_RADIUS + self.ORANGE_RADIUS + stem
            pos = (hang + np.array([sway[0], sway[1], -drop], dtype=np.float32)).astype(np.float32)

            if len(self.oranges) >= self.MAX_TOTAL_FRUIT:
                return   # global cap (= N_MAX_FRUIT = 20 high-level obs/action slots)
            # R56: this hang point may bear a CLUSTER of touching fruit (envelope model only; with
            # GRIPPER_ENVELOPE False no extra random numbers are drawn -> the old trees exactly)
            k = 1
            if self.GRIPPER_ENVELOPE and n_fruit - placed >= 2 and \
                    float(self.np_random.random()) < self.CLUSTER_PROB:
                sizes, w = zip(*self.CLUSTER_SIZES)
                k = min(int(self.np_random.choice(sizes, p=np.asarray(w) / np.sum(w))), n_fruit - placed)
            if not self._fruit_pos_ok(pos):
                continue
            if self._add_fruit(feeder, pos, stem, cluster=None if k == 1 else f"c{len(self.oranges)}"):
                placed += 1
            else:
                continue
            cid = self.oranges[-1].get("cluster")
            for off in (self._cluster_offsets(k) if k > 1 else []):
                if placed >= n_fruit or len(self.oranges) >= self.MAX_TOTAL_FRUIT:
                    break
                q = (pos + off).astype(np.float32)
                stem_q = float(self.np_random.uniform(*self.FRUIT_PEDICEL_RANGE))
                if self._fruit_pos_ok(q) and self._add_fruit(feeder, q, stem_q, cluster=cid):
                    placed += 1

        if placed < n_fruit:
            self._node.get_logger().warn(
                f'{feeder["name"]}: placed only {placed}/{n_fruit} fruit '
                f'(feeder tip {np.round(feeder["tip"], 2)}) -- remaining fruit '
                f'rejected by the workspace/z/trunk/robot-column gates; the '
                f'feeder tip may be out of reach (tree too far or too high) '
                f'for this layout')

    def _fruit_pos_ok(self, pos):
        """A fruit centre is valid: in the reach shell and above ground, clear of every other fruit
        (FRUIT_TOUCH_SEP with the envelope model, else FRUIT_MIN_SEP), of all wood and of the robot
        column, and (envelope model, R56) it leaves every fruit pickable in some order."""
        d = float(np.linalg.norm(pos))
        if d < 0.15 or d > 1.40 or pos[2] < 0.3:   # a larger out-of-reach shell (was 1.20): far/back
            return False                            # feeders also bear (unreachable) fruit
        sep = self.FRUIT_TOUCH_SEP if self.GRIPPER_ENVELOPE else self.FRUIT_MIN_SEP
        if any(np.linalg.norm(pos - o["pos"]) < sep for o in self.oranges):
            return False
        # the hanging fruit must not intersect any WOOD (stem attaches from above)
        if any(self._seg_point_dist(p["insertion"], p["insertion"] + p["axis"] * p["length"],
                                    pos) < self.PRIMARY_RADIUS + self.ORANGE_RADIUS
               for p in self.primary_branches):
            return False
        if any(self._seg_point_dist(b["base"], b["tip"], pos)
               < self.FEEDER_RADIUS + self.ORANGE_RADIUS
               for b in self.branches if "base" in b):
            return False
        if self.trunk is not None and self._seg_point_dist(
                self.trunk["base"], self.trunk["top"], pos) < (
                self.trunk["radius"] + self.ORANGE_RADIUS + self.OVERLAP_MARGIN):
            return False
        if not self._clears_robot_column(pos, pos, self.ORANGE_RADIUS):
            return False
        if self.GRIPPER_ENVELOPE and self._creates_deadlock(pos):
            self._spawn_stat("reject_fruit_deadlock")
            return False
        return True

    def _add_fruit(self, feeder, pos, stem, cluster=None):
        name = f"orange_{len(self.oranges)}"
        if not self._spawn_orange(name, pos):
            return False
        self.oranges.append({"name": name, "pos": pos,
                              "picked": False, "resolved": False,
                              "deferred_at": None,
                              "was_deferred": False,   # ever deferred -> defer-and-return metric
                              "defer_count": 0,        # # high-level retries -> defer-cap
                              "last_true_feasibility": -1.0,  # low->high feedback (-1 = never tried)
                              "reachable_from_home": False,
                              "parent_primary": feeder.get("primary_name"),
                              "parent_feeder": feeder.get("name"),
                              # stem length (m): how far the hanging fruit can swing
                              # away when brushed (perception contact rule, Q17)
                              "stem": stem,
                              "cluster": cluster})     # R56: cluster id (None = single fruit)
        return True

    # ── scene assembly: oranges+gripper (base) + feeder+ground
    #    (inherited, reusing self.branches=feeder) + primary + trunk ──
    def _update_planning_scene(self):
        # laterals: the inherited loop adds them at their own size; inflated by WOOD_MARGIN
        saved = [(b, b.get("length"), b.get("radius")) for b in self.branches]
        if self.WOOD_MARGIN:
            for b, L, r in saved:
                if L is not None:
                    b["length"] = L + 2 * self.WOOD_MARGIN
                b["radius"] = (r if r is not None else self.BRANCH_RADIUS) + self.WOOD_MARGIN
        try:
            super()._update_planning_scene()   # oranges+gripper, feeder branches, ground
        finally:
            for b, L, r in saved:              # the env's own geometry stays the true size
                if L is not None:
                    b["length"] = L
                if r is None:
                    b.pop("radius", None)
                else:
                    b["radius"] = r
        for primary in self.primary_branches:
            self._add_primary_to_scene(primary)
        if self.trunk is not None:
            self._add_trunk_to_scene()
        self._add_basket_to_scene()        # collection basket (static)
        if self.CATCH_NET:
            self._add_catch_net_to_scene() # catch net under the canopy (static, R79)
        if self.CAMERA_IN_SCENE:
            self._add_camera_to_scene()    # global camera + bracket (static)

    # ── corridor check: TRUNK + PRIMARY branches (the occlusion signal) ──
    def _corridor_clear(self, pose, include_fruit=True):
        # include_fruit=False -> only PERMANENT obstacles (wood) count; used by the
        # reachability census, since fruit occluders can be removed by picking.
        # The flange -> fruit corridor (where the wrist + gripper sit at the grasp pose) must
        # clear the TRUNK, EVERY SCAFFOLD and EVERY woody LATERAL -- including, since
        # 2026-10-11, the scaffold and lateral the target itself hangs from
        # (CORRIDOR_SKIP_OWN_BRANCHES = False) -- and, unless include_fruit=False, the other
        # un-picked FRUIT. Cheap geometric pre-filter; MoveIt still plans against the full
        # scene. If feasible poses collapse to ~0, relax WRIST_RADIUS first.
        if self.orange_position is None:
            return True
        # TWO_STAGE: the straight Cartesian approach starts at the stand-off point
        a = (self._standoff_point(pose) if self.TWO_STAGE
             else np.asarray(pose[:3], dtype=np.float32))
        b = np.asarray(self.orange_position, dtype=np.float32)
        # OWN BRANCHES: until 2026-10-11 the target's own scaffold and lateral were skipped
        # (with fruit balled at twig tips every approach crossed them). Fruit now HANG 5-10 cm
        # below their lateral and a median 17 cm from their scaffold, so they are counted
        # like any other branch: on 200 sampled trees that removes 7.6% of corridor-clear
        # poses (20% of the from-above ones, which come down through the lateral) and
        # leaves 1.4% of fruit without a pose. MoveIt always treated them as obstacles.
        own_primary = None
        if (self.CORRIDOR_SKIP_OWN_BRANCHES and self.target_idx is not None
                and 0 <= self.target_idx < len(self.oranges)):
            own_primary = self.oranges[self.target_idx].get("parent_primary")
        for primary in self.primary_branches:
            if primary["name"] == own_primary:
                continue
            half = primary["length"] / 2.0
            p0 = primary["pos"] - primary["axis"] * half
            p1 = primary["pos"] + primary["axis"] * half
            if self._seg_seg_dist(a, b, p0, p1) < (self.WRIST_RADIUS + self.PRIMARY_RADIUS):
                return False
        if self.trunk is not None:
            if self._seg_seg_dist(a, b, self.trunk["base"], self.trunk["top"]) < (
                    self.WRIST_RADIUS + self.trunk["radius"]):
                return False
        # woody LATERALS (2026-10-04: now real secondary branches, not tip-twigs)
        own_feeder = None
        if (self.CORRIDOR_SKIP_OWN_BRANCHES and self.target_idx is not None
                and 0 <= self.target_idx < len(self.oranges)):
            own_feeder = self.oranges[self.target_idx].get("parent_feeder")
        for br in self.branches:
            if "base" not in br or br["name"] == own_feeder:
                continue
            if self._seg_seg_dist(a, b, br["base"], br["tip"]) < (
                    self.WRIST_RADIUS + self.FEEDER_RADIUS):
                return False
        if not include_fruit:
            return True
        # NEW: sibling oranges are real obstacles MoveIt sees -- check them too
        # (not the target itself). Catches poses blocked by neighboring fruit.
        cur = self._current_orange()
        others = [o["pos"] for o in self.oranges
                  if not (o["picked"] or o is cur or o.get("unknown"))]   # unknown = not yet detected
        return not np.any(self._fruit_blocks(pose, b, others))

    def _fruit_blocks(self, pose, target, others):
        """Boolean per position in `others`: does that fruit block the approach `pose` (flange at
        the grasp) onto the fruit centred at `target`? GRIPPER_ENVELOPE (R56): gripper_model's body
        box + finger slabs, swept along the straight-in move. Else the old tube: WRIST_RADIUS +
        radius around the line from the stand-off point (TWO_STAGE) to the target's centre."""
        if not len(others):
            return np.zeros(0, dtype=bool)
        target = np.asarray(target, dtype=np.float64)
        others = np.asarray(others, dtype=np.float64).reshape(-1, 3)
        margin = float(getattr(self, "FRUIT_MARGIN", 0.0))
        if not getattr(self, "GRIPPER_ENVELOPE", False):
            a = (self._standoff_point(pose) if self.TWO_STAGE else np.asarray(pose[:3], dtype=np.float32))
            return np.array([self._seg_point_dist(a, target.astype(np.float32), c.astype(np.float32))
                             < self.WRIST_RADIUS + self.ORANGE_RADIUS + margin for c in others])
        from orange_rl.gripper_model import envelope_blocked
        u = target - np.asarray(pose[:3], dtype=np.float64)
        n = np.linalg.norm(u)
        if n < 1e-9:
            return np.zeros(len(others), dtype=bool)
        return envelope_blocked(target, u / n, others, self.ORANGE_RADIUS, self.ORANGE_RADIUS,
                                tip_offset=self.ORANGE_RADIUS + self.GRASP_INSET, length=self.GRIPPER_LEN,
                                standoff=(self.STANDOFF_DIST if self.TWO_STAGE else 0.0), margin=margin)

    def _wood_clear_poses(self, pos):
        """Candidate approach poses onto a fruit at `pos` that are in the workspace and clear of
        WOOD (the census's geometric part; IK not included). State restored."""
        saved = (self.target_idx, self.orange_position)
        try:
            self.target_idx, self.orange_position = None, np.asarray(pos, dtype=np.float32)
            out = []
            for k in range(self.N_POSES):
                pose = self._get_candidate_pose(k)
                if self._pose_in_workspace(pose) and self._corridor_clear(pose, include_fruit=False):
                    out.append(pose)
            return out
        finally:
            self.target_idx, self.orange_position = saved

    def _creates_deadlock(self, pos, radius=0.25):
        """R56 DEADLOCK GUARD: would a fruit at `pos` leave a set of fruit that can never all be
        picked? Among the fruit within `radius` of it (and it), repeatedly remove a fruit that has a
        wood-clear approach not blocked by any remaining fruit; whatever is left that HAS wood-clear
        approaches is deadlocked by fruit alone. (Fruit with no wood-clear approach are unreachable
        anyway and are ignored.)"""
        pos = np.asarray(pos, dtype=np.float64)
        near = [np.asarray(o["pos"], dtype=np.float64) for o in self.oranges
                if not o["picked"] and np.linalg.norm(np.asarray(o["pos"]) - pos) < radius]
        group = near + [pos]
        poses = [self._wood_clear_poses(p) for p in group]
        alive = [k for k in range(len(group)) if poses[k]]
        changed = True
        while changed and alive:
            changed = False
            for k in list(alive):
                others = [group[j] for j in alive if j != k]
                if any(not np.any(self._fruit_blocks(pz, group[k], others)) for pz in poses[k]):
                    alive.remove(k); changed = True
        return bool(alive)

    def _cluster_offsets(self, k):
        """Centre offsets of k - 1 neighbours touching a cluster's first fruit (they hang beside
        or below it), surface gaps CLUSTER_GAP_RANGE."""
        out = []
        for _ in range(k - 1):
            az = float(self.np_random.uniform(0, 2 * np.pi))
            tilt = np.radians(float(self.np_random.uniform(*self.CLUSTER_TILT_RANGE)))
            gap = float(self.np_random.uniform(*self.CLUSTER_GAP_RANGE))
            d = 2 * self.ORANGE_RADIUS + gap
            out.append(d * np.array([np.cos(tilt) * np.cos(az), np.cos(tilt) * np.sin(az), -np.sin(tilt)]))
        return out

    def _census_reachable_from_home(self):
        """Defines the denominator of CLEARANCE-PER-REACHABLE (the system's headline
        efficiency metric). Revised 2026-10-04:
        reachable = some pose is IK-feasible AND its approach corridor is clear of
        PERMANENT obstacles (trunk, scaffolds, laterals). Other FRUIT are ignored:
        a fruit hidden behind a sibling becomes reachable once the sibling is picked
        -- resolving that is exactly the sequencer's job, so counting such fruit as
        unreachable would hide the sequencer's main contribution. (Previously sibling
        fruit counted as blockers here.) Clearance-per-TOTAL uses all spawned fruit.
        Ground truth, independent of what the robot perceives."""
        # tag each fruit FRONT vs BACK: front = on the robot's side of the trunk
        # (fruit.y < trunk.y), i.e. the accessible robot-facing 180 deg. Used for the
        # front-180 clearance metric (the real accessible-side number) vs overall.
        trunk_y = self.trunk["base"][1] if self.trunk is not None else 0.0
        for o in self.oranges:
            o["is_front"] = bool(o["pos"][1] < trunk_y)
        if not self.use_ik_mask:
            for o in self.oranges:
                o["reachable_from_home"] = True
            return
        saved_target, saved_pos = self.target_idx, self.orange_position
        self._census_rescued = 0       # approaches only the deposit seed could solve
        cached = self._census_cache_get()   # per-fruit IK masks of this seeded tree, or None
        fresh = []
        for i, o in enumerate(self.oranges):
            self.target_idx = i
            self.orange_position = o["pos"].astype(np.float32)
            if cached is not None:
                mask, rescued = np.array(cached[i], dtype=bool), 0
            else:
                mask, rescued = self._census_ik_mask()  # two-seed IK (home + deposit)
                fresh.append([bool(v) for v in mask[:self.N_POSES]])
            self._census_rescued += rescued
            # cache per-pose IK (existence is ~independent of the arm's start pose):
            # the high level's per-decision accessibility reuses it instead of re-solving
            o["ik_mask"] = np.array(mask[:self.N_POSES], dtype=bool).copy()
            # same workspace pre-filter as action time, and an approach corridor
            # clear of WOOD (fruit occluders are removable)
            for k in range(self.N_POSES):
                pose = self._get_candidate_pose(k)
                if mask[k] and not (self._pose_in_workspace(pose) and
                                    self._corridor_clear(pose, include_fruit=False)):
                    mask[k] = False
            o["reachable_from_home"] = bool(np.any(mask[:self.N_POSES]))
            o["_census_poses"] = [k for k in range(self.N_POSES) if mask[k]]   # for the deadlock count
        self.target_idx, self.orange_position = saved_target, saved_pos
        self._mask_config = None   # invalidate cache -> next real mask recomputes
        if cached is None:
            self._census_cache_put(fresh)
        self._census_deadlock_count()

    def _census_deadlock_count(self):
        """R58 health counter (audit item 2): the generator's deadlock guard (R56) uses wood-clear
        approaches WITHOUT IK. With the census's IK answers, count the reachable fruit that can
        never be freed: repeatedly remove a reachable fruit with an IK-feasible, workspace-valid,
        wood-clear approach not blocked by the remaining fruit; what is left is deadlocked by fruit
        given IK. Flags them (o["census_deadlocked"]) and counts spawn_stats
        "census_deadlock_fruit". Measurement only: nothing is removed or masked."""
        reach = [i for i, o in enumerate(self.oranges) if o.get("reachable_from_home")]
        poses = {}
        saved = (self.target_idx, self.orange_position)
        try:
            for i in reach:
                self.target_idx, self.orange_position = i, self.oranges[i]["pos"].astype(np.float32)
                poses[i] = [self._get_candidate_pose(k) for k in self.oranges[i].get("_census_poses", [])]
        finally:
            self.target_idx, self.orange_position = saved
        alive, changed = list(reach), True
        while changed and alive:
            changed = False
            for i in list(alive):
                others = [self.oranges[j]["pos"] for j in alive if j != i]
                if any(not np.any(self._fruit_blocks(p, self.oranges[i]["pos"], others)) for p in poses[i]):
                    alive.remove(i); changed = True
        for o in self.oranges:
            o["census_deadlocked"] = False
        for i in alive:
            self.oranges[i]["census_deadlocked"] = True
        if alive:
            self._spawn_stat("census_deadlock_fruit", len(alive))
        return len(alive)

    # ── census cache (evaluation only) ──
    # The census is pure geometry EXCEPT its IK calls, whose random restarts can flip a
    # borderline fruit between runs (seen 2026-10-12: the reachable count differed by one
    # on 2 of 30 identical trees). For paired comparisons every policy must be judged on
    # the SAME reachable set and the same per-pose IK answers, so evaluation code sets
    # CENSUS_CACHE to a file: the IK masks of each SEEDED tree are stored the first time
    # and reused afterwards. Off by default (None); never used for unseeded training
    # resets. A stored tree is reused only if its fruit positions match exactly and the
    # approach geometry (frame, roll, gripper, pose count) is unchanged.
    CENSUS_CACHE = None

    def _census_signature(self):
        # '|lat2': laterals in MoveIt at their true length (2026-10-18); the census IK uses
        # MoveIt's scene, so masks cached before that fix are not reused
        return (f"{self.APPROACH_FRAME}|{self.APPROACH_ROLL}|{self.GRIPPER_LEN}|"
                f"{self.GRASP_INSET}|{self.N_POSES}|{self.TWO_STAGE}|lat2"
                + ("|clusters" if getattr(self, "GRIPPER_ENVELOPE", False) else "")   # R56: cluster trees
                + f"|rev{self.ENV_REVISION}"                                     # R59: env definition
                + (f"|r{self.ORANGE_RADIUS:g}" if self.ORANGE_RADIUS != 0.04 else "")   # radius in the key from env-v6
                + (f"|wood{self.WOOD_MARGIN:g}" if self.WOOD_MARGIN else "")
                + (f"|fruit{self.FRUIT_MARGIN:g}" if self.FRUIT_MARGIN else ""))

    def _census_cache_load(self):
        path = self.CENSUS_CACHE
        if getattr(self, "_census_cache_path", None) != path:
            self._census_cache_path, self._census_cache_data = path, {}
            try:
                d = json.load(open(path))
                if d.get("signature") == self._census_signature():
                    self._census_cache_data = d.get("trees", {})
            except (OSError, ValueError):
                pass
        return self._census_cache_data

    def _census_cache_get(self):
        seed = getattr(self, "_reset_seed", None)
        if not self.CENSUS_CACHE or seed is None or getattr(self, "tree_fallback", False):
            return None
        t = self._census_cache_load().get(str(int(seed)))
        if t is None or len(t["pos"]) != len(self.oranges):
            return None
        pos = np.array([o["pos"] for o in self.oranges], dtype=float)
        if not np.allclose(pos, np.array(t["pos"], dtype=float), atol=1e-4):
            return None                     # not the same tree (generator changed)
        return t["ik"]

    def _census_cache_put(self, ik_masks):
        seed = getattr(self, "_reset_seed", None)
        if not self.CENSUS_CACHE or seed is None or getattr(self, "tree_fallback", False):
            return
        data = self._census_cache_load()
        data[str(int(seed))] = {"pos": [[float(v) for v in o["pos"]] for o in self.oranges],
                                "ik": ik_masks}
        try:
            with open(self.CENSUS_CACHE, "w") as fh:
                json.dump({"signature": self._census_signature(), "trees": data}, fh)
        except OSError as e:
            self._node.get_logger().warn(f'census cache not written: {e}')
