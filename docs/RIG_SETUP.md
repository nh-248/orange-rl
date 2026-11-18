# Physical rig set-up to match the perception simulation

Agreed 2026-10-25/26. These are the positions the perception simulation (env-v5 + global camera) uses. Set the real rig up the same way before any real-robot validation.

The numbers the simulator reads live in `config/rig.yaml`. If the real rig differs (after calibration), change that file, not the code. Every perception run prints the mount it used and stores it with its results.

## Reference frame

The robot base frame (`base_link`), in metres and degrees:

- **Origin:** centre of the UR5e base, on the desk top. The desk top is the robot's base plane, z = 0.
- **+y:** toward the tree (green axis in RViz).
- **+x:** red axis.
- **+z:** up.

Axes were verified by the user in RViz and with the existing picker node (2026-10-25).

## 1. Tree

| item | value | how |
|---|---|---|
| placement | **on the desk**, on the robot's +y axis | the simulator builds the tree on the robot's base plane |
| trunk centre | **(0.00, 0.75)** m | tape measure from the base centre to the trunk centre at desk height; sideways offset 0 |
| tree height above the desk | about 1.2 m (simulator 1.2–1.4 m) | a short real tree; the pot raises the canopy by its height |
| where the fruit hang | **0.3–1.1 m above the desk top**, mostly on the robot-facing half | hang or check the fruit within this band |

The simulator randomises the trunk position within 0.70–0.80 m (y) and ±0.08 m (x). 0.75 / 0 is the centre of that range.

## 2. Global camera (Intel RealSense D435i), fixed for the whole run

| item | value | notes |
|---|---|---|
| position (optical centre of the **colour** sensor) | **(−0.985, +0.174, 0.15)** m | 98.5 cm to the robot's −x side, 17.4 cm in FRONT of the base (toward the tree), 15 cm above the desk top (a small stand or tripod; may be off the desk edge). Equivalently: 1.00 m from the base centre, on a bearing 10° in front of the −x axis. On the side away from the basket |
| tilt | **30° up** | fine-tune from the live image: the fruit band should sit in the middle of the frame |
| pan | **−65°** | turned 65° from +y toward +x, so it looks across at the canopy from the side |
| roll | 0° | camera level side to side |
| stream | **848 × 480 colour (16:9)** + depth aligned to colour | 16:9 uses the full sensor width (69.4 × 42.5° field of view); 640 × 480 crops it to 55° |
| never moved or re-aimed during a run | — | the transform must stay valid; only the future wrist camera moves |

**Why this mount** (results ledger R80, 2026-11-15; replaces R18 / R32's (−0.57, −0.19, 0.07), 35° / −30°, which was chosen with an arm model that put the upper arm 13.8 cm off, R49):

- With the corrected arm, the arm parked at the deposit pose (the first look of every tree and every look after a carry) hides much of the lower front canopy from the old mount: first-look detection 53.6% of reachable fruit, against 72.1% with no arm in the way.
- This mount, the best of 132 positions searched (radius 0.45–1.5 m, heights 0.07–0.45 m) under a rule set before the search, detects **63.5% (+9.9 points, 95% CI +6.8 to +12.9)** and keeps 98% of the reachable canopy in the frame ("the most encompassing view", user, 2026-11-15). Several positions 0.9–1.1 m out at 7–15 cm height are within 1 point of it, so a few centimetres of placement error do not matter.
- It stays at least 0.30 m from the arm in every sampled working posture (the old mount came within 0.18 m), outside the catch net, and its median distance to the fruit is 1.10 m (old 1.02 m; D435i depth error grows with distance squared).
- Looks taken with the arm inside the canopy (fruit to fruit, after each pick) are blocked about equally from either mount.

**Check on the real rig before the first camera run:** park the arm at the deposit pose (joints in §3) and look at the live colour image: the upper arm should not cover the lower front of the canopy.

## 3. Basket

| item | value |
|---|---|
| centre | **(0.45, 0.15, 0.10)** m (on the desk; its centre is 10 cm above the desk top) |
| size | 0.32 × 0.26 × 0.20 m (x × y × height) |
| deposit pose | tool0 at (0.45, 0.15, 0.45) m, gripper pointing down; joints (rad) [0.0369, −1.6532, 1.7463, −1.6639, −1.5708, −1.5339] |

## 4. Robot

| item | value |
|---|---|
| home pose (first look of each tree) | joints [0, −90°, 0, −90°, 0, 0] (arm upright) |
| planner | OMPL RRTConnect via MoveIt 2 |
| real velocity scaling | 0.1 (`REAL_VEL_SCALE`) |
| gripper (OnRobot 2FG7) collision box | 0.09 × 0.071 × 0.144 m on tool0; fingers kept horizontal |

## 5. Calibrating the camera (do not rely on a protractor)

1. **Initial placement:** tape measure for the position. Turn the stand 30° for the pan, and set the tilt with a phone inclinometer on the camera face.
2. **Tilt and roll from the D435i's own IMU.** Start `realsense2_camera` with `enable_accel:=true`. A small node averages the accelerometer while the camera is still and computes tilt and roll from gravity (±0.5–1°). It publishes the camera pose as a static TF `base_link` → colour optical frame, once at start-up. The IMU cannot give pan (no magnetometer; the gyroscope drifts).
3. **Pan, position, and a cross-check on tilt from point pairs:**
   - Touch 4–6 targets spread over the canopy volume with the gripper, and read their positions with `ros2 run tf2_ros tf2_echo base_link tool0` (plus the gripper length).
   - Read the same targets from the detection node in the camera frame.
   - A best-fit rotation and translation gives the full camera pose.
4. **Live check:** with the tree in place, the camera should see roughly 70–75% of the hung fruit. The detected positions should match the touched ones.
5. **Write the calibrated values into `config/rig.yaml`.**

Camera-to-robot transform convention (camera optical frame: z forward, x right, y down):

```
p_robot = R · p_camera + t,   R = Rz(pan) · Rx(tilt) · Rx(−90°),   t = camera position
```

## 6. First real validation: approach only, no grasping (user decision, 2026-10-26)

Until the wrist-camera stage, the real robot does not grasp. Per fruit it:

1. moves to the chosen **pre-grasp pose**: in the simulator the gripper tip stops 2 cm short of the fruit surface, with the gripper axis pointing at the fruit centre;
2. backs out (the 6 cm retreat when MoveIt confirms it is clear);
3. carries "empty" to the basket deposit pose;
4. starts the next approach from there.

Points to handle so the real run matches the simulation:

- **The fruit stays on the tree.** In the simulator a picked fruit is removed. This frees the approaches it was blocking and takes it out of MoveIt's scene. To mirror that, **remove the fruit by hand after each approach** (simplest). If the fruit is left on the tree but removed from the planning scene, the arm could hit it on later moves.
- **Timing:** the simulator charges 4 s per pick for gripper close + open (`T_GRASP_RELEASE`). Without grasping, real picks are about 4 s shorter. Account for this in the time-model comparison (RQ4).
- **Safety:** 2 cm from a real fruit at velocity scaling 0.1 is close. For the first runs, consider a larger stand-off on the real side (e.g. 5 cm). Note it, because it changes the reach slightly compared with the simulator.

## 7. Lighting: log it on every rig run, grade it if N8 pays (user decision, 2026-11-18)

The simulator has no lighting (its camera model is geometric: detection depends only on how much of a fruit is visible), so lighting can only be studied on the rig. ROBUSTNESS_PLAN N10.

**Logged automatically at every camera look** (from the D435i itself, no extra hardware):

| quantity | how (librealsense / `realsense2_camera`) | what it tells |
|---|---|---|
| exposure time and gain | frame metadata `ACTUAL_EXPOSURE`, `GAIN_LEVEL` (auto-exposure on) | how much light there is: dim scenes need long exposure and high gain; exposure × gain ≈ inverse of scene brightness |
| mean luminance of the crown region | Y (or HSV V) of the colour image, averaged over the crown pixels (the same depth-window mask as N8's green share) | brightness of the tree itself, not the room |
| clipped share | share of crown pixels with luminance > 250 (glare) or < 10 (deep shadow) | harsh or patchy light that hides fruit even when the average is fine |
| depth fill rate | share of crown pixels with a valid depth value | strong light washes out the IR pattern; shadows and glare leave holes; this is the direct effect on 3-D positions |
| detections and their confidence | the fruit detector's output | the end result lighting acts on |

Optional for the calibration sessions: a hand lux meter reading next to the tree.

**A lighting grade (only if N8 says the occlusion grade pays):** two numbers per look, (1) brightness = exposure × gain (or the luminance at a fixed exposure), (2) harshness = clipped share and depth holes, graded **dim / normal / harsh** with cut points fixed from calibration sessions on the artificial tree under controlled lamps (dim room, normal room light, a strong side lamp for shadows, a backlight), before any harvesting result is read. For the grading look, auto-exposure can be switched off (a fixed exposure makes the luminance itself the brightness measure).

**Repeatability first:** the green share (N8) and the lighting grade must give the same grade over several looks at the same tree under the same light; the green share must not change grade when only the light changes.
