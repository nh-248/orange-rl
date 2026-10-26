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
| position (optical centre of the **colour** sensor) | **(−0.57, −0.19, 0.07)** m | 57 cm to the robot's −x side, 19 cm behind the base, 7 cm above the desk top; on the side away from the basket |
| tilt | **35° up** (30° if the canopy turns out lower) | fine-tune from the live image: the fruit band should sit in the middle of the frame |
| pan | **−30°** | turned 30° from +y back toward +x, so it looks diagonally across at the trunk (about 1.1 m away) |
| roll | 0° | camera level side to side |
| stream | **848 × 480 colour (16:9)** + depth aligned to colour | 16:9 uses the full sensor width (69.4 × 42.5° field of view); 640 × 480 crops it to 55° |
| never moved or re-aimed during a run | — | the transform must stay valid; only the future wrist camera moves |

**Why this mount** (results ledger R18, R31, R32):

- It is the best position found, with tilt and pan both optimised: 75.8% of reachable fruit detected on the simulated trees, 72.4% if the tree is 15% shorter.
- In front of the robot it would see only 13–42% (the reachable canopy is overhead). Behind the robot with tilt only, it would see 71%.
- It is on the opposite side from the basket, so the arm parked at the basket (where every look after a carry is taken) stays out of view.
- It is low and outside the arm's working space.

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
