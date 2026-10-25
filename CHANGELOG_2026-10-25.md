# Changelog 2026-10-25

- **v8i seed 0 finished** (R29: training diagnostics; the fruit-clearance decision rule was triggered at 4.0% failed recoveries per episode) and was **evaluated on the validation trees** (R30: tied with nearest-first; best +0.6, end of training −2.2 at 243 s).
- **Camera mount is configurable** (user request): `config/rig.yaml` (or `$ORANGE_RL_RIG`) is read whenever a `GlobalCamera` is built with default arguments. Explicit arguments still win, and a missing file falls back to the adopted R18 mount. The MoveIt camera box follows the file. Perception runs print the mount and store it in their results (META `camera_mount`). New check `check_rig_config.py` (7). All 29 checks pass; install rebuilt.
- **Camera on the robot's y-axis, tilt only** (R31, `offline_checks/camera_axis_study.py`): in front of the robot 21–42% detected; behind it 69–71% at tilt 25–30°; the side mount 76%.
