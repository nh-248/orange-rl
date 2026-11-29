#!/usr/bin/env python3
"""
gripper_model.py -- the GRIPPER ENVELOPE used to decide whether other fruit block an approach
(2026-11-05, user decision; ledger R56). Pure geometry, no ROS.

WHY. Until R56 a fruit blocked an approach if it came within WRIST_RADIUS + its radius (8.25 cm)
of the line from the stand-off point to the target's CENTRE: a 5 cm tube pushed through the
target. Two TOUCHING fruit (6.5 cm apart) then blocked each other from every direction (R50),
so the generator had to keep fruit >= 8.25 cm apart -- no clusters, although real citrus bears
much of its fruit in touching clusters of 2-4 (and clusters are where the picking order matters:
the outer fruit must go first, and under partial knowledge the inner one is often hidden).

THE ENVELOPE (approach frame: u = approach axis toward the target, x = the fingers' closing
axis, horizontal as APPROACH_ROLL 'fingers_horizontal', y = u x x):
  BODY    the box MoveIt already attaches to tool0 (0.090 x 0.071 m, GRIPPER_LEN long), ending at
          the gripper tip = tip_offset (= fruit radius + GRASP_INSET) in front of the target's
          centre, swept back along the straight-in move (stand-off distance).
  FINGERS two thin slabs beside the target along x, inner face FINGER_GAP outside its surface,
          from the gripper tip to FINGER_PAST beyond its centre (just past the equator, where a
          parallel gripper holds a sphere), swept along the straight-in move. They stand for the
          final enveloping motion, which the simulator does not execute (the pick itself is
          abstracted: the fruit is removed), so MoveIt keeps the body box only. Wood: the corridor
          check keeps its conservative tube rule (5 cm tube to the centre covers the fingers: 4.6 cm
          < 5 cm). The camera env's CONTACT scoring (6-R119) uses this envelope for wood too (unseen
          wood sampled as spheres of its radius), the body box placed by FK along every motion, and the
          centre-line proxy only for the arm behind tool0.
A neighbour blocks if its sphere (+ margin) intersects BODY or FINGERS. Consequence: a touching
neighbour IN FRONT (body) or BESIDE the target along the closing axis (a finger would have to go
between them) blocks; one BEHIND it, or above / below it (the fingers close sideways), does not.

PROVISIONAL dimensions (finger slabs): measure on the real 2FG7 fingers; the body box is the one
MoveIt uses (cluster_orange_approach_env._update_planning_scene).
"""
import numpy as np

BODY_HALF_X = 0.045        # m, half-width of the gripper box along the closing axis (MoveIt box 0.090)
BODY_HALF_Y = 0.0355       # m, half-width across it (MoveIt box 0.071)
FINGER_GAP = 0.005         # m, open finger's inner face outside the fruit surface
FINGER_HALF_T = 0.004      # m, finger half-thickness (along x)
FINGER_HALF_W = 0.010      # m, finger half-width (along y)
FINGER_PAST = 0.015        # m, fingertips this far beyond the fruit centre


def approach_frame(u):
    """(x, y) of the approach frame for unit approach axis u: x horizontal, perpendicular to u
    (fingers_horizontal); near-vertical approaches fall back to world x."""
    u = np.asarray(u, dtype=float)
    x = np.cross(u, [0.0, 0.0, 1.0])
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0]) - u * u[0]
    x /= np.linalg.norm(x)
    return x, np.cross(u, x)


def _box_dist(p, lo, hi):
    """Distance from local point p to the axis-aligned box [lo, hi] (0 inside)."""
    q = np.clip(p, lo, hi)
    return float(np.linalg.norm(p - q))


def envelope_boxes(fruit_r, tip_offset, length, standoff):
    """The envelope's boxes in approach-frame coordinates (along u, along x, along y), as (lo, hi)."""
    body = (np.array([-(tip_offset + length + standoff), -BODY_HALF_X, -BODY_HALF_Y]),
            np.array([-tip_offset, BODY_HALF_X, BODY_HALF_Y]))
    fx = fruit_r + FINGER_GAP + FINGER_HALF_T
    fingers = [(np.array([-(tip_offset + standoff), s * fx - FINGER_HALF_T, -FINGER_HALF_W]),
                np.array([FINGER_PAST, s * fx + FINGER_HALF_T, FINGER_HALF_W])) for s in (-1.0, 1.0)]
    return [body] + fingers


def envelope_distance(target, u, others, fruit_r, tip_offset, length, standoff):
    """Distance from each centre in `others` to the gripper envelope (0 inside it) for an approach
    along unit u onto the fruit centred at `target`."""
    target = np.asarray(target, dtype=float)
    u = np.asarray(u, dtype=float) / np.linalg.norm(u)
    x, y = approach_frame(u)
    boxes = envelope_boxes(fruit_r, tip_offset, length, standoff)
    out = []
    for c in np.atleast_2d(np.asarray(others, dtype=float)):
        d = c - target
        p = np.array([d @ u, d @ x, d @ y])
        out.append(min(_box_dist(p, lo, hi) for lo, hi in boxes))
    return np.array(out)


def envelope_blocked(target, u, others, fruit_r, other_r, tip_offset, length, standoff, margin=0.0):
    """Boolean per other fruit: does its sphere (other_r + margin) intersect the envelope?"""
    if len(others) == 0:
        return np.zeros(0, dtype=bool)
    return envelope_distance(target, u, others, fruit_r, tip_offset, length, standoff) < other_r + margin
