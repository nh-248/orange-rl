"""(2026-10-25) MOUNT REFINEMENT for the desk-top tree (tilt AND pan optimised); heights x $SQUASH. Derived from the SHORTER TREE test: all heights scaled by $SQUASH. (user's question) Camera ON THE ROBOT'S Y-AXIS, tilt only: in front of the robot
(between robot and tree) and behind it, against the adopted panned side mount. Derived from
camera_nopan_study.py. Camera at the robot base vs the current low-left mount, with the botanical foliage model
(vision_model, 35 leaves per fruit), arm at HOME (first look) and at the DEPOSIT pose (later
looks). Occlusion does not depend on where the camera points, so each position's per-fruit
visible share is computed once and every tilt/pan/orientation is scored by masking with the
field of view. Orientation tuned on 40 trees (seeds 1000-1039), scored on 150 (0-149, as R16)."""
import sys, time
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl/offline_checks')
import numpy as np
from sample_tree_distribution import make_env
from orange_rl import vision_model as vm
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as CFE

HOME = np.array(CFE.HOME_JOINTS, float)
DEP = np.array(CFE.DEPOSIT_JOINTS, float)
ARM_HOME, ARM_DEP = vm.ur5e_skeleton(HOME), vm.ur5e_skeleton(DEP)


SQUASH = float(__import__('os').environ.get('SQUASH', '1.0'))
def _sq(p):
    p = np.array(p, float); p[..., 2] *= SQUASH; return p
def tree(seed):
    e = make_env(seed); e._spawn_cluster()
    g = vm.tree_geometry(e)
    g["fruit"] = _sq(g["fruit"])
    g["laterals"] = [(_sq(a), _sq(b)) for a, b in g["laterals"]]
    g["scaffolds"] = [(_sq(a), _sq(b)) for a, b in g["scaffolds"]]
    g["wood"] = (_sq(g["wood"][0]), _sq(g["wood"][1]), g["wood"][2])
    usable = []
    for i, o in enumerate(e.oranges):
        e.target_idx, e.orange_position = i, o["pos"].astype(np.float32)
        usable.append(any(e._pose_in_workspace(e._get_candidate_pose(k))
                          and e._corridor_clear(e._get_candidate_pose(k), include_fruit=False)
                          for k in range(12)))
    fol = vm.generate_foliage(g["laterals"], g["scaffolds"], g["fruit"], 0.04, seed, vm.FoliageParams())
    return dict(fruit=g["fruit"], wood=g["wood"], fol=fol, usable=np.array(usable))


def occlusion(t, pos):
    """visible share of every fruit from pos (no field-of-view cut), arm at home / deposit"""
    wide = vm.GlobalCamera(pos, 0, 0, hfov_deg=359, vfov_deg=359, depth_range=(0.0, 99.0))
    wide.in_view = lambda pts, radius=0.0: np.ones(len(np.atleast_2d(pts)), bool)
    out = []
    for arm in (ARM_HOME, ARM_DEP):
        _, f = wide.visibility(t["fruit"], 0.04, wood=t["wood"], foliage=t["fol"], arm=arm)
        out.append(f)
    return np.maximum(*out), out[0]


def orientations():
    for portrait in (False, True):
        for tilt in range(10, 81, 5):
            for pan in (0,):
                yield tilt, pan, portrait


FOV = (55.0, 42.6)
def cam(pos, tilt, pan, portrait):
    h, v = (FOV[1], FOV[0]) if portrait else FOV
    return vm.GlobalCamera(pos, tilt, pan, hfov_deg=h, vfov_deg=v)


def score(trees, occ, c):
    """share of usable fruit: in view, seen (>= half visible), expected detected"""
    n = inv_s = seen = det = 0.0
    det_tree = []
    for t, (f, _) in zip(trees, occ):
        u = t["usable"]
        if not u.any():
            continue
        inv = c.in_view(t["fruit"], 0.04) & u
        p = vm.detection_probability(np.where(inv, f, 0.0))[u]
        n += u.sum(); inv_s += inv.sum(); seen += (inv & (f >= 0.5)).sum(); det += p.sum()
        det_tree.append(p.mean())
    return 100 * inv_s / n, 100 * seen / n, 100 * det / n, np.array(det_tree)


CANDS = {}
for r in (0.45, 0.6, 0.75):                       # left-behind diagonal (R18 family)
    for ang in (20, 35, 50):                      # degrees behind the -x axis
        a = np.deg2rad(ang)
        CANDS[f"left-behind r {r:.2f}, {ang} deg"] = ((-r * np.cos(a), -r * np.sin(a), 0.07), "free")
CANDS["adopted mount (-0.57, -0.19, 0.07)"] = ((-0.57, -0.19, 0.07), "free")
CANDS["behind (0, -0.70, 0.07), tilt only"] = ((0.0, -0.7, 0.07), None)
t0 = time.time()
tune = [tree(s) for s in range(1000, 1040)]
test = [tree(s) for s in range(150)]
print(f"trees built in {time.time() - t0:.0f} s; usable fruit: tune {sum(t['usable'].sum() for t in tune)}, "
      f"test {sum(t['usable'].sum() for t in test)}", flush=True)

rows = []
import itertools
for (fov_name, FOV_), (name, (pos, fixed_pan)) in itertools.product([("16:9 69x42", (69.4, 42.5))], CANDS.items()):
    FOV = FOV_
    def orientations(fixed_pan=fixed_pan):
        pans = range(-60, 1, 5) if fixed_pan == "free" else [fixed_pan if fixed_pan is not None else 0]
        for portrait in (False,):
            for tilt in range(15, 61, 5):
                for pan in pans:
                    yield tilt, pan, portrait
    t1 = time.time()
    occ_tune = [occlusion(t, pos) for t in tune]
    best = max(orientations(), key=lambda o: score(tune, occ_tune, cam(pos, *o))[2])
    occ_test = [occlusion(t, pos) for t in test]
    inv, seen, det, per = score(test, occ_test, cam(pos, *best))
    # how much the arm at home blocks the FIRST look
    home_only = [(h, h) for _, h in occ_test]
    _, _, det_home, _ = score(test, home_only, cam(pos, *best))
    rows.append((name, best, inv, seen, det, det_home, np.percentile(per, 10), np.percentile(per, 90)))
    print(f"{fov_name:13s} {name:40s} tilt {best[0]:2d} pan {best[1]:+4d} {'portrait ' if best[2] else 'landscape'} | "
          f"in view {inv:5.1f}  seen {seen:5.1f}  detected {det:5.1f} (first look at home {det_home:5.1f}) "
          f"| per tree 10-90%: {np.percentile(per, 10) * 100:.0f}-{np.percentile(per, 90) * 100:.0f}  "
          f"[{time.time() - t1:.0f} s]", flush=True)
