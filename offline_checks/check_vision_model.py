"""Offline check of vision_model.py (2026-10-13): leaf ellipses and the ray test, the foliage
generator on real sampled trees, the camera's field of view and visibility, and detection
option B (decide once per view)."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl/offline_checks')
import numpy as np
from orange_rl import vision_model as vm

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

P = lambda *v: np.array(v, dtype=float)

# ── 1. one leaf: an ellipse 10 x 5 cm in the x-y plane at height 0.5, long axis along x ──
leaf = vm.Foliage(centre=P(0, 0, 0.5)[None], normal=P(0, 0, 1)[None], major=P(1, 0, 0)[None], a=0.05, b=0.025)
cam = P(0, 0, 0)
blk = lambda s: bool(vm.leaves_block(cam, P(*s), leaf)[0])
show("a ray through the leaf centre is blocked", blk((0, 0, 1.0)))
show("4 cm off-centre along the LONG axis: still inside the leaf -> blocked", blk((0.08, 0, 1.0)))
show("4 cm off-centre along the SHORT axis: outside the leaf -> clear", not blk((0, 0.08, 1.0)))
show("a target in FRONT of the leaf is not hidden by it", not blk((0, 0, 0.4)))
show("a ray parallel to the leaf plane is not blocked", not blk((1.0, 0, 0.0)))
show("no foliage -> nothing blocked", not vm.leaves_block(cam, P(0, 0, 1.0), None)[0])

# ── 2. foliage on real sampled trees ──
from sample_tree_distribution import make_env
counts, per_fruit, near, inside, fruit_leaves = [], [], [], 0, []
for seed in range(12):
    e = make_env(seed); e._spawn_cluster()
    g = vm.tree_geometry(e)
    f1 = vm.generate_foliage(g["laterals"], g["scaffolds"], g["fruit"], e.ORANGE_RADIUS, seed)
    f2 = vm.generate_foliage(g["laterals"], g["scaffolds"], g["fruit"], e.ORANGE_RADIUS, seed)
    if seed == 0:
        show(f"same tree + same seed -> identical leaves ({len(f1)} leaves)",
             np.array_equal(f1.centre, f2.centre) and np.array_equal(f1.normal, f2.normal))
        f3 = vm.generate_foliage(g["laterals"], g["scaffolds"], g["fruit"], e.ORANGE_RADIUS, seed + 1)
        show("a different seed gives different leaves", not np.array_equal(f1.centre[:20], f3.centre[:20]))
        show("normals and long axes are unit vectors and perpendicular",
             np.allclose(np.linalg.norm(f1.normal, axis=1), 1) and np.allclose(np.linalg.norm(f1.major, axis=1), 1)
             and np.allclose(np.sum(f1.normal * f1.major, 1), 0, atol=1e-9))
        show(f"leaf size 10 x 5 cm (semi-axes {f1.a}, {f1.b})", f1.a == 0.05 and f1.b == 0.025)
    n = len(g["fruit"]); counts.append(len(f1)); per_fruit.append(len(f1) / n)
    d = np.linalg.norm(f1.centre[:, None] - g["fruit"][None], axis=2)
    inside += int((d.min(1) < e.ORANGE_RADIUS + 0.015 - 1e-9).sum())
    near.append((d < 0.10).sum(0).mean()); fruit_leaves.append((f1.kind == 1).sum() / n)
    # every leaf belongs to the tree: within reach of a branch or a fruit
    w0, w1, _ = g["wood"]
    db = np.array([min(np.linalg.norm(c - (a + np.clip((c - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1) * (b - a)))
                       for a, b in g["laterals"] + g["scaffolds"]) for c in f1.centre[f1.kind == 0]])
    assert db.max() < 0.30, db.max()
show(f"leaf count follows the fruit count: {np.mean(per_fruit):.0f} leaves per fruit on average "
     f"(target 35; {min(counts)}-{max(counts)} leaves per tree)", 30 <= np.mean(per_fruit) <= 45)
show("no leaf centre inside or right against a fruit", inside == 0)
show(f"each fruit hangs on a leafy shoot: {np.mean(fruit_leaves):.1f} shoot leaves per fruit, "
     f"{np.mean(near):.1f} leaf centres within 10 cm of a fruit on average",
     3.0 <= np.mean(fruit_leaves) <= 6.0 and np.mean(near) >= 2.0)
show("vegetative leaves stay within 30 cm of a branch (asserted per tree above)", True)

# ── 3. camera ──
c = vm.GlobalCamera()
show(f"default camera = the chosen mount {tuple(c.c)}, looking up {vm.MOUNT_TILT_DEG:.0f} deg and turned "
     f"toward +x (forward {np.round(c.forward, 2)})", np.allclose(c.c, (-0.985, 0.174, 0.15))   # R80 mount (6-R79)
     and c.forward[0] > 0 and c.forward[1] > 0 and abs(np.rad2deg(np.arcsin(c.forward[2])) - 30) < 1e-6)
show("camera axes are orthonormal, image-down points downward",
     abs(c.forward @ c.right) < 1e-9 and abs(c.forward @ c.down) < 1e-9 and c.down[2] < 0
     and np.isclose(np.linalg.norm(c.right), 1) and np.isclose(np.linalg.norm(c.down), 1))
on_axis = c.c + c.forward * 1.2
show("a fruit on the optical axis at 1.2 m is in view; at 3.5 m or 0.1 m it is outside the depth window",
     c.in_view(on_axis, 0.04)[0] and not c.in_view(c.c + c.forward * 3.5, 0.04)[0]
     and not c.in_view(c.c + c.forward * 0.1, 0.04)[0])
off = lambda deg, ax: c.c + 1.2 * (np.cos(np.deg2rad(deg)) * c.forward + np.sin(np.deg2rad(deg)) * ax)
show("field of view 69.4 x 42.5 deg (16:9): 31 deg sideways in view, 36 out; 18 deg up in view, 23 out",
     c.in_view(off(31, c.right), 0.04)[0] and not c.in_view(off(36, c.right), 0.04)[0]
     and c.in_view(off(18, -c.down), 0.04)[0] and not c.in_view(off(23, -c.down), 0.04)[0])
aimed = vm.GlobalCamera.aimed_at((-0.9, -0.3, 0.10), (0.0, 0.45, 0.65))
show(f"aimed_at the canopy centre gives about the chosen tilt/pan (forward {np.round(aimed.forward, 2)})",
     np.allclose(_ := aimed.forward, vm._unit(P(0.9, 0.75, 0.55))))

# ── 4. visibility share ──
fruit = np.array([on_axis, on_axis + c.right * 0.25])
inv, fr = c.visibility(fruit, 0.04)
show(f"nothing in the way -> both fruit fully visible ({fr})", inv.all() and np.allclose(fr, 1.0))
mid = (c.c + on_axis) / 2
big = vm.Foliage(mid[None], c.forward[None], c.right[None], a=0.05, b=0.025)   # leaf facing the camera
_, fr = c.visibility(fruit, 0.04, foliage=big)
show(f"a leaf squarely between camera and fruit 0 hides it, fruit 1 unaffected ({fr})",
     fr[0] == 0.0 and fr[1] == 1.0)
half = vm.Foliage((on_axis - c.forward * 0.10 + c.right * 0.05)[None], c.forward[None], c.right[None], a=0.05, b=0.05)
_, fr = c.visibility(fruit, 0.04, foliage=half)
show(f"a leaf covering one side of the fruit gives a partial share ({fr[0]:.2f})", 0.2 < fr[0] < 0.8)
nearf = on_axis - c.forward * 0.10                      # 10 cm in front of the fruit
wood = (np.array([nearf - c.down * 0.3]), np.array([nearf + c.down * 0.3]), np.array([0.01]))
_, fr = c.visibility(fruit, 0.04, wood=wood)
show(f"a 2 cm lateral just in front of fruit 0 hides part of it ({fr[0]:.2f})", 0.3 < fr[0] < 0.9)
wood = (np.array([mid - c.down * 0.3]), np.array([mid + c.down * 0.3]), np.array([0.02]))
_, fr = c.visibility(fruit, 0.04, wood=wood)
show(f"a 4 cm scaffold HALFWAY to the camera covers twice the angle and hides it completely ({fr[0]:.2f})",
     fr[0] == 0.0 and fr[1] == 1.0)
front = np.vstack([fruit, (c.c + on_axis) / 2 + (on_axis - c.c) * 0.3])
_, fr = c.visibility(front, 0.04)
show(f"another fruit in front hides fruit 0 ({fr[0]:.2f}); once it is picked, fruit 0 is clear again",
     fr[0] < 0.5 and c.visibility(front, 0.04, alive=[True, True, False])[1][0] == 1.0)

# ── 5. detection, option B: decide once per view ──
det = vm.FruitDetector(n_fruit=2000, seed=3)
v = np.full(2000, 0.5)
d1, d2 = det.detected(v), det.detected(v)
show(f"an unchanged view gives the SAME detections at every look ({d1.mean():.0%} detected at half visible)",
     np.array_equal(d1, d2) and 0.64 < d1.mean() < 0.76)
show("clear fruit: about 97% detected; fully hidden: none",
     0.955 < det.detected(np.ones(2000)).mean() < 0.985 and not det.detected(np.zeros(2000)).any())
up = det.detected(np.full(2000, 0.9))
show("when the visible share rises, missed fruit can appear but no detected fruit is lost",
     (up & ~d1).any() and not (d1 & ~up).any())
p1, p2 = det.position(np.zeros((2000, 3)), v), det.position(np.zeros((2000, 3)), v)
show(f"reported position error is fixed per view and larger for hidden fruit "
     f"(1-sigma {1000 * det.position(np.zeros((2000, 3)), np.ones(2000)).std():.1f} mm clear, "
     f"{1000 * p1.std():.1f} mm half hidden)", np.array_equal(p1, p2)
     and det.position(np.zeros((2000, 3)), np.ones(2000)).std() < p1.std())
show("same seed -> same detector; different seed -> different draws",
     np.array_equal(vm.FruitDetector(50, 3).detected(np.full(50, 0.5)), vm.FruitDetector(50, 3).detected(np.full(50, 0.5)))
     and not np.array_equal(vm.FruitDetector(50, 3)._u, vm.FruitDetector(50, 4)._u))
print("\nALL CHECKS PASSED")
