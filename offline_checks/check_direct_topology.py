"""Offline check of the fruit-to-fruit ("direct") topology (2026-10-31, docs/FRUIT_TO_FRUIT_PLAN.md):
after the validated retreat the fruit is released in place (no carry, no carry recovery, no deposit
or fallback time); after a FAILED option the arm returns to the park pose (time charged); the
default stays "basket" (unchanged). Trainer/evaluator: --direct names, demo file, own budget
(refused until calibrated), own result folder, SHARED census cache, topology in META only when
direct, and the tsp routing baseline (exact open-path TSP, checked against brute force)."""
import sys, types, os, subprocess, itertools
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as CFE

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

SRC = '/home/eue/agri_ws/src/orange_rl/orange_rl/'
show("default topology is 'basket' (every existing run unchanged)", CFE.TOPOLOGY == "basket")

# ── stub env (as check_retreat.py): retreat planned/executed, carry recorded ──
def stub(topology):
    e = object.__new__(CFE)
    e.APPROACH_ROLL, e.APPROACH_VEL, e.DEPOSIT_VEL, e.TWO_STAGE = "fingers_horizontal", 0.5, 1.0, False
    e.DEPOSIT_ENABLED, e._deposit_joints, e.TOPOLOGY = True, np.zeros(6), topology
    e.spawn_stats = {}
    e._spawn_stat = lambda k, n=1: e.spawn_stats.__setitem__(k, e.spawn_stats.get(k, 0) + n)
    e._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(warn=lambda m: None))
    # R85: fruit low enough (drop <= 0.30 m onto the net) that no carry-down is needed here;
    # the carry-down itself is checked in check_release_direct.py
    fruit, pose = np.array([0.3, 0.6, 0.5]), np.array([0.3, 0.45, 0.5])
    e.orange_position = fruit
    e._last_approach_quat = e._get_approach_orientation(pose)
    e._get_tool0_position = lambda: np.array([0.3, 0.55, 0.5])
    e.calls = []
    path = [[float(i)] * 6 for i in range(7)]
    e._cartesian_plan = lambda xyz, quat, vel, avoid_collisions=True: (e.calls.append("plan"), ("R", 0.05, 0.8, path))[1]
    e._cartesian_execute = lambda res, traj_s: (e.calls.append("exec"), True)[1]
    e._goal_config_valid = lambda s: True
    e._move_to_joints = lambda j, vel=1.0: (e.calls.append("carry"), (True, 0.1, 3.0))[1]
    e.RETREAT_DIST, e.RETREAT_FREE, e.CART_MAX_STEP, e.RECOVERY_DISTS = 0.06, 0.02, 0.01, (0.04, 0.08)
    e.REAL_TRAJ_SCALE, e.REAL_VEL_SCALE, e.T_DECISION, e.T_GRASP_RELEASE = 1.0, 0.1, 0.0, 4.0
    e.T_DEPOSIT_FALLBACK = 100.0          # would show up if the fallback were wrongly charged
    e._last_exec = None
    return e

b = stub("basket"); b._after_pick()
show(f"basket: retreat then carry ({b.calls})", b.calls == ["plan", "exec", "carry"])
d = stub("direct"); d._after_pick()
show(f"direct: retreat, NO carry ({d.calls}); counted release_in_place and retreat_ok",
     d.calls == ["plan", "exec"] and d.spawn_stats.get("release_in_place") == 1
     and d.spawn_stats.get("retreat_ok") == 1 and "deposit_ok" not in d.spawn_stats)
dt_b, dt_d = b._primitive_dt(True), d._primitive_dt(True)
# basket: carry plan 0.1 + retreat plan 0.05 + carry 3.0 * 1.0 / 0.1 + retreat 0.8 + grasp 4
# direct: retreat plan 0.05 + retreat 0.8 + grasp 4 (no carry, no 100 s fallback)
show(f"direct pick time = retreat + grasp/release only ({dt_d:.2f} s; basket {dt_b:.2f} s)",
     np.isclose(dt_d, 0.05 + 0.8 + 4.0) and np.isclose(dt_b, 0.1 + 0.05 + 30.0 + 0.8 + 4.0))

# ── escape to the park pose after a failed option ──
d.calls = []; d._joint_positions = np.full(6, 0.3)
t = d._escape_to_park()
show(f"direct, arm away from park: escape moves there, time charged as a carry ({t:.2f} s = 0.1 + 3.0 * 1.0 / 0.1)",
     d.calls == ["carry"] and np.isclose(t, 0.1 + 30.0) and d.spawn_stats.get("escape_ok") == 1)
d.calls = []; d._joint_positions = np.full(6, 0.02)
show("direct, arm already parked (within ESCAPE_TOL): no move, 0 s", d._escape_to_park() == 0.0 and d.calls == [])
b.calls = []; b._joint_positions = np.full(6, 0.3)
show("basket: never escapes (0 s, no move)", b._escape_to_park() == 0.0 and b.calls == [])
d.calls = []; d._joint_positions = np.full(6, 0.3)
d._move_to_joints = lambda j, vel=1.0: (d.calls.append("carry"), (False, 0.4, 0.0))[1]
d.ESCAPE_BACKOUT = False       # the plain failed escape; the R61 back-out has its own check (check_escape_backout)
show("a failed escape is counted and charged its planning time",
     np.isclose(d._escape_to_park(), 0.4) and d.spawn_stats.get("escape_failed") == 1)

hier = open(SRC + 'cluster_full_tree_hier_env.py').read()
step = hier.split("    def step(self, action):")[1]
# (2026-11-04: the escape time is kept in escape_dt for the option log, then added to dt)
i_esc = step.index("dt += escape_dt")
show("hierarchical step: escape only after an option WITHOUT a pick, before the reward, the "
     "truncation test and the SMDP info (so its time is in the option's dt)",
     "if picked_after == picked_before and not (dropped and not moved):\n            escape_dt = self._escape_to_park()" in step
     and step.index("escape_dt = self._escape_to_park()") < i_esc
     and i_esc < step.index("reward = self._option_reward(") < step.index("self._out_of_time(dt)")
     < step.index("**self._smdp_info(dt, tau)"))

# ── trainer names / files / budget (separate processes: argv read at import) ──
def names(args):
    code = ("import sys; sys.argv=['x']+%r; import orange_rl.run_hier_experiments as r; "
            "print(r.MODEL_PREFIX, r.DEMO_FILE.split('/')[-1], r.TIME_BUDGET_S, r.DIRECT)" % (args,))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": "/home/eue/agri_ws/src/orange_rl:" + os.environ.get("PYTHONPATH", "")}).stdout.split()
    return out[-4:]
n0, n1, n2 = names([]), names(['--direct']), names(['--imitation', '--free-finetune', '--direct', '--perception'])
n3 = names(['--imitation', '--free-finetune', '--direct', '--perception', '--old-contact-rule'])
# perception names carry 't' since the Q17 touch-discovery rule (2026-11-04); the old rule keeps
# the old names, so old-rule files are never reused by a touch-rule run
show(f"names: default {n0[0]} / {n0[1]} / budget {n0[2]}; --direct {n1[0]} / {n1[1]} / budget {n1[2]}; "
     f"imitation+free+direct+perception {n2[0]} / {n2[1]}; old contact rule {n3[0]} / {n3[1]}",
     n0 == ['hier_v9', 'demos_nearest_v9.npz', '106.0', 'False']   # 6-R88 budgets from V1 (R95) / V2 re-run (R98); 6-R61: 108 / 79
     and n1 == ['hier_v9d', 'demos_nearest_v9d.npz', '73.0', 'True']
     and n2[:2] == ['hier_v9ifdpt', 'demos_nearest_v9dpt.npz']
     and n3[:2] == ['hier_v9ifdp', 'demos_nearest_v9dp.npz'])
tr = open(SRC + 'run_hier_experiments.py').read()
main = tr.split("def main():")[1]
show("trainer: refuses demos and training until the budget is calibrated (both topologies since "
     "env-v6); make_env sets the topology",
     main.index("if DISCOUNTED and TIME_BUDGET_S is None:") < main.index("if COLLECT_DEMOS:")
     and main.index("if missing:") < main.index("if COLLECT_DEMOS:")
     and "env.TOPOLOGY = 'direct' if DIRECT else 'basket'" in tr)
ev = open(SRC + 'run_hier_eval_only.py').read()
show("evaluator: own folder/files (_direct), SHARED census cache, topology in META only when direct, "
     "tsp arm only when direct and after random (random's draws unchanged)",
     "('_direct' if DIRECT else '')" in " ".join(ev.split("\n_TAG = ")[1].split("\n")[:2])   # 2 lines since Q17; line start (_LL_TAG, L1p)
     and "_direct" not in ev.split("_CENSUS_TAG = ")[1].split("\n")[0]
     and "census_cache_eval{_V}{_CENSUS_TAG}.json" in ev
     and "if DIRECT:   # only when direct" in ev
     and ev.index("('random', lambda e, o, m: _random_order(e, m, rng))") < ev.index("arms += [('tsp'"))

# ── the two topologies are never mixed (user, 2026-11-01) ──
import json, tempfile, re as _re
def _fn(src, name):
    """Source of one top-level function of the evaluator, exec'd alone (no ROS import)."""
    return _re.search(r"^def %s\(.*?(?=^\S)" % name, src, _re.S | _re.M).group(0)
g = {}
exec(_fn(ev, "_model_topology"), g)
mt = g["_model_topology"]
show("model topology from its name: v8if/v8i/v8ip/v7i/v6r/v5ctrl = basket; v8d/v8ifd/v8idp/smoked = direct",
     all(mt(p) == "basket" for p in ("hier_v8if", "hier_v8i", "hier_v8ip", "hier_v7i", "hier_v6r", "hier_v5ctrl", "hier_smoke"))
     and all(mt(p) == "direct" for p in ("hier_v8d", "hier_v8ifd", "hier_v8idp", "hier_smoked"))
     and mt("lowlevel_v3_lambda0.0") is None)
def refused(args):
    out = subprocess.run([sys.executable, SRC + "run_hier_eval_only.py"] + args, capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": "/home/eue/agri_ws/src/orange_rl:" + os.environ.get("PYTHONPATH", "")},
                         timeout=120)
    return "[topology]" in out.stdout + out.stderr and out.returncode != 0
# only the REFUSED combinations are run (they stop at import, before any simulator call)
show("evaluator refuses a basket model under --direct, a direct model under basket, and a cross "
     "--also, before touching the simulator",
     refused(["--direct", "--models", "hier_v8if"]) and refused(["--models", "hier_v8ifd"])
     and refused(["--direct", "--also", "hier_v8i"]))
show("--cross-topology is the only override, and is opt-in", "'--cross-topology' not in sys.argv" in ev)
for cond, stored, expect in (("basket", None, True), ("basket", "direct", False),
                             ("direct", "direct", True), ("direct", None, False)):
    with tempfile.TemporaryDirectory() as td:
        meta = {"low_level": "ll.zip", "eval_version": 5}
        saved = dict(meta, **({"topology": stored} if stored else {}))
        p = os.path.join(td, "partial.json")
        json.dump({"meta": saved, "arms": {"nearest": {"curves": [1, 2]}}}, open(p, "w"))
        cur = dict(meta, **({"topology": "direct"} if cond == "direct" else {}))
        g = dict(json=json, os=os, sys=types.SimpleNamespace(argv=["x"]), PARTIAL=p, META=cur, CONDITION=cond)
        exec(_fn(ev, "load_partial"), g)
        got = g["load_partial"]() != {}
    show(f"saved records: {cond} run, file topology {stored or 'absent (= basket)'} -> reused {got}", got == expect)

# ── tsp baseline ──
from orange_rl.run_hier_experiments import _open_tsp_order, _tsp_first, _quickest_first
rng = np.random.default_rng(0)
def plen(s, P, o):
    return np.linalg.norm(P[o[0]] - s) + sum(np.linalg.norm(P[o[k]] - P[o[k + 1]]) for k in range(len(o) - 1))
worst = 0.0
for _ in range(150):
    n = int(rng.integers(1, 8)); s = rng.uniform(-0.5, 0.5, 3); P = rng.uniform(-0.5, 0.5, (n, 3))
    o = _open_tsp_order(s, P)
    best = min(plen(s, P, list(p)) for p in itertools.permutations(range(n)))
    worst = max(worst, plen(s, P, o) - best)
    assert sorted(o) == list(range(n))
show(f"exact open-path TSP = brute force on 150 random instances (1-7 fruit; worst excess {worst:.1e} m)", worst < 1e-9)
s = np.zeros(3); P = rng.uniform(-0.5, 0.5, (14, 3))
o = _open_tsp_order(s, P)
nn, left, cur = [], set(range(14)), s
while left:
    j = min(left, key=lambda q: np.linalg.norm(P[q] - cur)); nn.append(j); left.discard(j); cur = P[j]
show(f"14 fruit (heuristic branch): a full tour, no longer than nearest-neighbour "
     f"({plen(s, P, o):.3f} vs {plen(s, P, nn):.3f} m)", sorted(o) == list(range(14)) and plen(s, P, o) <= plen(s, P, nn) + 1e-12)
# a case where nearest-first and the shortest tour disagree: start at 0; the nearest fruit (+0.10)
# is on the LONG side (a chain to +1.0), one fruit (-0.12) on the short side. Nearest-first goes
# +0.10 ... +1.0 and back to -0.12 (1.0 + 1.12 = 2.12 m); the tour goes -0.12 first (0.24 + 1.0 = 1.24 m)
from orange_rl.run_hier_experiments import _nearest_first
xs = [0.10, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0, -0.12]
u = types.SimpleNamespace(oranges=[{"pos": np.array([x, 0.0, 0.0])} for x in xs],
                          _get_tool0_position=lambda: np.zeros(3))
envw = types.SimpleNamespace(unwrapped=u)
mask = np.array([True] * len(xs) + [False] * (20 - len(xs)))
show(f"tsp takes the tour's first fruit (index {_tsp_first(envw, mask)} = -0.12 m), nearest-first the "
     f"nearest (index {_nearest_first(envw, mask)} = +0.10 m)", _tsp_first(envw, mask) == 7 and _nearest_first(envw, mask) == 0)

# ── quickest: start of the next attempt ──
u2 = types.SimpleNamespace(oranges=[{"pos": np.array([0.45, 0.15, 0.6])}, {"pos": np.array([0.0, 0.7, 0.8])}],
                           DEPOSIT_TOOL0=np.array([0.45, 0.15, 0.45]), _access=lambda: {},
                           _get_tool0_position=lambda: np.array([0.0, 0.7, 0.75]), TOPOLOGY="basket")
e2 = types.SimpleNamespace(unwrapped=u2); m2 = np.array([True, True] + [False] * 18)
q_basket = _quickest_first(e2, m2); u2.TOPOLOGY = "direct"; q_direct = _quickest_first(e2, m2)
show(f"quickest measures from the deposit pose under basket (fruit {q_basket}) and from the arm "
     f"under direct (fruit {q_direct})", q_basket == 0 and q_direct == 1)
print("\nALL CHECKS PASSED")
