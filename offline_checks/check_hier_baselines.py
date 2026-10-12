"""Offline check of the high-level baseline rules added 2026-10-12 (random floor, quickest-
first, easiest-first), the v5 naming / low-level v3 switch, the per-arm saving of the
evaluation, and the exclusion of the floor from the time-budget calibration."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import json, os, tempfile, types
import numpy as np
import orange_rl.run_hier_experiments as rh

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

P = lambda *v: np.array(v, dtype=np.float32)
u = types.SimpleNamespace(
    DEPOSIT_TOOL0=P(0.45, 0.15, 0.45),
    oranges=[dict(pos=P(0.40, 0.30, 0.50)),     # 0: near the basket, 2 free approaches
             dict(pos=P(-0.30, 0.55, 0.70)),    # 1: far from the basket, near the gripper, 6 free
             dict(pos=P(0.10, 0.60, 0.60)),     # 2: in between, 6 free
             dict(pos=P(0.40, 0.30, 0.40))],    # 3: same distance from the basket as 0, 5 free
    _get_tool0_position=lambda: P(-0.25, 0.50, 0.70),          # gripper left at a pick pose
    _access=lambda: {0: dict(n_free=2), 1: dict(n_free=6), 2: dict(n_free=6), 3: dict(n_free=5)})
env = types.SimpleNamespace(unwrapped=u)
mask = np.array([True, True, True, True] + [False] * 16)

# 1. the three rules
show("nearest-first: nearest to the GRIPPER -> fruit 1", rh._nearest_first(env, mask) == 1)
d0 = np.linalg.norm(u.oranges[0]["pos"] - u.DEPOSIT_TOOL0); d3 = np.linalg.norm(u.oranges[3]["pos"] - u.DEPOSIT_TOOL0)
show(f"quickest-first: nearest to the DEPOSIT pose; fruit 0 and 3 tie ({d0:.3f} m, {d3:.3f} m) "
     f"-> the one with more free approaches, fruit 3", abs(d0 - d3) < 1e-6
     and rh._quickest_first(env, mask) == 3)
show("easiest-first: most free approaches (1 and 2 tie at 6) -> the nearer to the gripper, fruit 1",
     rh._easiest_first(env, mask) == 1)
m2 = mask.copy(); m2[[1, 3]] = False
show("rules respect the mask (fruit 1 and 3 not selectable): quickest -> 0, easiest -> 2",
     rh._quickest_first(env, m2) == 0 and rh._easiest_first(env, m2) == 2)
rng = np.random.default_rng(12345)
picks = [rh._random_order(env, m2, rng) for _ in range(200)]
show(f"random floor: only selectable fruit, both get chosen ({sorted(set(picks))}); "
     f"reproducible with a fixed seed", set(picks) == {0, 2}
     and picks == [rh._random_order(env, m2, r) for r in [np.random.default_rng(12345)] for _ in range(200)])

# 2. configuration: low level v3, v5 names (obsolete Sept models / CSVs never picked up)
show(f"frozen low level = {os.path.basename(rh.LOW_LEVEL_CKPT)}",
     os.path.basename(rh.LOW_LEVEL_CKPT) == "lowlevel_v3_lambda0.0_seed0")
show(f"v5 names: models {rh.MODEL_PREFIX}_seed<N>.zip, {rh.CSV_NAME}, {os.path.basename(rh.TB_DIR)}",
     rh.MODEL_PREFIX == "hier_v5" and rh.CSV_NAME == "results_hier_v5.csv"
     and rh.TB_DIR.endswith("tb_hier_v5") and rh.TIME_BUDGET_S is None)

# 3. calibration ignores the floor arm even if it were (absurdly) the fastest
fast = [dict(n_reach=4, reach_times=[10.0, 20.0, 30.0, 40.0])] * 3
slow = [dict(n_reach=4, reach_times=[50.0, 100.0, 150.0, 200.0])] * 3
import orange_rl.run_hier_eval_only as ev
rules = {a: c for a, c in {"nearest": slow, "random": fast}.items() if a not in ev.FLOOR_ARMS}
show("time budget is calibrated on the RULES only: 75% of reachable at 150 s (the floor's 30 s is ignored)",
     rh.calibrate_budget(rules, 0.75) == 150.0 and rh.calibrate_budget({"random": fast}, 0.75) == 30.0)

# 4. per-arm saving: finished arms are reused only for the same low level and tree count
d = tempfile.mkdtemp()
ev.PARTIAL = os.path.join(d, "partial.json")
show("no saved arms yet -> nothing reused", ev.load_partial() == {})
json.dump({"meta": ev.META, "arms": {"nearest": {"clearance": 0.5, "t80_mean": float("nan")}}},
          open(ev.PARTIAL, "w"))
got = ev.load_partial()
show("saved arm reused on a rerun (NaN values survive the round trip)",
     list(got) == ["nearest"] and np.isnan(got["nearest"]["t80_mean"]))
json.dump({"meta": {"low_level": "some_other_model", "episodes": ev.META["episodes"]},
           "arms": {"nearest": {}}}, open(ev.PARTIAL, "w"))
show("saved arms from a DIFFERENT low level are ignored", ev.load_partial() == {})
json.dump({"meta": ev.META, "arms": {"nearest": {}}}, open(ev.PARTIAL, "w"))
sys.argv.append("--fresh")
show("--fresh ignores saved arms", ev.load_partial() == {})
sys.argv.remove("--fresh")
print("\nALL CHECKS PASSED")
