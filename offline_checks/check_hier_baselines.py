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
    TOPOLOGY="basket",                          # the default (quickest measures from the deposit pose)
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
show(f"frozen low level = {os.path.basename(rh.LOW_LEVEL_CKPT)} (v4 from env-v6 on, R54; 'd' under --direct)",
     os.path.basename(rh.LOW_LEVEL_CKPT) == "lowlevel_v4_lambda0.0_seed0_selected")   # R58: best vs final by fruit/h
show(f"v7 names (fixed env, 2026-10-18): models {rh.MODEL_PREFIX}_seed<N>.zip, {rh.CSV_NAME}, {os.path.basename(rh.TB_DIR)}",
     rh.MODEL_PREFIX == "hier_v9" and rh.CSV_NAME == "results_hier_v9.csv"   # v9 = env-v6
     and rh.TB_DIR.endswith("tb_hier_v9"))
show(f"time budget calibrated in 6-R88 from the V1 rules run (R92; 6-R61 108 s, env-v5 243 s): {rh.TIME_BUDGET_S}", rh.TIME_BUDGET_S == 106.0)

# 3. calibration ignores the floor arm even if it were (absurdly) the fastest
fast = [dict(n_reach=4, reach_times=[10.0, 20.0, 30.0, 40.0])] * 3
slow = [dict(n_reach=4, reach_times=[50.0, 100.0, 150.0, 200.0])] * 3
import orange_rl.run_hier_eval_only as ev
rules = {a: c for a, c in {"nearest": slow, "random": fast}.items() if a not in ev.FLOOR_ARMS}
show("time budget is calibrated on the RULES only: 75% of reachable at 150 s (the floor's 30 s is ignored)",
     rh.calibrate_budget(rules, 0.75) == 150.0 and rh.calibrate_budget({"random": fast}, 0.75) == 30.0)

# 4. per-arm saving and the 90-tree extension: trees an arm already has are reused, only the
#    missing ones are run, and the two batches are pooled
d = tempfile.mkdtemp()
ev.PARTIAL = os.path.join(d, "partial.json")
show("no saved records yet -> nothing reused", ev.load_partial() == {})
def rec(i, old=False):                       # tree i: 4 reachable, i % 4 + 1 picked by 200 s
    r = dict(n_reach=4, n_spawn=8, ep_time=250.0, reach_times=[50.0 * (k + 1) for k in range(i % 4 + 1)],
             all_times=[50.0 * (k + 1) for k in range(i % 4 + 1)])
    if not old:
        r.update(seed=9000 + i, n_front=6, picked_front=i % 4 + 1, unlocked=1, retried=0, options=5,
                 taus=[1] * 5, outcomes=dict(picked=i % 4 + 1, plan_fail=4 - i % 4, contact=0))
    return r
old30 = [rec(i, old=True) for i in range(30)]          # records in the pre-10-13 format
json.dump({"meta": {**ev.META, "episodes": 30},
           "arms": {"nearest": rh.aggregate(old30)}}, open(ev.PARTIAL, "w"))
have = ev.load_partial()
show("30 trees saved in the OLD record format are loaded (old 'episodes' key ignored)",
     list(have) == ["nearest"] and len(have["nearest"]) == 30)
calls = []
def fake_eval(env, n, chooser, first=0):
    calls.append((first, n)); return rh.aggregate([rec(i) for i in range(first, first + n)])
ev.evaluate = fake_eval
ev.N_TREES = 90
r90 = ev.run_arm(None, "nearest", None, have)
show(f"--trees 90 with 30 on disk: only trees 30-89 are run (calls {calls}) and pooled to 90",
     calls == [(30, 60)] and r90["n_trees"] == 90 and len(have["nearest"]) == 90)
direct = rh.aggregate([rec(i) for i in range(90)])
show("pooled summary = summary of all 90 trees run together (clearance within 214 s "
     f"{100 * rh.clearance_at(r90['curves'], 214):.1f}%)",
     np.isclose(rh.clearance_at(r90["curves"], 214), rh.clearance_at(direct["curves"], 214))
     and np.isclose(r90["reachable_clearance"], direct["reachable_clearance"])
     and np.isclose(r90["t80_mean"], direct["t80_mean"], equal_nan=True))
calls.clear(); ev.N_TREES = 30
r30 = ev.run_arm(None, "nearest", None, ev.load_partial())
show("asking for 30 again runs nothing and reports the first 30 trees only",
     calls == [] and r30["n_trees"] == 30)
json.dump({"meta": {"low_level": "some_other_model"}, "arms": {"nearest": rh.aggregate(old30)}},
          open(ev.PARTIAL, "w"))
show("records from a DIFFERENT low level are ignored", ev.load_partial() == {})
json.dump({"meta": ev.META, "arms": {"nearest": rh.aggregate(old30)}}, open(ev.PARTIAL, "w"))
sys.argv.append("--fresh")
show("--fresh ignores saved records", ev.load_partial() == {})
sys.argv.remove("--fresh")

# 5. sequencer training log (hl/* in TensorBoard)
from orange_rl.training_callbacks import SequencerLogger
cb = SequencerLogger(); rec = {}
cb.model = types.SimpleNamespace(
    logger=types.SimpleNamespace(record_mean=lambda k, v: rec.setdefault(k, []).append(v)),
    get_env=lambda: types.SimpleNamespace(num_envs=1))
cb._on_training_start()
steps = [("picked", False), ("plan_fail", False), ("picked", False),
         ("picked", True)]                        # 4 options, 3 picks, episode ends
for k, (outcome, done) in enumerate(steps):
    cb.locals = dict(infos=[dict(outcome=outcome, ep_time=50.0 * (k + 1), unlocked_picks=1,
                                 reach_picked=min(k + 1, 3), n_reach=5)], dones=[done])
    cb._on_step()
show(f"episode logged once at its end: 3 picks, 4 options, 25% failed, 200 s, reachable "
     f"clearance 3/5 ({ {k: v for k, v in rec.items()} })",
     rec["hl/picks_per_ep"] == [3] and rec["hl/options_per_ep"] == [4]
     and rec["hl/failed_option_frac"] == [0.25] and rec["hl/ep_time_s"] == [200.0]
     and rec["hl/reach_clearance"] == [0.6] and rec["hl/unlocked_picks"] == [1.0])
cb.locals = dict(infos=[dict(outcome="picked", ep_time=40.0, reach_picked=1, n_reach=4)], dones=[True])
cb._on_step()
show("counters reset between episodes (next episode: 1 option, 1 pick)",
     rec["hl/options_per_ep"] == [4, 1] and rec["hl/picks_per_ep"] == [3, 1])

# 6. the end-of-training model is kept and evaluated as well
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_hier_experiments.py').read()
esrc = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py').read()
show("trainer saves <prefix>_final_seed<N>.zip; the evaluation reports it as extra rows",
     "_final_seed{seed}.zip" in src and "_final_seed{seed}.zip" in esrc and "SequencerLogger(" in src)

# 7. only seeds whose training FINISHED are evaluated (a seed in progress already has a
#    best-so-far model on disk -- seen 2026-10-14 when seed 1 started by itself)
d2 = tempfile.mkdtemp(); ev.OUT_DIR = d2
show("no results CSV -> no finished seeds", ev.finished_seeds("hier_v5") == set())
open(os.path.join(d2, "results_hier_v5.csv"), "w").write("seed,train_seconds\n0,44322.8\n")
show("seed 0 has a results row -> finished; seed 1 (model on disk, no row) is not",
     ev.finished_seeds("hier_v5") == {0})
esrc2 = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py').read()
show("both learned loops (best and end-of-training models) skip unfinished seeds",
     esrc2.count("if seed not in done_seeds:") == 2)

# 8. learned models are saved per finished model too, keyed by file name + modification time
esrc3 = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py').read()
show("all learned loops (best, final, snapshots/--also) go through run_arm (saved per model, reused on a rerun, pooled to 90 trees)",
     esrc3.count("r = run_arm(env, _model_key(ckpt)")  == 3 and "r = evaluate(env, N_TREES" not in esrc3)
fm = os.path.join(d2, "hier_v5_seed0.zip"); open(fm, "w").write("x")
k1 = ev._model_key(fm); os.utime(fm, (1_000_000_000, 1_000_000_000)); k2 = ev._model_key(fm)
show(f"a model file that changes gets a new key, so stale results are never reused ({k1} -> {k2})",
     k1 != k2 and k2.startswith("model:hier_v5_seed0.zip:"))
print("\nALL CHECKS PASSED")
