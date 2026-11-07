"""Offline check of the R57 audit follow-ups (2026-11-07, user decisions; ledger R58):
(1) high-level decision cap 60; (2) census-level deadlock counter (IK-aware); (3) test-tree switch
with dwell caps chosen on the validation records; (4) the v4 pose selector kept by fruit per hour
(best vs end of training); (5) a separate 'dropped' outcome for a fruit the pose selector declined."""
import sys, os, json, types, subprocess, tempfile
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as C
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv as H
from orange_rl.cluster_foliage_env import ClusterFoliageEnv as FE

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

SRC = '/home/eue/agri_ws/src/orange_rl/orange_rl/'

# (1)
show(f"high-level decision cap = {H.HL_MAX_STEPS} (was 30; env-v5 max 19 decisions per tree)", H.HL_MAX_STEPS == 60)

# (2) census deadlock counter: A and B touch side by side; each one's only IK-feasible approach is
#     from the side where the other hangs -> deadlocked given IK; C is free
R = C.ORANGE_RADIUS
e = object.__new__(C)
e.ORANGE_RADIUS, e.TWO_STAGE, e.WRIST_RADIUS, e.FRUIT_MARGIN, e.GRIPPER_ENVELOPE = R, False, C.WRIST_RADIUS, 0.0, True
e.GRASP_INSET, e.GRIPPER_LEN, e.STANDOFF_DIST = C.GRASP_INSET, C.GRIPPER_LEN, C.STANDOFF_DIST
A, B, Cc = np.array([0.5, 0.0, 0.6]), np.array([0.5 + 2 * R + 0.004, 0.0, 0.6]), np.array([0.2, -0.4, 0.8])
e.oranges = [dict(pos=p.astype(np.float32), reachable_from_home=True) for p in (A, B, Cc)]
L = R + C.GRASP_INSET + C.GRIPPER_LEN
# approach axis u (toward the target; the arm comes from the -u side): A's only approach comes
# through B (u = -x), B's only one through A (u = +x); C is alone
dirs = {0: np.array([-1.0, 0, 0]), 1: np.array([1.0, 0, 0]), 2: np.array([0, 1.0, 0]), 3: np.array([-1.0, 0, 0])}
e.oranges[0]["_census_poses"], e.oranges[1]["_census_poses"], e.oranges[2]["_census_poses"] = [0], [1], [2]
e.target_idx, e.orange_position = None, None
e._get_candidate_pose = lambda k: (e.orange_position - dirs[k] * L).astype(np.float32)   # approach from -dir
e.spawn_stats = {}
n = e._census_deadlock_count()
show(f"census deadlock counter: the touching pair whose only IK-feasible approaches face each other is counted "
     f"({n} fruit), the free fruit is not; spawn_stats {e.spawn_stats}",
     n == 2 and e.oranges[0]["census_deadlocked"] and e.oranges[1]["census_deadlocked"]
     and not e.oranges[2]["census_deadlocked"] and e.spawn_stats.get("census_deadlock_fruit") == 2)
e.oranges[1]["_census_poses"] = [1, 3]         # B can now also be approached from its free (+x) side
e.spawn_stats = {}
n2 = e._census_deadlock_count()
show(f"... and with a free approach for one of them, both can be picked in order (counted {n2})", n2 == 0)
show("the counter runs right after the census, and the evaluator raises a health alert for it",
     "self._census_deadlock_count()" in open(SRC + 'cluster_full_tree_env.py').read()
     and "census_deadlock_fruit" in open(SRC + 'run_hier_eval_only.py').read())

# (3) test-tree switch
def run(code):
    return subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
imp = "import sys; sys.argv=['x']+%r; sys.path.insert(0,'/home/eue/agri_ws/src/orange_rl'); "
r = run(imp % ([],) + "import orange_rl.run_hier_experiments as r; print(r.EVAL_SEED_BASE, r.TEST_TREES)")
rt = run(imp % (['--test'],) + "import orange_rl.run_hier_experiments as r; print(r.EVAL_SEED_BASE, r.TEST_TREES)")
show(f"trainer/evaluator seeds: validation {r.stdout.split()[-2:]}, --test {rt.stdout.split()[-2:]}",
     r.stdout.split()[-2:] == ['9000', 'False'] and rt.stdout.split()[-2:] == ['9100', 'True'])
ref = run(imp % (['--test'],) + "import orange_rl.run_hier_eval_only as v")
show("evaluator --test without --select-from is refused (caps must come from the validation trees)",
     "--test needs --select-from" in (ref.stdout + ref.stderr))
d = tempfile.mkdtemp(); vf = os.path.join(d, 'val.json'); json.dump({'curves': {'nearest': []}}, open(vf, 'w'))
ok = run(imp % (['--test', '--select-from', vf],) +
         "import orange_rl.run_hier_eval_only as v, os; print(os.path.basename(v.RUN_DIR), v.N_TREES, v.META.get('trees'))")
show(f"--test --select-from: own folder, 90 test trees, META trees=test ({ok.stdout.split()[-3:]})",
     ok.stdout.split()[-3:] == ['eval_v6_test', '90', 'test'])
src = open(SRC + 'run_hier_eval_only.py').read()
show("the throughput report and the online leave arm take T* from the validation records when given",
     "select=(sel.get(arm) if sel and rule in ('cap_nominal', 'best_cap') else None)" in src
     and "select=(sel or {}).get('nearest')" in src)
from orange_rl import throughput as tp
val = [dict(all_times=[10.0, 100.0], reach_times=[10.0, 100.0], n_reach=2, ep_time=100.0, dec_t=[0.0, 10.0, 100.0],
            dec_legal=[2, 1, 0], dec_fresh=[2, 1, 0])]
tst = [dict(all_times=[10.0, 20.0], reach_times=[10.0, 20.0], n_reach=2, ep_time=20.0, dec_t=[0.0, 10.0, 20.0],
            dec_legal=[2, 1, 0], dec_fresh=[2, 1, 0])]
a_in, a_out = tp.Arm(tst, 'cap_nominal'), tp.Arm(tst, 'cap_nominal', select=val)
show(f"T* chosen on other records is used as is (in-sample T* {a_in.curve([30.0])[2][0]:.0f} s, from validation "
     f"{a_out.curve([30.0])[2][0]:.0f} s) and the arm is not flagged in-sample",
     a_out.in_sample is False and a_in.in_sample is True and a_out.curve([30.0])[2][0] == tp.best_cap(val, 30.0))

# (4) v4 selection by fruit per hour
import orange_rl.run_fulltree_diagnostic as rfd
show("fruit per hour of an evaluation's per-tree lists (ratio of sums, tau 30 s)",
     np.isclose(rfd.fph_of(dict(cleared_per_episode=[3, 1], ep_times_per_episode=[90.0, 30.0])), 3600 * 4 / 180))
tsrc = open(SRC + 'run_fulltree_diagnostic.py').read()
show("trainer evaluates best AND end-of-training selector, keeps the higher fruit/h (tie -> final) as "
     "<stem>_selected with its meta; the high level loads _selected",
     "if fm['fruit_per_hour'] >= metrics['fruit_per_hour']:" in tsrc and "sel_stem = best_stem + '_selected'" in tsrc
     and "write_meta(sel_stem, env" in tsrc
     and "'_lambda0.0_seed0_selected')" in open(SRC + 'run_hier_experiments.py').read())
rr = run(imp % (['--test'],) + "import orange_rl.run_fulltree_diagnostic as r; print(r.EVAL_SEED_BASE)")
show("LL eval-only --test uses the test trees (RQ1 final)", rr.stdout.split()[-1:] == ['9100'])

# (5) 'dropped'
show(f"sequencer outcomes {H.OUTCOMES}, slots {H.OUTCOME_SLOTS}, caps {H.CAPS}; slots 0-13 unchanged, alive last",
     H.OUTCOMES == ("plan_fail", "contact", "dropped") and H.OUTCOME_SLOTS == {"plan_fail": 9, "contact": 10, "dropped": 14}
     and H.CAPS["dropped"] == H.CAPS["plan_fail"] == 3 and H.HL_FEATURES == 16 and H.HL_DIST_INDEX == 12)
f = object.__new__(FE)
f.N_POSES = 12
f._pose_counts = np.zeros(13); f.step_count, f.max_steps = 0, 99
f._consecutive_skips = f._consecutive_failures = 0
f.oranges = [dict(pos=np.zeros(3), picked=False, resolved=False)]
f.target_idx, f._scene_version = 0, 0
f._advance_after_resolved = lambda: None; f._cluster_cleared = lambda: False; f._spin_once = lambda: None
f._get_observation = lambda: np.zeros(3)
def skip_with(raw_any, live_any, free):
    f.target_idx = 0; f.oranges[0].pop("last_outcome", None); f.LL_FREE_SKIP = free
    f._pose_masks = lambda apply_failed=True: np.array([raw_any if not apply_failed else live_any] * 12 + [True])
    FE.step(f, 12)
    return f.oranges[0]["last_outcome"]
show("pose selector's skip: no pose feasible -> 'blocked'; v4 free skip with a pose available -> 'dropped'; "
     "poses masked by earlier failures -> 'plan_fail'; v3 (restricted skip) -> as before",
     skip_with(False, False, True) == "blocked" and skip_with(True, True, True) == "dropped"
     and skip_with(True, False, True) == "plan_fail" and skip_with(True, True, False) == "plan_fail")
hs = open(SRC + 'cluster_full_tree_hier_env.py').read()
show("the observation writes each last-failure flag to its own slot (dropped -> 14), alive at 15",
     "for name, slot in self.OUTCOME_SLOTS.items():" in hs and "obs[i, 15]  = 1.0" in hs)
rs = open(SRC + 'run_hier_experiments.py').read()
show("evaluation records and the summary count dropped options", '"picked", "plan_fail", "contact", "dropped"' in rs)
print("ALL PASS")
