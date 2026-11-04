"""Offline check of the evaluation health monitor (2026-10-18): per-tree env counters are
recorded with each tree, logged to CSV and TensorBoard, and anything that looks like an
infrastructure failure raises an ALERT; MoveIt's own log is counted per arm; everything goes
to the run's own folder."""
import sys, os, json, tempfile, types, csv, glob
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
import orange_rl.run_hier_experiments as rh
import orange_rl.run_hier_eval_only as ev

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

show(f"this evaluation has its own folder ({os.path.basename(ev.RUN_DIR)}) holding its results",
     os.path.basename(ev.RUN_DIR) == f"eval_v{ev.EVAL_VERSION}" and os.path.dirname(ev.PARTIAL) == ev.RUN_DIR)

# 1. evaluate() records per-tree health deltas and calls the hook
class U:
    def __init__(self):
        self.spawn_stats = {"reject_no_reach": 5, "deposit_ok": 10}
        self.tree_fallback = False
    def action_masks(self):
        return np.array([self.k > 0])
class Env:
    def __init__(self): self.unwrapped = U()
    def reset(self, seed=None):
        u = self.unwrapped; u.k = 2; u.spawn_stats["reject_no_reach"] += 1
        u.oranges = [dict(pos=np.zeros(3), picked=False, reachable_from_home=True, is_front=True) for _ in range(2)]
        u._pick_log, u._ep_time = [], 0.0
        return np.zeros(3), {}
    def step(self, a):
        u = self.unwrapped; u.k -= 1; u._ep_time += 50.0
        if u.k == 1:
            u.spawn_stats["plan_fail_code_-4"] = u.spawn_stats.get("plan_fail_code_-4", 0) + 1
            return np.zeros(3), 0, False, False, {"outcome": "plan_fail", "tau": 1}
        u.oranges[0]["picked"] = True; u._pick_log.append((u._ep_time, 0)); u.spawn_stats["deposit_ok"] += 1
        return np.zeros(3), 10, True, False, {"outcome": "picked", "tau": 1}
seen = []
rh.EVAL_TREE_HOOK = seen.append
r = rh.evaluate(Env(), 2, lambda e, o, m: 0)
h = r["curves"][0]["health"]
show(f"each tree carries what the env counted during it: {h}",
     h.get("plan_fail_code_-4") == 1 and h.get("reject_no_reach") == 1 and h.get("deposit_ok") == 1
     and h["tree_fallback"] == 0 and "wall_s" in h and len(seen) == 2)
show("counters are per tree (deltas), not running totals", r["curves"][1]["health"].get("plan_fail_code_-4") == 1)
rh.EVAL_TREE_HOOK = None

# 2. Health: CSV, TensorBoard, alerts
d = tempfile.mkdtemp()
counts = iter([dict(file="mg.log", executions=100, rejections=0, start_in_collision=0),     # __init__
               dict(file="mg.log", executions=100, rejections=0, start_in_collision=0),     # start_arm
               dict(file="mg.log", executions=300, rejections=1, start_in_collision=0),     # end_arm ok
               dict(file="mg.log", executions=300, rejections=1, start_in_collision=0),     # start_arm
               dict(file="mg.log", executions=400, rejections=9, start_in_collision=2)])    # end_arm bad
ev.Health._moveit_counts = staticmethod(lambda: next(counts))
H = ev.Health(d)
def rec(seed, health, plan_fail=0, options=5, n_reach=4, times=(50.0, 120.0, 300.0)):
    return dict(seed=seed, n_reach=n_reach, reach_times=list(times), all_times=list(times),
                options=options, outcomes={"picked": options - plan_fail, "plan_fail": plan_fail, "contact": 0},
                health=dict(health, wall_s=60.0))
ev.TIME_BUDGET_S = 243.0   # env-v6 has no calibrated budget yet (column = nan then); test the column with a set budget
H.start_arm("nearest")
H.tree(rec(9000, {"deposit_ok": 3}))
H.tree(rec(9001, {"plan_fail_code_-4": 2, "plan_fail_code_-2": 1, "exec_start_rejected": 3}, plan_fail=1))
H.tree(rec(9002, {"exec_start_retry_gave_up": 1, "deposit_failed": 2}, plan_fail=3, options=5))
H.tree(rec(9003, {"tree_fallback": 1}))
H.end_arm()
H.start_arm("final0")
H.tree(rec(9000, {}))
H.end_arm()
rows = list(csv.DictReader(open(H.csv)))
show(f"per-tree CSV: {len(rows)} rows; tree 9000 cleared {rows[0]['clear_budget']} within the budget",
     len(rows) == 5 and rows[0]["clear_budget"] == "0.5" and rows[1]["failed_plans"] == "3")
al = open(H.alerts).read().splitlines()
show(f"alerts raised for the bad trees only ({len(al)}): 3 failed plans; unresolved rejection + "
     f"failed carries + 60% failed options; fallback; MoveIt start-in-collision",
     len(al) == 4 and "9001" in al[0] and "not resolved" in al[1] and "failed carries" in al[1]
     and "60% of options" in al[1] and "FALLBACK" in al[2] and "start states" in al[3] and "final0" in al[3])
arm = list(csv.DictReader(open(H.arm_csv)))
show(f"MoveIt log counted per arm: {[(a['arm'], a['start_rejections'], a['start_in_collision']) for a in arm]}",
     arm[0]["executions"] == "200" and arm[0]["start_rejections"] == "1" and arm[1]["start_in_collision"] == "2")
show("TensorBoard event file written in the run folder", len(glob.glob(os.path.join(d, "tb", "events.*"))) == 1)

# 3. main wires the hook (static)
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py').read()
show("main() installs the hook and arms are bracketed by start_arm/end_arm",
     "_rh.EVAL_TREE_HOOK = HEALTH.tree" in src and "HEALTH.start_arm(name)" in src and "HEALTH.end_arm()" in src)
print("\nALL CHECKS PASSED")
