"""Offline check of the low-level pose-usage log (2026-10-23, user request): per-tree pose deltas
in the hierarchical evaluation, their totals in aggregate(), the per-arm CSV rows (shares, sides,
heights, success), the training logger's ll_pose/* shares and JSON totals, and the low-level
evaluation's pose fields."""
import json
import os
import sys
import tempfile
import types

sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
sys.argv = [sys.argv[0]]
import numpy as np


def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond


import orange_rl.run_hier_experiments as rh


class FakeTreeEnv:
    """Minimal stand-in for the hierarchical env: each option on fruit i makes two low-level
    decisions, pose 3 (fails) then pose 7 (picks), as the env's cumulative counters record."""
    N_POSES = 12

    def __init__(self):
        self.unwrapped = self
        self._pose_counts = np.zeros(13, dtype=np.int64)
        self._pose_success = np.zeros(13, dtype=np.int64)
        self.spawn_stats = {}

    def reset(self, seed=None):
        self.oranges = [dict(picked=False, reachable_from_home=True, is_front=True) for _ in range(3)]
        self._pick_log, self._ep_time = [], 0.0
        return np.zeros(4), {}

    def action_masks(self):
        return np.array([not o["picked"] for o in self.oranges])

    def step(self, a):
        self._pose_counts[3] += 1
        self._pose_counts[7] += 1
        self._pose_success[7] += 1
        self.oranges[a]["picked"] = True
        self._ep_time += 30.0
        self._pick_log.append((self._ep_time, a))
        done = all(o["picked"] for o in self.oranges)
        return np.zeros(4), 10.0, done, False, {"tau": 2, "outcome": "picked"}


env = FakeTreeEnv()
env._pose_counts[0] = 5                              # counts from before the evaluation
res = rh.evaluate(env, 2, lambda e, o, m: int(np.argmax(m)))
c0, c1 = res["curves"]
show("each tree records only ITS OWN pose decisions (delta of the cumulative counters)",
     c0["poses"]["chosen"][3] == 3 and c0["poses"]["chosen"][7] == 3 and c0["poses"]["chosen"][0] == 0
     and c1["poses"]["chosen"] == c0["poses"]["chosen"])
show("picks per pose recorded (3 picks with pose 7, none with pose 3)",
     c0["poses"]["picked"][7] == 3 and c0["poses"]["picked"][3] == 0)
show(f"aggregate() sums the trees: pose_chosen[3] = {res['pose_chosen'][3]}, pose_picked[7] = {res['pose_picked'][7]}",
     res["pose_chosen"][3] == 6 and res["pose_picked"][7] == 6 and len(res["pose_chosen"]) == 13)
old = rh.aggregate([{k: v for k, v in c0.items() if k != "poses"}])
show("records without pose data (before 2026-10-23) aggregate to None, nothing breaks",
     old["pose_chosen"] is None and old["pose_picked"] is None)

import orange_rl.run_hier_eval_only as ev
rows = ev.pose_usage_rows({"nearest": res["curves"], "old_arm": [{k: v for k, v in c0.items() if k != "poses"}]})
r = rows[0]
show("CSV rows only for arms with pose data", len(rows) == 1 and r["arm"] == "nearest")
show(f"shares of all decisions: p3 {r['share_p3']}%, p7 {r['share_p7']}%, skip {r['share_skip']}% (sum 100)",
     r["share_p3"] == 50.0 and r["share_p7"] == 50.0 and r["share_skip"] == 0.0
     and abs(sum(r[f"share_{n}"] for n in ev.POSE_NAMES) - 100.0) < 0.5)
show(f"grouped by side (p3 = -y robot side, p7 = -y robot side) and height (p3 level, p7 above)",
     r["side_-y (robot)"] == 100.0 and r["height_level"] == 50.0 and r["height_above"] == 50.0)
show("success per pose: p7 100%, p3 0%, unused poses blank",
     r["success_p7"] == 100.0 and r["success_p3"] == 0.0 and r["success_p0"] == "")

from orange_rl.training_callbacks import SequencerLogger
tmp = tempfile.mkdtemp()
log = os.path.join(tmp, "pose_usage_test.json")
rec = {}
fake_logger = types.SimpleNamespace(record_mean=lambda k, v: rec.setdefault(k, []).append(v))
cb = SequencerLogger(pose_log=log)
u = FakeTreeEnv()
venv = types.SimpleNamespace(num_envs=1, envs=[types.SimpleNamespace(unwrapped=u)])
cb.model = types.SimpleNamespace(logger=fake_logger, get_env=lambda: venv)
cb._on_training_start()
u._pose_counts[1] += 3; u._pose_counts[12] += 1; u._pose_success[1] += 2
cb.locals = {"infos": [{"outcome": "picked", "n_reach": 2, "reach_picked": 2}], "dones": [True]}
cb._on_step()
show(f"training: ll_pose/share_* per episode (p1 {rec['ll_pose/share_p1'][0]:.0f}%, skip {rec['ll_pose/share_skip'][0]:.0f}%)",
     rec["ll_pose/share_p1"][0] == 75.0 and rec["ll_pose/share_skip"][0] == 25.0)
d = json.load(open(log))
show("training: running totals written to the pose_usage JSON", d["chosen"][1] == 3 and d["picked"][1] == 2
     and d["chosen"][12] == 1)
cb2 = SequencerLogger(pose_log=log)
cb2.model, cb2.locals = cb.model, cb.locals
cb2._on_training_start()
u._pose_counts[1] += 1
cb2._on_step()
show("training: env/* health per episode logged (retreats, recoveries, failed carries)",
     "env/recovery_retrace" in rec and "env/retreat_ok" in rec)
show("training: totals continue after a resume (3 + 1 decisions with pose 1)",
     json.load(open(log))["chosen"][1] == 4)

src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_fulltree_diagnostic.py').read()
show("low-level evaluation resets the counters and returns pose_chosen / pose_picked",
     "u.reset_pose_counts()" in src and "pose_chosen=[int(v) for v in getattr(u, \"_pose_counts\", [])]" in src)
print("\nALL CHECKS PASSED")
