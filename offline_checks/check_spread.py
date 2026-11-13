"""Offline check of the per-tree standard deviations (2026-11-13, user: "do we have data on standard
deviation of our results? if not, is it not best to add them?"): throughput.spread / paired_sd,
the evaluator report, and the pose-level CSV (fruit/h + its per-tree SD beside clearance)."""
import sys, os, json, tempfile
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
from orange_rl import throughput as TP

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

def rec(picks, t_end, n_reach):
    times = list(np.linspace(t_end / (picks + 1), t_end * picks / (picks + 1), picks)) if picks else []
    return dict(all_times=times, reach_times=times, n_reach=n_reach, ep_time=float(t_end),
                dec_t=[0.0] + times, dec_legal=[1] * (picks + 1), dec_fresh=[1] * (picks + 1))

A = [rec(4, 90.0, 5), rec(6, 120.0, 6), rec(2, 60.0, 4)]
B = [rec(3, 100.0, 5), rec(6, 100.0, 6), rec(2, 90.0, 4)]
a, b = TP.Arm(A, 'until_done'), TP.Arm(B, 'until_done')
rate_a = np.array([3600 * 4 / 120, 3600 * 6 / 150, 3600 * 2 / 90])
rate_b = np.array([3600 * 3 / 130, 3600 * 6 / 130, 3600 * 2 / 120])
sp = TP.spread(a, 30.0)
show(f"per-tree fruit/h mean ± SD (ddof 1) = {sp['fph_tree_mean']:.1f} ± {sp['fph_tree_sd']:.1f}, as by hand",
     np.isclose(sp['fph_tree_mean'], rate_a.mean()) and np.isclose(sp['fph_tree_sd'], rate_a.std(ddof=1)))
show(f"per-tree reachable clearance mean ± SD = {sp['clearance_mean']:.3f} ± {sp['clearance_sd']:.3f}",
     np.isclose(sp['clearance_mean'], np.mean([0.8, 1.0, 0.5])) and np.isclose(sp['clearance_sd'], np.std([0.8, 1.0, 0.5], ddof=1)))
show("the headline stays the ratio of sums (differs from the per-tree mean)",
     np.isclose(a.curve([30.0])[0][0], 3600 * 12 / 360) and not np.isclose(a.curve([30.0])[0][0], sp['fph_tree_mean']))
show(f"paired SD of the per-tree difference = {TP.paired_sd(a, b, 30.0):.2f}",
     np.isclose(TP.paired_sd(a, b, 30.0), (rate_a - rate_b).std(ddof=1)))
c = TP.Arm(A, 'cap_nominal')
P, S, R = c.at(30.0)
show("cap_nominal: the spread is taken at the arm's own operating point (the chosen cap)",
     np.isclose(TP.tree_rates(P, S, 30.0).sum(), (3600 * P / (S + 30)).sum())
     and np.isclose(3600 * P.sum() / (S + 30).sum(), c.curve([30.0])[0][0]))

src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py').read()
show("evaluator report prints and saves the spread of every arm and the paired SD vs nearest-first",
     "out['spread'][f'{arm}:{rule}'] = sp" in src and "out['sweeps'][name]['paired_sd_at_nominal'] = psd" in src)

import orange_rl.run_fulltree_diagnostic as rfd
m = dict(cleared_per_episode=[4, 6, 2], ep_times_per_episode=[90.0, 120.0, 60.0])
show(f"pose level: per-tree fruit/h SD {rfd.fph_tree_sd(m):.1f}", np.isclose(rfd.fph_tree_sd(m), rate_a.std(ddof=1)))
rfd.OUT_DIR = tempfile.mkdtemp()
rfd.save([dict(m, model='x', mean_episode_reachable_clearance=0.8)])
row = open(os.path.join(rfd.OUT_DIR, rfd.CSV_NAME)).read().splitlines()
hdr = row[0].split(',')
show("pose-level CSV carries fruit_per_hour and sd_tree_fruit_per_hour beside the clearance columns",
     'fruit_per_hour' in hdr and 'sd_tree_fruit_per_hour' in hdr and 'mean_episode_reachable_clearance' in hdr
     and json.load(open(os.path.join(rfd.OUT_DIR, rfd.JSON_NAME)))[0]['sd_tree_fruit_per_hour'] > 0)
print("ALL PASS")
