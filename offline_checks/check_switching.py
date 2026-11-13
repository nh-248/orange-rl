"""Offline check of the adaptive-policy analysis (2026-11-13, user: camera knowledge only; ledger R74):
it finds a real difficulty effect, finds none where there is none, and refuses full-knowledge
records and other environment revisions."""
import sys, os, json, tempfile
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
from orange_rl import switching_analysis as SW
from orange_rl import provenance as pv

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

rng = np.random.default_rng(1)
def rec(picks, t_end, hidden, leaves):
    times = sorted(rng.uniform(5, t_end - 1, picks).tolist())
    n_fruit = 12
    return dict(all_times=times, reach_times=times, n_reach=max(picks, 1), n_spawn=n_fruit, ep_time=float(t_end),
                dec_t=[0.0] + times, dec_legal=[1] * (picks + 1), dec_fresh=[1] * (picks + 1),
                percept=dict(n_fruit=n_fruit, detected_at_start=int(round(n_fruit * (1 - hidden))), leaves=leaves))

def run(effect):
    n = 40
    hidden = np.linspace(0.1, 0.7, n)
    A, B = [], []
    for h in hidden:
        hard = h > 0.4
        lv = int(300 + 400 * h)
        # A is better on easy trees, B on hard ones (effect) -- or both equal (no effect)
        pa, pb = (8, 5) if effect and not hard else ((5, 8) if effect else (6, 6))
        A.append(rec(pa, 100.0, h, lv)); B.append(rec(pb, 100.0, h, lv))
    return {'A': A, 'B': B}

r1 = SW.analyse(run(True), reps=8)
f = r1['features']['detected']
show(f"real difficulty effect: switching by the first-look detection count gains {f['gain_mean']:+.1f} fruit/h "
     f"(95% {f['ci_lo_median']:+.1f} to {f['ci_hi_median']:+.1f}); rule: {r1['pre_set_rule'][:40]}",
     f['ci_lo_median'] > 0 and r1['pre_set_rule'].startswith('WORTH'))
show(f"... and the per-group best policy flips (low {f['groups']['low']['top'][0][0]}, high {f['groups']['high']['top'][0][0]})",
     f['groups']['low']['top'][0][0].split('+')[0] != f['groups']['high']['top'][0][0].split('+')[0])
r0 = SW.analyse(run(False), reps=8)
show(f"no effect: gain {r0['features']['detected']['gain_mean']:+.1f}, interval contains 0; rule: {r0['pre_set_rule'][:45]}",
     r0['features']['detected']['ci_lo_median'] <= 0 and r0['pre_set_rule'].startswith('NOT'))
show("hidden_share is reported as a perfect-estimate bound, not used by the pre-set rule",
     r1['features']['hidden_share']['observable'] is False and 'hidden_share' not in SW.OBSERVABLE)

d = tempfile.mkdtemp()
full = os.path.join(d, 'eval_curves_v6_direct.json')
cv = run(True); [c.pop('percept') for v in cv.values() for c in v]
json.dump({'meta': {'env_revision': pv.current()}, 'curves': cv}, open(full, 'w'))
try:
    SW.load_camera_curves(full); refused = False
except SystemExit as e:
    refused = 'not a camera-knowledge run' in str(e)
show("full-knowledge records are refused (camera knowledge only, user decision)", refused)
cam = os.path.join(d, 'eval_curves_v6_direct_perception.json')
json.dump({'meta': {'env_revision': '6-R59', 'contact_rule': 'severity'}, 'curves': run(True)}, open(cam, 'w'))
try:
    SW.load_camera_curves(cam); refused = False
except SystemExit as e:
    refused = 'made in environment revision 6-R59' in str(e)
show("camera records of another environment revision are refused (R59)", refused)
show("... unless --cross-version (code smoke only)", SW.load_camera_curves(cam, cross_version=True)[1] is not None)
json.dump({'meta': {'env_revision': pv.current(), 'contact_rule': 'severity'}, 'curves': run(True)}, open(cam, 'w'))
show("camera records of this revision are accepted", SW.load_camera_curves(cam)[1] is None)
print("ALL PASS")
