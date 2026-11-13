"""Offline check of the 'slower' leaving rule (2026-11-13, user: "leave when slower than the orchard
rate ... analysing from all angles is good for the study"): the marginal value theorem as a
giving-up time G = m * 3600 / rho, offline (throughput.py) and online (run_hier_experiments)."""
import sys, types
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
from orange_rl import throughput as TP

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

c = dict(all_times=[10.0, 20.0, 60.0], reach_times=[10.0, 20.0, 60.0], n_reach=4, ep_time=80.0,
         dec_t=[0.0, 10.0, 20.0, 40.0, 60.0, 70.0], dec_legal=[3, 3, 2, 2, 1, 1], dec_fresh=[3, 3, 2, 2, 1, 1])
show("G 15 s: no pick between 20 s and the decision at 40 s -> leave at 40 s with 2 picks",
     TP.tree_outcome(c, 'slower', T=15.0) == (2, 40.0, 2))
show("G 45 s: never 45 s without a pick -> stays until done (3 picks, 80 s)",
     TP.tree_outcome(c, 'slower', T=45.0) == (3, 80.0, 3))
c2 = dict(c, dec_legal=[3, 3, 2, 0, 1, 1])
show("never leaves at a decision with nothing selectable (that is 'until done', not a leave)",
     TP.tree_outcome(c2, 'slower', T=15.0)[1] != 40.0)
old = {k: v for k, v in c.items() if not k.startswith('dec_')}
show("records without the decision log (before R51) -> until done", TP.tree_outcome(old, 'slower', T=1.0) == (3, 80.0, 3))

recs = [c, dict(c, all_times=[5.0, 50.0], reach_times=[5.0, 50.0], ep_time=55.0, dec_t=[0.0, 5.0, 30.0, 50.0],
                dec_legal=[2, 2, 1, 1], dec_fresh=[2, 2, 1, 1])]
a = TP.Arm(recs, 'slower')
rho = 3600.0 * 5 / (80 + 55 + 2 * 30)
show(f"rho = the arm's own until-done rate ({rho:.1f} fruit/h at tau 30), G = 3600/rho = {3600 / rho:.1f} s",
     np.isclose(a.giving_up(30.0), 3600 / rho))
a2 = TP.Arm(recs, 'slower_x2')
show("slower_x2: G doubles (tolerant); slower_x0.5 halves it (strict)",
     np.isclose(a2.giving_up(30.0), 2 * 3600 / rho) and np.isclose(TP.Arm(recs, 'slower_x0.5').giving_up(30.0), 0.5 * 3600 / rho))
f, cl, G = a.curve([30.0])
P, S, R = TP.per_tree(recs, 'slower', T=3600 / rho)[:3]
show("curve() = ratio of sums of the per-tree outcomes at that G", np.isclose(f[0], 3600 * P.sum() / (S.sum() + 60)))
show("G follows rho with tau (a longer drive -> lower orchard rate -> longer giving-up time)",
     a.giving_up(120.0) > a.giving_up(0.0))
P2, S2, _ = a.at(30.0)
show("Arm.at gives the same operating point (spread, switching analysis)", np.isclose(3600 * P2.sum() / (S2.sum() + 60), f[0]))
d, lo, hi = TP.paired_bootstrap(a, TP.Arm(recs, 'until_done'), [30.0], n=50)
show("paired bootstrap against until done runs", np.isfinite(d[0]))
show("'slower' is a leaving rule of the report and of the switching analysis", 'slower' in TP.RULES and 'slower' in TP.PARAM_FREE_RULES)

# online
import orange_rl.run_hier_experiments as rhe
class U:
    LEAVE_ACTION, N_MAX_FRUIT = True, 20
    def __init__(self): self._ep_time, self.oranges = 0.0, [dict(picked=False), dict(picked=False), dict(picked=False)]
u = U(); env = types.SimpleNamespace(unwrapped=u)
rhe._legal_fruit = lambda e, m: [i for i, o in enumerate(e.unwrapped.oranges) if not o['picked']]
ch = rhe.with_leave(lambda e, m: 0, 'slower', 15.0)
seq = []
for t, pick in [(0.0, None), (10.0, 0), (20.0, 1), (30.0, None), (36.0, None)]:
    u._ep_time = t
    if pick is not None: u.oranges[pick]['picked'] = True
    seq.append(ch(env, None))
show(f"online: picks at 10 and 20 s, G 15 s -> keeps picking until 30 s, leaves at 36 s ({seq})",
     seq == [0, 0, 0, 0, 20])
u2 = U(); env2 = types.SimpleNamespace(unwrapped=u2); u2._ep_time = 5.0
show("online: a new tree (clock restarts) resets the last pick time", ch(env2, None) == 0)
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py').read()
show("evaluator: the report prints the slower rule's sensitivity (m 0.5-3) paired vs until done, and the "
     "online arm is opt-in (--leave-slower)",
     "out['slower'][f'{arm}:m{m:g}']" in src and "LEAVE_SLOWER = '--leave-slower' in sys.argv" in src)
print("ALL PASS")
