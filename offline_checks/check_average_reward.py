"""Offline check of the AVERAGE-REWARD objective and the LEAVE action (2026-11-05, user decision;
ledger R51). Primary metric = orchard throughput (fruit per hour); the high level gets a "leave
this tree" action, reward PICK_REWARD * (picks - RHO * dt), no discount. Rules never leave; their
leaving variants are read off their records (throughput.py). Simulator stubbed."""
import sys, types
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
import torch as th
import gymnasium as gym
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv as H
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as PEnv
from orange_rl.set_policy import SetDQNPolicy, SetQNetwork
from orange_rl.masked_dqn import SequencerDDQN
from orange_rl import imitation as im
from orange_rl import throughput as tp
import orange_rl.run_hier_experiments as rh

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

N, F, G = H.N_MAX_FRUIT, H.HL_FEATURES, H.GLOBAL_FEATURES
RHO = 100.0 / 3600.0                                   # 100 fruit per hour, in fruit per second

# ── 1. defaults ──
show("default objective is average reward, with the LEAVE action", H.OBJECTIVE == "average_reward"
     and H.LEAVE_ACTION is True and H.RHO is None)


def env(topology="basket", fruit=(True, False, True), rho=RHO, objective="average_reward"):
    e = object.__new__(H)
    e.TOPOLOGY, e.TIME_BUDGET, e.OBJECTIVE, e.RHO = topology, None, objective, rho
    e._left_tree, e._hl_steps, e._ep_time, e._pick_log = False, 0, 100.0, []
    e.oranges = [dict(picked=False, resolved=False, reachable_from_home=True) for _ in fruit]
    e._fm = np.zeros(N, bool); e._fm[:len(fruit)] = fruit
    e.fruit_mask = lambda: np.zeros(N, bool) if e._left_tree else e._fm.copy()
    e._get_observation = lambda: np.zeros(N * F + G, np.float32)
    e.stats, e.moves = {}, []
    def esc(stat="escape"):
        if e.TOPOLOGY != "direct":
            return 0.0
        e.moves.append(stat); return 3.0               # plan + trajectory of the stow move
    e._escape_to_park = esc
    return e


# ── 2. the mask ──
e = env()
m = e.action_masks()
show(f"mask = fruit slots + LEAVE (length {len(m)} = N_MAX_FRUIT + 1); LEAVE legal while a fruit is",
     len(m) == N + 1 and m[N] and np.array_equal(m[:N], e._fm))
e2 = env(fruit=(False, False))
show("nothing selectable -> LEAVE not legal either (so 'nothing legal' still ends the episode)",
     not e2.action_masks().any())

# ── 3. LEAVE, basket: decision time only, terminal, no discount ──
e = env("basket")
obs, r, term, trunc, info = e.step(N)
show(f"basket LEAVE: outcome leave, terminated, dt = T_DECISION {H.T_DECISION} s, no stow move",
     info["outcome"] == "leave" and term and not trunc and np.isclose(info["dt"], H.T_DECISION) and not e.moves)
show(f"reward = -PICK_REWARD * RHO * dt = {-10 * RHO * H.T_DECISION:.4f} (got {r:.4f}); discount 1",
     np.isclose(r, -10 * RHO * H.T_DECISION) and info["discount"] == 1.0)
show("after LEAVE nothing is selectable (mask all False, next-state mask in info too)",
     not e.action_masks().any() and not info["action_mask"].any() and np.isclose(e._ep_time, 100.5))

# ── 4. LEAVE, fruit to fruit: the arm is stowed at park first ──
e = env("direct")
obs, r, term, trunc, info = e.step(N)
show("direct LEAVE: the stow move to park is made (counted as leave_*, not escape_*) and charged",
     e.moves == ["leave"] and np.isclose(info["dt"], H.T_DECISION + 3.0)
     and np.isclose(r, -10 * RHO * (H.T_DECISION + 3.0)) and np.isclose(e._option_escape_dt, 3.0))

# ── 5. LEAVE when not legal -> the usual illegal no-op ──
e = env(fruit=(False,))
obs, r, term, trunc, info = e.step(N)
show("LEAVE with nothing selectable -> 'illegal' no-op (penalty -0.1 minus the decision's time cost)",
     info["outcome"] == "illegal" and np.isclose(r, -0.1 - 10 * RHO * H.T_DECISION))

# ── 6. option reward and discount ──
e = env()
show("average reward: option reward = 10 * picks - 10 * RHO * dt, discount 1",
     np.isclose(e._option_reward(1, 36.0), 10 - 10 * RHO * 36.0) and np.isclose(e._option_reward(0, 36.0), -10 * RHO * 36.0)
     and e._transition_discount(36.0) == 1.0)
e = env(rho=None)
show("RHO None (rule evaluations): no time cost, picks only", e._option_reward(1, 36.0) == 10.0 and e._time_cost(50) == 0.0)
e = env(objective="discounted")
show("discounted ablation: 10 * picks * gamma^(dt/T0), discount gamma^(dt/T0), LEAVE pays 0",
     np.isclose(e._option_reward(1, 36.0), 10 * 0.95 ** 3.6) and np.isclose(e._transition_discount(36.0), 0.95 ** 3.6)
     and e._time_cost(36.0) == 0.0)
import inspect
src = inspect.getsource(H.step)
show("the option's reward uses _option_reward (after the escape time is added to dt)",
     "reward = self._option_reward(picked_after - picked_before, dt)" in src
     and src.index("dt += escape_dt") < src.index("reward = self._option_reward("))

# ── 7. perception env: LEAVE ends the tree without another look; the final look is charged ──
PARK = np.array(PEnv.DEPOSIT_JOINTS, float)
def penv():
    p = object.__new__(PEnv)
    p.TOPOLOGY, p.TIME_BUDGET, p.OBJECTIVE, p.RHO = "direct", None, "average_reward", RHO
    p._deposit_joints, p._joint_positions = PARK.copy(), PARK + 0.8
    p.oranges = [dict(picked=True, unknown=False, resolved=True, reachable_from_home=True),
                 dict(picked=False, unknown=True, resolved=False, reachable_from_home=True)]
    p.percept = dict(detected=1, contacts=0, carry_contacts=0, misses=0)
    p.spawn_stats, p._ep_time, p._option_escape_dt, p._left_tree = {}, 100.0, 0.0, False
    p._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(warn=lambda m: None))
    p.looks = []
    def move(q, vel=1.0):
        p._joint_positions = np.asarray(q, float).copy(); return True, 0.5, 1.0
    p._move_to_joints = move
    p._observe = lambda: (p.looks.append(1), False)[1]
    p._update_planning_scene = lambda: None
    p._get_observation = lambda: np.zeros(4, np.float32)
    p.fruit_mask = lambda: np.zeros(N, bool)
    return p
real_step = H.step
try:
    H.step = lambda self, a: (np.zeros(4), -0.01, True, False, dict(outcome="leave", dt=0.5, ep_time=100.5))
    p = penv(); obs, r, term, trunc, info = p.step(N)
    show("perception LEAVE: no post-option look, no final look, still terminated",
         not p.looks and info["final_look"] is False and term and "known" in info)
    H.step = lambda self, a: (np.zeros(4), 9.0, False, False, dict(outcome="picked", dt=20.0, ep_time=120.0))
    p = penv(); obs, r, term, trunc, info = p.step(0)
    move_s = 0.5 + 1.0 * PEnv.DEPOSIT_VEL / PEnv.REAL_VEL_SCALE
    show(f"final look from park under average reward: its {move_s:.1f} s are charged in the reward "
         f"(9 - 10*RHO*{move_s:.1f}) and the discount stays 1",
         info["final_look"] and np.isclose(r, 9.0 - 10 * RHO * move_s) and info["discount"] == 1.0
         and np.isclose(info["dt"], 20.0 + move_s))
finally:
    H.step = real_step

# ── 8. the network: Q(leave) from the pooled context ──
def qnet(n_actions):
    obs_space = gym.spaces.Box(-np.inf, np.inf, (N * F + G,), np.float32)
    pol = SetDQNPolicy(obs_space, gym.spaces.Discrete(n_actions), lambda _: 1e-3,
                       n_slots=N, slot_features=F, alive_index=F - 1, net_arch=[32])
    return pol.q_net
th.manual_seed(0)
q1 = qnet(N + 1)
x = th.zeros(2, N * F + G)
sl = x[:, :N * F].view(2, N, F); sl[:, :5, :F - 1] = th.rand(2, 5, F - 1); sl[:, :5, F - 1] = 1.0
x[:, N * F:] = th.rand(2, G)
out = q1(x)
perm = th.randperm(N)
xp = x.clone(); xp[:, :N * F] = x[:, :N * F].view(2, N, F)[:, perm].reshape(2, -1)
outp = q1(xp)
show(f"N+1 actions -> Q has {out.shape[1]} columns, the last = leave", out.shape == (2, N + 1) and q1.has_leave)
show("permuting the fruit slots permutes their Q-values and leaves Q(leave) unchanged",
     th.allclose(outp[:, :N], out[:, perm], atol=1e-5) and th.allclose(outp[:, N], out[:, N], atol=1e-5))
q0 = qnet(N)
show("N actions (models before R51) -> unchanged network, no leave head",
     q0(x).shape == (2, N) and not q0.has_leave and not hasattr(q0, "leave_head"))

# ── 9. exploration: LEAVE on 5% of exploratory moves, never when illegal ──
class FakeEnv:
    def __init__(self, m): self.m = m
    def action_masks(self): return self.m
m = np.zeros(N + 1, bool); m[[0, 3, 7, N]] = True
fake = types.SimpleNamespace(env=FakeEnv(m), num_timesteps=0, exploration_rate=1.0,
                             q_net=types.SimpleNamespace(has_leave=True), LEAVE_EXPLORE_SHARE=0.05)
np.random.seed(0)
acts = np.array([SequencerDDQN._sample_action(fake, 100)[0][0] for _ in range(20000)])
share = (acts == N).mean()
show(f"exploratory LEAVE share {100 * share:.1f}% (set 5%); fruit uniform among the legal ones",
     abs(share - 0.05) < 0.006 and set(acts.tolist()) <= {0, 3, 7, N})
fake.env = FakeEnv(np.zeros(N + 1, bool) | np.eye(N + 1, dtype=bool)[0])
show("LEAVE never explored when it is not legal",
     all(SequencerDDQN._sample_action(fake, 100)[0][0] == 0 for _ in range(500)))

# ── 10. imitation ──
rng = np.random.default_rng(0)
nd = 50
obs = np.zeros((nd, N * F + G), np.float32)
sl = obs[:, :N * F].reshape(nd, N, F); sl[:, :6, F - 1] = 1.0; sl[:, :6, H.HL_DIST_INDEX] = rng.uniform(0.1, 1, (nd, 6))
obs[:, :N * F] = sl.reshape(nd, -1)
mask = np.zeros((nd, N + 1), bool); mask[:, :6] = True; mask[:, N] = True
demos = dict(obs=obs, mask=mask)
model = types.SimpleNamespace(q_net=q1, device="cpu")
ao, am, al = im.subset_rule_batch(model, demos, np.arange(nd), rng, F, H.HL_DIST_INDEX)
show("augmented ranking examples rank FRUIT only: LEAVE masked out, labels are fruit slots",
     not am[:, N].any() and bool((al < N).all()))
d = dict(act=np.zeros(3, int), rew=np.zeros(3, np.float32), disc=np.full(3, 0.9, np.float32),
         dt=np.array([30.0, 20.0, 0.5]), picked=np.array([1, 0, 0]))
d2 = im.recompute_rewards(d, RHO, 10.0)
show("demo rewards recomputed for any rho from the stored dt and picks; discount 1",
     np.allclose(d2["rew"], 10 * (np.array([1, 0, 0]) - RHO * np.array([30.0, 20.0, 0.5])))
     and (d2["disc"] == 1).all() and (d["disc"] == 0.9).all())
show("demonstrations record dt and picked", "dt" in im.DEMO_KEYS and "picked" in im.DEMO_KEYS)

# ── 11. rules never leave; the demonstrator's no_fresh rule does ──
u = types.SimpleNamespace(N_MAX_FRUIT=N, LEAVE_ACTION=True,
                          oranges=[dict(pos=np.array([0.5, 0, 0.3]) * (k + 1), n_fail={}) for k in range(3)],
                          _get_tool0_position=lambda: np.zeros(3), _nearest_woody_dist=lambda p: 0.1)
re = types.SimpleNamespace(unwrapped=u)
m = np.zeros(N + 1, bool); m[[1, 2, N]] = True
show("nearest-first ignores the LEAVE entry and picks a fruit", rh._nearest_first(re, m) == 1)
show("rules on the full mask choose fruit only (lam1.0, random)",
     rh._lambda_heuristic(re, m, 1.0) in (1, 2) and rh._random_order(re, m, np.random.default_rng(0)) in (1, 2))
show("no_fresh demonstrator: nearest while a never-failed fruit is selectable", rh._nearest_leave_no_fresh(re, m) == 1)
u.oranges[1]["n_fail"] = {"plan_fail": 1}; u.oranges[2]["n_fail"] = {"contact": 1}
show("... and LEAVE once every selectable fruit has failed before", rh._nearest_leave_no_fresh(re, m) == N)

# ── 12. throughput metric ──
c1 = dict(all_times=[20.0, 50.0, 90.0], reach_times=[20.0, 50.0, 90.0], n_reach=4, ep_time=150.0,
          dec_t=[0.0, 20.0, 50.0, 90.0, 120.0], dec_legal=[3, 2, 2, 1, 1], dec_fresh=[3, 2, 1, 0, 0])
c2 = dict(all_times=[30.0], reach_times=[30.0], n_reach=1, ep_time=40.0,
          dec_t=[0.0], dec_legal=[1], dec_fresh=[1])
cv = [c1, c2]
show("until_done: 3600 * 4 picks / (150 + 40 + 2*30) s at tau 30", np.isclose(tp.fph(cv, "until_done", 30), 3600 * 4 / 250))
show("oracle: leave at the last pick (90, 30 s)", np.isclose(tp.fph(cv, "oracle", 30), 3600 * 4 / (90 + 30 + 60)))
show("no_fresh: tree 1 leaves at 90 s (first decision with no never-failed fruit), 3 picks",
     tp.tree_outcome(c1, "no_fresh")[:2] == (3, 90.0))
show("cap 60 s: picks by 60 s, time min(60, end)", np.isclose(tp.fph(cv, "cap", 0, 60.0), 3600 * 3 / (60 + 40)))
brute = max(np.arange(0, 151, 0.5), key=lambda T: tp.fph(cv, "cap", 30, T))
show(f"best_cap T* = {tp.best_cap(cv, 30)} s matches a brute-force grid ({brute} s)",
     np.isclose(tp.fph(cv, "cap", 30, tp.best_cap(cv, 30)), tp.fph(cv, "cap", 30, brute)))
show("clearance per reachable at the operating point (cap 60 s: 2/4 and 1/1)",
     np.isclose(tp.clearance(cv, "cap", 60.0), (0.5 + 1.0) / 2))
d0, lo, hi = tp.paired_bootstrap(cv, "until_done", cv, "until_done", 30, n=200)
show("paired bootstrap of a policy against itself = 0 (0 to 0)", d0 == 0 and lo == 0 and hi == 0)
show("records without the decision log are detected (no_fresh then skipped)",
     tp.has_decisions(cv) and not tp.has_decisions([dict(c2, dec_t=None) if False else {k: v for k, v in c2.items() if k != "dec_t"}]))

# ── 13. evaluate() writes the decision log and whether the policy left ──
class U2:
    N_MAX_FRUIT = 2
    def __init__(self): self.spawn_stats = {}; self.tree_fallback = False
    def action_masks(self):
        f = np.array([not o["picked"] for o in self.oranges]) & (not self.left)
        return np.append(f, f.any())
class Env2:
    def __init__(self): self.unwrapped = U2()
    def reset(self, seed=None):
        u = self.unwrapped; u.left = False
        u.oranges = [dict(pos=np.zeros(3), picked=False, reachable_from_home=True, is_front=True) for _ in range(2)]
        u._pick_log, u._ep_time = [], 0.0
        return np.zeros(3), {}
    def step(self, a):
        u = self.unwrapped
        if a == 2:
            u.left = True; u._ep_time += 0.5
            return np.zeros(3), 0, True, False, {"outcome": "leave", "tau": 1}
        u._ep_time += 30.0; u.oranges[a]["picked"] = True; u._pick_log.append((u._ep_time, a))
        return np.zeros(3), 10, False, False, {"outcome": "picked", "tau": 1}
r = rh.evaluate(Env2(), 1, lambda e, o, m: 0 if m[0] else 2)
c = r["curves"][0]
show(f"evaluate(): decision log {c['dec_t']} / {c['dec_legal']} / {c['dec_fresh']}, left = {c['left']}",
     c["dec_t"] == [0.0, 30.0] and c["dec_legal"] == [2, 1] and c["dec_fresh"] == [2, 1] and c["left"] == 1
     and len(c["all_times"]) == 1 and np.isclose(c["ep_time"], 30.5))
show(f"aggregate(): fruit per hour as run at tau {tp.NOMINAL_TAU:.0f} s = {r['fph_as_run']:.1f}, left 100%",
     np.isclose(r["fph_as_run"], 3600 * 1 / (30.5 + tp.NOMINAL_TAU)) and r["left_frac"] == 1.0)
print("ALL PASS")
