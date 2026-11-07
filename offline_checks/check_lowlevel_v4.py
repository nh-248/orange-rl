"""Offline check of the v4 pose selector's objective (2026-11-05, user decision; ledger R54):
ONE CURRENCY at both levels -- reward 10 * (pick - rho * dt), return per attempt, free skip ("drop
this fruit"), rho learned from the selector's own rate, one selector per cycle design. The
trainer, the replay buffer's re-scoring and the high level's loading are tested; simulator stubbed."""
import sys, os, json, types, pickle, subprocess, tempfile
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
import gymnasium as gym
from orange_rl.cluster_foliage_env import ClusterFoliageEnv
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv
from orange_rl.masked_dqn import SMDPMaskedReplayBuffer, RhoReward
import orange_rl.run_fulltree_diagnostic as rfd

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

SRC = '/home/eue/agri_ws/src/orange_rl/orange_rl/'
RHO = 160.0 / 3600.0

# ── 1. free skip ──
e = object.__new__(ClusterFullTreeEnv)
e.N_POSES, e.use_ik_mask, e.target_idx = 12, False, None
e._get_candidate_pose = lambda k: np.array([0.5, 0.0, 0.3 + 0.01 * k])
e._pose_in_workspace = lambda pose: True
e._corridor_clear = lambda pose, include_fruit=True: True
m_old = e._pose_masks()
e.LL_FREE_SKIP = True
m_new = e._pose_masks()
show("restricted skip (v3): skip legal only when no pose is; free skip (v4): always legal",
     m_old[:12].all() and not m_old[12] and m_new[:12].all() and m_new[12])

# ── 2. attempt end / picked in the primitive step's info ──
real_step, real_dt = ClusterFoliageEnv.step, ClusterFullTreeEnv._primitive_dt
def run_step(effect):
    s = object.__new__(ClusterFullTreeEnv)
    s.oranges = [dict(picked=False), dict(picked=False)]
    s.target_idx, s.SMDP_GAMMA, s.SMDP_T0, s.orange_position, s.N_POSES = 0, 0.95, 10.0, None, 12
    def fake(self, a):
        effect(self)
        return np.zeros(3), 0.0, False, False, {}
    ClusterFoliageEnv.step = fake
    ClusterFullTreeEnv._primitive_dt = lambda self, picked: 7.0
    try:
        return ClusterFullTreeEnv.step(s, 0)[4]
    finally:
        ClusterFoliageEnv.step, ClusterFullTreeEnv._primitive_dt = real_step, real_dt
def pick(s): s.oranges[0]["picked"] = True; s.target_idx = 1
def fail_retry(s): pass                                        # plan failure, same target goes on
def defer_same(s): s.oranges[0]["n_defer"] = 1                  # deferred, re-selected at once
def skip(s): s.target_idx = 1
i_p, i_f, i_d, i_s = run_step(pick), run_step(fail_retry), run_step(defer_same), run_step(skip)
show("info: a pick ends the attempt (picked 1, attempt_end)", i_p["picked"] == 1 and i_p["attempt_end"])
show("info: a failed pose with the same target still on is NOT the end of the attempt",
     i_f["picked"] == 0 and not i_f["attempt_end"])
show("info: a deferral ends the attempt even if the same fruit is re-selected at once (n_defer)",
     i_d["attempt_end"] and run_step(skip)["attempt_end"] and i_s["picked"] == 0)

# ── 3. the AlignedLowLevel wrapper ──
class Fake(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (3,), np.float32)
    action_space = gym.spaces.Discrete(13)
    def __init__(self, topology, script):
        self.TOPOLOGY, self.script, self.k, self.escapes = topology, script, 0, []
    target_idx, orange_position, N_POSES = None, None, 12
    def _escape_to_park(self, stat="escape"):
        self.escapes.append(stat); return 4.0
    def _get_observation(self):
        return np.zeros(3, np.float32)
    def _pose_masks(self):
        return np.ones(13, bool)
    def reset(self, seed=None, options=None):
        return np.zeros(3, np.float32), {}
    def step(self, a):
        dt, picked, end, term = self.script[self.k]; self.k += 1
        return np.zeros(3, np.float32), -99.0, term, False, dict(dt=dt, picked=picked, attempt_end=end)
# a tree: fail (same attempt), pick, then a dropped fruit, then the tree ends after a pick
script = [(2.0, 0, False, False), (10.0, 1, True, False), (0.5, 0, True, False), (12.0, 1, True, True)]
w = rfd.AlignedLowLevel(Fake("basket", list(script)))
w.reset()
out = [w.step(0) for _ in script]
r = [o[1] for o in out]; disc = [o[4]["discount"] for o in out]
show("reward = 10 * (picked - rho * dt), rho = RHO0 160 /h at the start (env reward ignored)",
     np.allclose(r, [10 * (p - RHO * d) for d, p, _, _ in script]))
show("discount 0 at the primitive that ends the attempt, 1 inside it (return per attempt)",
     disc == [1.0, 0.0, 0.0, 0.0])
show("the env is set to the free skip", w.env.unwrapped.LL_FREE_SKIP is True)
w2 = rfd.AlignedLowLevel(Fake("direct", list(script)))
w2.reset()
o2 = [w2.step(0) for _ in script]
show("fruit to fruit: an attempt ending WITHOUT a pick escapes to park (+4 s, charged); the tree "
     "ends with the arm stowed (end_stow)",
     w2.env.escapes == ["escape", "end_stow"] and o2[2][4]["dt"] == 4.5 and o2[3][4]["dt"] == 16.0
     and np.isclose(o2[2][1], 10 * (0 - RHO * 4.5)))
# audit 2026-11-07: after the escape the observation / next mask must be the ones AT PARK
fk = Fake("direct", [(2.0, 0, True, False)])
fk.target_idx, fk.orange_position, fk.N_POSES = 1, np.zeros(3), 12
fk._get_observation = lambda: np.full(3, float(len(fk.escapes)), np.float32)      # changes after a move
fk._pose_masks = lambda: np.array([len(fk.escapes) > 0] * 13)
wf = rfd.AlignedLowLevel(fk); wf.reset()
o_f, _, _, _, i_f2 = wf.step(0)
show("fruit to fruit: after the escape to park the returned observation and next pose mask are "
     "recomputed at park (not the pre-move ones)", fk.escapes == ["escape"] and o_f[0] == 1.0 and i_f2["action_mask"].all())
w3 = rfd.AlignedLowLevel(Fake("basket", []))
for k in range(rfd.RHO_MIN_TREES + 5):                         # trees of 2 picks in 50 s
    w3.env.script, w3.env.k = [(25.0, 1, True, False), (25.0, 1, True, True)], 0
    w3.reset(); w3.step(0); w3.step(0)
exp = 3600 * 2 / (50 + rfd.NOMINAL_TAU)
show(f"rho is learned: rolling fruit per hour of the last trees = 3600*2/(50+{rfd.NOMINAL_TAU:.0f}) = {exp:.1f} "
     f"(got {w3.rho_per_h:.1f}); before {rfd.RHO_MIN_TREES} trees it stays at RHO0",
     np.isclose(w3.rho_per_h, exp))
w4 = rfd.AlignedLowLevel(Fake("basket", []))
for k in range(rfd.RHO_MIN_TREES - 1):
    w4.env.script, w4.env.k = [(25.0, 1, True, True)], 0
    w4.reset(); w4.step(0)
show("... still RHO0 after fewer trees", np.isclose(w4.rho_per_h, rfd.RHO0_FRUIT_PER_H))
w3.frozen = True; before = w3.rho_per_h
w3.env.script, w3.env.k = [(1000.0, 0, True, True)], 0; w3.reset(); w3.step(0)
show("frozen (evaluation): rho does not move", w3.rho_per_h == before)

# ── 4. replay buffer re-scores at the current rho; RhoReward is picklable ──
rb = SMDPMaskedReplayBuffer(10, gym.spaces.Box(-1, 1, (3,), np.float32), gym.spaces.Discrete(13), device="cpu")
for p, d in ((1, 10.0), (0, 2.0), (1, 30.0)):
    rb.add(np.zeros((1, 3)), np.zeros((1, 3)), np.array([[0]]), np.array([-99.0]), np.array([False]),
           [dict(picked=p, dt=d, discount=1.0, action_mask=np.ones(13, bool))])
idx = np.array([0, 1, 2])
show("without reward_fn the stored rewards are used (high level, v3)",
     np.allclose(rb._get_samples(idx).rewards.numpy().ravel(), -99.0))
rb.reward_fn = RhoReward(RHO)
got = rb._get_samples(idx).rewards.numpy().ravel()
show("with reward_fn every sampled transition is re-scored at the CURRENT rho",
     np.allclose(got, [10 * (1 - RHO * 10), 10 * (0 - RHO * 2), 10 * (1 - RHO * 30)], atol=1e-5))
rb.reward_fn.rho = 2 * RHO
show("... and follows rho as it is learned", np.allclose(rb._get_samples(idx).rewards.numpy().ravel()[0],
                                                          10 * (1 - 2 * RHO * 10), atol=1e-5))
rb2 = pickle.loads(pickle.dumps(rb))
show("the buffer (with its RhoReward) survives the checkpoint pickle", np.isclose(rb2.reward_fn.rho, 2 * RHO))
# resume: the wrapper adopts the buffer's last rho
w5 = rfd.AlignedLowLevel(Fake("basket", []))
mon = types.SimpleNamespace(env=w5)
rfd.link_rho(types.SimpleNamespace(replay_buffer=rb2), mon)
show("resume: the wrapper takes over the saved rho (link_rho)", np.isclose(w5.reward_fn.rho, 2 * RHO))
rb3 = SMDPMaskedReplayBuffer(10, gym.spaces.Box(-1, 1, (3,), np.float32), gym.spaces.Discrete(13), device="cpu")
rfd.link_rho(types.SimpleNamespace(replay_buffer=rb3), mon)
show("fresh: the buffer gets the wrapper's RhoReward", rb3.reward_fn is w5.reward_fn)

# ── 5. RQ1 baseline: a random feasible POSE, not the free skip ──
act = rfd.random_policy(0)
m = np.ones(13, bool)
picks = [act(None, m) for _ in range(500)]
show("random baseline draws poses only while a pose is legal (skip only when none is)",
     12 not in picks and act(None, np.eye(13, dtype=bool)[12]) == 12)

# ── 6. names, meta and the high level's loading ──
def consts(*argv):
    code = ("import sys; sys.argv=['x']+%r; sys.path.insert(0,'/home/eue/agri_ws/src/orange_rl'); "
            "import orange_rl.run_fulltree_diagnostic as r; print(r.MODEL_PREFIX, r.LEGACY, r.DIRECT)") % (list(argv),)
    return subprocess.run([sys.executable, '-c', code], capture_output=True, text=True).stdout.split()[-3:]
show("trainer names: lowlevel_v4 (basket), lowlevel_v4d (--direct), lowlevel_v3 (--legacy)",
     consts()[0] == 'lowlevel_v4' and consts('--direct')[0] == 'lowlevel_v4d' and consts('--legacy')[0] == 'lowlevel_v3')
d = tempfile.mkdtemp(); stem = os.path.join(d, 'lowlevel_v4_lambda0.0_seed0')
fake_mon = types.SimpleNamespace(env=w3, unwrapped=types.SimpleNamespace(ENV_VERSION=6))
meta = rfd.write_meta(stem, fake_mon)
show(f"meta written next to the model: objective, free skip, topology, learned rho ({meta['rho_fruit_per_h']:.1f})",
     json.load(open(stem + '_meta.json'))['free_skip'] is True and meta['objective'] == 'average_reward'
     and meta['topology'] == 'basket' and meta['env_version'] == 6)
def hl(*argv):
    code = ("import sys, os; sys.argv=['x']+%r; sys.path.insert(0,'/home/eue/agri_ws/src/orange_rl'); "
            "import orange_rl.run_hier_experiments as r; print(os.path.basename(r.LOW_LEVEL_CKPT)); "
            "print(r.low_level_meta(%r))") % (list(argv), stem)
    return subprocess.run([sys.executable, '-c', code], capture_output=True, text=True).stdout.strip().splitlines()[-2:]
h0, hd = hl(), hl('--direct')
show(f"high level loads lowlevel_v4 (basket) / lowlevel_v4d (direct) by default ({h0[0]}, {hd[0]})",
     h0[0] == 'lowlevel_v4_lambda0.0_seed0_selected' and hd[0] == 'lowlevel_v4d_lambda0.0_seed0_selected'
     and "'free_skip': True" in h0[1])
src = open(SRC + 'run_hier_experiments.py').read()
show("make_env runs the selector as trained (free skip from its meta) and refuses the other "
     "condition's selector unless --cross-topology",
     "env.LL_FREE_SKIP = bool(meta.get('free_skip', False))" in src and "was trained for" in src)
tsrc = open(SRC + 'run_fulltree_diagnostic.py').read()
show("LL evaluation reads the census of the CURRENT env version and counts picks from the env's flags",
     "census_cache_eval_v{getattr(u, \"ENV_VERSION\", 5)}.json" in tsrc and 'info.get("picked", reward >= 9.0)' in tsrc
     and "census_cache_eval_v5.json')" not in tsrc)
print("ALL PASS")
