"""Offline check of the imitation start (2026-10-18, orange_rl/imitation.py): demonstrations
are recorded as full transitions, DQfD-style pretraining makes the sequencer pick nearest-first
with calibrated values, the demos sit in the replay memory with their SMDP discounts and next
masks, and the trainer's switches/names are right. Stubbed env, no Gazebo."""
import sys, os, json, subprocess, tempfile
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
import torch as th
import gymnasium as gym
from orange_rl.imitation import collect_demos, load_demos, dqfd_pretrain, demos_into_buffer, agreement
from orange_rl.set_policy import SetDQNPolicy
from orange_rl.masked_dqn import SequencerDDQN, SMDPMaskedReplayBuffer
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv as H

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

N, F, G, DI = H.N_MAX_FRUIT, H.HL_FEATURES, H.GLOBAL_FEATURES, H.HL_DIST_INDEX

class TreeEnv(gym.Env):
    """Fruit with a distance feature; picking the nearest gives more discounted reward
    (shorter option) -- so nearest-first is a sensible expert here too."""
    observation_space = gym.spaces.Box(-np.inf, np.inf, (N * F + G,), np.float32)
    action_space = gym.spaces.Discrete(N)
    def reset(self, seed=None, options=None):
        self.rng = np.random.default_rng(seed)
        k = int(self.rng.integers(3, 9))
        self.slots = np.zeros((N, F), np.float32)
        self.slots[:k, :F - 1] = self.rng.uniform(0, 1, (k, F - 1))
        self.slots[:k, DI] = self.rng.uniform(0.2, 1.0, k)
        self.slots[:k, F - 1] = 1.0
        self.t = 0
        return self._obs(), {}
    def _obs(self):
        return np.concatenate([self.slots.reshape(-1), np.zeros(G)]).astype(np.float32)
    def action_masks(self):
        return self.slots[:, F - 1] > 0.5
    @property
    def unwrapped(self):
        return self
    def step(self, a):
        d = float(self.slots[a, DI]); self.slots[a] = 0.0; self.t += 1
        dt = 10 + 40 * d
        term = not self.action_masks().any()
        trunc = (not term) and self.t >= 5
        return self._obs(), 10.0 * 0.95 ** (dt / 10), term, trunc, \
            {"discount": 0.95 ** (dt / 10), "action_mask": self.action_masks().copy()}

def nearest(env, mask):
    d = env.slots[:, DI].copy(); d[~mask] = np.inf
    return int(np.argmin(d))

d = tempfile.mkdtemp(); path = os.path.join(d, "demos.npz")
env = TreeEnv()
demos = collect_demos(env, nearest, range(100, 255), path, log=lambda m: None)   # ~ the real 100-tree size
n = len(demos["act"])
show(f"recorded {n} decisions on 155 trees, every field present", n > 500 and all(k in demos for k in
     ("obs", "act", "rew", "next_obs", "terminated", "truncated", "disc", "mask", "next_mask", "seed")))
ok = all(demos["act"][i] == np.argmin(np.where(demos["mask"][i], demos["obs"][i][:N * F].reshape(N, F)[:, DI], np.inf))
         for i in range(n))
show("every recorded action is nearest-first among the legal fruit of that state", ok)
show("episode ends recorded: some terminated (tree cleared), some truncated (budget)",
     demos["terminated"].any() and demos["truncated"].any())
demos2 = collect_demos(env, nearest, range(100, 260), path, log=lambda m: None)
show("an interrupted collection resumes: only the 5 new trees are added",
     len(set(demos2["seed"].tolist())) == 160 and len(demos2["act"]) > n)
demos = demos2

kw = dict(n_slots=N, slot_features=F, alive_index=F - 1, net_arch=[128])
model = SequencerDDQN(SetDQNPolicy, TreeEnv(), gamma=0.95, seed=0, policy_kwargs=kw,
                      replay_buffer_class=SMDPMaskedReplayBuffer, learning_starts=10, buffer_size=5000)
st = dqfd_pretrain(model, demos, steps=6000, margin=8.0, log=lambda m: None, subset_rule=(F, DI))   # as in the trainer
show(f"pretraining: agreement with nearest-first {st['agreement_before']:.2f} -> {st['agreement_after']:.2f}",
     st["agreement_before"] < 0.6 and st["agreement_after"] > 0.95)
# calibrated values: Q of the expert action ~ its return target (TD loss small vs reward scale 10)
# calibrated values: Q(s, expert action) vs the actual discounted return of the demonstration
# from that state (episodes that ended by clearing the tree, so the return is complete)
G_ret, Qe, ep = [], [], []
seeds = demos["seed"]
for s_ in np.unique(seeds):
    idx = np.where(seeds == s_)[0]
    if not demos["terminated"][idx[-1]]:
        continue
    g = 0.0
    for i in idx[::-1]:
        g = demos["rew"][i] + demos["disc"][i] * g * (0.0 if demos["terminated"][i] else 1.0)
        G_ret.append(g); ep.append(i)
with th.no_grad():
    q = model.q_net(th.as_tensor(demos["obs"][ep], dtype=th.float32))
    Qe = q.gather(1, th.as_tensor(demos["act"][ep]).long().view(-1, 1)).view(-1).numpy()
G_ret = np.array(G_ret); corr = np.corrcoef(G_ret, Qe)[0, 1]; rel = np.mean(np.abs(Qe - G_ret)) / np.mean(G_ret)
show(f"values calibrated, not just the ranking: Q(s, expert) vs actual return on {len(G_ret)} states: "
     f"correlation {corr:.2f}, mean error {100 * rel:.0f}% of the mean return", corr > 0.8 and rel < 0.25)
show("target net synced to the pretrained net",
     all(th.equal(a, b) for a, b in zip(model.q_net.state_dict().values(), model.q_net_target.state_dict().values())))
fresh = load_demos(path)
fresh_test = {k: v for k, v in fresh.items()}
show(f"generalises to new trees: agreement on 40 unseen trees "
     f"{agreement(model, collect_demos(TreeEnv(), nearest, range(900, 940), os.path.join(d, 't.npz'), log=lambda m: None)):.2f}",
     agreement(model, load_demos(os.path.join(d, 't.npz'))) > 0.9)   # 0.88 with ~200 demos, 0.95 with ~730

k = demos_into_buffer(model, demos)
rb = model.replay_buffer
i = int(np.where(demos["truncated"])[0][0])
show(f"{k} demos in the replay memory with their SMDP discounts and next masks",
     rb.size() == k and np.allclose(rb.discounts[:k, 0], demos["disc"]) and
     np.array_equal(rb.next_masks[:k, 0], demos["next_mask"]))
show("a budget truncation is stored as a timeout (bootstraps), a cleared tree as terminal",
     rb.timeouts[i, 0] == 1 and rb.dones[int(np.where(demos["terminated"])[0][0]), 0] == 1)
model.learn(200)
show("fine-tuning runs on top (demos stay: memory not full)", model.num_timesteps == 200 and rb.size() == k + 200)

# trainer switches (separate processes: the trainer reads sys.argv at import)
def names(args):
    code = ("import sys; sys.argv=['x']+%r; import orange_rl.run_hier_experiments as r; "
            "print(r.MODEL_PREFIX, r.CSV_NAME, r.TOTAL_TIMESTEPS, r.IMITATION, r.COLLECT_DEMOS, "
            "r.IMITATION_PRETRAIN['margin'], r.DEMO_FILE.split('/')[-1])" % (args,))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": "/home/eue/agri_ws/src/orange_rl:" + os.environ.get("PYTHONPATH", "")}).stdout.split()
    return out[-7:]
a = names(['--imitation', '--steps', '2000'])
show(f"--imitation --steps 2000 -> {a[0]}, {a[1]}, {a[2]} decisions, margin {a[5]}, demos {a[6]}",
     a[:3] == ['hier_v8i', 'results_hier_v8i.csv', '2000'] and a[5] == '8.0' and a[6] == 'demos_nearest_v8.npz')
b = names([])
show(f"default (from scratch, fixed env) -> {b[0]}; --prior -> {names(['--prior'])[0]}",
     b[0] == 'hier_v8' and names(['--prior'])[0] == 'hier_v8r')
c = names(['--collect-demos', '100'])
show("--collect-demos 100 parsed", c[4] == '100')
# perception names carry 't' since the Q17 touch-discovery rule (2026-11-04); --old-contact-rule
# keeps the old names (hier_v8ip / demos_nearest_v8p.npz, made under the old rule)
d = names(['--perception', '--imitation'])
show(f"--perception --imitation -> {d[0]}, demos {d[6]} (own file: the full-knowledge one is never resumed)",
     d[0] == 'hier_v8ipt' and d[6] == 'demos_nearest_v8pt.npz')
e = names(['--perception', '--imitation', '--free-finetune'])
show(f"--perception --imitation --free-finetune -> {e[0]}, demos {e[6]} (new prefix: never resumes v8ip)",
     e[0] == 'hier_v8ifpt' and e[6] == 'demos_nearest_v8pt.npz' and names(['--imitation', '--free-finetune'])[0] == 'hier_v8if')
f = names(['--perception', '--imitation', '--old-contact-rule'])
show(f"--perception --imitation --old-contact-rule -> {f[0]}, demos {f[6]} (the old rule's own files)",
     f[0] == 'hier_v8ip' and f[6] == 'demos_nearest_v8p.npz')
show("--free-finetune without --imitation is refused", names(['--free-finetune']) == [])
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_hier_experiments.py').read()
fresh_branch = src.split("print(f'===== TRAIN seed={seed} (fresh) =====')")[1]
show("pretraining happens only for a FRESH model (a resumed checkpoint already contains it), "
     "and the pretrained model is saved as snapshot step 0",
     "dqfd_pretrain" in fresh_branch and "dqfd_pretrain" not in src.split("print(f'===== TRAIN seed={seed} (fresh) =====')")[0]
     and "_step0.zip" in fresh_branch)
print("\nALL CHECKS PASSED")
