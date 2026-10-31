"""Offline check of DQfD's second phase (2026-10-19, masked_dqn.SequencerDQfD): during
fine-tuning the margin loss is applied to the demonstration samples in each batch (same margin
and weight as pretraining), not to the agent's own data; it keeps the sequencer nearer to
nearest-first than plain fine-tuning; n_demos / demo_masks survive save/load; without demos it
is exactly SequencerDDQN."""
import sys, os, tempfile
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
src = open('/home/eue/agri_ws/src/orange_rl/offline_checks/check_imitation.py').read()
exec(src.split('d = tempfile.mkdtemp()')[0])              # TreeEnv, nearest, show, N/F/G/DI, imports
import numpy as np, torch as th
from orange_rl.masked_dqn import SequencerDQfD, SequencerDDQN, SMDPMaskedReplayBuffer
from orange_rl.imitation import collect_demos, dqfd_pretrain, demos_into_buffer, agreement

d = tempfile.mkdtemp()
demos = collect_demos(TreeEnv(), nearest, range(100, 260), os.path.join(d, 'a.npz'), log=lambda m: None)
test = collect_demos(TreeEnv(), nearest, range(900, 960), os.path.join(d, 't.npz'), log=lambda m: None)
kw = dict(n_slots=N, slot_features=F, alive_index=F - 1, net_arch=[128])
hp = dict(gamma=0.95, policy_kwargs=kw, replay_buffer_class=SMDPMaskedReplayBuffer, buffer_size=5000,
          learning_starts=10, exploration_initial_eps=0.2, exploration_final_eps=0.05, exploration_fraction=0.3,
          learning_rate=1e-3, batch_size=32, train_freq=4, gradient_steps=4, target_update_interval=500)

def make(cls, with_demos=True, seed=0):
    m = cls(SetDQNPolicy, TreeEnv(), seed=seed, **hp)
    return m
base = make(SequencerDDQN)
dqfd_pretrain(base, demos, steps=6000, margin=8.0, log=lambda s: None, subset_rule=(F, DI))
state = {k: v.clone() for k, v in base.policy.state_dict().items()}

def finetuned(cls, steps=1500):
    m = make(cls)
    m.policy.load_state_dict(state); m.q_net_target.load_state_dict(m.q_net.state_dict())
    n = demos_into_buffer(m, demos)
    if cls is SequencerDQfD:
        m.n_demos, m.demo_masks, m.demo_margin, m.demo_lambda = n, demos["mask"].astype(bool), 8.0, 1.0
    m.learn(steps)
    return m
dq = finetuned(SequencerDQfD); plain = finetuned(SequencerDDQN)
a_dq, a_pl = agreement(dq, test), agreement(plain, test)
show(f"after 1,500 decisions of fine-tuning, agreement with nearest-first on unseen trees: "
     f"DQfD {a_dq:.2f} vs plain {a_pl:.2f} (the margin keeps it nearer)", a_dq >= a_pl - 0.02 and a_dq > 0.85)
show("demo margin logged during fine-tuning, with the demo fraction of the batches",
     "train/demo_margin_loss" in dq.logger.name_to_value and dq.logger.name_to_value["train/demo_fraction"] > 0)

# margin only on demo samples: force the sampled indices
m = finetuned(SequencerDQfD, steps=50)
real = np.random.randint
np.random.randint = lambda *a, **k: np.full(k['size'], m.n_demos + 5) if k.get('size') and len(a) == 2 and a[0] == 0 and a[1] == m.replay_buffer.pos else real(*a, **k)
m.train(1, 16); agent_only = m.logger.name_to_value["train/demo_margin_loss"]
np.random.randint = lambda *a, **k: np.arange(k['size']) % m.n_demos if k.get('size') and len(a) == 2 and a[0] == 0 and a[1] == m.replay_buffer.pos else real(*a, **k)
m.demo_margin = 50.0; m.train(1, 16); demo_only = m.logger.name_to_value["train/demo_margin_loss"]
np.random.randint = real
show(f"margin loss is zero on a batch of the agent's own data ({agent_only:.3f}) and positive on demos "
     f"(margin 50: {demo_only:.2f})", agent_only == 0.0 and demo_only > 0.0)

# save / load
p = os.path.join(d, 'dq.zip'); dq.save(p)
l = SequencerDQfD.load(p)
show("n_demos, demo_masks, margin and weight survive save/load (a resumed run keeps DQfD)",
     l.n_demos == dq.n_demos and np.array_equal(l.demo_masks, dq.demo_masks) and l.demo_margin == 8.0 and l.demo_lambda == 1.0)
show("evaluation can load it as a plain SequencerDDQN", SequencerDDQN.load(p).q_net is not None)

# without demos: the training step is SequencerDDQN's own, unchanged
calls = []
orig = SequencerDDQN.train
SequencerDDQN.train = lambda self, g, b=100: (calls.append((g, b)), orig(self, g, b))[1]
x = make(SequencerDQfD, seed=3); x.learn(60)
SequencerDDQN.train = orig
show(f"without demonstrations SequencerDQfD hands every training step to SequencerDDQN.train ({len(calls)} steps)",
     len(calls) > 0 and x.n_demos == 0)
srcT = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_hier_experiments.py').read()
show("trainer: --imitation uses SequencerDQfD for a fresh run AND a resume, with the pretraining margin/weight; "
     "--free-finetune uses plain SequencerDDQN in both and sets no margin",
     srcT.count("Algo = SequencerDQfD if (IMITATION and not FREE_FINETUNE) else SequencerDDQN") == 2
     and "if not FREE_FINETUNE:\n                    # DQfD phase 2" in srcT
     and "model.demo_margin = IMITATION_PRETRAIN['margin']" in srcT)
# --free-finetune as the trainer builds it: pretrained SequencerDDQN, demos in the replay memory
# as ordinary transitions (sampled uniformly with the agent's data), no margin term
show(f"--free-finetune (pretrain + plain DDQN, demos as replay data): agreement {a_pl:.2f} after 1,500 "
     f"decisions, no margin logged, demos still in memory ({plain.replay_buffer.size()} transitions)",
     "train/demo_margin_loss" not in plain.logger.name_to_value
     and plain.replay_buffer.size() == len(demos["act"]) + 1500)
print("\nALL CHECKS PASSED")
