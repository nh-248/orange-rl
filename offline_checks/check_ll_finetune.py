#!/usr/bin/env python3
"""check_ll_finetune.py -- R95 (user, 2026-11-17: "agree with option 1, lets fine-tune"): the rho check's
fine-tune of the fruit-to-fruit pose selector. run_fulltree_diagnostic.py --finetune-from PATH --rho-fixed X:
own names (<prefix>_ft), 1,000 primitives, rho FIXED at X through training (never re-estimated), the
trained weights as the start, exploration kept at the final epsilon, meta records the source and the
fixed rho; without the flags nothing changes. Real trainer code; the Gazebo env is replaced by a stub.
ORANGE_RL_SRC overrides the source tree (used to test the patch before it is applied)."""
import os, sys, json, subprocess, tempfile
SRC = os.environ.get('ORANGE_RL_SRC', '/home/eue/agri_ws/src/orange_rl')
SEL = '/home/eue/agri_ws/experiment_results/env6-R88/lowlevel_v4d_lambda0.0_seed0_selected.zip'
ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


def probe(args, code):
    """Import the trainer with these argv in a fresh interpreter; run `code`; return (rc, stdout)."""
    prog = (f"import sys; sys.path.insert(0, {SRC!r}); sys.argv = ['run_fulltree_diagnostic.py'] + {args!r}\n"
            f"import orange_rl.run_fulltree_diagnostic as M\n{code}")
    r = subprocess.run([sys.executable, '-c', prog], capture_output=True, text=True,
                       env=dict(os.environ, TF_CPP_MIN_LOG_LEVEL='3'))
    return r.returncode, r.stdout + r.stderr


FT = ['--direct', '--seeds', '0', '--finetune-from', SEL, '--rho-fixed', '207.3']
rc, out = probe(FT, "print('CFG', M.MODEL_PREFIX, M.TOTAL_TIMESTEPS, M.SAVE_FREQ, M.CSV_NAME, M.FT_META)")
line = [l for l in out.splitlines() if l.startswith('CFG')]
show(f"fine-tune config: prefix lowlevel_v4d_ft, 1000 steps, own results file ({line[0][4:] if line else out[-300:]})",
     rc == 0 and line and 'lowlevel_v4d_ft 1000 250 results_lowlevel_v4d_ft.csv' in line[0]
     and "'rho_fixed_fruit_per_h': 207.3" in line[0] and 'lowlevel_v4d_lambda0.0_seed0_selected.zip' in line[0])

rc, out = probe(['--direct', '--seeds', '0'], "print('CFG', M.MODEL_PREFIX, M.TOTAL_TIMESTEPS, M.SAVE_FREQ, M.FINETUNE, M.FT_META)")
line = [l for l in out.splitlines() if l.startswith('CFG')]
show("without the flags: unchanged (lowlevel_v4d, 5000 steps, save every 500, no fine-tune meta)",
     rc == 0 and line and line[0].strip() == 'CFG lowlevel_v4d 5000 500 False {}')

rc, out = probe(['--direct', '--finetune-from', SEL], "")
show("--finetune-from without --rho-fixed is refused", rc != 0 and 'go together' in out)
rc, out = probe(['--direct', '--rho-fixed', '207.3'], "")
show("--rho-fixed without --finetune-from is refused", rc != 0 and 'go together' in out)
rc, out = probe(['--smoke'] + FT, "")
show("not with --smoke", rc != 0 and 'not with --legacy or --smoke' in out)

STUB = r'''
import numpy as np, gymnasium as gym, json, tempfile, os, torch
class Stub(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (2,)); action_space = gym.spaces.Discrete(2)
    TOPOLOGY = 'basket'; ENV_VERSION = 6; ENV_REVISION = '6-R88'
    def reset(self, seed=None, options=None): self.k = 0; return np.zeros(2, np.float32), {}
    def step(self, a):
        self.k += 1
        return np.zeros(2, np.float32), 0.0, self.k % 3 == 0, False, dict(picked=1, dt=5.0, attempt_end=True)
def run_trees(a, n=15):
    for _ in range(n):
        a.reset(); done = False
        while not done:
            _, r, t, tr, info = a.step(0); done = t or tr
    return r, info
a = M.aligned_wrapper(Stub())
r, info = run_trees(a)
print('RHO', round(a.rho_per_h, 6), a.frozen, round(r, 6), len(a.trees))
d = tempfile.mkdtemp(); m = M.write_meta(os.path.join(d, 'x'), a)
print('META', json.dumps({k: m.get(k) for k in ('rho_fruit_per_h', 'finetuned_from', 'rho_fixed_fruit_per_h', 'finetune_steps')}))
'''
rc, out = probe(FT, STUB)
line = [l for l in out.splitlines() if l.startswith('RHO')]
exp_r = round(10 * (1 - 207.3 / 3600 * 5.0), 6)
show(f"fine-tune: rho stays at 207.3 over 15 training trees (the stub's own rate would be 240/h), reward 10*(1-rho*dt) = {exp_r} ({line[0] if line else out[-300:]})",
     rc == 0 and line and line[0].split()[1:] == ['207.3', 'True', str(exp_r), '15'])
line = [l for l in out.splitlines() if l.startswith('META')]
meta = json.loads(line[0][5:]) if line else {}
show(f"meta: rho 207.3, source and fixed rho recorded ({meta})",
     abs((meta.get('rho_fruit_per_h') or 0) - 207.3) < 1e-9 and meta.get('finetuned_from') == os.path.basename(SEL)
     and meta.get('rho_fixed_fruit_per_h') == 207.3 and meta.get('finetune_steps') == 1000)

rc, out = probe(['--direct', '--seeds', '0'], STUB)
line = [l for l in out.splitlines() if l.startswith('RHO')]
show(f"normal training: rho is still learned from the trees (160 -> the stub's 3 picks per 15 s + 30 s = 240/h) ({line[0] if line else out[-300:]})",
     rc == 0 and line and abs(float(line[0].split()[1]) - 240.0) < 1e-6 and line[0].split()[2] == 'False')

LOAD = r'''
import torch
from orange_rl.masked_dqn import MaskedDQN
m = MaskedDQN.load(M.FINETUNE_FROM, device='cpu')
w0 = {k: v.clone() for k, v in m.policy.state_dict().items()}
eps = M.prepare_finetune(m)
same = all(torch.equal(w0[k], v) for k, v in m.policy.state_dict().items())
print('LOAD', eps, m.exploration_schedule(1.0), m.exploration_schedule(0.0), same, m.learning_starts,
      type(m.replay_buffer).__name__ if m.replay_buffer is not None else m.replay_buffer_class.__name__)
'''
rc, out = probe(FT, LOAD)
line = [l for l in out.splitlines() if l.startswith('LOAD')]
show(f"the selected v4d selector loads; weights untouched; exploration 0.05 from the first step (a fresh schedule would start at 1.0) ({line[0] if line else out[-400:]})",
     rc == 0 and line and line[0].split()[1:4] == ['0.05', '0.05', '0.05'] and line[0].split()[4] == 'True'
     and line[0].split()[6] == 'SMDPMaskedReplayBuffer')

src = open(os.path.join(SRC, 'orange_rl', 'run_fulltree_diagnostic.py')).read()
show("trainer: provenance check on the source selector's meta before loading it",
     "src_meta = FINETUNE_FROM[:-4] + '_meta.json'" in src and src.index('src_meta =') < src.index('MaskedDQN.load(FINETUNE_FROM'))

print("\nALL PASS" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
