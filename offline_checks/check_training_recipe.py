"""Offline check of the high-level training recipe (2026-11-05, user decisions; ledger R55):
replay ratio 4, target sync every 100 decisions, 5,000 decisions by default, a replay memory that
keeps the demonstrations for a 10,000-decision run, kept end checkpoints and --extend, the
per-episode log and the pre-set extend rule (extend_check.py). Also: the training loggers count
picks from the env's flag (v4 reward), backward compatible."""
import sys, os, tempfile, types
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
import orange_rl.run_hier_experiments as rh
from orange_rl import extend_check as ec
from orange_rl.training_callbacks import HarvestTimeLogger, SequencerLogger

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

H = rh.HYPERPARAMS
show(f"replay ratio 4: {H['gradient_steps']} gradient steps every {H['train_freq']} decision(s)",
     H['gradient_steps'] / H['train_freq'] == 4 and H['train_freq'] == 1)
show(f"target network synced every {H['target_update_interval']} decisions (50 syncs in 5,000)",
     H['target_update_interval'] == 100)
show(f"default length {rh.TOTAL_TIMESTEPS} decisions; replay memory {H['buffer_size']} holds ~1,000 demos "
     f"+ a 10,000-decision extension (demos never evicted)", rh.TOTAL_TIMESTEPS == 5000 and H['buffer_size'] >= 11_000)
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_hier_experiments.py').read()
main = src.split('def main():')[1]
show("a finished seed KEEPS its end checkpoint + buffer (+ best-reward sidecar); --extend resumes it",
     "model.save_replay_buffer(buf_file)" in main and "for p in (ckpt_file, buf_file,               # seed done" not in main
     and "if seed in done and not EXTEND:" in main and "--extend: no kept end checkpoint" in main)
show("each finished run records how many decisions it trained", "'decisions': int(model.num_timesteps)" in main)

# HarvestTimeLogger: picks from the env's flag, old envs unchanged
def run_logger(cb, infos_rewards):
    rec = {}
    env1 = types.SimpleNamespace(num_envs=1, envs=[])
    cb.model = types.SimpleNamespace(logger=types.SimpleNamespace(
        record_mean=lambda k, v: rec.setdefault(k, []).append(v), record=lambda *a, **k: None),
        num_timesteps=0, get_env=lambda: env1)
    cb._on_training_start()
    for info, r, d in infos_rewards:
        cb.locals = dict(infos=[info], rewards=[r], dones=[d])
        cb._on_step()
    return rec
rec = run_logger(HarvestTimeLogger(), [({"dt": 10, "picked": 1}, 5.6, False), ({"dt": 5, "picked": 0}, -2.2, True)])
show("low-level logger: a v4 pick (reward 5.6 < 9) is counted from info['picked']", rec["harvest/picks_per_ep"] == [1])
rec = run_logger(HarvestTimeLogger(), [({"dt": 10}, 10.0, False), ({"dt": 5}, -0.1, True)])
show("... and an env without the flag is counted as before (reward >= 9)", rec["harvest/picks_per_ep"] == [1])

# SequencerLogger writes one row per episode
d = tempfile.mkdtemp(); path = os.path.join(d, "ep.csv")
sl = SequencerLogger(episode_csv=path)
env1 = types.SimpleNamespace(num_envs=1, envs=[])
sl.model = types.SimpleNamespace(num_timesteps=0, logger=types.SimpleNamespace(
    record_mean=lambda k, v: None, record=lambda *a, **k: None), get_env=lambda: env1)
sl._on_training_start()
steps = [({"outcome": "picked"}, False), ({"outcome": "plan_fail"}, False), ({"outcome": "leave", "ep_time": 40.0}, True)]
for k, (info, dn) in enumerate(steps, 1):
    sl.model.num_timesteps = k
    sl.locals = dict(infos=[info], dones=[dn])
    sl._on_step()
rows = open(path).read().splitlines()
show(f"per-episode log: header + one row per episode ({rows[1]})", rows[0].startswith("decision,picks") and rows[1] == "3,1,40.00,1,2")

# the extend rule
def write(path, per_window):
    with open(path, "w") as fh:
        fh.write("decision,picks,ep_time_s,left,options\n")
        d, rng = 0, np.random.default_rng(1)
        for k, mean in enumerate(per_window):
            while d < 1000 * (k + 1):
                d += 20
                fh.write(f"{d},{rng.poisson(mean)},{60 + rng.normal(0, 5):.1f},0,20\n")
p_up = os.path.join(d0 := tempfile.mkdtemp(), "up.csv"); write(p_up, [3, 3, 3, 4, 5])
p_flat = os.path.join(d0, "flat.csv"); write(p_flat, [4, 4, 4, 4, 4])
r_up, r_flat = ec.decide(ec.load(p_up)), ec.decide(ec.load(p_flat))
show(f"extend rule: still rising (5 vs 4 picks per tree in the last two 1,000-decision windows) -> "
     f"{r_up['decision']} (P {r_up['p_rising']:.2f})", r_up["decision"] == "EXTEND")
show(f"... flat -> {r_flat['decision']} (P {r_flat['p_rising']:.2f})", r_flat["decision"] == "STOP")
# a resume replays episodes since the checkpoint: counted once
p_res = os.path.join(d0, "res.csv")
with open(p_res, "w") as fh:
    fh.write("decision,picks,ep_time_s,left,options\n")
    for dd in (20, 40, 60, 80):
        fh.write(f"{dd},1,60,0,20\n")
    for dd in (60, 80, 100):                     # resumed from a checkpoint at 40
        fh.write(f"{dd},2,60,0,20\n")
rows = ec.load(p_res)
show(f"episodes replayed after a resume are counted once (decisions {[r[0] for r in rows]})",
     [r[0] for r in rows] == [20, 40, 60, 80, 100] and [r[1] for r in rows][2:] == [2, 2, 2])
print("ALL PASS")
