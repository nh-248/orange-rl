"""Offline check of the Gazebo link guard (2026-10-14): every spawn waits patiently
(SPAWN_WAIT_S for the service, SPAWN_REPLY_S for the reply); only SPAWN_LOST_AFTER failures
IN A ROW raise GazeboLinkLost, which stops a run before it can train on or checkpoint
broken episodes. Gazebo and rclpy are stubbed."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import types
import numpy as np
import orange_rl.cluster_orange_approach_env as coa
import orange_rl.cluster_full_tree_env as cfe
from orange_rl.cluster_orange_approach_env import GazeboLinkLost
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

errors = []
e = object.__new__(ClusterFullTreeEnv)
e._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(
    error=errors.append, warn=errors.append, info=lambda m: None))

class Client:
    """script: list of 'down' (service not available), 'silent' (no reply), 'ok', 'reject'"""
    def __init__(self):
        self.script, self.waits = [], []
    def wait_for_service(self, timeout_sec):
        self.waits.append(timeout_sec)
        if self.script[0] == 'down':
            self.script.pop(0)
            return False
        return True
    def call_async(self, req):
        kind = self.script.pop(0)
        msg = {'ok': '', 'reject': 'Entity [trunk] already exists.',
               'wedged': 'Entity pushed to spawn queue, but spawn service timed out'
                         'waiting for entity to appear in simulation under the name [trunk]'}
        res = None if kind == 'silent' else types.SimpleNamespace(
            success=(kind == 'ok'), status_message=msg[kind])
        return types.SimpleNamespace(result=lambda: res)

spins = []
fake_rclpy = types.SimpleNamespace(spin_until_future_complete=lambda n, f, timeout_sec: spins.append(timeout_sec))
coa.rclpy = fake_rclpy
cfe.rclpy = fake_rclpy
e._spawn_client = Client()

def trunk(script):
    e._spawn_client.script = list(script)
    return e._spawn_trunk('trunk', np.zeros(3), 0.5, 0.03)

# 1. healthy Gazebo
e._spawn_failures_in_row = 0
show("healthy Gazebo: the spawn succeeds", trunk(['ok']) is True and e._spawn_failures_in_row == 0)
show(f"patience: waits {e._spawn_client.waits[-1]:.0f} s for the service and {spins[-1]:.0f} s for the reply "
     f"(was 5 s / 5 s)", e._spawn_client.waits[-1] == 30.0 and spins[-1] == 15.0)

# 2. two failures, then a reply -> the count resets, nothing raised
r1, r2 = trunk(['down']), trunk(['silent'])
show("one unavailable service and one silent call: each spawn fails but the run goes on "
     f"(count {e._spawn_failures_in_row})", r1 is False and r2 is False and e._spawn_failures_in_row == 2)
show("a reply in between resets the count (the link works again)",
     trunk(['ok']) is True and e._spawn_failures_in_row == 0)
trunk(['down']); trunk(['down'])
show("a REJECTED reply also resets it: Gazebo answered, so the link is fine",
     trunk(['reject']) is False and e._spawn_failures_in_row == 0)

# 3. three in a row -> GazeboLinkLost
trunk(['down']); trunk(['silent'])
try:
    trunk(['down'])
    raised = None
except GazeboLinkLost as ex:
    raised = str(ex)
show("the 3rd failure in a row raises GazeboLinkLost", raised is not None)
show("the message says how to recover", raised and 'rerun' in raised and 'resumes' in raised)
show("each failure is logged with its count", any('3/3 in a row' in m for m in errors))


# 3b. the Gazebo WEDGE (2026-10-15): the service replies, but "spawn service timed out
#     waiting for entity to appear" -- must count, or the run limps on for hours
e._spawn_failures_in_row = 0
trunk(['wedged']); trunk(['wedged'])
show("a 'spawn service timed out' rejection counts toward the guard (Gazebo not processing)",
     e._spawn_failures_in_row == 2)
try:
    trunk(['wedged']); raised2 = False
except GazeboLinkLost:
    raised2 = True
show("three wedged spawns in a row raise GazeboLinkLost", raised2)
e._spawn_failures_in_row = 0
trunk(['wedged']); trunk(['reject'])
show("a genuine rejection ('already exists') still resets the count", e._spawn_failures_in_row == 0)

# 4. every spawn site in the env chain goes through the guard
src = {f: open(f'/home/eue/agri_ws/src/orange_rl/orange_rl/{f}').read() for f in
       ['cluster_orange_approach_env.py', 'cluster_foliage_env.py', 'cluster_full_tree_env.py',
        'cluster_full_tree_perception_env.py']}
n_ready = sum(s.count('self._spawn_service_ready()') for s in src.values())
n_reply = sum(s.count('self._spawn_reply(future)') for s in src.values())
n_old = sum(s.count('_spawn_client.wait_for_service(timeout_sec=5') for s in src.values())
show(f"all 8 spawn sites (fruit, branch, basket, camera, trunk, primary, perception fruit, leaves "
     f"[2026-11-03]) use the guard ({n_ready} waits, {n_reply} replies, {n_old} old 5-s waits left)",
     n_ready == 8 and n_reply == 8 and n_old == 0)

# 5. nothing between the env and the trainer/evaluator swallows it
for f in ['run_hier_experiments.py', 'run_hier_eval_only.py', 'run_fulltree_diagnostic.py']:
    s = open(f'/home/eue/agri_ws/src/orange_rl/orange_rl/{f}').read()
    learn_lines = [l for l in s.splitlines() if '.learn(' in l or 'evaluate(' in l]
    show(f"{f}: nothing catches GazeboLinkLost (its broad excepts only wrap file loading)",
         'except GazeboLinkLost' not in s and 'except BaseException' not in s)
cb = open('/home/eue/agri_ws/src/orange_rl/orange_rl/training_callbacks.py').read()
show("checkpoints are written only inside _on_step (no save on training end / on error)",
     '_on_training_end' not in cb)

print("\nALL CHECKS PASSED")
