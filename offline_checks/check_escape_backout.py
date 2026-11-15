#!/usr/bin/env python3
"""check_escape_backout.py -- R61 (2026-11-07, user decision): fruit to fruit, when the direct move to
the park pose fails, the arm backs out the way it came in (the executed approach trail, newest first,
then the validated straight back-out) and tries park again. Real env code; MoveIt stubbed."""
import sys
import types

import numpy as np

sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as E  # noqa: E402
from orange_rl.env_revision import ENV_REVISION  # noqa: E402

ok_all = True


def show(msg, cond):
    global ok_all
    print(('PASS  ' if cond else 'FAIL  ') + msg)
    ok_all &= bool(cond)


PARK = np.array(E.DEPOSIT_JOINTS if hasattr(E, 'DEPOSIT_JOINTS') else [0, -1.6, 1.7, -1.6, -1.6, -1.5], float)


def make(topology='direct', park_ok=(), retrace=(), backout=()):
    """park_ok / retrace / backout: scripted outcomes consumed in order."""
    e = object.__new__(E)
    e.TOPOLOGY = topology
    e._deposit_joints = PARK.tolist()
    e._joint_positions = (PARK + 0.8).astype(np.float32)          # in the canopy
    e.stats, e.calls = [], []
    e._spawn_stat = lambda k: e.stats.append(k)
    e._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(
        warn=lambda m: None, info=lambda m: None, error=lambda m: None))
    e._park_moves = []
    po, rt, bo = list(park_ok), list(retrace), list(backout)

    def move(j, vel=1.0):
        ok = po.pop(0) if po else False
        e.calls.append(('park', ok))
        if ok:
            e._joint_positions = PARK.astype(np.float32)
        return ok, 0.4, 3.0

    def retr(path, times, partial):
        r = rt.pop(0) if rt else (False, 0.0, False)
        e.calls.append(('retrace', len(path), r[0]))
        return r

    def back(d):
        r = bo.pop(0) if bo else (False, 0.1, 0.0, None)
        e.calls.append(('straight', d, r[0]))
        return r
    e._move_to_joints, e._retrace_once, e._validated_back_out = move, retr, back
    e._last_approach_quat = (0, 0, 0, 1)
    e._park_trail = [([[0] * 6] * 3, [0.0, 1.0, 2.0]), ([[1] * 6] * 5, [0.0, 1.0, 2.0, 3.0, 4.0])]
    return e


show(f"environment revision bumped for the change (6-R61 or later; now {ENV_REVISION})",
     ENV_REVISION.startswith('6-R') and int(ENV_REVISION.split('R')[1]) >= 61)
show("back-out is on by default, trail of at most 8 paths", E.ESCAPE_BACKOUT is True and E.ESCAPE_TRAIL_MAX == 8)

e = make(park_ok=[True])
s = e._escape_to_park()
show(f"direct move to park works: no back-out, trail cleared, {s:.1f} s charged",
     e.calls == [('park', True)] and e.stats == ['escape_ok'] and e._park_trail == [] and abs(s - 3.4) < 1e-6)

e = make(park_ok=[False, True], retrace=[(True, 2.5, True)])
s = e._escape_to_park()
show(f"park fails -> retrace the NEWEST path first (5 waypoints) -> park works ({s:.1f} s = 2 plans + retrace + park move)",
     e.calls == [('park', False), ('retrace', 5, True), ('park', True)]
     and e.stats == ['escape_backout_ok', 'escape_ok'] and abs(s - (0.4 + 0.4 + 3.0 + 2.5)) < 1e-6
     and e._park_trail == [] and e._park_moves[-1]['backout'] == 1)

e = make(park_ok=[False, False, True], retrace=[(True, 2.0, True), (True, 1.0, True)])
s = e._escape_to_park()
show("still blocked after the newest path -> retrace the older one too -> park",
     [c[0] for c in e.calls] == ['park', 'retrace', 'park', 'retrace', 'park'] and e.calls[3][1] == 3
     and e.stats[-1] == 'escape_ok' and e._park_moves[-1]['backout'] == 2)

e = make(park_ok=[False, True], retrace=[(False, None, False), (False, None, False)],
         backout=[(True, 0.2, 1.1, [1])])
s = e._escape_to_park()
show("arm not near any trail path -> validated straight back-out -> park",
     [c[0] for c in e.calls] == ['park', 'retrace', 'retrace', 'straight', 'park']
     and e.stats == ['escape_backout_ok', 'escape_ok'])

e = make(park_ok=[False, False], retrace=[(True, 1.5, True), (False, 0.0, False)])
s = e._escape_to_park(stat='end_stow')
show("everything fails -> counted as end_stow_failed, the arm stays, the trail is kept, time still charged",
     e.stats == ['end_stow_failed'] and len(e._park_trail) == 2 and s > 0
     and not e._park_moves[-1]['ok'])

b = make(topology='basket', park_ok=[True])
show("basket: never escapes, nothing moves (0 s)", b._escape_to_park() == 0.0 and b.calls == [])

e = make(park_ok=[True]); e._joint_positions = PARK.astype(np.float32)
show("already at park: 0 s, no move, trail cleared", e._escape_to_park() == 0.0 and e.calls == [] and e._park_trail == [])

# the step hook records only EXECUTED direct approaches, capped at ESCAPE_TRAIL_MAX
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/cluster_full_tree_env.py').read()
step = src.split("    def step(self, action):")[1]
show("step() appends the executed path (error_code 1, path + times) under direct only, capped",
     'self.TOPOLOGY == "direct" and _ex.get("error_code") == 1' in step and 'del trail[:-self.ESCAPE_TRAIL_MAX]' in step)
show("reset() starts every tree with an empty trail", "self._park_trail = []              # R61" in src)
print('\nALL CHECKS PASSED' if ok_all else '\nSOME CHECKS FAILED')
sys.exit(0 if ok_all else 1)
