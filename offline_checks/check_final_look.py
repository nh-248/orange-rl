"""Offline check of the final look from the park pose (2026-11-04 review item a, ledger R45):
under fruit to fruit + perception, when nothing is selectable after an option while the arm is
still in the canopy, the arm moves to the park pose (time charged to the transition and to the
option log's escape time) and the camera looks once more before the episode can end. Never under
basket, never when the arm is already parked, never while a fruit is still selectable. The
counters are final_look_*, kept apart from the failure escapes (escape_*). Simulator stubbed."""
import sys, types
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as PEnv

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

PARK = np.array(PEnv.DEPOSIT_JOINTS, dtype=float)
CANOPY = PARK + 0.8                                   # far from park (beyond ESCAPE_TOL)


def env(topology, at_park=False, reveal=True, budget=None):
    """A perception env whose last option picked fruit 0 and left fruit 1 hidden behind the arm."""
    e = object.__new__(PEnv)
    e.TOPOLOGY, e.TIME_BUDGET = topology, budget
    e.OBJECTIVE = 'discounted'   # discount tested here; average reward: check_average_reward.py
    e._deposit_joints = PARK.copy()
    e._joint_positions = (PARK if at_park else CANOPY).copy()
    e.oranges = [dict(picked=True, unknown=False, resolved=True, reachable_from_home=True),
                 dict(picked=False, unknown=True, resolved=False, reachable_from_home=True)]
    e.percept = dict(detected=1, contacts=0, carry_contacts=0, misses=0)
    e.spawn_stats, e._ep_time, e._option_escape_dt = {}, 100.0, 0.0
    e._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(warn=lambda m: None))
    e.looks, e.moves = [], []
    def move(q, vel=1.0):
        e.moves.append(np.asarray(q, float)); e._joint_positions = np.asarray(q, float).copy()
        return True, 0.5, 1.0                         # plan 0.5 s, sim trajectory 1.0 s
    e._move_to_joints = move
    def observe():                                    # the hidden fruit is seen only from park
        e.looks.append(e._at_park())
        if reveal and e._at_park() and e.oranges[1]["unknown"]:
            e.oranges[1]["unknown"] = False; e.percept["detected"] = 2
            return True
        return False
    e._observe = observe
    e._update_planning_scene = lambda: None
    e._get_observation = lambda: np.zeros(4, np.float32)
    e.action_masks = lambda: np.array([False, not e.oranges[1]["unknown"]])
    return e


def fake_option(self, action):                        # the option itself (hier env), stubbed
    self._ep_time += 20.0
    return (np.zeros(4, np.float32), 9.0, False, False,
            dict(outcome="picked", dt=20.0, ep_time=self._ep_time,
                 discount=float(self.SMDP_GAMMA ** (20.0 / self.SMDP_T0))))


real_step = ClusterFullTreeHierEnv.step
ClusterFullTreeHierEnv.step = fake_option
try:
    move_s = 0.5 + 1.0 * PEnv.DEPOSIT_VEL / PEnv.REAL_VEL_SCALE      # as _escape_to_park charges it

    # 1. direct, arm in the canopy, nothing selectable after the post-option look
    e = env("direct")
    obs, r, term, trunc, info = e.step(0)
    show("direct, arm in the canopy, mask empty: the arm moves to park, then looks again",
         info["final_look"] and len(e.moves) == 1 and np.allclose(e.moves[0], PARK)
         and e.looks == [False, True])
    show(f"the move's time ({move_s:.1f} s) is added to dt, ep_time and the option log's escape time",
         np.isclose(info["dt"], 20.0 + move_s) and np.isclose(info["ep_time"], 120.0 + move_s)
         and np.isclose(e._ep_time, 120.0 + move_s) and np.isclose(e._option_escape_dt, move_s))
    show("the discount covers the whole transition: gamma^((option + move) / T0)",
         np.isclose(info["discount"], PEnv.SMDP_GAMMA ** ((20.0 + move_s) / PEnv.SMDP_T0)))
    show("the reward (the pick, at the end of the option) is unchanged", r == 9.0)
    show("the fruit found from park is selectable, so the episode goes on (terminated False)",
         not term and info["action_mask"][1] and info["known"] == 2)
    show("counted as final_look_ok / final_look_new_fruit, NOT as a failure escape (escape_*)",
         e.spawn_stats.get("final_look_ok") == 1 and e.spawn_stats.get("final_look_new_fruit") == 1
         and "escape_ok" not in e.spawn_stats and "escape_failed" not in e.spawn_stats)

    # 2. nothing found from park either -> the episode ends there
    e = env("direct", reveal=False)
    obs, r, term, trunc, info = e.step(0)
    show("nothing new from park: the move is made once, the episode ends",
         info["final_look"] and len(e.moves) == 1 and term and "final_look_new_fruit" not in e.spawn_stats)

    # 3. arm already parked (e.g. after a failed option's escape): no extra move
    e = env("direct", at_park=True, reveal=False)
    obs, r, term, trunc, info = e.step(0)
    show("direct, arm already at park: no move, no extra time",
         not info["final_look"] and not e.moves and np.isclose(info["dt"], 20.0) and e.looks == [True])

    # 4. basket: never (the arm is parked at the basket after a pick)
    e = env("basket")
    obs, r, term, trunc, info = e.step(0)
    show("basket: never moves for a final look (unchanged behaviour)",
         not info["final_look"] and not e.moves and np.isclose(info["dt"], 20.0) and term)

    # 5. a fruit is still selectable -> no move (the episode is not ending)
    e = env("direct"); e.oranges[1]["unknown"] = False
    obs, r, term, trunc, info = e.step(0)
    show("direct, a fruit still selectable: no move", not info["final_look"] and not e.moves)

    # 6. the move pushes the episode past the time budget -> truncated
    e = env("direct", budget=120.0 + move_s / 2)       # the option ends at 120 s, the move after
    obs, r, term, trunc, info = e.step(0)
    show("the move crosses the time budget -> truncated", info["final_look"] and trunc)
    e = env("direct", budget=1000.0)
    obs, r, term, trunc, info = e.step(0)
    show("...and does not truncate when the budget is not reached", info["final_look"] and not trunc)

    # 7. switch off -> previous behaviour
    e = env("direct"); e.FINAL_LOOK_FROM_PARK = False
    obs, r, term, trunc, info = e.step(0)
    show("FINAL_LOOK_FROM_PARK = False: no final look, the episode ends, and the arm is still stowed "
         "at park once (END_STOW, R52: no look after it)",
         not info["final_look"] and term and len(e.moves) == 1 and e.looks == [False]
         and e.spawn_stats.get("end_stow_ok") == 1)
    show("default: FINAL_LOOK_FROM_PARK is on", PEnv.FINAL_LOOK_FROM_PARK is True)
finally:
    ClusterFullTreeHierEnv.step = real_step
print("ALL PASS")
