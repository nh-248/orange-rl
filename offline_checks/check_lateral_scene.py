"""Offline check (2026-10-18, results ledger R20): every lateral reaches MoveIt's planning
scene with the SAME length, radius and pose as the cylinder spawned in Gazebo. Before the fix,
MoveIt got the class BRANCH_LENGTH (0.26 m) for every lateral (Gazebo: 0.15-0.30 m)."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl/offline_checks')
import types
import numpy as np
from sample_tree_distribution import make_env
import orange_rl.cluster_foliage_env as cfol
from orange_rl.cluster_orange_approach_env import ClusterOrangeApproachEnv

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

cfol.time = types.SimpleNamespace(sleep=lambda s: None)
worst_len, worst_pos, n_lat, lens = 0.0, 0.0, 0, []
for seed in range(40):
    e = make_env(seed)
    gz = {}
    def rec(name, pos, quat, _e=e):                       # what Gazebo would be sent
        gz[name] = (float(_e.BRANCH_LENGTH), float(_e.BRANCH_RADIUS), np.array(pos, float), np.array(quat, float))
        return True
    e._spawn_branch = rec
    _td = e._teardown_previous
    e._teardown_previous = lambda _td=_td: (gz.clear(), _td())   # a rejected layout is rebuilt
    e._spawn_cluster()
    sent = []
    e._scene_pub = types.SimpleNamespace(publish=lambda m: sent.extend(m.world.collision_objects))
    ClusterOrangeApproachEnv._update_planning_scene = lambda self: None   # oranges/gripper: not tested here
    cfol.ClusterFoliageEnv._update_planning_scene(e)
    moveit = {o.id[4:]: (o.primitives[0].dimensions[0], o.primitives[0].dimensions[1],
                         np.array([o.primitive_poses[0].position.x, o.primitive_poses[0].position.y,
                                   o.primitive_poses[0].position.z]))
              for o in sent if o.id.startswith("col_feeder_")}
    assert set(moveit) == set(gz), (seed, set(gz) ^ set(moveit))
    for name, (L, r, p, q) in gz.items():
        mL, mr, mp = moveit[name]
        worst_len = max(worst_len, abs(mL - L)); worst_pos = max(worst_pos, np.linalg.norm(mp - p))
        n_lat += 1; lens.append(L)
        assert abs(mr - r) < 1e-9
show(f"40 trees, {n_lat} laterals (Gazebo lengths {min(lens):.2f}-{max(lens):.2f} m): MoveIt length = Gazebo length "
     f"(max difference {worst_len:.1e} m), same centre (max {worst_pos:.1e} m) and radius", worst_len < 1e-6 and worst_pos < 1e-6)
show("lateral lengths really vary (so the old fixed 0.26 m was wrong for most of them)",
     np.mean(np.abs(np.array(lens) - 0.26) > 0.01) > 0.5)
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as CFE
show("census cache signature changed (masks from the buggy MoveIt scene are not reused)",
     (lambda x: (setattr(x, "N_POSES", 12), setattr(x, "WOOD_MARGIN", 0.0), setattr(x, "RETREAT_DIST", 0.0), x._census_signature())[3])(object.__new__(CFE)).split("|")[6:7] == ["lat2"])
import orange_rl.run_hier_eval_only as ev
show(f"versioned evaluation files, own census cache ({ev.PARTIAL.split('/')[-1]})",
     ev.EVAL_VERSION >= 3 and ev.PARTIAL.endswith(f"eval_baselines_partial_v{ev.EVAL_VERSION}.json"))
print("\nALL CHECKS PASSED")
