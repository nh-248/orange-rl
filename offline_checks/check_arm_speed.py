"""Offline check of the arm speed in the time model (env-v6, 2026-11-04; user: 10% -> 60%).
The sim plans every motion at the real picker's velocity AND acceleration scaling, so the planned
trajectory duration is the modelled real duration (no linear rescaling)."""
import inspect, sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as CFE
from orange_rl.cluster_orange_approach_env import ClusterOrangeApproachEnv as COA


def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond


show(f"real picker scaling REAL_VEL_SCALE = 0.6 (got {CFE.REAL_VEL_SCALE})", CFE.REAL_VEL_SCALE == 0.6)
show(f"approach/retreat (APPROACH_VEL {CFE.APPROACH_VEL}) and carry/escape (DEPOSIT_VEL {CFE.DEPOSIT_VEL}) "
     f"planned at the real scaling", CFE.APPROACH_VEL == CFE.REAL_VEL_SCALE == CFE.DEPOSIT_VEL)
show(f"no rescaling: REAL_TRAJ_SCALE = 1 (got {CFE.REAL_TRAJ_SCALE}); carry factor DEPOSIT_VEL / REAL_VEL_SCALE = 1",
     CFE.REAL_TRAJ_SCALE == 1.0 and CFE.DEPOSIT_VEL / CFE.REAL_VEL_SCALE == 1.0)
src = inspect.getsource(COA._execute_approach)
show("the approach goal uses APPROACH_VEL for velocity AND acceleration (no hard-coded 0.5)",
     'max_velocity_scaling_factor = float(getattr(self, "APPROACH_VEL", 0.5))' in src
     and 'max_acceleration_scaling_factor = float(getattr(self, "APPROACH_VEL", 0.5))' in src
     and "= 0.5\n" not in src)
mv = inspect.getsource(CFE._move_to_joints) + inspect.getsource(CFE._cartesian_plan)
show("joint moves and Cartesian moves scale velocity and acceleration together",
     "max_acceleration_scaling_factor = float(vel)" in mv
     and "req.max_velocity_scaling_factor = req.max_acceleration_scaling_factor = float(vel)" in mv)
print("ALL PASS")
