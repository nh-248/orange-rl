"""wrist_contact_env.py -- the WRIST-CAMERA environment under the CONTACT-AWARE objective C1 (agri-ws-e1, 2026-12-07;
user 2026-12-07: "go ahead" on the wrist version of the contact-aware environment; "A now, B later": the wrist camera
of these runs is W2, wrist_env_w2.py).

ClusterFullTreeWristContactEnv = ContactAwareMixin + ClusterFullTreeWristEnvW2, nothing else of its own except one
logging refinement (below). The existing classes stay unchanged (user: "inherit then change in our own class"):
  - the world, the robot and every check are the W2 wrist env's (W1: global + wrist looks, looks along executed
    moves, the camera body in MoveIt; W2: + looks along the approach, none along the simulated contact reverse);
    ENV_REVISION 6-R137, WRIST_REVISION "W2";
  - the reward, the contact events, the carry tags and the motion log (v2) are contact_aware.py's (C1, frozen
    weights); results carry both labels: [wrist camera] and objective C1.
Logging refinement (no effect on any decision): in the wrist env a wrist look along the SIMULATED contact reverse can
find a fruit and start a step-away, which is a real, charged motion. The mixin marks every motion logged during
_contact_stop sim_only; here only the reverse itself stays sim_only (role ending in contact_reverse_sim), so a
step-away started inside it is counted.
Order in motion_log: an entry is appended when its executor returns, so a step-away started by a wrist look DURING a
move appears just before that move's entry (totals are unaffected).
(With W2 there are no wrist looks along the simulated reverse, so the refinement is kept only as a safeguard.)"""
from orange_rl.contact_aware import ContactAwareMixin
from orange_rl.wrist_env_w2 import ClusterFullTreeWristEnvW2


class ClusterFullTreeWristContactEnv(ContactAwareMixin, ClusterFullTreeWristEnvW2):
    """[wrist camera] world (6-R137, W2) under the contact-aware objective C1."""
    CONDITION = "wrist_camera_contact_aware"

    def _contact_stop(self, *a, **k):
        pc = getattr(self, "percept", None)
        n_log = len((pc or {}).get("motion_log") or [])
        out = super()._contact_stop(*a, **k)
        for m in ((pc or {}).get("motion_log") or [])[n_log:]:
            if m.get("sim_only") and not str(m.get("role", "")).endswith("contact_reverse_sim"):
                del m["sim_only"]                       # a real motion started inside the simulated reverse
        return out
