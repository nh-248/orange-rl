#!/usr/bin/env python3
"""check_validity_gripper.py -- R88 (user, 2026-11-16): every /check_state_validity request keeps the
planning scene's attached gripper (robot_state.is_diff True). Before 6-R88 the requests carried only the
joint state with is_diff False, so MoveIt dropped the attached gripper and every check was blind to it
(R87; confirmed live: 2 of 9 logged rejected postures are invalid only with is_diff True, gripper vs upper
arm). Real env code, the service stubbed: the request each check sends is captured.

6-R137 (2026-12-04): the rule used to be "only cluster_full_tree_env.py builds a validity request". 6-R137's
step-away (_state_contacts, perception env) builds its own, with is_diff True, and the old rule failed on it.
The rule is now what R88 protects: EVERY GetStateValidity request built anywhere in the package (all modules,
legacy included) sets robot_state.is_diff = True in the function that builds it. Checked two ways: the source
(per function, by syntax tree, not by counting strings) and the behaviour (each env builder called against a
stubbed service; the request it sends is inspected). A negative control proves the source scan can fail."""
import ast
import glob
import os
import sys
import types

ROOT = os.environ.get('ORANGE_RL_SRC', '/home/eue/agri_ws/src/orange_rl')
sys.path.insert(0, ROOT)
import numpy as np
import orange_rl.cluster_full_tree_env as M
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as E
from orange_rl.env_revision import ENV_REVISION

ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


# ── 1. source: every request, per function ──
def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return '.'.join(reversed(parts))


def scan(text):
    """[(function, line, ok, why)] for every GetStateValidity.Request() call in the source text. ok = the
    request is assigned to a plain name and the same function sets <name>.robot_state.is_diff = True."""
    out = []
    tree = ast.parse(text)
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    seen = set()
    for f in funcs:
        diff_true = {_dotted(t)[:-len('.robot_state.is_diff')]
                     for n in ast.walk(f) if isinstance(n, ast.Assign)
                     and isinstance(n.value, ast.Constant) and n.value.value is True
                     for t in n.targets if _dotted(t).endswith('.robot_state.is_diff')}
        for n in ast.walk(f):
            if not (isinstance(n, ast.Call) and _dotted(n.func).endswith('GetStateValidity.Request')):
                continue
            if id(n) in seen:            # nested functions: each call reported once, by the outer function
                continue
            seen.add(id(n))
            owner = next((a for a in ast.walk(f) if isinstance(a, ast.Assign) and a.value is n), None)
            names = [t.id for t in owner.targets if isinstance(t, ast.Name)] if owner else []
            ok = bool(names) and any(v in diff_true for v in names)
            why = ('not assigned to a plain name' if not names else
                   ('' if ok else f'{names[0]}.robot_state.is_diff = True not set in {f.name}'))
            out.append((f.name, n.lineno, ok, why))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and _dotted(n.func).endswith('GetStateValidity.Request') and id(n) not in seen]
    out += [('<module level>', n.lineno, False, 'built outside a function') for n in calls]
    return out


files = sorted(glob.glob(os.path.join(ROOT, 'orange_rl', '**', '*.py'), recursive=True))
found = []
for f in files:
    txt = open(f, errors='replace').read()
    if 'GetStateValidity' not in txt:
        continue
    for fn, line, ok, why in scan(txt):
        found.append((os.path.relpath(f, ROOT), fn, line, ok, why))
for path, fn, line, ok, why in found:
    print(f"      {'ok ' if ok else 'BAD'} {path}:{line} {fn}" + (f"  ({why})" if why else ''))
bad = [x for x in found if not x[3]]
show(f"source: every GetStateValidity request in the package sets is_diff True "
     f"({len(found)} requests in {len({x[0] for x in found})} modules, {len(files)} modules scanned)",
     not bad and len(found) >= 3)
show("source: the known builders are all seen (_home_state_valid, _goal_config_valid, _state_contacts)",
     {'_home_state_valid', '_goal_config_valid', '_state_contacts'} <= {x[1] for x in found})

# negative control: the scan must reject a request without is_diff, a False one, and one set on another name
neg = scan("def a():\n    req = GetStateValidity.Request()\n    req.group_name = 'g'\n"
           "def b():\n    req = GetStateValidity.Request()\n    req.robot_state.is_diff = False\n"
           "def c():\n    req = GetStateValidity.Request()\n    other.robot_state.is_diff = True\n"
           "def d():\n    r = srv.GetStateValidity.Request()\n    r.robot_state.is_diff = True\n")
show("negative control: missing / False / wrong-name is_diff rejected, a correct one accepted",
     [x[2] for x in neg] == [False, False, False, True])

# ── 2. behaviour: the request each builder actually sends ──
sent = []


class Client:
    def wait_for_service(self, timeout_sec=None):
        return True

    def call_async(self, req):
        sent.append(req)
        return types.SimpleNamespace(result=lambda: types.SimpleNamespace(valid=True, contacts=[]))


fake_rclpy = types.SimpleNamespace(spin_until_future_complete=lambda *a, **k: None, ok=lambda: True)
M.rclpy = fake_rclpy
e = object.__new__(E)
e._state_validity_client = Client()
e._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(warn=lambda m: None, info=lambda m: None))

show(f"revision {ENV_REVISION}: the gripper-aware check from 6-R88 on (6-R119 = N11 + N12, camera only; "
     f"6-R137 = step away, camera only)", ENV_REVISION in ("6-R88", "6-R119", "6-R121", "6-R124", "6-R137"))
q = [0.2556, -1.3185, 2.5226, -3.9064, 1.3385, -0.1077]
e._goal_config_valid(q)
r = sent[-1]
show("_goal_config_valid: is_diff True (keeps the attached gripper), joints overridden",
     r.robot_state.is_diff is True and list(r.robot_state.joint_state.position) == q
     and list(r.robot_state.joint_state.name) == list(E.JOINT_NAMES))
show("... and it does not send its own attached objects (the scene's gripper is kept as is)",
     len(r.robot_state.attached_collision_objects) == 0)
e._home_state_valid()
r = sent[-1]
show("_home_state_valid: is_diff True as well", r.robot_state.is_diff is True)

import orange_rl.cluster_full_tree_perception_env as PM
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as PE
PM.rclpy = fake_rclpy
p = object.__new__(PE)
p._state_validity_client = Client()
p._node = e._node
n0 = len(sent)
valid, cts = p._state_contacts(q)
r = sent[-1] if len(sent) > n0 else None
show("_state_contacts (6-R137 step away): sends one request, is_diff True, joints overridden, no own attached "
     "objects", r is not None and r.robot_state.is_diff is True and list(r.robot_state.joint_state.position) == q
     and list(r.robot_state.joint_state.name) == list(PE.JOINT_NAMES)
     and len(r.robot_state.attached_collision_objects) == 0 and valid is True and cts == [])

print("\nALL PASS" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
