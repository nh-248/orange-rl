#!/usr/bin/env python3
"""check_policies_from.py -- R124 (user 2026-11-29: "Re-evaluate, don't retrain"). Policies trained in 6-R88 may be
EVALUATED in the current revision with --policies-from 6-R88 (env_revision.POLICIES_VALID_FROM), never trained on
or resumed; everything else from another revision is refused as before (R59).
  1. evaluation (EVAL_ONLY) + the flag + a listed revision -> accepted; the evaluator records META policies_from;
  2. no flag, a different flag value, an unlisted revision, or the TRAINER (EVAL_ONLY False) -> refused;
  3. the current revision needs nothing;
  4. the evaluator's finished-seed lookup applies the same test per seed (results_<prefix>.csv env_revision);
  5. FULL_KNOWLEDGE_SAME_AS is empty in 6-R124 (the safety net changes the full-knowledge simulation)."""
import inspect
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import orange_rl.run_hier_experiments as rh
from orange_rl import env_revision as er

ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


def refused(rev, flag, eval_only):
    rh.POLICIES_FROM, rh.EVAL_ONLY = flag, eval_only
    try:
        return ('ok', rh.policy_revision_ok(rev, 'test policy'))
    except SystemExit as e:
        return ('refused', str(e))


show(f"revision {er.ENV_REVISION}; POLICIES_VALID_FROM {er.POLICIES_VALID_FROM}; FULL_KNOWLEDGE_SAME_AS {er.FULL_KNOWLEDGE_SAME_AS}",
     er.POLICIES_VALID_FROM == ("6-R88",) and ((er.ENV_REVISION == "6-R124" and er.FULL_KNOWLEDGE_SAME_AS == ())
     or (er.ENV_REVISION == "6-R137" and er.FULL_KNOWLEDGE_SAME_AS == ("6-R124",))))
show("evaluation + --policies-from 6-R88 + a 6-R88 policy -> accepted", refused("6-R88", "6-R88", True) == ('ok', True))
show("the current revision needs nothing (returns False = not a cross-revision policy)",
     refused(er.ENV_REVISION, None, True) == ('ok', False) and refused(er.ENV_REVISION, None, False) == ('ok', False))
show("no flag -> refused", refused("6-R88", None, True)[0] == 'refused')
show("the flag names another revision -> refused", refused("6-R88", "6-R119", True)[0] == 'refused')
show("an unlisted revision (6-R61) even with its own flag -> refused", refused("6-R61", "6-R61", True)[0] == 'refused')
show("no revision recorded -> refused", refused(None, "6-R88", True)[0] == 'refused')
r = refused("6-R88", "6-R88", False)
show("the TRAINER (EVAL_ONLY False) -> refused (never trained on or resumed)", r[0] == 'refused' and 'EVALUATION only' in r[1])
src_me = inspect.getsource(rh.make_env)
show("pose selector: --policies-from accepts only full-knowledge selectors (perception / hidden input refused)",
     "policy_revision_ok(meta.get('env_revision'), _what)" in src_me and "meta.get('perception') or meta.get('hidden_input')" in src_me)
ev = open(os.path.join(REPO, 'orange_rl/run_hier_eval_only.py')).read()
show("evaluator: sets EVAL_ONLY, checks every seed's results row, records META['policies_from']",
     "_rh_mod.EVAL_ONLY = True" in ev and "policy_revision_ok(rev, f'{prefix} seed" in ev and "rev = r.get('env_revision') or None" in ev
     and "META['policies_from']" in ev)
tr = open(os.path.join(REPO, 'orange_rl/run_hier_experiments.py')).read()
show("the trainer never sets EVAL_ONLY True", "EVAL_ONLY = True" not in tr)

# the evaluator's sequencer gate (_require_revision; agri-ws-e1 review): run its own source on temp sidecars
import ast, json, tempfile
from orange_rl import provenance
fn = [n for n in ast.parse(ev).body if isinstance(n, ast.FunctionDef) and n.name == '_require_revision'][0]
ns = dict(os=os, _prov=provenance, _rh_mod=rh)
exec(compile(ast.Module(body=[fn], type_ignores=[]), 'run_hier_eval_only._require_revision', 'exec'), ns)
req = ns['_require_revision']
tmp = tempfile.mkdtemp()
def sidecar(prefix, seed, rev):
    with open(os.path.join(tmp, f'{prefix}_seed{seed}_env.json'), 'w') as fh:
        json.dump(dict(env_revision=rev), fh)
    return os.path.join(tmp, f'{prefix}_final_seed{seed}.zip')
def gate(ckpt, flag):
    rh.POLICIES_FROM, rh.EVAL_ONLY = flag, True
    argv = sys.argv[:]; sys.argv = [a for a in sys.argv if a != '--cross-version']
    try:
        return ('ok', req(ckpt))
    except SystemExit as e:
        return ('refused', str(e))
    finally:
        sys.argv = argv
c88 = sidecar('hier_v9if', 0, '6-R88'); c119 = sidecar('hier_v9if', 1, '6-R119'); ccur = sidecar('hier_v9if', 2, er.ENV_REVISION)
show("sequencer gate: a 6-R88 model (final / snapshot share the seed's sidecar) is accepted with --policies-from 6-R88",
     gate(c88, "6-R88") == ('ok', False) and gate(os.path.join(tmp, 'hier_v9if_snap_seed0_step3000.zip'), "6-R88") == ('ok', False))
show("sequencer gate: the same 6-R88 model is refused without the flag", gate(c88, None)[0] == 'refused')
show("sequencer gate: a 6-R119 model is refused even with --policies-from 6-R88", gate(c119, "6-R88")[0] == 'refused')
show("sequencer gate: a current-revision model passes as before (True)", gate(ccur, None) == ('ok', True))

print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
