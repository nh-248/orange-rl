#!/usr/bin/env python3
"""train_pose_selector_contact.py -- the camera pose selector trained under the CONTACT-AWARE objective C1
(contact_aware.py; agri-ws-e1, 2026-12-06; user: contact-aware retrain YES, "one new class", weights frozen).

It IS train_pose_selector_camera.py (same learner, hyperparameters, inputs, exploration, 5,000 primitives, return
per attempt, rho learned from its own rate, snapshots, save-best), with that file UNCHANGED, configured here:
  - env class: ClusterFullTreeContactEnv (the [camera] world, unchanged, + the C1 cost and logging);
  - reward per primitive: 10 * (pick - cost_j - rho * dt), cost_j = the primitive's contact cost in fruit
    (env: _option_primitives[j]["contact_cost"]). Done by giving the replay buffer picked - cost_j as "picked":
    RhoReward and the buffer's re-scoring at the current rho (R54) are unchanged and stay exact;
  - rho = the MARKETABLE rate: (picks - contact cost) per second over the rolling window (run_tree reports
    picks - cost);
  - names: <prefix>_contact (models, TensorBoard, checkpoints, results), option logs *_contact; meta + objective;
  - best vs final on the validation trees by MARKETABLE fruit/h (descriptive: the pre-named model for any reading
    is the END model, as N5).
Only --perception (the camera) is allowed. Usage as train_pose_selector_camera.py:
  python3 train_pose_selector_contact.py [--direct] --seeds 0       -> lowlevel_v4pt_contact / lowlevel_v4dpt_contact"""
import json
import os
import shutil
import sys
import time

if '--no-camera' in sys.argv:
    raise SystemExit('the contact-aware objective is defined under the camera only (no --no-camera)')
import orange_rl.train_pose_selector_camera as TP                         # noqa: E402 (reads the command line)
from orange_rl import contact_aware as CA                                 # noqa: E402
from orange_rl.run_contact_eval import install_class                     # noqa: E402

_option_transitions = TP.option_transitions
_run_tree = TP.run_tree
_meta_for = TP.meta_for


def option_transitions(prims, option_dt, picked, reward_fn):
    """As the camera trainer's, with each primitive's contact cost subtracted from its 'picked' (reward and the
    buffer's stored info['picked'], so re-scoring at a new rho keeps the cost)."""
    out = []
    for (o, no, a, r, d, info), p in zip(_option_transitions(prims, option_dt, picked, reward_fn), prims):
        pk = float(info['picked']) - float(p.get('contact_cost', 0.0))
        info = dict(info, picked=pk, contact_cost=float(p.get('contact_cost', 0.0)))
        out.append((o, no, a, float(reward_fn(pk, info['dt'])), d, info))
    return out


def run_tree(env, rule, seed):
    """As the camera trainer's; 'picks' = marketable picks (picks - the tree's contact cost), so rho is the
    marketable rate."""
    opts, picks, secs, pc = _run_tree(env, rule, seed)
    return opts, picks - float(pc.get('contact_cost', 0.0)), secs, pc


def meta_for(stem, rho_fn, extra=None):
    return _meta_for(stem, rho_fn, extra=dict(extra or {}, objective_c=CA.objective_meta(),
                                              rho_is='marketable fruit per second'))


def marketable(r):
    """Marketable fruit/h of an evaluate() result: fph_as_run * (1 - cost / picks) over its trees."""
    cs = r.get('curves') or []
    picks = sum(len(c.get('all_times') or []) for c in cs)
    cost = sum(float((c.get('percept') or {}).get('contact_cost', 0.0)) for c in cs)
    return float(r['fph_as_run']) * (1.0 - cost / picks) if picks else 0.0


def install():
    install_class()
    if not TP.PREFIX.endswith('_contact'):
        TP.PREFIX += '_contact'
        TP.TB_DIR = os.path.join(TP.OUT_DIR, f'tb_{TP.PREFIX}')
    TP.option_transitions, TP.run_tree, TP.meta_for = option_transitions, run_tree, meta_for
    return TP


def main():
    """train_pose_selector_camera.main, with best vs final chosen by MARKETABLE fruit/h."""
    import rclpy
    TP._paths.log_run()
    if not rclpy.ok():
        rclpy.init()
    os.makedirs(TP.OUT_DIR, exist_ok=True)
    print(f'=== C1 {TP.PREFIX}: pose selector, contact-aware objective {CA.OBJECTIVE_REVISION} (weights '
          f'{CA.CONTACT_WEIGHTS}), under the camera ({"direct" if TP.DIRECT else "basket"}, obs {TP.OBS_DIM}), '
          f'{TP.TOTAL} primitives ===', flush=True)
    for seed in TP.SEEDS:
        res_f = os.path.join(TP.OUT_DIR, f'results_{TP.PREFIX}_seed{seed}.json')
        if os.path.exists(res_f) and not TP.SMOKE:
            print(f'  seed {seed} done ({res_f}); skipping')
            continue
        t0 = time.time()
        env, best, final, rho_fn = TP.train(seed)
        train_s = time.time() - t0
        print(f'  learned marketable rate rho = {3600.0 * rho_fn.rho:.1f} fruit/h; evaluating best and final '
              f'on {TP.EVAL_TREES} validation trees', flush=True)
        rb = TP.evaluate_model(env, best)
        rf = TP.evaluate_model(env, final) if os.path.exists(final + '.zip') else rb
        mb, mf = marketable(rb), marketable(rf)
        print(f'    best {mb:.1f} vs final {mf:.1f} marketable fruit/h (throughput {rb["fph_as_run"]:.1f} / '
              f'{rf["fph_as_run"]:.1f})', flush=True)
        chosen, rc, mc = (final, rf, mf) if mf >= mb else (best, rb, mb)
        sel = os.path.join(TP.OUT_DIR, f'{TP.PREFIX}_lambda0.0_seed{seed}_selected')
        shutil.copyfile(chosen + '.zip', sel + '.zip')
        meta_for(sel, rho_fn, extra=dict(selected_from=os.path.basename(chosen),
                                         fruit_per_hour_validation=rc['fph_as_run'],
                                         marketable_fruit_per_hour_validation=mc))
        print(f'  SELECTED: {os.path.basename(chosen)} -> {os.path.basename(sel)}.zip (+ _meta.json)', flush=True)
        with open(res_f + '.tmp', 'w') as fh:
            json.dump(dict(prefix=TP.PREFIX, seed=seed, train_seconds=train_s, rho_marketable_per_h=3600.0 * rho_fn.rho,
                           selected=os.path.basename(chosen), env_revision=TP.provenance.current(),
                           objective=CA.objective_meta(), best=rb, final=rf,
                           marketable=dict(best=mb, final=mf)), fh, default=float)
        os.replace(res_f + '.tmp', res_f)
        env.close()


if __name__ == '__main__':
    install()
    main()
