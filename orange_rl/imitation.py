#!/usr/bin/env python3
"""
imitation.py -- start the high-level sequencer from nearest-first by IMITATION (2026-10-18).

DQfD-style (Hester et al., AAAI 2018), adapted to the masked, SMDP-discounted Double DQN:
  1. collect_demos   nearest-first plays TRAINING trees in the real env; every decision is
                     stored as a full transition (obs, action, reward, next obs, SMDP
                     discount, legal mask now and next).
  2. dqfd_pretrain   the Q-network is trained on the demonstrations with
                       TD loss     the same masked Double-DQN target as fine-tuning, so the
                                   Q-VALUES are calibrated to real returns (pretraining on
                                   choices alone leaves them arbitrary, and fine-tuning then
                                   wipes out the head start), plus
                       margin loss max_a [Q(s,a) + l(a_E, a)] - Q(s, a_E) over LEGAL a, with
                                   l = MARGIN for a != a_E and 0 for the expert action:
                                   the expert's choice must score highest by a margin.
  3. demos_into_buffer  the demonstrations stay in the replay memory during fine-tuning
                     (buffer 5,000 > demos + training decisions, so they are never evicted).

  Augmentation (subset_rule): nearest-first is a KNOWN rule, so each demonstrated state also
  yields extra ranking examples: hide a random subset of its legal fruit (slots zeroed, as the
  env does for fruit that are gone) and label it with the rule's choice among the rest. These
  feed the margin loss only (no transitions exist for them); values still come from the real
  demonstrations. Without it, ~200-700 demonstrations copy nearest-first well on the states
  seen but less well on new trees (offline check).

Nothing is fixed: every parameter stays learnable; nearest-first is only where it starts.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

DEMO_KEYS = ("obs", "act", "rew", "next_obs", "terminated", "truncated", "disc", "mask", "next_mask",
             "dt", "picked")    # dt (s) and fruit picked per decision: since R51 (2026-11-05), so
                                # the rewards can be recomputed for any rho (recompute_rewards)


# ── 1. demonstrations ────────────────────────────────────────────
def collect_demos(env, chooser, seeds, path, log=print):
    """chooser(env, mask) -> action. One episode per seed (env.reset(seed=s)); appends to the
    .npz at `path` after every tree, so an interrupted collection resumes where it stopped."""
    have = load_demos(path) if os.path.exists(path) else None
    if have is not None and not all(k in have for k in DEMO_KEYS):
        raise SystemExit(f"{path} was written before R51 (no dt / picked): collect into a new file")
    done_seeds = set(have["seed"].tolist()) if have is not None else set()
    rec = {k: (list(have[k]) if have is not None else []) for k in DEMO_KEYS + ("seed",)}
    for s in seeds:
        if s in done_seeds:
            continue
        st0 = dict(getattr(env.unwrapped, "spawn_stats", {}))   # health of THIS tree = delta
        obs, _ = env.reset(seed=int(s))
        n, picks = 0, 0.0
        while True:
            mask = np.asarray(env.unwrapped.action_masks(), dtype=bool).copy()
            if not mask.any():
                break
            a = int(chooser(env, mask))
            nxt, r, term, trunc, info = env.step(a)
            for k, v in (("obs", obs), ("act", a), ("rew", r), ("next_obs", nxt),
                         ("terminated", term), ("truncated", trunc),
                         ("disc", info.get("discount", np.nan)), ("mask", mask),
                         ("next_mask", np.asarray(info["action_mask"], dtype=bool)),
                         ("dt", float(info.get("dt", np.nan))),
                         ("picked", int(info.get("outcome") == "picked")), ("seed", s)):
                rec[k].append(np.asarray(v).copy() if isinstance(v, np.ndarray) else v)
            obs, n, picks = nxt, n + 1, picks + r
            if term or trunc:
                break
        np.savez_compressed(path, **{k: np.asarray(v) for k, v in rec.items()})
        st1 = dict(getattr(env.unwrapped, "spawn_stats", {}))
        hd = {k: st1.get(k, 0) - st0.get(k, 0) for k in st1
              if k.startswith(("retreat", "recovery", "deposit_failed", "plan_fail_code"))
              and st1.get(k, 0) != st0.get(k, 0)}
        log(f'[demos] seed {s}: {n} decisions, reward {picks:.1f} (total {len(rec["act"])})'
            + (f'  health {hd}' if hd else ''))
    return load_demos(path)


def load_demos(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def recompute_rewards(demos, rho, pick_reward):
    """Average-reward objective (R51): reward = pick_reward * (picked - rho * dt), discount 1,
    from the stored dt and picks, so one demonstration file serves any rho (Dinkelbach steps).
    rho in fruit per second. Returns a copy."""
    d = dict(demos)
    if "dt" not in d or "picked" not in d:
        raise ValueError("demonstrations without dt / picked (before R51): collect them again")
    d["rew"] = (pick_reward * (d["picked"].astype(np.float64) - float(rho) * d["dt"])).astype(np.float32)
    d["disc"] = np.ones(len(d["act"]), dtype=np.float32)
    return d


# ── 2. pretraining ───────────────────────────────────────────────
def _td_and_margin(model, b, margin):
    q = model.q_net(b["obs"])                                          # (B, A)
    with torch.no_grad():
        nq_online = model.q_net(b["next_obs"]).masked_fill(~b["next_mask"], -1e9)
        nxt_a = nq_online.argmax(1, keepdim=True)
        nq = model.q_net_target(b["next_obs"]).gather(1, nxt_a)
        nq = nq * b["next_mask"].any(1, keepdim=True)                  # no legal next -> 0
        gamma = torch.where(torch.isnan(b["disc"]), torch.full_like(b["disc"], model.gamma), b["disc"])
        target = b["rew"] + (1.0 - b["terminated"]) * gamma * nq       # truncation bootstraps
    q_a = q.gather(1, b["act"])
    td = F.smooth_l1_loss(q_a, target)
    l = torch.full_like(q, float(margin)).scatter(1, b["act"], 0.0)    # 0 for the expert action
    best = (q + l).masked_fill(~b["mask"], -1e9).max(1, keepdim=True).values
    marg = (best - q_a).mean()
    return td, marg


def _to_torch(model, demos, idx):
    dev = model.device
    t = lambda x, dt=torch.float32: torch.as_tensor(x[idx], dtype=dt, device=dev)
    return dict(obs=t(demos["obs"]), next_obs=t(demos["next_obs"]),
                act=t(demos["act"], torch.long).view(-1, 1), rew=t(demos["rew"]).view(-1, 1),
                terminated=t(demos["terminated"]).view(-1, 1), disc=t(demos["disc"]).view(-1, 1),
                mask=t(demos["mask"], torch.bool), next_mask=t(demos["next_mask"], torch.bool))


def agreement(model, demos):
    """Share of demonstration states where the masked greedy choice = the expert's."""
    with torch.no_grad():
        q = model.q_net(torch.as_tensor(demos["obs"], dtype=torch.float32, device=model.device))
        q = q.masked_fill(~torch.as_tensor(demos["mask"], dtype=torch.bool, device=model.device), -1e9)
        return float((q.argmax(1).cpu().numpy() == demos["act"]).mean())


def subset_rule_batch(model, demos, idx, rng, slot_features, dist_index):
    """Augmented ranking examples (see module docstring): obs with a random subset of the
    legal fruit hidden, mask, and the nearest-first label (min of the distance feature)."""
    obs = demos["obs"][idx].copy()
    mask = demos["mask"][idx].copy()
    n_slots = int(getattr(model.q_net, "n_slots", mask.shape[1]))
    # fruit ranking only (R51): the LEAVE action (index n_slots, if any) is not an option in the
    # augmented examples, so they never say "a fruit beats leaving" beyond the real demonstrations
    mask[:, n_slots:] = False
    labels = np.zeros(len(idx), dtype=np.int64)
    for j in range(len(idx)):
        legal = np.where(mask[j])[0]
        if len(legal) == 0:              # cannot occur (LEAVE is legal iff a fruit is); kept safe:
            mask[j, 0] = True            # a lone legal label gives a zero margin loss
            continue
        keep = legal[rng.random(len(legal)) < 0.5]
        if len(keep) == 0:
            keep = legal[[rng.integers(len(legal))]]
        for i in set(legal) - set(keep):
            obs[j, i * slot_features:(i + 1) * slot_features] = 0.0
            mask[j, i] = False
        d = obs[j, :n_slots * slot_features].reshape(n_slots, slot_features)[:, dist_index]
        labels[j] = keep[int(np.argmin(d[keep]))]
    dev = model.device
    return (torch.as_tensor(obs, dtype=torch.float32, device=dev),
            torch.as_tensor(mask, dtype=torch.bool, device=dev),
            torch.as_tensor(labels, dtype=torch.long, device=dev).view(-1, 1))


def dqfd_pretrain(model, demos, steps=3000, batch_size=32, margin=8.0, lam=1.0,
                  target_every=500, seed=0, log=print, subset_rule=None):
    """Pretrain model.q_net on the demonstrations (TD + lam * margin); syncs the target net
    every `target_every` steps and at the end. subset_rule = (slot_features, dist_index) adds
    the augmented nearest-first ranking examples (margin loss only). Returns statistics."""
    rng = np.random.default_rng(seed)
    n = len(demos["act"])
    model.policy.set_training_mode(True)
    before = agreement(model, demos)
    model.q_net_target.load_state_dict(model.q_net.state_dict())
    tds, margs = [], []
    for step in range(1, steps + 1):
        b = _to_torch(model, demos, rng.integers(0, n, size=batch_size))
        td, marg = _td_and_margin(model, b, margin)
        if subset_rule is not None:
            ao, am, al = subset_rule_batch(model, demos, rng.integers(0, n, size=batch_size), rng, *subset_rule)
            q2 = model.q_net(ao)
            l2 = torch.full_like(q2, float(margin)).scatter(1, al, 0.0)
            best2 = (q2 + l2).masked_fill(~am, -1e9).max(1, keepdim=True).values
            marg = 0.5 * (marg + (best2 - q2.gather(1, al)).mean())
        loss = td + lam * marg
        model.policy.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.policy.parameters(), model.max_grad_norm)
        model.policy.optimizer.step()
        tds.append(td.item()); margs.append(marg.item())
        if step % target_every == 0:
            model.q_net_target.load_state_dict(model.q_net.state_dict())
        if step % max(1, steps // 6) == 0:
            log(f'[pretrain] step {step}/{steps}: TD {np.mean(tds[-200:]):.3f}  '
                f'margin {np.mean(margs[-200:]):.3f}  agreement {agreement(model, demos):.3f}')
    model.q_net_target.load_state_dict(model.q_net.state_dict())
    model.policy.set_training_mode(False)
    return dict(transitions=n, agreement_before=before, agreement_after=agreement(model, demos),
                td_final=float(np.mean(tds[-200:])), margin_final=float(np.mean(margs[-200:])))


# ── 3. keep the demonstrations in the replay memory ──────────────
def demos_into_buffer(model, demos):
    rb = model.replay_buffer
    n = len(demos["act"])
    assert n < rb.buffer_size, "demonstrations must fit in the replay memory"
    for i in range(n):
        term, trunc = bool(demos["terminated"][i]), bool(demos["truncated"][i])
        rb.add(demos["obs"][i][None], demos["next_obs"][i][None],
               np.array([[demos["act"][i]]]), np.array([demos["rew"][i]], dtype=np.float32),
               np.array([term or trunc]),
               [{"discount": float(demos["disc"][i]), "action_mask": demos["next_mask"][i],
                 "TimeLimit.truncated": trunc and not term}])
    return n
