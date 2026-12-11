#!/usr/bin/env python3
"""
set_policy.py -- permutation-equivariant ("Deep Sets") Q-network for the high level.

WHY
The high-level observation is N_MAX padded slots x F features (+ optional global
features such as arm state). A plain MLP over the flattened vector learns a SEPARATE
mapping per slot index -- the same "is this fruit a good next pick?" logic must be
learned N_MAX times from data spread thin across slots, even though slot i is just
"the i-th orange spawned" (arbitrary). This network instead scores EVERY fruit with
the SAME weights:

    phi_i   = phi(x_i)                                   per-fruit encoder (shared)
    context = [masked_mean_i(phi_i), masked_max_i(phi_i), global]   over ALIVE slots
    q_i     = head([phi_i, context])                     per-fruit scorer (shared)

RESIDUAL PRIOR (optional, 2026-10-14; off by default -> earlier models unchanged)
    Q(s, i) = head(...) - prior_weight * x_i[prior_index]
A FIXED (not learned) term added to every Q-value the network outputs -- online and target
net, acting, the Double-DQN target and evaluation alike. With prior_index = the slot's
distance-to-gripper feature, an untrained network (head ~ 0) is greedy NEAREST-FIRST, and
what the network learns is when and how far to depart from it. Only a starting point: the
objective, reward, masks and the set of representable policies are unchanged (the network
sees the same feature and can cancel the prior wherever another fruit is worth more).

LEAVE ACTION (2026-11-05, ledger R51; average-reward objective): if the action space has
n_slots + 1 actions, the last one is "leave this tree", scored from the pooled context alone:
    Q(s, leave) = leave_head(context)
It sees what is left on the tree (mean/max over the alive fruit) and the arm state, not any one
slot, so the network stays permutation-equivariant over the fruit. No prior on it. With
n_slots actions (all models before R51) the network is unchanged.

Properties: works for any number of fruit (padding/masking only for batching); adding
a per-fruit feature adds parameters once; every fruit in every transition trains the
same weights; permuting the slots permutes the Q-values (no slot-index bias).

OBS LAYOUT CONTRACT: obs = [slot_0 (F), ..., slot_{N-1} (F), global (G)], with a
per-slot alive flag at `alive_index` (1 = fruit present/selectable-candidate, 0 =
padding/picked). G = obs_dim - N*F is inferred (0 for the current hier env).

USE (SB3):
    SequencerDDQN(SetDQNPolicy, env, policy_kwargs=dict(
        n_slots=env.N_MAX_FRUIT, slot_features=env.HL_FEATURES, alive_index=8,
        net_arch=[128]), ...)
"""
from typing import Any, Dict

import torch as th
from torch import nn
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork


class SetQNetwork(QNetwork):
    """Q-network with Q(s, i) = head(phi(x_i), pooled context). Output (batch, N)."""

    def __init__(self, observation_space, action_space, features_extractor, features_dim,
                 net_arch=None, activation_fn=nn.ReLU, normalize_images=True,
                 n_slots=20, slot_features=9, alive_index=8, prior_weight=0.0, prior_index=None):
        # Skip QNetwork's flat MLP; build our own set network instead.
        BasePolicy.__init__(self, observation_space, action_space,
                            features_extractor=features_extractor,
                            normalize_images=normalize_images)
        self.net_arch = net_arch if net_arch else [128]
        self.activation_fn = activation_fn
        self.features_dim = features_dim
        self.n_slots = int(n_slots)
        self.slot_features = int(slot_features)
        self.alive_index = int(alive_index)
        self.prior_weight = float(prior_weight)
        self.prior_index = None if prior_index is None else int(prior_index)
        assert self.prior_weight == 0.0 or self.prior_index is not None, "prior needs prior_index"
        self.global_dim = int(features_dim - self.n_slots * self.slot_features)
        assert self.global_dim >= 0, "obs smaller than n_slots * slot_features"
        assert int(action_space.n) in (self.n_slots, self.n_slots + 1), \
            "one action per slot expected (+ optionally LEAVE as the last action)"
        self.has_leave = int(action_space.n) == self.n_slots + 1

        h = int(self.net_arch[0])
        self.phi = nn.Sequential(nn.Linear(self.slot_features, h), activation_fn(),
                                 nn.Linear(h, h), activation_fn())
        self.head = nn.Sequential(nn.Linear(h + 2 * h + self.global_dim, h), activation_fn(),
                                  nn.Linear(h, 1))
        if self.has_leave:                       # Q(s, leave) from the pooled context only
            self.leave_head = nn.Sequential(nn.Linear(2 * h + self.global_dim, h), activation_fn(),
                                            nn.Linear(h, 1))

    def forward(self, obs):
        x = self.extract_features(obs, self.features_extractor)          # (B, D)
        b = x.shape[0]
        n, f = self.n_slots, self.slot_features
        slots = x[:, :n * f].reshape(b, n, f)                            # (B, N, F)
        glob = x[:, n * f:]                                              # (B, G)
        alive = (slots[:, :, self.alive_index] > 0.5).unsqueeze(-1)      # (B, N, 1)
        any_alive = alive.any(dim=1)                                     # (B, 1)

        e = self.phi(slots)                                              # (B, N, h)
        cnt = alive.sum(dim=1).clamp(min=1).to(e.dtype)                  # (B, 1)
        mean = (e * alive).sum(dim=1) / cnt                              # (B, h)
        mx = e.masked_fill(~alive, -1e9).max(dim=1).values               # (B, h)
        mx = th.where(any_alive, mx, th.zeros_like(mx))                  # no fruit -> 0
        ctx = th.cat([mean, mx, glob], dim=1)                            # (B, 2h+G)

        ctx_rep = ctx.unsqueeze(1).expand(b, n, ctx.shape[1])            # (B, N, 2h+G)
        q = self.head(th.cat([e, ctx_rep], dim=2)).squeeze(-1)           # (B, N)
        if self.prior_weight:                                            # fixed residual prior
            q = q - self.prior_weight * slots[:, :, self.prior_index]
        if self.has_leave:
            q = th.cat([q, self.leave_head(ctx)], dim=1)                 # (B, N+1)
        return q

    def _get_constructor_parameters(self) -> Dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(dict(n_slots=self.n_slots, slot_features=self.slot_features,
                         alive_index=self.alive_index, prior_weight=self.prior_weight,
                         prior_index=self.prior_index))
        return data


class SetDQNPolicy(DQNPolicy):
    """DQNPolicy whose online and target Q-networks are SetQNetworks."""

    def __init__(self, *args, n_slots=20, slot_features=9, alive_index=8,
                 prior_weight=0.0, prior_index=None, **kwargs):
        # must exist before DQNPolicy.__init__ -> _build -> make_q_net
        self.set_kwargs = dict(n_slots=n_slots, slot_features=slot_features,
                               alive_index=alive_index, prior_weight=prior_weight,
                               prior_index=prior_index)
        super().__init__(*args, **kwargs)

    def make_q_net(self) -> SetQNetwork:
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return SetQNetwork(**net_args, **self.set_kwargs).to(self.device)

    def _get_constructor_parameters(self) -> Dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(self.set_kwargs)
        return data


# ── COUNT FIX (decided 2026-12-07, ROBUSTNESS_PLAN "SEQUENCER NETWORK"; NEW classes, the ones above unchanged) ──
# Mean + max pooling cannot tell 2 similar fruit from 10: the context is the same. The count variant appends
# n_alive / n_slots (the number of ALIVE slots: under the camera the seen, workable fruit only) to the context, so the
# per-fruit head and the LEAVE head can see how much is left. Computed inside the network from the alive flags: the
# observation and the env are unchanged. Still permutation-equivariant (a count is invariant to the slot order).
class SetQNetworkCount(SetQNetwork):
    """SetQNetwork with context = [masked mean, masked max, n_alive / n_slots, global]."""

    def __init__(self, observation_space, action_space, features_extractor, features_dim, net_arch=None,
                 activation_fn=nn.ReLU, normalize_images=True, **set_kwargs):
        super().__init__(observation_space, action_space, features_extractor, features_dim, net_arch=net_arch,
                         activation_fn=activation_fn, normalize_images=normalize_images, **set_kwargs)
        h = int(self.net_arch[0])
        c = 2 * h + 1 + self.global_dim                                  # context width with the count
        self.head = nn.Sequential(nn.Linear(h + c, h), activation_fn(), nn.Linear(h, 1))
        if self.has_leave:
            self.leave_head = nn.Sequential(nn.Linear(c, h), activation_fn(), nn.Linear(h, 1))

    def forward(self, obs):
        x = self.extract_features(obs, self.features_extractor)          # (B, D)
        b = x.shape[0]
        n, f = self.n_slots, self.slot_features
        slots = x[:, :n * f].reshape(b, n, f)                            # (B, N, F)
        glob = x[:, n * f:]                                              # (B, G)
        alive = (slots[:, :, self.alive_index] > 0.5).unsqueeze(-1)      # (B, N, 1)
        any_alive = alive.any(dim=1)                                     # (B, 1)

        e = self.phi(slots)                                              # (B, N, h)
        n_alive = alive.sum(dim=1).to(e.dtype)                           # (B, 1)
        mean = (e * alive).sum(dim=1) / n_alive.clamp(min=1)             # (B, h)
        mx = e.masked_fill(~alive, -1e9).max(dim=1).values               # (B, h)
        mx = th.where(any_alive, mx, th.zeros_like(mx))                  # no fruit -> 0
        ctx = th.cat([mean, mx, n_alive / float(n), glob], dim=1)        # (B, 2h+1+G)

        ctx_rep = ctx.unsqueeze(1).expand(b, n, ctx.shape[1])            # (B, N, 2h+1+G)
        q = self.head(th.cat([e, ctx_rep], dim=2)).squeeze(-1)           # (B, N)
        if self.prior_weight:                                            # fixed residual prior
            q = q - self.prior_weight * slots[:, :, self.prior_index]
        if self.has_leave:
            q = th.cat([q, self.leave_head(ctx)], dim=1)                 # (B, N+1)
        return q


class SetDQNPolicyCount(SetDQNPolicy):
    """SetDQNPolicy whose online and target Q-networks are SetQNetworkCount (the count fix)."""

    def make_q_net(self) -> SetQNetworkCount:
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return SetQNetworkCount(**net_args, **self.set_kwargs).to(self.device)
