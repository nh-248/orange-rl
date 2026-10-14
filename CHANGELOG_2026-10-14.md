# Changelog 2026-10-14: DDS stalls fixed; Gazebo link guard

## What was stalling the runs

Two stalls the same day, both at the moment the Wi-Fi interface (wlo1) changed:
- 13:22: an automatic Wi-Fi reconnect stopped HL seed 1 at decision 2,385;
- 15:12: a switch to the "EUE 1" network stopped the seed-0 evaluation.

CycloneDDS was still affected by interface changes with `ROS_LOCALHOST_ONLY=1`. Processes kept running but could no longer reach each other ("ddsi_udp_conn_write ... failed", then "spawn_entity service unavailable").

## Fixes

- **DDS pinned to loopback (outside the repo).**
  - New file `~/cyclonedds_lo.xml`: interface `lo`, multicast off, peer 127.0.0.1, up to 100 participants.
  - `~/.bashrc`: `CYCLONEDDS_URI` now points to that file, replacing the two `ROS_LOCALHOST_ONLY=1` lines. Backup: `~/.bashrc.bak_2026-10-14`.
  - Verified: the seed-0 evaluation kept running through six Wi-Fi drops between 16:20 and 16:26.
- **Gazebo link guard** (`ClusterOrangeApproachEnv`, used by every spawn in the env chain).
  - *Patience:* each spawn waits up to `SPAWN_WAIT_S = 30` s for the service and `SPAWN_REPLY_S = 15` s for the reply (both were 5 s). A healthy Gazebo answers immediately, so normal runs lose no time.
  - *Guard:* `SPAWN_LOST_AFTER = 3` failures in a row, with no reply in between, raise `GazeboLinkLost`. Any reply resets the count, including a rejection.
  - *Effect:* the exception leaves `model.learn()` / the evaluation before the next checkpoint. Broken episodes are never trained on or saved, and rerunning the same command resumes from the last checkpoint or the saved per-arm and per-model results.
  - *Why it was needed:* after the 13:22 stall the trainer limped on at about 20 decisions per 40 minutes. A stall lasting a few hours overnight would have written broken episodes into the next 500-step checkpoint.
- **Evaluation: learned-model results are saved per finished model** (`run_hier_eval_only.py`). Each result is keyed by the model file's name and modification time, so a rerun after a stall keeps finished models.

## Data affected by the stalls

- **HL seed 0:** trained without a stall; clean.
- **HL seed 1:**
  - The TensorBoard point at decision 2,405 (14:00) spans the stall. Its failed-option share was 25%, against 0–9% before it. Discard that point.
  - Resuming from checkpoint 2,000 logs decisions 2,000–2,405 a second time into `tb_hier_v5/seed1_1`. When exporting thesis figures, keep the latest value at each step.
  - The checkpoint itself was saved at 11:47, before the stall, and is clean.
- **Census cache:** `census_cache_eval.json` was rewritten at 15:12. All 30 trees still match the rules run (same fruit count; every reachable fruit still has an IK solution).

**Checks:**
- `check_gazebo_guard.py` 13/13 (new);
- `check_tree_fallback` 12, `check_perception_env` 30, `check_deposit_seed` 7, `check_scene_purge` 7, `check_census_cache` 9;
- `check_hier_baselines` 24.

## Addendum 1: R17 result, tree split, residual nearest-first prior

- **R17** (results ledger): the learned sequencer, seed 0, cleared 77.6% within 214 s against nearest-first's 80.3%, a difference of −2.8 (−5.5 to −0.3). It is level with quickest, lam0.5 and keystone.
- **Tree split (user decision):** trees 9000–9029 are now VALIDATION trees. The final tables use 90 fresh TEST trees, 9100–9189 (`OPEN_ITEMS.md`). The test-set switch in `run_hier_eval_only.py` is not coded yet.
- **Residual nearest-first prior (user approved).**
  - *Policy:* `SetQNetwork` takes `prior_weight` and `prior_index`. Q = network − prior_weight × slot[prior_index], a fixed term with no parameters, used in the online and target nets, when acting, in the Double-DQN target and in evaluation. The defaults are 0 / None, so v5 models load and behave exactly as before.
  - *Environment:* `ClusterFullTreeHierEnv.HL_DIST_INDEX = 12` names the existing dist_to_tool feature. No behaviour change.
  - *Trainer:* `run_hier_experiments.py --prior` uses `PRIOR_WEIGHT = 6.0` per metre on that feature, with its own names (`hier_v6r*`, `results_hier_v6r.csv`, `tb_hier_v6r`; `hier_v6rp*` with `--perception`). Everything else is as in v5 (reward, budget, exploration 0.3, 3,000 decisions, network), so v5 is the from-scratch comparison.
  - *Evaluation:* `run_hier_eval_only.py --prior` evaluates the v6r models against the saved rule results.
  - *How the weight was set (before training, not tuned on results):*
    - one pick delayed by one option (34 s) costs 10 × (1 − 0.95^3.4) = 1.6 in Q;
    - the median gap between the two fruit nearest the basket on the validation trees is 0.063 m;
    - that gap is set to be worth a quarter of a delayed pick, giving 6.3 → 6.0 per m.
  - *Untrained behaviour:* the untrained sequencer is greedy nearest-first. The check confirms this on 50/50 states with the real observation code and the real nearest-first rule.
- **Checks:** `check_residual_prior.py` 11/11 (new); `check_learner_fixes` 5/5; `check_hier_baselines` 24; `check_perception_env` 30; `check_gazebo_guard` 13.

## Addendum 2: training snapshots (user approved)

- **What changed:** `ResumeCheckpoint` takes an optional `snapshot_stem`. The high-level trainer passes `<prefix>_snap_seed<N>`, and a copy of the model is kept at every 500-decision checkpoint (`_step<N>.zip`, named by the true step, also across a resume). The low-level trainer is unchanged.
- **Why:**
  - v5 seed 0's smoothed reward peaked around decision 2,000 and fell by 3,000;
  - its decision-2,004 model beat the decision-3,000 model by +2.1 points (−2.5 to +6.9) on the validation trees.
  - v6r keeps 3,000 decisions, so the comparison with v5 is clean. The snapshots at 1,500 / 2,000 / 2,500 / 3,000 are evaluated on the validation trees to choose the training length for the remaining seeds.
- **Not yet done:** the evaluation does not pick up snapshots yet (a `--snapshots` option is needed in `run_hier_eval_only.py`).
- **Checks:** `check_snapshots.py` 5/5 (new); `check_residual_prior.py` 11/11.
