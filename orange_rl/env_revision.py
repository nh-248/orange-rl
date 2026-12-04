"""The exact environment DEFINITION (ledger R59/R60). A tiny module on purpose: shell scripts
(supervise.sh) and paths.py read it without importing ROS.

Bump ENV_REVISION with ANY change to the environment definition (tree generator, geometry, blocking
rules, time model, observation / action layout, reward meaning) BEFORE any run. Every reused artefact
is stamped with it (provenance.py) and every output goes to its own results folder
experiment_results/env<ENV_REVISION>/ (paths.py), so revisions are never mixed.
History: 6-R46 (65 mm) -> R50 (spacing) -> R56 (clusters) -> R58 (obs 329) -> R59 (no escape after a drop)
-> R61 (fruit to fruit: back out along the executed approach trail when the move to park fails)
-> R79 (2026-11-15: the catch net under the canopy is a MoveIt obstacle, box from the desk top to
   0.25 m = real top 0.20 m + 0.05 m margin, footprint x -0.75..0.75, y 0.25..1.25; R76, user decision).
-> R85 (2026-11-15: releasing the fruit: drop <= 0.30 m onto a padded surface; fruit to fruit carries the
   fruit down before release, or to the basket when no catching surface is below; the stepped net with a
   low apron y 0.10..0.25, real top 0.05 m, MoveIt 0.10 m, R84; user decisions).
-> R88 (2026-11-16: the state-validity check keeps the attached gripper (is_diff), so census goals, the
   deposit check, back-outs / retraces, the stand-off and the carry-down see the gripper; R87, user decision).
-> R119 (2026-11-27, CAMERA environment only; the full-knowledge code path is unchanged: N11 hidden wood
   (the planner knows only the wood segments the camera has seen or the arm has touched; unseen wood on
   the path is a firm contact; wood is visual-only in Gazebo there) and N12 backed fruit (a fruit with
   wood behind it, directly or through one neighbour, is a firm contact; PROVISIONAL estimates of
   2026-11-23); user decisions 2026-11-19 / 11-23, approved 2026-11-27).
-> R124 (2026-11-29, BOTH conditions; user decisions 2026-11-29): (1) camera: after a FIRM contact the arm stops
   where the contact becomes firm (the earliest along the path), reverses along its executed path to the
   attempt's start (time = to the stop + the same back), and only then does the touched object enter the
   planner's map (R120; before, it entered with the arm against it and every next plan failed); (2) both:
   the SAFETY NET -- before every plan / execution the simulated arm must be still (it sometimes oscillates
   while holding, a simulator artefact, R121-R123), wall time only, the time model unchanged; the Cartesian
   request plans from the actual state. No 6-R119 result was kept (its first run was stopped after 3 trees).
-> R137 (2026-12-03, CAMERA environment only; the full-knowledge code path is unchanged: user decision 2026-12-03,
   R135): the STEP AWAY -- after every change of the planner's fruit map (a touch, a look, the first look), if MoveIt
   finds the arm's current state in collision with MAPPED FRUIT, tool0 steps straight away from them (only those
   fruit exempt along the step, the end fully valid, wood never exempt, time charged). Before, a fruit mapped
   against the arm (after a touch in the canopy, tree 9006; or a camera estimate + FRUIT_MARGIN, tree 9054) made
   every plan fail for the rest of the tree. PROVISIONAL constants: STEP_AWAY_DISTS (0.02, 0.04, 0.06) m,
   STEP_AWAY_MAX_JOINT 0.35 rad. The tree generator is unchanged (its home / park check already uses the true
   fruit). Camera results of 6-R124 (R134-R136) stay 6-R124; the camera pose runs are re-run in 6-R137.
"""
ENV_REVISION = "6-R137"
# Revisions whose FULL-KNOWLEDGE definition is identical to the current one (R119 changed only the camera
# environment; check_hidden_wood_backed proves the full-knowledge modules unchanged). A pose selector
# trained under full knowledge in one of these may be used with --ll-revision <rev> (and nothing else).
FULL_KNOWLEDGE_SAME_AS = ("6-R124",)   # R137 changes the camera environment only (check_step_away_bump)
# R124 (user 2026-11-29: "Re-evaluate, don't retrain"): revisions whose trained POLICIES (pose selectors and
# sequencers, all trained under full knowledge) may be EVALUATED in the current revision with
# --policies-from <rev> -- never trained on or resumed. The fix removed a simulator artefact, not part of
# the task. Recorded in each evaluation's META (policies_from).
POLICIES_VALID_FROM = ("6-R88",)
