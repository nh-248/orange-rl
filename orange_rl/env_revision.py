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
"""
ENV_REVISION = "6-R119"
# Revisions whose FULL-KNOWLEDGE definition is identical to the current one (R119 changed only the camera
# environment; check_hidden_wood_backed proves the full-knowledge modules unchanged). A pose selector
# trained under full knowledge in one of these may be used with --ll-revision <rev> (and nothing else).
FULL_KNOWLEDGE_SAME_AS = ("6-R88",)
