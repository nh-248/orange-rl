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
"""
ENV_REVISION = "6-R88"
