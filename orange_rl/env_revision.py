"""The exact environment DEFINITION (ledger R59/R60). A tiny module on purpose: shell scripts
(supervise.sh) and paths.py read it without importing ROS.

Bump ENV_REVISION with ANY change to the environment definition (tree generator, geometry, blocking
rules, time model, observation / action layout, reward meaning) BEFORE any run. Every reused artefact
is stamped with it (provenance.py) and every output goes to its own results folder
experiment_results/env<ENV_REVISION>/ (paths.py), so revisions are never mixed.
History: 6-R46 (65 mm) -> R50 (spacing) -> R56 (clusters) -> R58 (obs 329) -> R59 (no escape after a drop)
-> R61 (fruit to fruit: back out along the executed approach trail when the move to park fails).
"""
ENV_REVISION = "6-R61"
