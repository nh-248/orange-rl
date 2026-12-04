# Novelty check: where the study stands against published work (2026-12-04)

Written by agri-ws-17 at the user's request ("is our novelty really a novelty … it looks more like a comparison").
**Scope and limits:** a targeted web search (about 12 searches, 3 full abstracts / papers read), NOT a systematic review.
Several sources are 2026 preprints; some full texts could not be read (paywall / 403). Every claim below should be
confirmed against Scopus / IEEE Xplore / Google Scholar before it goes into the thesis. Our numbers are labelled by
revision (6-R124 = the fixed simulator; ledger IDs in brackets).

---

## Q1. Harvest-cycle design: basket (return after every pick) vs fruit to fruit (release at the tree)

**What exists.**
- *Pick-and-catch* (apple): a picking arm drops the fruit into a second robot's catcher near the detachment point. It
  cut average cycle time by more than 50% versus pick-and-place, in lab tests on an artificial tree (reported in the
  survey by Droukas et al., J. Intell. Robot. Syst. 107:21, 2023; original paper not retrieved).
- An apple harvester whose arm drops fruit from above a "dropping component" without returning home, explicitly to
  shorten the cycle (Zhang et al., J. Field Robotics 2024).
- Monash apple robot: median 12.6 s per apple at half speed, about 9 s in "streamlined pick-and-drop" scenarios.
- Field cycle times of current systems: 5–8 s per fruit (MSU dual-arm apple, 5.97 s; modular dual-arm 7.53 s per arm),
  with return travel a modest share (1.35 s of 5.27 s in one negative-pressure system).

**Reading.** "Not returning to a basket after every pick is faster" is **already known qualitatively**. Our cycle
result (full knowledge: fruit to fruit − basket +30.2 fruit/h, +17.8% [R127 / R129]; camera: +18.7, +8.8 to +28.7,
+13%, nearest vs nearest [R135]) is not new on its own.

**What could still be ours.**
- The same system compared under the same constraints, including the bruise-safe release (carry-down to a padded
  catch surface ≤ 30 cm).
- How the advantage **changes with partial observability**: the camera narrows it, −6.2 nearest vs nearest, n.s.
  [R135]. We found no paper on this.
- How the cycle interacts with order and pose choice.
- This needs real-robot timing to be credible.

---

## Q2. Learned picking order and learned approach pose

**What exists (closest first).**
- **Lang, Li & Chai, IJCAI 2026 (tomato).** A two-level RL framework: "Path RL" (DDPG) scores the picking order to
  reduce travel and occlusion; "Posture RL" picks the approach direction on the reachable hemisphere.
  - Simulation (Unity greenhouse): ≈ 20% faster than a geometry / A* method, > 30% faster than a left-to-right baseline.
  - Real robot (EC60 arm): 7.2 s per fruit, 91% success, compared with eight systems' *published* numbers (not re-run).
  - **This is structurally very close to our hierarchy** (sequencer + pose selector). Our framework is NOT novel in
    structure.
- Multi-arm apple / horticulture task planning with RL (MARL; PPO; LSTM-PPO; Horticulturae 2025, Agriculture 2025,
  arXiv 2303.00460). These report RL beating a fixed-sequence heuristic, mostly through recovery from failed picks.
- Pose / approach learning in clutter: strawberry hierarchical RL for push-vs-grasp (arXiv 2607.13799); two-phase
  approach / grasp RL (DRFW-TQC); occlusion-aware target and grasp-point selection (HarvestPoint-ACT, arXiv
  2608.18446); Push-or-Avoid (Agriculture 2026, obstacle-aware harvesting; full text not read).
- Sequencing as a TSP with nearest-neighbour or metaheuristics (apple, sweet pepper: ≈ 12% cost reduction from
  sequencing; SOM-GA). We found no head-to-head of nearest-neighbour against a learned sequencer.

**Reading.**
- Published learned methods are mostly compared with WEAK baselines: left-to-right, fixed sequence, or other systems'
  published numbers on different hardware.
- **Our results differ:** against STRONG, fairly tuned heuristics, learning shows no measurable gain.
  - Full knowledge: the learned sequencer ties nearest-first [R127 / R129]; no order rule beats nearest-first [R133];
    the pose selector ≈ shortest ≈ random, with oracle headroom ≈ 1–1.5 fruit/h (6-R88, R103).
  - Camera: the pose selector ties shortest (−4.7 basket, +0.8 fruit to fruit, n.s.); no measurable ceiling; the
    selector agrees with the oracle LESS often than chance (6-R124 preview, R139).
- That contrast, plus the **oracle ceilings and measured noise floors**, is the most defensible contribution we found
  no direct counterpart for: *"against strong heuristics, how much can learning gain in harvest decisions, at most?"*

---

## Q3. Simulators with occlusion / partial observability

**What exists.**
- OrchardBench (arXiv 2607.06337, Jul 2026): GPU-parallel apple orchard on the Newton engine; L-system trees;
  compliant, breakable branches; stem detachment forces; moving foliage occlusion; wrist depth camera; metrics for
  completeness, throughput and damage by canopy zone; an analytic baseline only.
- Gazebo / ROS custom environments: view planning under occlusion with a UR5e + wrist RGB-D (arXiv 2503.10334,
  imitation learning); strawberry viewpoint optimisation with deep RL (arXiv 1903.02074).
- Find the Fruit (Isaac Lab, arXiv 2505.16547): learn to move leaves and stems to expose fruit; zero-shot sim-to-real.
- Gazebo Plants (Cosserat-rod plant interaction; a tool, not a benchmark).

**Reading.** "A harvest simulator with occlusion" is not new, and OrchardBench is a strong recent benchmark.
**Possibly distinctive in ours** (to verify in a proper search):
- hidden fruit AND hidden wood found by contact, with a brush-vs-firm severity rule;
- the reverse-out after a firm contact and the step away;
- a planner map built only from what was seen or touched.

Contact-as-information under occlusion did not appear in this search.

---

## Q4. When to leave a tree (the learner's LEAVE action, average reward)

No published stopping rule for "when should the arm leave this tree" was found; sources only frame throughput as
fruit / time. **A possible gap**, but our results have not yet isolated the value of leaving (the headline learned
models tie the rules, which pick until done).

---

## Assessment and recommendations

1. **As it stands the study is mainly a rigorous comparison.** Its framework (two-level sequencer + pose selector) has
   a close 2026 counterpart (Lang et al., IJCAI), and the cycle-design advantage is known qualitatively.
2. **The strongest publishable angle we can defend now:** a strong-baseline, headroom-bounded evaluation of learning in
   harvest decisions, across two cycle designs and two knowledge levels. In contrast to work that reports RL gains
   against weak baselines, our gains vanish against nearest-first / shortest-move, and the oracle shows little room.
   To sharpen it:
   - (a) add one WEAK baseline of the kind the literature uses (e.g. left-to-right / fixed order), evaluation only,
     about 1.5 h per cycle, to show learning beats weak baselines but not strong ones (proposal; the user decides);
   - (b) keep the pre-set rules, noise floors and test trees;
   - (c) more than 2 seeds where a learner is the claim.
3. **The cycle-design result** becomes a contribution if it is backed by real-robot timing on the rig (a few measured
   cycles of each kind) and framed around how partial observability changes it.
4. **A methods contribution** still needs a learner that wins where there is headroom. The candidates, in order:
   - the camera-trained pose selector with the hidden-corridor input (N5; fruit to fruit is where the oracle came
     closest, +10.6, −0.0 to +20.8 [R139]);
   - active perception with the wrist camera (no simple rule exists for "where to look");
   - possibly the leave-the-tree decision.
5. **Before the thesis claims novelty:** a systematic search (Scopus / IEEE Xplore / Web of Science; terms below), and
   reading Lang et al. 2026, OrchardBench, Push-or-Avoid and the original pick-and-catch paper in full. Discuss the
   framing with the supervisor.

Suggested search terms: "harvesting robot" AND (sequence OR "picking order") AND (reinforcement OR heuristic);
"catch" OR "drop" AND "cycle time" AND harvesting; occlusion AND "partial observability" AND harvesting AND simulation;
"robotic harvesting" AND (stopping OR "time budget" OR throughput).

## Sources (as found; verify before citing)
- Lang, Li, Chai, "Learning to Harvest: VR-Guided Expert Behaviour Capture for Decision Modelling in Agricultural Robots", IJCAI 2026: https://ijcai.org/proceedings/2026/404
- Droukas et al., "A Survey of Robotic Harvesting Systems and Enabling Technologies", J. Intell. Robot. Syst. 2023: https://arxiv.org/abs/2207.10457
- Zhang et al., "An automated apple harvesting robot—From system design to field evaluation", J. Field Robotics 2024: https://onlinelibrary.wiley.com/doi/full/10.1002/rob.22268
- Dual-arm apple harvesting robot field evaluation: https://arxiv.org/html/2506.05714v1 ; modular dual-arm: https://arxiv.org/html/2606.14089
- Negative-pressure apple harvester field evaluation: https://www.mdpi.com/2077-0472/16/7/717
- Monash apple robot: https://www.monash.edu/engineering/about/news/articles/2021/advanced-core-processing-new-robot-technology-appealing-for-apple-growers
- Multi-arm RL task planning: https://arxiv.org/abs/2303.00460 ; https://doi.org/10.3390/horticulturae11010088 ; https://doi.org/10.3390/agriculture15060588
- Strawberry hierarchical RL (obstacle separation): https://arxiv.org/abs/2607.13799 ; DRFW-TQC: https://doi.org/10.3390/agriengineering7070208 ; HarvestPoint-ACT: https://arxiv.org/pdf/2608.18446 ; Push-or-Avoid: https://www.mdpi.com/2077-0472/16/6/670
- Sequencing: apple TSP / nearest neighbour: https://arxiv.org/pdf/2203.00582 ; sweet pepper task sequencing: https://cris.bgu.ac.il/en/publications/planning-the-sequence-of-tasks-for-harvesting-robots/ ; SOM-GA: https://www.mdpi.com/2073-4395/15/5/1230 ; dual-arm strawberry scheduling: https://arxiv.org/html/2507.04240v1
- Simulators: OrchardBench: https://arxiv.org/abs/2607.06337 ; view planning (Gazebo, UR5e): https://arxiv.org/pdf/2503.10334 ; strawberry viewpoint RL: https://arxiv.org/html/1903.02074 ; Find the Fruit: https://arxiv.org/html/2505.16547v3 ; Gazebo Plants: https://arxiv.org/pdf/2402.02570
- Review of field-tested harvesting robots: https://link.springer.com/article/10.1007/s11119-022-09913-3
