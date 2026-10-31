# Literature notes: novelty gap and Chapter 2 themes

Search run 2026-10-11 (web search, about 25 queries). **Read this first:**

- **Abstracts only.** Most entries were read from the abstract or a search summary. Read the full text before citing anything in the thesis.
- **Four sources could not be opened** (publisher pages blocked). Their details come from search summaries only and are marked "not read".
- **A web search is not a systematic review.** A proper database search (Scopus, Web of Science, IEEE Xplore) is still needed before writing "to our knowledge, no prior work…".
- **Several of the closest papers are from mid-2026.** The field is moving, so re-check close to submission.

## 1. Where the gap is and is not

### Already done by others (do not claim as novel)

| Topic | Closest work found | What it does |
|---|---|---|
| Planning the picking sequence | Kurtser & Edan 2020 | Travelling-salesman planning of sensing and harvesting tasks for a sweet-pepper robot; reports a 12% cost reduction. Not read (summary only). |
| Learned task planning for harvesting | Li, Xie, Xiong & Feng 2023 | Multi-agent RL (Markov game) for a FOUR-arm harvester: sequence and allocation across arms; simulation and orchard tests. Occlusion between fruit is not mentioned in the abstract. |
| Learned task planning, multi-arm | "Dynamic Task Planning for Multi-Arm Apple-Harvesting Robots Using LSTM-PPO" (Agriculture 2025); "Dynamic Task Planning for Multi-Arm Harvesting Robots Under Multiple Constraints Using Deep RL" (Horticulturae 2025) | PPO with LSTM for multi-arm coordination and picking sequences. Not read (summaries only). |
| Hierarchical RL in harvesting | Li, Shi, Zhao & Xiong 2026 (IROS 2026) | Strawberry clusters. The high level decides whether to SEPARATE obstacles or GRASP; the low level controls the motion. Simulation 96.7%, real 71.7–88.3%. |
| RL for the whole harvesting process | Miao, Li & Xiong 2026 (IROS 2026) | Strawberry: obstacle separation, detachment, placement. A shared policy plus impedance control; heuristic logic coordinates the phases. |
| Occlusion-aware ordering by a hand-written rule | Hu et al. 2026, HarvestPoint-ACT (submitted to ROBIO 2026) | A scheduler ranks detected fruit by OCCLUSION and TRAVEL distance and RE-RANKS after every attempt; the motion is an imitation-learned policy. 88% success, 75% under heavy occlusion, on a canopy mock-up. No RL. |
| Occlusion-aware approach by learning | Ren & Miao 2026 (Sensors) | A network predicts the next viewing direction and occlusion probability for approaching one fruit; pure simulation. About the approach path, not the order among fruit. |
| Exposing occluded fruit | Subedi et al. 2025, "Find the Fruit" | RL to move stems and leaves aside to reveal fruit; zero-shot sim-to-real, up to 86.7% success. |
| Sequence planning in clustered fruit | Dai et al. 2024, "3MSP2" (Comput. Electron. Agric. 225) | Sequential picking planning for clustered tomatoes from multiple views. Not read (summary only). |
| Harvest-order planning, multi-arm | Zion et al. 2014 (Comput. Electron. Agric. 103) | Melon harvester with several Cartesian arms; graph-colouring and heuristic assignment. |
| Active perception for occluded fruit | Menon et al. 2023 (NBV-SC, IROS); Zeng et al. 2022 (ICRA) | Next-best-view planning on a UR5e with an RGB-D camera, using shape completion; deep RL for next-best-view. |

### Not found in this search (the candidate gap)

No paper was found that does all of the following together:

1. a **single arm** choosing the **order** among fruit that **occlude one another**;
2. the order **learned**, formulated as a **semi-Markov decision process** over "harvest fruit i" options with **time-based discounting**, on top of feasibility-masked pose selection;
3. compared with **heuristic orders** (nearest-first, occlusion-weighted, "clear the blocker first") on **throughput within a time budget**;
4. evaluated both with **full knowledge** and under **partial observation**.

**How to phrase it safely:** "Existing work either plans the sequence by optimisation or hand-written rules, or learns it for multi-arm allocation, or uses hierarchy to decide between separating and grasping. Whether a learned order improves single-arm throughput over occlusion-aware heuristics, and how that depends on what the robot can observe, has not been quantified." Keep "to our knowledge" out until the database search is done.

**Two consequences for the thesis:**

- **The heuristic baselines are well grounded.** The occlusion-plus-travel ranking with re-ranking after each attempt (Hu et al. 2026) is the same family as the λ-weighted and keystone baselines. Cite it as the state-of-the-art rule the learned sequencer is measured against.
- **"Hierarchical RL for harvesting" alone is not a novelty claim.** It exists (Li et al. 2026). The distinguishing points are WHAT the high level decides (the order among fruit, not separate-versus-grasp), the time-based SMDP formulation and the full-versus-partial observation comparison.

### Contribution wording (2026-10-22, supersedes the phrasing above for the deck and thesis)

> Harvest sequencing has so far been treated largely as a routing problem. Fruit, and sometimes sensing actions, are ordered to minimise travel or a known action cost, either by travelling-salesman planning (Kurtser & Edan, 2020) or by learned routing for single- and multi-arm harvesters. Alternatively, they are ranked after each attempt by a fixed rule of occlusion and distance (Hu et al., 2026). For a single arm that returns each fruit to a collection basket, this framing breaks down. Every pick starts and ends at the basket, so there is no travel between fruit to optimise. Throughput is decided instead by quantities that are not known in advance: whether a fruit can currently be planned to, how long an attempt actually takes once failures are included, and which other fruit picking it frees. This thesis therefore learns the harvest order from execution outcomes rather than planning it from distances. A set-based (permutation-equivariant) sequencer, trained with a time-based semi-Markov discount on the robot's real cycle time, chooses the next fruit among those the arm can currently plan to, and a feasibility-masked pre-grasp selector chooses how to approach it. It is evaluated against the best hand-written orders on held-out, procedurally generated trees, first with full knowledge of the fruit and then with camera-based perception. The thesis establishes when learning the harvest order improves throughput over hand-written rules, and when it does not.

- **Why this survives a viva:** no component is claimed as new. The claim is a contrast with named prior work (routing, known costs, fixed rules), backed by a structural argument (the basket removes travel between fruit) and by data. It holds whatever the result.
- **Must still check:** Kurtser & Edan 2020 in full. If their action costs include plan failures or fruit freeing other fruit, narrow "known in advance".
- **With the wrist camera (final thesis):** the same contribution extends to "the order also decides where the wrist camera gets to look". Do not claim "the order is the only way to change what is seen". With a fixed camera only about 7% of fruit hide behind other fruit (R12, FOLIAGE_PROPOSAL).

### Added 2026-10-22 (search summaries unless marked; read before citing)

| Topic | Source | What it does / why it matters to us |
|---|---|---|
| Sequencing of sensing + harvesting (closest prior work) | Kurtser & Edan, "Planning the sequence of tasks for harvesting robots", Robotics and Autonomous Systems 131, 103591, 2020 | TSP formulation; sensing actions included; **re-planned online** as sensor data arrive; ~12% cost reduction against **random** order; lab + greenhouse, sweet pepper. Publisher page blocked (403); not read. |
| Cycle-time breakdown of a real harvester (supports the basket argument) | Arad et al., "Development of a sweet pepper harvesting robot" (SWEEPER), J. Field Robotics 37, 2020, doi 10.1002/rob.21937 | Average cycle 24 s per fruit, **about half of it logistics** (carrying and placing fruit). Cite when arguing that with a basket the cycle, not travel between fruit, dominates. |
| Approach-direction selection (prior work for the low level / RQ1) | Kurtser, Ringdahl & Edan, "Strategies for selecting best approach direction for a sweet-pepper harvesting robot", TAROS 2017 | Best approach = least obstructed direction, compared with trying directions until one succeeds. Same question as our masked pose selection. |
| Approach strategies (low level / RQ1) | Ringdahl, Kurtser & Edan, "Evaluation of approach strategies for harvesting robots: case study of sweet pepper harvesting", J. Intelligent & Robotic Systems, 2019, doi 10.1007/s10846-018-0892-7 | Compares approach strategies on a real harvester. Check the authors/year in the PDF. |
| DRL for picking order: review | AgriEngineering 7(7), 208, 2025 (MDPI review) | Cites a pointer-network actor–critic that solves picking order as a **3-D TSP**, and DRL picking-order planning for clustered kiwifruit. Find the two primary papers through it. |
| Learned routing for harvesting | pointer-network actor–critic, 3-D TSP picking sequence (primary paper not yet identified; via the review above) | The "learned routing" family our contribution is contrasted with. |
| Multi-arm, learned sequence | "Dynamic Task Planning for Multi-Arm Harvesting Robots Under Multiple Constraints Using Deep RL", Horticulturae 11(1), 88, 2025 | Two-agent Markov game with self-attention; −10.7% / −3.1% execution time for 25 / 50 targets against traditional methods (static simulation). Already in section 1; numbers added. |
| Dual-arm, learned | MAPPO dual-arm picking strategy, MDPI 2025 (one of Sustainability 18(2), 829 or Agronomy 15(11), 2565; identify which) | Reports 15.11% path optimisation and 92.3% success, in simulation. Another "path" objective. |
| Graph-based scheduling from images | Bigi, Politecnico di Milano MSc thesis, 2023 | Graph attention network predicting the strawberry picking schedule from visual input; Franka Emika arm. |
| Heuristic scheduling, multi-arm | "Fast Heuristic Scheduling and Trajectory Planning for Robotic Fruit Harvesters with Multiple Cartesian Arms", arXiv 2505.10028, 2025 | Optimisation/heuristic scheduling baseline family (multi-arm). |
| Hierarchical planning (non-RL) | "Hierarchical Tri-manual Planning for Vision-assisted Fruit Harvesting with Quadrupedal Robots", arXiv 2409.17116, 2024 | Two-stage hierarchy: viewpoint waypoint by optimisation, then a fixed arm sequence. Hierarchy without learning. |
| Simple order rules on a real robot | Robofruit, "Autonomous Strawberry Picking Robotic System", arXiv 2301.03947, 2023 | Tests min/max-distance ordering rules; argues that target choice raises success and reduces later occlusion; cites Kurtser & Edan 2020. |
| View planning for occlusion (moving camera) | "Enhanced View Planning for Robotic Harvesting: Tackling Occlusions with Imitation Learning", arXiv 2503.10334, 2025 | Viewpoint policy learned from human demonstrations. Relevant to the wrist-camera stage. |
| Clearing occluders | Dual-arm harvesting thesis, Université de Montpellier (esploro record "Robots à deux bras pour la …") | One arm pushes blocking branches aside before picking. |
| Grasping occluded fruit | arXiv 2506.14066, 2025 | Reconstructs occluded strawberry shape from partial point clouds to grasp directly. |
| Hierarchical RL, ground fruit | TAMUCC thesis "Autonomous harvesting via hierarchical reinforcement learning in dynamic environments" | DDPG/PPO agents for goal-reaching and obstacle avoidance; collects fallen fruit; no fruit-order selection. Already listed as unread. |

### Added 2026-10-31: what happens to the fruit between picks (decides whether order is routing)

Search summaries only; read before citing. Question (user, 2026-10-31): do other harvesters return to a container after every pick, or go fruit to fruit?

| Fruit handling | Source | What it says |
|---|---|---|
| Vacuum tube carries the fruit away; the arm goes fruit to fruit | Zhang et al., "System Design and Control of an Apple Harvesting Robot", arXiv 2010.11296 (2020); "Algorithm Design and Integration for a Robotic Apple Harvesting System", arXiv 2203.00582 (2022); dual-arm follow-up arXiv 2506.05714 (2025) (Michigan State) | Vacuum end effector; picked apples drop to a conveyor and a bin, so the arm never carries them. About 3.5 s per fruit (press report). The dual-arm coordination cuts harvest time 28% vs one arm. |
| Gripper with internal storage for several fruit | Xiong et al., "Design and Evaluation of a Novel Cable-Driven Gripper with Perception Capabilities for Strawberry Picking Robots", ICRA 2018, arXiv 1804.09771 | The gripper stores several strawberries "to reduce travel time for the manipulator arm"; 10.6 s per strawberry including all procedures. |
| Multi-arm kiwifruit, scheduled across arms | Williams et al., Biosystems Eng. 181, 140–156, 2019 (doi 10.1016/j.biosystemseng.2019.03.007); J. Field Robotics 2019 (doi 10.1002/rob.21890) | 4 arms, dynamic fruit scheduling; 5.5 s then 2.78 s per fruit. How fruit leave the gripper not confirmed in the summaries (check the full text). |
| Each fruit placed in a container (star topology, like ours) | Arad et al. 2020, SWEEPER (see above) | About half of the 24 s cycle is logistics (carrying and placing the fruit). |
| Picking order as a TSP | Kurtser & Edan 2020 (above); citrus, single arm, IEEE Trans. Robotics and Automation 1991 (joint-space geodesic distances as TSP costs; estimated and exact distances gave nearly the same order; author/title to confirm); apple, Agronomy 15(5) 1230, 2025 (SOM + genetic algorithm for the picking path); multi-arm: arXiv 2505.10028 (2025), dual-arm strawberry MIP arXiv 2507.04240 | These all assume travel between fruit, i.e. the fruit leaves the arm without a trip to a container. |

**Reading for the thesis:** the sequencing literature is routing BECAUSE those robots (vacuum tubes, catching devices, in-gripper storage) go fruit to fruit. A single parallel gripper that must place every fruit (SWEEPER, our UR5e + 2FG7) has a star topology, where travel between fruit disappears and the order only decides which picks fit in the time budget (ledger R38). Human citrus pickers use a picking bag and go fruit to fruit, emptying the bag into a bin only when it is full; they do NOT walk to the bin after each fruit.

## 2. Standard references (existence verified; read before citing)

| Use in the thesis | Reference | Where verified |
|---|---|---|
| Options and semi-MDPs | Sutton, Precup & Singh, "Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning", Artificial Intelligence 112, 181–211, 1999 | cs.utexas.edu reading list; UMass PDF |
| RL for semi-Markov and continuous-time problems (time-based discount) | Bradtke & Duff, "Reinforcement Learning Methods for Continuous-Time Markov Decision Problems", NeurIPS 7, 393–400 (conference 1994, often cited as 1995) | NeurIPS proceedings |
| DQN (the base algorithm) | Mnih et al., "Human-level control through deep reinforcement learning", Nature 518, 529–533, 2015 | known reference, added 2026-10-31; look up before citing |
| Double DQN | van Hasselt, Guez & Silver, "Deep Reinforcement Learning with Double Q-learning", AAAI 2016 | AAAI proceedings |
| Dueling networks (NOT used; say why in Methods) | Wang, Schaul, Hessel, van Hasselt, Lanctot & de Freitas, "Dueling Network Architectures for Deep Reinforcement Learning", ICML 2016 (arXiv 1511.06581) | known reference, added 2026-10-31; look up before citing |
| Invalid-action masking | Huang & Ontañón, "A Closer Look at Invalid Action Masking in Policy Gradient Algorithms", FLAIRS 35, 2022 (arXiv 2006.14171) | arXiv; FLAIRS proceedings. Note: it analyses POLICY-GRADIENT methods, so cite it for masking in general, not for masked Q-learning targets. |
| Set networks | Zaheer et al., "Deep Sets", NeurIPS 2017 | NeurIPS proceedings |
| Set networks in value-based RL | Huegle et al., "Dynamic Input for Deep Reinforcement Learning in Autonomous Driving" (DeepSet-Q), arXiv 1907.10994; Karch et al., "Deep Sets for Generalization in RL", arXiv 2003.09443 | arXiv |
| Learning from demonstrations (the imitation start of the sequencer) | Hester, Vecerik, Pietquin, Lanctot, Schaul, Piot, Horgan, Quan, Sendonaris, Osband, Dulac-Arnold, Agapiou, Leibo & Gruslys, "Deep Q-learning from Demonstrations", AAAI 2018 (arXiv 1704.03732) | arXiv v4 PDF; methods and hyperparameter appendix READ IN FULL 2026-10-19. Differences from our use are listed under "DQfD and our imitation start" below. |
| Large-margin loss used by DQfD | Piot, Geist & Pietquin, "Boosted Bellman residual minimization handling expert demonstrations", ECML-PKDD 2014 | cited by DQfD as the source of the margin loss; not yet looked up |
| Prioritised experience replay (the one DQfD component we leave out) | Schaul, Quan, Antonoglou & Silver, "Prioritized Experience Replay", ICLR 2016 (arXiv 1511.05952) | cited by DQfD; not yet looked up |
| Sampling-based planning | Kuffner & LaValle, "RRT-Connect: An efficient approach to single-query path planning", ICRA 2000, 995–1001 | Illinois Experts; UU PDF |
| Harvesting-robot reviews | Bac, van Henten, Hemming & Edan, "Harvesting Robots for High-value Crops: State-of-the-art Review and Challenges Ahead", J. Field Robotics, 2014. Zhou, Wang, Au, Kang & Chen, "Intelligent robots for fruit harvesting: recent developments and future challenges", Precision Agriculture, 2022 | BGU repository; Springer |
| Learned solvers for routing problems (why the TSP is a problem, not an RL method; the "learned routing" family) | Bello, Pham, Le, Norouzi & Bengio, "Neural Combinatorial Optimization with Reinforcement Learning", arXiv 1611.09940, 2016. Kool, van Hoof & Welling, "Attention, Learn to Solve Routing Problems!", ICLR 2019 (arXiv 1803.08475) | known references, added 2026-10-22; look up before citing |
| Exact TSP by dynamic programming (an optimisation upper bound if one is built) | Held & Karp, "A dynamic programming approach to sequencing problems", J. SIAM 10(1), 196–210, 1962 | known reference, added 2026-10-22; look up before citing |
| Policy-gradient alternative (MaskablePPO discussion, future work) | Schulman, Wolski, Dhariwal, Radford & Klimov, "Proximal Policy Optimization Algorithms", arXiv 1707.06347, 2017; MaskablePPO in sb3-contrib (Stable-Baselines3 contrib, software) | known reference, added 2026-10-22; cite with Huang & Ontañón for masking |
| Related problem outside agriculture | Kurenkov et al., "Visuomotor Mechanical Search: Learning to Retrieve Target Objects in Clutter", arXiv 2008.06073 | arXiv |

Useful figures from Bac et al. 2014 for the introduction (check them in the paper):
- average harvest success 66%;
- average cycle time 33 s;
- none of 50 reviewed robots commercialised.

### DQfD and our imitation start: what we take and how we differ (for the Methods chapter)

All DQfD values below are from the paper (arXiv 1704.03732v4, Algorithm 1 and Supplementary Material).

**What we take from DQfD:**
- pretraining on demonstrations only, before any interaction;
- the combined TD + large-margin loss, `J_E = max_a [Q(s,a) + l(a_E,a)] − Q(s,a_E)`;
- demonstrations kept permanently in the replay memory;
- the margin loss applied to demonstration samples during interaction as well, and not to self-generated data;
- the margin loss with the same weight in both phases (`λ2 = 1.0`).

| aspect | DQfD (Hester et al. 2018) | our imitation start (2026-10-19) |
|---|---|---|
| task | Atari (42 games), pixel input, 18 actions per step | high-level fruit sequencer: each action is an option (harvest fruit i via the frozen low-level policy); per-fruit feature sets; illegal fruit masked |
| demonstrator | a human player; 5,574 to 75,472 transitions per game | a hand-designed rule (nearest-first) playing 100 training trees, about 700 transitions; more can be generated on demand |
| losses | 1-step double-Q + n-step double-Q (n = 10, λ1 = 1.0) + large margin (λ2 = 1.0) + L2 regularisation (λ3 = 1e-5) | 1-step masked, SMDP-discounted double-Q + large margin (λ = 1.0). **No n-step loss, no L2 term.** |
| margin | l = 0.8 (rewards log-scaled: r = sign(r) log(1+\|r\|)) | l = 8.0, i.e. DQfD's 0.8 scaled to our reward of 10 per pick, which is not log-transformed |
| max in the margin loss | over all actions | over the **legal** actions only (masking) |
| extra ranking examples | none | each demonstrated state also yields margin-only examples with a random subset of fruit hidden, labelled by the rule (possible because the expert is a known rule) |
| pretraining length | 750,000 mini-batch updates | 6,000 updates |
| replay sampling | proportional **prioritised** replay (α = 0.4, β0 = 0.6), with a demonstration bonus (ε_d = 1.0 vs ε_a = 0.001) so demonstrations are sampled more often | **uniform** sampling, no demonstration bonus: the share of demonstrations in a batch is their share of the memory, so it falls as the agent's own data grows |
| demonstration storage | never overwritten | the same in effect: the demonstrations sit at the start of a 5,000-transition memory that a 2,500-decision run never fills |
| exploration during interaction | ε-greedy, ε = 0.01 | ε-greedy from 0.2 down to 0.05 over the first 30% of training |
| target network update | every 10,000 steps | every 500 decisions |
| network | dueling convolutional network | Deep Sets set network over fruit (no dueling head) |
| discount | γ = 0.99 per step | 0.95 per 10 s of modelled robot time (SMDP, varying option durations) |

**Main consequence of uniform sampling.** In DQfD the demonstration bonus keeps demonstrations a large, roughly steady share of every batch, so the margin's pull stays strong throughout. In ours their share falls from 100% at the start towards roughly 20% by decision 2,500 (about 700 of 3,200 stored transitions), so the pull weakens over training. This is a deliberate simplification: no other run in the thesis uses prioritised replay, which keeps the from-scratch / prior / imitation comparison clean. It should be stated as a difference from DQfD and as a possible extension.

## 3. Still to do

- [ ] Database search (Scopus / Web of Science / IEEE Xplore) with terms: harvesting AND (sequence OR order OR scheduling) AND (reinforcement learning OR learned); harvesting AND hierarchical reinforcement learning; harvesting AND semi-Markov.
- [ ] Read in full: Li et al. 2023 (multi-arm MARL); Li et al. 2026 (hierarchical strawberry); Hu et al. 2026 (HarvestPoint-ACT); Kurtser & Edan 2020; Dai et al. 2024 (3MSP2).
- [ ] Open the four unread sources: Kurtser & Edan 2020; Dai et al. 2024; the Horticulturae 2025 multi-arm paper; the Texas A&M–Corpus Christi thesis "Autonomous harvesting via hierarchical reinforcement learning in dynamic environments".
- [ ] Citrus-specific harvesting robots and RL (only one path-planning paper surfaced; search further).
- [ ] Masked Q-learning targets: find a reference that treats masking in VALUE-based methods.
- [ ] (2026-10-22) Read in full, in this order: Kurtser & Edan 2020 (decides the contribution wording); Arad et al. 2020 (SWEEPER cycle-time breakdown); Kurtser, Ringdahl & Edan 2017 and Ringdahl et al. 2019 (approach direction, for RQ1); the AgriEngineering 2025 review (to find the pointer-network 3-D TSP and kiwifruit DRL papers); Robofruit 2023.
- [ ] (2026-10-22) Identify the MAPPO dual-arm paper (Sustainability 18(2) 829 or Agronomy 15(11) 2565) and the SCAU journal paper (doi 10.7671/j.issn.1001-411X.202206024) that came up in the picking-order search.

## Sources

- https://arxiv.org/abs/1704.03732 (Hester et al., Deep Q-learning from Demonstrations, AAAI 2018; PDF read 2026-10-19)

- https://arxiv.org/abs/2303.00460 (Li, Xie, Xiong & Feng 2023)
- https://doi.org/10.3390/horticulturae11010088 (multi-arm, multiple constraints, 2025; not read)
- https://doi.org/10.3390/agriculture15060588 (multi-arm LSTM-PPO, 2025; not read)
- https://arxiv.org/abs/2607.13799 (Li, Shi, Zhao & Xiong 2026)
- https://arxiv.org/abs/2607.14708 (Miao, Li & Xiong 2026)
- https://arxiv.org/abs/2608.18446 (Hu et al. 2026, HarvestPoint-ACT)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC13306637/ (Ren & Miao 2026)
- https://arxiv.org/abs/2505.16547 (Subedi et al. 2025)
- https://www.sciencedirect.com/science/article/abs/pii/S0921889020304310 and https://cris.bgu.ac.il/en/publications/planning-the-sequence-of-tasks-for-harvesting-robots/ (Kurtser & Edan 2020; not read)
- https://www.sciencedirect.com/science/article/abs/pii/S016816992400694X (Dai et al. 2024, 3MSP2; not read)
- https://cris.bgu.ac.il/en/publications/harvest-order-planning-for-a-multiarm-robotic-harvester-2/ (Zion et al. 2014)
- https://tamucc-ir.tdl.org/items/4aa0ff76-42a8-4cff-8f08-1bba829d8747 (TAMUCC thesis; not read)
- https://arxiv.org/pdf/2209.15376 (NBV-SC) and https://www.hrl.uni-bonn.de/publications/zeng22icra.pdf (Zeng et al. 2022)
- https://www.cs.utexas.edu/~shivaram/readings/b2hd-SuttonPS1999.html (Sutton, Precup & Singh 1999)
- https://proceedings.neurips.cc/paper/1994/hash/07871915a8107172b3b5dc15a6574ad3-Abstract.html (Bradtke & Duff)
- https://ojs.aaai.org/index.php/AAAI/article/view/10295 (van Hasselt, Guez & Silver 2016)
- https://arxiv.org/abs/2006.14171 (Huang & Ontañón)
- https://papers.nips.cc/paper/6931-deep-sets (Zaheer et al. 2017)
- https://arxiv.org/pdf/1907.10994 (Huegle et al. 2019) and https://arxiv.org/abs/2003.09443 (Karch et al. 2020)
- https://experts.illinois.edu/en/publications/rrt-connect-an-efficient-approach-to-single-query-path-planning/ (Kuffner & LaValle 2000)
- https://cris.bgu.ac.il/en/publications/harvesting-robots-for-high-value-crops-state-of-the-art-review-an/ (Bac et al. 2014)
- https://link.springer.com/article/10.1007/s11119-022-09913-3 (Zhou et al. 2022)
- https://arxiv.org/pdf/2008.06073 (Kurenkov et al. 2020)
- https://arxiv.org/pdf/2207.10457 and https://arxiv.org/pdf/2304.09617 (two further harvesting surveys, not yet read)

Added 2026-10-22:
- https://onlinelibrary.wiley.com/doi/10.1002/rob.21937 (Arad et al. 2020, SWEEPER)
- https://www.researchgate.net/publication/342155873_Planning_the_sequence_of_tasks_for_harvesting_robots (Kurtser & Edan 2020)
- https://cris.iucc.ac.il/en/publications/strategies-for-selecting-best-approach-direction-for-a-sweet-pepp/ (Kurtser, Ringdahl & Edan 2017)
- https://link.springer.com/content/pdf/10.1007/s10846-018-0892-7.pdf (approach strategies, JIRS)
- https://mdpi-res.com/d_attachment/agriengineering/agriengineering-07-00208/article_deploy/agriengineering-07-00208.pdf (AgriEngineering 2025 review)
- https://www.mdpi.com/2071-1050/18/2/829 and https://www.mdpi.com/2073-4395/15/11/2565 (one is the MAPPO dual-arm paper; identify)
- https://journal.scau.edu.cn/en/article/pdf/preview/10.7671/j.issn.1001-411X.202206024.pdf (SCAU paper; identify)
- https://www.politesi.polimi.it/retrieve/534dffff-b419-4cf1-871d-b3a87c859fb3/2023_05_Bigi.pdf (Bigi 2023)
- https://arxiv.org/html/2505.10028v1 (multi-Cartesian-arm heuristic scheduling)
- https://arxiv.org/abs/2409.17116 (tri-manual quadruped planning)
- https://arxiv.org/pdf/2301.03947 (Robofruit)
- https://arxiv.org/pdf/2503.10334 (view planning by imitation learning)
- https://esploro.umontpellier.fr/esploro/outputs/doctoral/Robots-à-Deux-Bras-pour-la/9992045409311 (Montpellier dual-arm thesis)
- https://arxiv.org/pdf/2506.14066v1 (occluded strawberry shape completion)
- https://arxiv.org/abs/1611.09940 (Bello et al. 2016); https://arxiv.org/abs/1803.08475 (Kool et al. 2019); https://arxiv.org/abs/1707.06347 (Schulman et al. 2017)
- https://arxiv.org/pdf/2010.11296 and https://arxiv.org/pdf/2203.00582 and https://arxiv.org/html/2506.05714v1 (MSU apple, vacuum tube)
- https://arxiv.org/pdf/1804.09771 (Xiong 2018, strawberry gripper with storage)
- https://researchcommons.waikato.ac.nz/handle/10289/13355 and https://www.x-mol.com/paper/5773484 (Williams 2019, kiwifruit)
- https://independent.academia.edu/UPeiper (citrus TSP, IEEE TRA 1991)
- https://www.mdpi.com/2073-4395/15/5/1230/htm (apple picking path, Agronomy 2025)
- https://arxiv.org/html/2505.10028v1 (multi-arm Cartesian scheduling) and https://web3.arxiv.org/pdf/2507.04240 (dual-arm strawberry)
