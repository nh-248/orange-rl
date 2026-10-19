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

## 2. Standard references (existence verified; read before citing)

| Use in the thesis | Reference | Where verified |
|---|---|---|
| Options and semi-MDPs | Sutton, Precup & Singh, "Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning", Artificial Intelligence 112, 181–211, 1999 | cs.utexas.edu reading list; UMass PDF |
| RL for semi-Markov and continuous-time problems (time-based discount) | Bradtke & Duff, "Reinforcement Learning Methods for Continuous-Time Markov Decision Problems", NeurIPS 7, 393–400 (conference 1994, often cited as 1995) | NeurIPS proceedings |
| Double DQN | van Hasselt, Guez & Silver, "Deep Reinforcement Learning with Double Q-learning", AAAI 2016 | AAAI proceedings |
| Invalid-action masking | Huang & Ontañón, "A Closer Look at Invalid Action Masking in Policy Gradient Algorithms", FLAIRS 35, 2022 (arXiv 2006.14171) | arXiv; FLAIRS proceedings. Note: it analyses POLICY-GRADIENT methods, so cite it for masking in general, not for masked Q-learning targets. |
| Set networks | Zaheer et al., "Deep Sets", NeurIPS 2017 | NeurIPS proceedings |
| Set networks in value-based RL | Huegle et al., "Dynamic Input for Deep Reinforcement Learning in Autonomous Driving" (DeepSet-Q), arXiv 1907.10994; Karch et al., "Deep Sets for Generalization in RL", arXiv 2003.09443 | arXiv |
| Learning from demonstrations (the imitation start of the sequencer) | Hester, Vecerik, Pietquin, Lanctot, Schaul, Piot, Horgan, Quan, Sendonaris, Osband, Dulac-Arnold, Agapiou, Leibo & Gruslys, "Deep Q-learning from Demonstrations", AAAI 2018 (arXiv 1704.03732) | arXiv v4 PDF; methods and hyperparameter appendix READ IN FULL 2026-10-19. Differences from our use are listed under "DQfD and our imitation start" below. |
| Large-margin loss used by DQfD | Piot, Geist & Pietquin, "Boosted Bellman residual minimization handling expert demonstrations", ECML-PKDD 2014 | cited by DQfD as the source of the margin loss; not yet looked up |
| Prioritised experience replay (the one DQfD component we leave out) | Schaul, Quan, Antonoglou & Silver, "Prioritized Experience Replay", ICLR 2016 (arXiv 1511.05952) | cited by DQfD; not yet looked up |
| Sampling-based planning | Kuffner & LaValle, "RRT-Connect: An efficient approach to single-query path planning", ICRA 2000, 995–1001 | Illinois Experts; UU PDF |
| Harvesting-robot reviews | Bac, van Henten, Hemming & Edan, "Harvesting Robots for High-value Crops: State-of-the-art Review and Challenges Ahead", J. Field Robotics, 2014. Zhou, Wang, Au, Kang & Chen, "Intelligent robots for fruit harvesting: recent developments and future challenges", Precision Agriculture, 2022 | BGU repository; Springer |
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
