# Foliage and global-camera sensor model: proposal

2026-10-13. Approved in outline by the user the same day (decisions near the end); numbers still to be calibrated. Every number here is from a geometry-only prototype (`offline_checks/camera_placement_study.py`, 80 sampled trees) with uncalibrated leaf parameters and a nominal field of view of 55 × 42.6°.

## What you have already decided

- Geometric sensor model; no rendered images in the training loop.
- Foliage is modelled.
- Global camera first; wrist camera later.
- The policy and the planner know only what the sensor reported.
- Contact with unseen fruit is possible and penalised.
- No overhead mount looking down on the canopy.

## What the prototype showed

**1. Where the leaves are matters more than how many there are.** With leaves placed only along the upper side of the branches, a low or side camera still saw 87% of reachable fruit at 426 leaves per tree, against 88% with no leaves. The fruit hang below the branches in clear view. A real canopy carries most of its leaves on small twigs around the fruit, which the simulated branch skeleton does not have. Leaves have to be placed around the fruit as well.

**2. With leaves around the fruit, visibility responds smoothly to density.** Share of reachable fruit that is seen (at least half visible) / partly visible / fully hidden, in %:

| foliage | leaves per tree | low, left side | mid height, left-behind | tripod 1.2 m, left-behind |
|---|---|---|---|---|
| none | 0 | 88 / 6 / 3 | 86 / 8 / 3 | 88 / 7 / 3 |
| branch leaves all around (150 per metre) | 399 | 81 / 11 / 4 | 75 / 17 / 5 | 63 / 26 / 10 |
| + 4 twig leaves per fruit | 448 | 71 / 19 / 6 | 63 / 26 / 8 | 54 / 30 / 14 |
| + 8 twig leaves per fruit | 496 | 63 / 27 / 7 | 55 / 31 / 11 | 46 / 37 / 16 |
| + 12 twig leaves per fruit | 544 | 54 / 34 / 9 | 50 / 34 / 13 | 42 / 38 / 20 |
| branch 300 per metre + 16 twig leaves | 992 | 40 / 42 / 15 | 35 / 40 / 22 | 29 / 37 / 32 |

(The remainder in each cell is fruit outside the field of view.)

**3. The low mount on the left side is best at every foliage level,** and the higher the camera, the more it loses to leaves. That supports your decision not to look down on the canopy.

**4. The current mount, (0, 0.30, 0.055) tilted 37° up, would see about 4% of the reachable fruit** on the simulated tree. The reachable canopy is almost overhead of it.

## Proposed foliage model

- **Leaves are flat discs** (radius 3 cm to start), generated once per tree from the tree's seed, so the same tree always has the same leaves.
- **Two populations:**
  - *Branch leaves:* around every lateral, and at half density on the outer half of every scaffold; 2–15 cm from the branch axis, in all directions.
  - *Twig leaves:* a set number per fruit, 5.5–12 cm from the fruit centre, in random directions and orientations.
- **Two knobs:** branch leaves per metre and twig leaves per fruit. Three conditions for the experiments (sparse, medium, dense). Until the real tree is measured, medium is "150 per metre + 8 per fruit" (63% seen from the low left mount).
- **Leaves block the camera only.** They are not obstacles for the arm or the planner; the arm passes through foliage. *(Assumption for you to confirm.)*
- **Not spawned in Gazebo.** Hundreds of leaf entities per tree would make resets far slower. Leaves live in the sensor model only. A visual-only version can be added later for figures.

## Proposed sensor model (global camera)

1. **When:** one observation at the start, and one after every carry, while the arm is parked at the basket and out of the camera's way.
2. **Visibility:** for each fruit, the share of 9 rays from the camera that reach it without crossing a leaf, a branch, another fruit or the arm; zero if outside the field of view or the 0.2–3.0 m depth window.
3. **Detection:** a fruit is detected if its visible share exceeds a threshold drawn once per fruit from the detector's measured miss curve. The scene is static, so a fruit that is not detected stays undetected until the view of it changes (a fruit in front is picked). There is no frame-to-frame luck. *(Assumption for you to confirm.)*
4. **Position:** detected position = true position + noise, larger for partly visible and for distant fruit.
5. **Fruit map:** detections persist. The sequencer chooses among detected fruit only.
6. **Planner:** its scene holds detected fruit only, so undetected fruit can be touched (contact penalty).
7. **Wood:** assumed known to the planner, as if the tree's structure had been scanned once before harvesting. Sensing the wood from depth is a separate, larger problem. *(Assumption for you to confirm; it is the one place the planner knows more than the fruit sensor reports.)*
8. **Scoring:** clearance is still measured against the TRUE reachable fruit, so fruit that are never seen count as not picked.

## Calibration against your real tree

Four measurements, all at the chosen mount:

| measurement | sets |
|---|---|
| camera intrinsics at 640 × 480 | the field of view |
| count the fruit on the tree; in one camera image, count how many are clear / partly hidden / not visible | the foliage density (matched to the "seen / partly / hidden" shares above) |
| run the detector on 30–50 tagged photos | the miss curve by visibility level |
| compare detected 3D positions with measured ones for ~10 fruit | the position noise |

## Camera mount

**Recommended:** low on the left side (the side away from the basket), at about (−0.9, −0.3, 0.10) m in the robot base frame, tilted up about 25° and turned about 50° toward the tree. It is about 1.3 m from the canopy centre.

**Alternative** if a floor-level mount is awkward: (−1.0, −0.3, 0.6) on a short tripod, level, turned about 53° toward the tree.

Both need the camera turned toward the tree (a pan), not only a tilt. Re-check with the real intrinsics before fixing it.

## What a fixed global camera can and cannot test

With a fixed camera and leaves that do not move, what is hidden at the start mostly stays hidden. Only about 7% of fruit sit behind another fruit, so picking reveals little. The global-camera stage therefore tests:
- how much throughput is lost when the fruit map is incomplete and noisy;
- whether the rules and the learned sequencer degrade differently;
- how often unseen fruit get touched.

It gives a policy little to gain by acting in order to see more. That part of RQ3 needs the wrist camera, which sees different fruit depending on where the arm goes. I recommend building the stages in your order (global first), and treating the wrist stage as part of the main plan, not an extra, if time allows.

## Detector retraining (as I understood "start fresh")

Once the mount is fixed:
1. Collect new images of the real leafy tree (and the artificial one) from that mount.
2. Use one class, `orange` (the current set has three: `1`, `Orange`, `orange`).
3. Split by scene, so augmented copies of one photo never sit on both sides. Aim for at least 100 validation and 100 test images, each fruit tagged clear / partly hidden / mostly hidden.
4. Retrain YOLOv8m; report recall for each visibility level.

## Decisions (user, 2026-10-13)

| question | decision |
|---|---|
| Leaves block the camera but not the arm? | **Yes.** |
| Where and how dense are the leaves? | **Match a real small orange tree** (see below). |
| Wood known to the planner? | **Known, as a starting point only.** The preferred end state is that the planner knows only the wood the camera has seen. Pinned as the next step after the first perception runs. |
| Detection fixed per view? | Explained to the user (a still scene gives the same detections every time; re-rolling at each look would make hidden fruit appear by chance). Proposed: fixed per view. |
| Mount | **Whichever gives the better view: low on the left side**, (-0.9, -0.3, 0.10) m, up ~25 deg, turned ~50 deg toward the tree. Confirm with the real intrinsics. |
| "Start fresh and retrain" | **The fruit detector**, as assumed above. |
| Wrist camera | **Part of the main plan**, after the global-camera stage (pinned). |
| Global camera mount (2026-10-15) | **Fixed relative to the robot base, never moved or tilted during operation.** New mount (R18): fixed angled bracket at (−0.57, −0.19, 0.07), tilt 35°, pan −30°, 16:9 colour stream. |
| What a contact reveals (2026-10-15) | **Option A, strict.** Contact can only happen with an UNDETECTED fruit (wood and detected fruit are in MoveIt's scene). The attempt fails and its time is charged, but the touched fruit stays unknown, because no sensor at this stage would report it. The robot only knows that its target's attempt ended in a contact (failure features). Revisit with the wrist camera. Wood contacts will be modelled separately, and more harshly, once wood is known only from the camera. |

## Matching a real small orange tree

Figures found so far (cultivar descriptions and a growers' magazine; check the sources before citing them in the thesis):

- **Leaf size.** Sweet-orange leaves are about 8-12 cm long and 4.6-6.4 cm wide (five cultivar descriptions: 109.8 x 63.7 mm, 122 x 52 mm, 105 x 48 mm, 110.4 x 53.2 mm, 76.7 x 46.1 mm). The model leaf becomes an ELLIPSE of about 10 x 5 cm (about 39 cm2), not the 3 cm disc of the prototype.
- **Leaf count.** About 30-40 leaves per fruit is the figure given for adequate fruit growth (30 reported as sufficient for 'Salustiana' sweet orange). For a tree with 12 fruit that is a floor of roughly 360-480 leaves; a healthy ornamental tree may carry many more. The prototype's "medium" condition (about 500 leaves per tree) is at that floor.
- **Where fruit and leaves sit.** The young bearing wood, and with it the fruit, drifts to the outside of the canopy; the simulated tree already places fruit on the outer half of the laterals.

Placement rule to implement: leaves sit on short shoots, alternately along the shoot, on the laterals and at the fruit (a fruit hangs at the end of a leafy shoot). This replaces the prototype's "random shell around the fruit".

**Measurements needed from your tree** to set the numbers (about 20 minutes with a ruler and a phone):
1. Length and width of 10 leaves.
2. On 3 fruit-bearing shoots: shoot length, number of leaves, spacing between leaves.
3. For 5 fruit: how many leaves lie within about 10 cm of the fruit.
4. A rough total: number of leafy shoots on the tree x leaves per shoot.
5. Photos of the whole tree from the front, from the left side and from below the canopy.

Sources:
- https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/PP29824 ('Florida EV2')
- https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/PP34721 ('OLL-20')
- https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/PP26087 ('OLL-8')
- https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/PP37550 ('N14-10')
- https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/PP21224 ('N7-3')
- https://citrusindustry.net/2026/06/02/leaf-quantity-matters-fruit-quality/ (30-40 leaves per fruit)
- https://www.scielo.br/j/rbf/a/9PjCPsHZk8CbMtZDJsJYpbK/abstract/?lang=en ('Salustiana', 30 leaves)
- https://journals.flvc.org/edis/article/download/121684/128458/212960 (bearing wood drifts to the outside of the canopy)

## Work once approved

| step | effort |
|---|---|
| foliage generator + visibility function + offline tests | 1–2 days |
| perception environment (fruit map, masks, planner scene, contacts) + offline tests | 3–4 days |
| rules under perception on the held-out trees; sequencer training | 2–3 nights of runs |
| wrist-camera stage | about a week, after the above |
