# Literature: contact weights, detachment force, picker benchmark (agri-ws-17, 2026-12-06)

For the contact-aware objective (user 2026-12-06: weights "from the citrus bruising literature"), the knock-off estimate and the
discussion chapter. **Scope: a targeted web search (≈ 10 searches), not a systematic review**. Values are as reported in the
sources found; test methods differ. Verify every row in the full paper before it goes into the thesis.

## 1. Fruit detachment force (citrus, sweet orange)
| quantity | value | source / notes |
|---|---|---|
| Valencia, pull test (tensile, near the calyx, along the branch) | abscission zone A 66.6 N; zone C 88.7 N; peel tear 99.3 N (means) | "Fruit abscission pattern of 'Valencia' orange with canopy shaker system", Sci. Hortic. (UCO repository PDF) |
| Valencia, older pull data | max ≈ 22.8 lb (≈ 101 N); mean bonding force > 15 lb (≈ 67 N) through the season | Ismail, "Seasonal variation in bonding force…", Proc. Fla. State Hort. Soc. |
| "loose" vs "tight" fruit cut-off | 6 kgf (≈ 59 N) | JASHS 149(5), 2024 (HLB pre-harvest drop) |
| trend | detachment force falls during maturation; lower with HLB symptoms | HortScience 51(4), 2016 |
| bend / twist modes | **not found** | gap |
| **For the knock-off estimate:** | pull force ≈ 60–100 N (mature Valencia); bend / twist usually need less force than a straight pull, so 60 N is a conservative-high bound and a lower range (e.g. 30–60 N) should be in the sensitivity | assumption to state |

## 2. Stem / fruit-on-stem stiffness
- **Not found for citrus.** Citrus shaker papers model the fruit-peduncle system as a (double) pendulum or a thin beam (UPV repository; canopy-shaker limb modelling), without a usable lateral stiffness. Blue honeysuckle / olive / coffee models exist (beam / pendulum, FEA) but are not transferable.
- **Proposal:** an ASSUMED stiffness range for the knock-off estimate (e.g. a lateral push stiffness of 0.5–5 N/mm once the stem's give is used up), reported as a sensitivity band. That is a modelling assumption, flagged as such.

## 3. Fruit compression and damage thresholds (orange)
| quantity | value | source / notes |
|---|---|---|
| whole-fruit compression firmness | ≈ 41 N/mm (same paper also reports ≈ 100 N/mm elsewhere: treat with caution); failure ≈ 1,046 N at 25.6 mm | "Physical and frictional properties of orange and sweet lemon" |
| peel puncture force | 6.3 N (rose orange); 22.6 N (another study); 15–17 N (storage study) | rose orange FEA (core.ac.uk); citrus peel framework (PMC); storage study (ResearchGate) |
| handling limit (recommendation) | ≤ 100 N ("should not exceed 100 N in picking and transport", rose orange; rupture ≈ 127 N) | "Compression characteristics and damage mechanism of rose orange" |
| bioyield stress | 0.03 MPa (distortion-energy) / 0.01 MPa (max shear) | orange transport / storage study (White Rose eprints) |
| oleocellosis mechanism | rind oil-gland rupture by impact or pressure, worse with turgid (wet) fruit; mostly cosmetic for juice, a defect for fresh market | Citrus Australia guide; HortScience 46(3), 2011 |
| drop / impact | mandarins: no oleocellosis below 0.7 m onto steel; citrus damage from > 0.3 m onto abrasive surfaces; manual harvest 47–69 g impacts, mechanical detachment +347% | shock-absorbing surfaces (Biosyst. Eng.); SciELO "Mechanical damage during harvest and loading…"; packing-line study |
| **Our release:** carry-down to ≤ 0.30 m onto a padded net (R85) | below the reported damage heights → state as compliant | — |

## 4. Damage rates of harvesting robots (citrus): a calibration anchor
| system | damage | source |
|---|---|---|
| orange-harvesting robot, field | **average 8%; occluded fruit 11%, unoccluded 6%** (wrong orientation, bruising, occlusion) | "In-Depth Evaluation of Automated Fruit Harvesting in Unstructured Environment…", Machines 12(3):151, 2024 |
| early rotating-lip end-effector | damage in 37% of attempts | ASABE Trans. 34(2), 1991 |
| vacuum orange end-effector | no visible damage except peel plugging at some points | CIGR journal |
| stem-cutting citrus end-effector (isolated) | 0 / 142 damaged | ScienceDirect, 2026 |

## 5. Picker benchmark and harvest cost (Florida; discussion chapter)
| quantity | value | source |
|---|---|---|
| hand-harvest productivity | 8–11 boxes / h; ≈ 9 boxes / h (90-lb box ≈ 40.8 kg); hand-picked blocks averaged 9.44 boxes / h | UF/IFAS EDIS "Measuring productivity of citrus hand harvesters…"; Rural Migration News 1998 |
| in fruit / h (assuming ≈ 0.2 kg per orange, ≈ 200 fruit per box) | **≈ 1,600–2,200 fruit / h per picker** | conversion, assumption to state |
| hand-harvest cost (2012) | ≈ $1.90–2.25 per box picked + roadside; 2007: $2.01 (pick), $2.51 (roadside) | UF/IFAS; ageconsearch |
| canopy-shaker mechanical harvest | ≈ $1.25–1.75 per box (2011/12) | UF/IFAS EDIS FE951 |
| **Our simulated single arm (6-R137 camera)** | ≈ 140–165 fruit / h → roughly **10× slower than one human picker** | R140 / R142 |

## 6. PROPOSED per-event weights (fruit lost per event; the user decides)
- **Firm fruit contact: 0.3** (the mid value).
  - Support: a firm contact presses a neighbour beyond its stem's give or against wood, where forces quickly reach the ≈ 100 N handling limit (whole-fruit stiffness ≈ 41 N/mm → 100 N at ≈ 2.5 mm once backed).
  - Calibration: our firm contacts are ≈ 19–34 per 100 picks (R144 v2), so at 0.3 that gives ≈ 6–10 damaged fruit per 100 picks, matching the field robot's **6–11%** (Machines 2024).
  - Could be split later: backed 0.5 / unbacked 0.2 (we log "backed").
- **Brush: 0.025.** A light touch below the stem's give; oleocellosis needs pressure or impact. Small but not zero for fresh market.
- **Wood: 0.125.** **NO direct literature value** (branch contact is a tree-damage and robot-wear cost, not fruit). It stays an ASSUMPTION; report it with the low / high sensitivity.
- **Release drop:** no weight (≤ 0.30 m onto a padded net, below the damage heights).

## 7. Gaps to state as limitations
Bend / twist detachment forces; citrus stem lateral stiffness; a direct citrus rind-damage threshold in force; wood-contact damage
costs; stem-end damage (plugging) per detachment method; a modern picker-productivity source (most are 10–25 years old).

## USER DECISION (2026-12-06, agri-ws-17's session): weights FROZEN ("Freeze 0.3 / 0.025 / 0.125")
- Firm fruit contact (incl. the held fruit's): **0.3**; brush: **0.025**; wood: **0.125** (an assumption; low 0.05 / high 0.20 reported as sensitivity), in fruit lost per event.
- Used in the contact-aware objective (the new class) and as the headline weights of marketable fruit/h. Low / high sets stay as sensitivity.
