// Supervisor-meeting deck: hierarchical DDQN for citrus harvesting on a UR5e (2026-10-22)
// Build: NODE_PATH=<dir with pptxgenjs 3.12> node build_supervisor_deck.js out.pptx  (uses the pptx skill's apply_theme.js)
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/home/eue/.claude/skills/synced/510fd524-026d-49a3-9991-bd7d0400aaab_d6a73730-35d7-442a-8294-c894c336a409/pptx/scripts/apply_theme.js");

const OUT = process.argv[2] || "deck.pptx";
const THEME = {
  name: "Citrus Harvest",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2A24", lt1: "FFFFFF", dk2: "1F4E3D", lt2: "EEF3EF",
    accent1: "E8812A", accent2: "2E7D5B", accent3: "7A8C83",
    accent4: "D9A21B", accent5: "B23A2E", accent6: "4F6A8A",
    hlink: "2E7D5B", folHlink: "7A8C83",
  },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";            // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Learned sequencing for robotic citrus harvesting";
pres.subject = "Supervisor meeting, October 2026";
const C = pres.SchemeColor;
const W = 13.333, H = 7.5, MX = 0.6;
const FOOT = "Supervisor meeting  ·  October 2026";

// ───────────────────────── layouts ─────────────────────────
pres.defineSlideMaster({
  title: "TITLE", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.9, fontSize: 40, bold: true, color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.15, w: 11.7, h: 1.4, fontSize: 20, color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 2.35, w: 6, h: 0.6, fontSize: 22, bold: true, color: C.accent1, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 3.0, w: 11.7, h: 1.4, fontSize: 40, bold: true, color: C.background1, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.32, w: W - 2 * MX, h: 0.85, fontSize: 32, bold: true, color: C.text2, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: MX, y: 7.03, w: 6, h: 0.3, fontSize: 10, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: 12.15, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.accent3, align: "right" },
});

// ───────────────────────── helpers ─────────────────────────
let N = 0;
const T = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "top" }, o));
function content(section, title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}
function card(s, x, y, w, h, opt) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: opt.fill || C.background2 }, line: { type: "none" }, objectName: "card" });
  let tx = x + 0.25;
  if (opt.badge !== undefined) {
    const bo = opt.compact ? 0.1 : 0.22;
    s.addShape(pres.shapes.OVAL, { x: x + 0.22, y: y + bo, w: 0.5, h: 0.5, fill: { color: opt.badgeColor || C.accent1 }, line: { type: "none" } });
    T(s, String(opt.badge), { x: x + 0.22, y: y + bo, w: 0.5, h: 0.5, fontSize: opt.badgeSize || 16, bold: true, color: C.background1, align: "center", valign: "middle" });
    tx = x + 0.9;
  }
  const hy = opt.compact ? y + 0.1 : y + 0.2, hh = opt.compact ? 0.42 : 0.55;
  if (opt.head) T(s, opt.head, { x: tx, y: hy, w: x + w - tx - 0.2, h: hh, fontSize: opt.headSize || 17, bold: true, color: opt.headColor || C.text2, valign: "middle" });
  if (opt.body) {
    const by = opt.head ? (opt.compact ? y + 0.52 : y + 0.82) : y + 0.22;
    const bx = (opt.compact && opt.badge !== undefined) ? tx : x + 0.25;
    const bh = opt.bodyH || (y + h - by - 0.15);
    T(s, opt.body, { x: bx, y: by, w: x + w - bx - 0.25, h: bh, fontSize: opt.bodySize || 14, color: C.text1, paraSpaceAfter: 4 });
  }
}
function bullets(items, size) {
  return items.map((t, i) => {
    const run = typeof t === "string" ? { text: t } : t;
    return { text: run.text, options: Object.assign({ bullet: { indent: 16 }, breakLine: i < items.length - 1, fontSize: size || 15, paraSpaceAfter: 6 }, run.options || {}) };
  });
}
function stat(s, x, y, w, big, label, color, size) {
  T(s, big, { x, y, w, h: 0.95, fontSize: size || 44, bold: true, color: color || C.accent1, fontFace: THEME.headFontFace });
  T(s, label, { x, y: y + 0.95, w, h: 0.7, fontSize: 13, color: C.accent3 });
}
const chartBase = (o) => Object.assign({
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  catAxisLabelColor: "4A5550", valAxisLabelColor: "4A5550", catAxisLabelFontSize: 11, valAxisLabelFontSize: 11,
  dataLabelFontSize: 11, dataLabelColor: "1B2A24", valGridLine: { color: "DDE4E0", size: 0.75 }, catGridLine: { style: "none" },
  showTitle: true, titleFontSize: 13, titleColor: "1F4E3D",
}, o);

// ═════════════════════════ 1. TITLE ═════════════════════════
pres.addSection({ title: "Opening" });
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Opening" });
  s.addText("Learning to sequence robotic citrus harvesting", { placeholder: "title" });
  s.addText("A hierarchical Double DQN on a UR5e: problem, simulation, results so far and the plan to March 10", { placeholder: "body" });
  T(s, "PhD progress  ·  supervisor meeting  ·  October 2026", { x: 0.8, y: 6.4, w: 8, h: 0.4, fontSize: 14, color: C.accent1, bold: true });
  s.addNotes("Purpose of the meeting: show where the project stands, the results that survived the simulator fixes, and agree the plan to the March 10 submission. Two decisions are coming up (what the learned-vs-heuristic evaluation means for RQ2, and the scope of the wrist-camera stage); I would like your input on both at the end.");
}

// ═════════════════════════ 2. AGENDA ═════════════════════════
{
  const s = content("Opening", "Today", "Agenda. About 25 minutes plus discussion. The last slide lists the questions I want your input on.");
  const items = [
    ["1", "Objective and research questions", "What the thesis asks and how each answer is validated"],
    ["2", "System and formulation", "Simulation, SMDP formulation, hierarchy, DDQN, spaces, planner"],
    ["3", "Making the simulator trustworthy", "Bugs found, fixes, and the health monitoring now in every run"],
    ["4", "Results so far", "Heuristics in the final environment; learned sequencers"],
    ["5", "Toward the real world", "Sim-to-real transfer; from full knowledge to camera-only knowledge"],
    ["6", "Plan to March 10", "Next evaluations, Gantt chart, risks, questions for you"],
  ];
  items.forEach((it, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    card(s, MX + col * 6.15, 1.5 + row * 1.75, 5.95, 1.55, { badge: it[0], head: it[1], body: it[2], bodySize: 14, badgeColor: i < 2 ? C.accent2 : (i < 4 ? C.accent1 : C.accent6) });
  });
}

// ═════════════════════════ SECTION 1 ═════════════════════════
pres.addSection({ title: "Objective and questions" });
{
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: "Objective and questions" });
  s.addText("01", { placeholder: "body" }); s.addText("Objective and research questions", { placeholder: "title" });
}
// 3. Objective
{
  const s = content("Objective and questions", "Research objective",
    "The objective in one sentence: reduce harvest cycle time by learning the order in which fruit are picked, rather than using a fixed rule. The key constraint is realism: occlusion, a real planner, a real robot, and eventually a camera instead of perfect knowledge.");
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: 1.45, w: W - 2 * MX, h: 1.95, rectRadius: 0.15, fill: { color: C.text2 }, line: { type: "none" } });
  T(s, "To what extent can a learned, hierarchical decision policy reduce the cycle time of robotic citrus harvesting on a single-arm manipulator, compared with heuristic picking orders, when fruit occlude one another and the canopy is only partially observed?",
    { x: MX + 0.45, y: 1.6, w: W - 2 * MX - 0.9, h: 1.65, fontSize: 20, italic: true, color: C.background1, valign: "middle", fontFace: THEME.headFontFace });
  const why = [
    ["Why it matters", "Harvesting robots are slow: reviewed systems average about 33 s per fruit and ~66% success (Bac et al. 2014). Cycle time decides whether robotic picking pays off."],
    ["What is new", "Sequencing as a semi-Markov decision problem over 'harvest fruit i' options, with time-based discounting, feasibility masks and a set network over a variable number of fruit."],
    ["What is measured", "Fruit harvested within a fixed time per tree, against hand-designed orders, on held-out trees, first with full knowledge and then camera-only."],
  ];
  why.forEach((w, i) => card(s, MX + i * 4.1, 3.75, 3.93, 3.0, { head: w[0], body: w[1], bodySize: 14, headColor: C.accent2 }));
}
// 4. Research questions
{
  const s = content("Objective and questions", "Four research questions",
    "RQ1 is about the low level (which approach pose), RQ2 and RQ3 about the high level (which fruit next) with full and camera-only knowledge, RQ4 about the real robot. RQ4 is not optional; it validates the time model all results depend on.");
  const rq = [
    ["RQ1", "Pose selection", "Given feasibility masking (reach, IK, collision corridor), does learning which approach pose to use reduce time per pick vs any feasible pose?", "Re-measure in final environment", C.accent6],
    ["RQ2", "Sequencing, full knowledge", "With all fruit positions known, does a learned picking order harvest more fruit within a fixed time than nearest-first and other heuristics?", "Evaluation running now", C.accent1],
    ["RQ3", "Sequencing under perception", "With fruit known only through a camera (missed, noisy detections), does the answer to RQ2 change?", "Environment built; runs next", C.accent2],
    ["RQ4", "Real-robot validation", "How well does the simulated cycle-time model match the real UR5e?", "Lab timing planned (not optional)", C.accent4],
  ];
  rq.forEach((r, i) => {
    const col = i % 2, row = Math.floor(i / 2), x = MX + col * 6.15, y = 1.45 + row * 2.75;
    card(s, x, y, 5.95, 2.55, { badge: r[0], badgeSize: 13, badgeColor: r[4], head: r[1], body: r[2], bodySize: 14, bodyH: 1.2 });
    T(s, r[3], { x: x + 0.25, y: y + 2.12, w: 5.5, h: 0.3, fontSize: 12, bold: true, color: r[4] });
  });
}
// 5. Contributions
{
  const s = content("Objective and questions", "The contribution",
    "One contribution, stated against named prior work. No component is claimed as new: DDQN, masking, Deep Sets, the SMDP discount and DQfD are cited tools. " +
    "If asked 'isn't this just DDQN?': yes, the learner is standard; the contribution is what the decision is about (feasibility and time, learned from execution) instead of distance. " +
    "Closest prior work: Kurtser & Edan 2020 (RAS 131, 103591) order sensing and harvesting actions as a TSP, re-planned online, 12% cost reduction against random order; " +
    "HarvestPoint-ACT (arXiv 2608.18446, 2026) re-ranks visible fruit by occlusion and travel distance after every attempt; " +
    "learned sequencers (pointer-network actor-critic, PPO/LSTM, MAPPO for multi-arm) optimise travel or path length. " +
    "The SWEEPER pepper robot spent about half of its 24 s cycle on logistics, i.e. carrying and placing fruit, which supports the point that with a basket the cycle, not the travel, dominates. " +
    "It holds whatever the result: a tie with the best rule under full knowledge is the 'when it does not' half.");
  // prior work -> this thesis
  card(s, MX, 1.45, 3.85, 3.35, {
    head: "Prior work: order as routing", headColor: C.accent3, bodySize: 13,
    body: "Order fruit (and views) to minimise travel or a known action cost: TSP planning (Kurtser & Edan 2020), learned routing (pointer networks, PPO, MAPPO).\n" +
          "Or rank fruit by occlusion and distance after each attempt (HarvestPoint-ACT 2026).",
  });
  s.addShape(pres.shapes.RIGHT_ARROW, { x: MX + 3.98, y: 2.85, w: 0.5, h: 0.55, fill: { color: C.accent1 }, line: { type: "none" } });
  const rx = MX + 4.62, rw = W - MX - rx;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: rx, y: 1.45, w: rw, h: 3.35, rectRadius: 0.12, fill: { color: C.text2 }, line: { type: "none" }, objectName: "card" });
  T(s, "This thesis: learn the harvest order from execution, not from distance", { x: rx + 0.3, y: 1.62, w: rw - 0.6, h: 0.75, fontSize: 19, bold: true, color: C.background1, valign: "middle", fontFace: THEME.headFontFace });
  T(s, "With one arm and a basket, every pick starts and ends at the basket: there is no travel between fruit to optimise. " +
       "Throughput is decided by what is not known in advance: can the fruit be planned to, how long does the attempt take (failures included), and which fruit does picking it free.\n" +
       "A set-based sequencer learns the order from these outcomes, choosing among the fruit the arm can currently plan to; a learned pre-grasp selector chooses each approach. Both are trained on the robot's real cycle time.",
    { x: rx + 0.3, y: 2.45, w: rw - 0.6, h: 2.25, fontSize: 14, color: C.background2, paraSpaceAfter: 6 });
  // evidence strip
  T(s, "How it is shown: evidence, not separate contributions", { x: MX, y: 5.0, w: 8, h: 0.35, fontSize: 14, bold: true, color: C.accent1 });
  const ev = [
    ["Benchmark", "procedural botanical trees; fixed validation and test trees"],
    ["Against the best rule", "paired, held-out trees; full knowledge (RQ2) and camera (RQ3)"],
    ["Pose masking", "feasibility masks do most of the pose work (RQ1)"],
    ["Real UR5e", "cycle-time model checked on the robot (RQ4)"],
  ];
  const ew = (W - 2 * MX - 3 * 0.15) / 4;
  ev.forEach((e, i) => card(s, MX + i * (ew + 0.15), 5.42, ew, 1.4, { head: e[0], body: e[1], compact: true, headSize: 15, bodySize: 12.5, headColor: C.accent2 }));
}
// 6. Validation design
{
  const s = content("Objective and questions", "How the answers are validated",
    "The validation design was fixed before learned results came in: the time budget was calibrated on the heuristics only; validation trees are used for decisions such as early stopping; the test trees are untouched until the final runs.");
  const v = [
    ["Fixed trees, paired", "30 validation trees (seeds 9000–9029) for every method and decision; 90 untouched test trees (9100–9189) for the final claims."],
    ["Time-based metric", "Share of reachable fruit picked within 214 s per tree. 214 s = when nearest-first reaches 80%; set from heuristics only, re-checked after each fix (217 s)."],
    ["Statistics", "Per-tree paired differences; 95% bootstrap intervals over trees (20,000 resamples); several training seeds per method."],
    ["Early stopping", "Snapshots every 250 decisions; the best one chosen on validation trees, never on test trees."],
    ["Simulator health", "Every evaluated tree logs failed plans, MoveIt rejections, collisions; alerts during runs; results reported with and without affected trees."],
    ["Real robot (RQ4)", "Timed picks on the physical UR5e to check the cycle-time model the metric relies on."],
  ];
  v.forEach((it, i) => {
    const col = i % 3, row = Math.floor(i / 3);
    card(s, MX + col * 4.1, 1.45 + row * 2.75, 3.93, 2.55, { head: it[0], body: it[1], bodySize: 14, headColor: C.accent2 });
  });
}

// ═════════════════════════ SECTION 2 ═════════════════════════
pres.addSection({ title: "System and formulation" });
{
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: "System and formulation" });
  s.addText("02", { placeholder: "body" }); s.addText("System and formulation", { placeholder: "title" });
}
// 7. Simulation & environments
{
  const s = content("System and formulation", "Simulation: a botanical tree, a UR5e and MoveIt",
    "Gazebo classic executes motion; MoveIt2 plans (RRTConnect) against a planning scene with the tree as collision objects; ROS2 Iron ties it together. Each tree is generated from a seed, so every method sees exactly the same trees. The environment is a chain of Gym classes, each adding one capability.");
  T(s, "Software stack", { x: MX, y: 1.4, w: 5.6, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  s.addText(bullets([
    "ROS 2 Iron · Gazebo classic · MoveIt 2 (OMPL RRTConnect)",
    "UR5e + gripper (collision box), basket beside the robot",
    "Gymnasium environments; Stable-Baselines3 (customised DQN)",
    "Each tree generated from a seed: trunk → scaffolds → laterals → fruit hanging 5–10 cm below laterals",
    "Census per tree: which fruit are reachable (IK + wood-clear approach) = denominator of the metric",
  ], 14), { x: MX, y: 1.85, w: 5.7, h: 4.9, isTextBox: true, margin: 0, valign: "top", color: C.text1 });
  T(s, "Environment chain (each adds one capability)", { x: 6.7, y: 1.4, w: 6.0, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  const chain = [
    ["Cluster", "fruit cluster picked in sequence; 12 poses, masking"],
    ["Foliage", "2 shared feeder branches as obstacles, ground"],
    ["Full tree", "botanical tree, basket, carry, time model"],
    ["Seq-bias", "fruit selection, occlusion features"],
    ["Hierarchical", "high level picks fruit; frozen low level picks pose"],
    ["Perception", "fruit known only via the camera model"],
  ];
  chain.forEach((c, i) => {
    const y = 1.88 + i * 0.82;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.7, y, w: 6.0, h: 0.66, rectRadius: 0.1, fill: { color: i >= 4 ? C.text2 : C.background2 }, line: { type: "none" } });
    T(s, c[0], { x: 6.9, y, w: 1.9, h: 0.66, fontSize: 15, bold: true, color: i >= 4 ? C.accent1 : C.text2, valign: "middle" });
    T(s, c[1], { x: 8.8, y, w: 3.8, h: 0.66, fontSize: 13, color: i >= 4 ? C.background1 : C.text1, valign: "middle" });
  });
}
// 8. Formulation
{
  const s = content("System and formulation", "Problem formulation: a semi-Markov decision process",
    "Each high-level action is an option of variable duration: try to harvest fruit i. The discount depends on how long the option took, so the learner directly trades travel and failures against time. Masks remove fruit that cannot be attempted. The episode ends when the tree is cleared or the 214 s budget runs out.");
  const rows = [
    ["State", "Per fruit: position, reachability, usable approaches (wood-only and now), blocking fruit, fruit it would free, openness, failure history, distance to gripper; plus arm state"],
    ["Action (option)", "\"Harvest fruit i\": the frozen low level tries approach poses until the fruit is picked, fails or is abandoned"],
    ["Reward", "10 per fruit picked during the option, discounted by the option's duration"],
    ["Discount", "d = 0.95^(dt / 10 s): time, not steps, sets the horizon (semi-MDP; Sutton, Precup & Singh 1999)"],
    ["Feasibility mask", "Only fruit that are known, not picked, reachable, not blocked and within retry budget can be chosen"],
    ["Episode end", "All reachable fruit resolved, or 214 s of modelled robot time used"],
  ];
  rows.forEach((r, i) => {
    const y = 1.45 + i * 0.88;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y, w: 2.9, h: 0.76, rectRadius: 0.1, fill: { color: C.text2 }, line: { type: "none" } });
    T(s, r[0], { x: MX + 0.2, y, w: 2.6, h: 0.76, fontSize: 16, bold: true, color: C.background1, valign: "middle" });
    T(s, r[1], { x: MX + 3.15, y, w: 8.9, h: 0.76, fontSize: 14, valign: "middle" });
  });
  T(s, "Target (masked Double DQN):  y = r + d · Q_target(s′, argmax over legal a′ of Q(s′, a′))", { x: MX, y: 6.66, w: 12, h: 0.3, fontSize: 13, italic: true, color: C.accent2 });
}
// 9. Why hierarchical
{
  const s = content("System and formulation", "Why a hierarchy: two different decisions",
    "Which fruit next is a long-horizon, combinatorial, time-driven decision. Which approach pose is a local geometric decision. Splitting them keeps both action spaces small, lets the time model live at the option level, and lets the low level be trained once and frozen.");
  card(s, MX, 1.45, 5.9, 3.0, { badge: "H", badgeColor: C.accent1, head: "High level: which fruit next", body: "Up to 20 fruit per decision · long horizon (whole tree) · trades travel, unblocking and failures against time · Deep Sets network, SMDP discount · this is what RQ2/RQ3 study", bodySize: 14 });
  card(s, 6.83, 1.45, 5.9, 3.0, { badge: "L", badgeColor: C.accent2, head: "Low level: which approach pose", body: "12 candidate poses (4 directions × 3 heights) + skip · short horizon (one fruit) · masked by workspace, IK and collision corridor · trained once, frozen while the high level learns (RQ1)", bodySize: 14 });
  const pros = [
    ["Smaller action spaces", "20 fruit and 13 poses instead of 20 × 13 joint actions per step"],
    ["Right time scale", "Time discount per option: the learner sees cycle time directly"],
    ["Credit assignment", "A failed pose is the low level's problem; a bad order the high level's"],
    ["Reuse", "One pose selector serves full-knowledge and perception sequencers"],
  ];
  pros.forEach((p, i) => {
    const x = MX + i * 3.08;
    T(s, p[0], { x, y: 4.8, w: 2.9, h: 0.5, fontSize: 16, bold: true, color: C.text2 });
    T(s, p[1], { x, y: 5.3, w: 2.9, h: 1.4, fontSize: 13, color: C.text1 });
  });
}
// 10. Pipeline diagram
{
  const s = content("System and formulation", "The full pipeline",
    "Loop per tree: fruit map → state → mask → sequencer chooses fruit i → pose mask → pose selector → MoveIt approach, grasp, carry → outcome and elapsed time → update scene and repeat until the tree is done. In training, each option's reward and time discount go to the replay buffer that updates the sequencer.");
  const box = (x, y, w, h, title, sub, fill, tcol) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1, fill: { color: fill }, line: { type: "none" } });
    T(s, title, { x: x + 0.1, y: y + 0.08, w: w - 0.2, h: 0.4, fontSize: 14, bold: true, color: tcol || C.text2, align: "center" });
    T(s, sub, { x: x + 0.1, y: y + 0.48, w: w - 0.2, h: h - 0.55, fontSize: 11, color: tcol || C.text1, align: "center" });
  };
  const arrow = (x1, y1, x2, y2, dashed) => s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001, flipH: x2 < x1, flipV: y2 < y1, line: { color: C.text2, width: 1.5, endArrowType: "triangle", dashType: dashed ? "dash" : "solid" } });
  const y1 = 1.55, bh = 1.25, bw = 2.25, g = 0.27;
  const top = [
    ["Tree + scene", "Gazebo tree, basket; MoveIt planning scene", C.background2],
    ["Fruit map", "perfect sensor now; camera model later", C.background2],
    ["State", "20 fruit × 14 features + arm state", C.background2],
    ["Fruit mask", "known, reachable, not blocked, retries left", C.background2],
    ["Sequencer (HL)", "Deep Sets Double DQN: one value per fruit", C.text2],
  ];
  top.forEach((b, i) => box(MX + i * (bw + g), y1, bw, bh, b[0], b[1], b[2], i === 4 ? C.background1 : undefined));
  for (let i = 0; i < 4; i++) arrow(MX + i * (bw + g) + bw, y1 + bh / 2, MX + (i + 1) * (bw + g), y1 + bh / 2);
  const y2 = 3.45;
  const bot = [
    ["Scene update", "picked fruit removed; fruit behind it freed", C.background2],
    ["Outcome + time", "picked / plan failed / contact; dt from time model", C.background2],
    ["MoveIt motion", "IK goal → RRTConnect → approach, grasp, carry", C.background2],
    ["Pose selector (LL)", "masked Double DQN, frozen; pose k or skip", C.accent2],
    ["Pose mask", "12 poses: workspace → IK → corridor → memory", C.background2],
  ];
  bot.forEach((b, i) => box(MX + i * (bw + g), y2, bw, bh, b[0], b[1], b[2], i === 3 ? C.background1 : undefined));
  for (let i = 4; i > 0; i--) arrow(MX + i * (bw + g), y2 + bh / 2, MX + (i - 1) * (bw + g) + bw, y2 + bh / 2);
  const xs = MX + 4 * (bw + g) + bw / 2;
  arrow(xs, y1 + bh, xs, y2);                                         // sequencer -> pose mask
  const x0 = MX + bw / 2;
  arrow(x0, y2, MX + (bw + g) + bw / 2 - 0.6, y1 + bh, true);        // scene update -> fruit map (loop)
  T(s, "next decision, until the tree is cleared or 214 s are used", { x: 3.8, y: 2.95, w: 4.2, h: 0.4, fontSize: 11, italic: true, color: C.accent3 });
  // learning strip
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: 5.05, w: W - 2 * MX, h: 1.75, rectRadius: 0.1, fill: { color: "FDF1E6" }, line: { color: C.accent1, width: 1, dashType: "dash" } });
  T(s, "Training only", { x: MX + 0.25, y: 5.15, w: 3, h: 0.4, fontSize: 15, bold: true, color: C.accent1 });
  const learn = [
    ["Reward + discount", "10 per pick, d = 0.95^(dt/10 s)"],
    ["Replay memory", "state, fruit, reward, next state, d, next mask (+ demonstrations)"],
    ["Double DQN update", "masked target; DQfD margin for imitation runs"],
  ];
  learn.forEach((l, i) => {
    const x = MX + 0.3 + i * 4.05;
    T(s, l[0], { x, y: 5.6, w: 3.8, h: 0.4, fontSize: 14, bold: true, color: C.text2 });
    T(s, l[1], { x, y: 6.0, w: 3.8, h: 0.7, fontSize: 12, color: C.text1 });
  });
}
// 11. Why DDQN + learners
{
  const s = content("System and formulation", "Why Double DQN, and how the two learners are built",
    "Value-based off-policy learning fits: the actions are discrete and masked, and every simulated decision costs ~14 s of wall time, so reusing experience from a replay memory matters. Double DQN removes the max-operator overestimation that plain DQN shows; with noisy returns that bias is real. Policy-gradient methods would need many more on-policy samples.");
  const why = [
    ["Discrete, masked actions", "Fruit index and pose index; illegal actions masked in the choice and in the target"],
    ["Sample efficiency", "Off-policy replay: each expensive decision (~14 s wall time) is reused many times"],
    ["Less overestimation", "Double DQN: online net selects, target net evaluates (van Hasselt et al. 2016)"],
    ["Fits the SMDP", "Per-transition discount d = 0.95^(dt/10 s) stored with each transition"],
  ];
  why.forEach((w, i) => card(s, MX, 1.45 + i * 1.32, 5.6, 1.2, { head: w[0], body: w[1], headSize: 15, bodySize: 13, compact: true }));
  T(s, "Learners", { x: 6.6, y: 1.45, w: 6, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  s.addText(bullets([
    { text: "High level: Deep Sets Q-network (Zaheer et al. 2017): the same weights score every fruit from its features plus pooled context of all fruit → works for any number of fruit, no slot-order bias" },
    { text: "Masked Double DQN target over legal next fruit; SMDP replay memory stores discount and next mask" },
    { text: "Low level: masked Double DQN over 12 poses + skip, trained first, then frozen" },
    { text: "Three ways to start the sequencer were tested (next slides): from scratch, fixed nearest-first prior, imitation (DQfD)" },
  ], 14), { x: 6.6, y: 1.95, w: 6.1, h: 4.8, isTextBox: true, margin: 0, valign: "top", color: C.text1 });
}
// 12. Observation and action spaces
{
  const s = content("System and formulation", "Observation and action spaces",
    "High-level observation: 20 fruit slots × 14 features + 9 global features = 289 numbers; slots of unknown, picked or unreachable fruit are zero. Low-level observation: 28 numbers for the current target. Actions: choose one of up to 20 fruit; choose one of 12 poses or skip.");
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 }, fontSize: 12 } });
  const cell = (t, b) => ({ text: t, options: { fontSize: 11.5, color: HEX.dk1, bold: !!b } });
  const hl = [
    [hdr("High level · per fruit (14)"), hdr("Meaning")],
    [cell("x, y, z", 1), cell("fruit position (robot base frame)")],
    [cell("reach", 1), cell("radial reach proxy from the base")],
    [cell("wood-clear / free now", 1), cell("share of approaches clear of wood; of wood + fruit")],
    [cell("blockers / unlocks", 1), cell("fruit blocking it; fruit it would free")],
    [cell("openness", 1), cell("distance to trunk and scaffolds")],
    [cell("last failure (2)", 1), cell("plan failed / contact, one-hot")],
    [cell("retries left", 1), cell("share of retry budget unused")],
    [cell("distance to gripper", 1), cell("what nearest-first sorts by")],
    [cell("alive", 1), cell("selectable now (1) or not (0)")],
    [cell("+ global (9)", 1), cell("gripper position (3) + joint angles (6)")],
  ];
  s.addTable(hl, { x: MX, y: 1.45, w: 6.4, colW: [2.4, 4.0], rowH: 0.42, border: { type: "solid", pt: 0.5, color: "D5DDD8" }, fill: { color: "FFFFFF" } });
  card(s, 7.35, 1.45, 5.38, 1.65, { head: "High-level action", body: "Pick one of up to 20 fruit slots (masked). Executes the option 'harvest fruit i'.", headSize: 16, bodySize: 14, headColor: C.accent1 });
  card(s, 7.35, 3.3, 5.38, 1.65, { head: "Low-level observation (28)", body: "target position (3), joint angles (6), feasibility of each of the 12 poses (12), offsets of 2 nearest fruit (6), fruit remaining (1)", headSize: 16, bodySize: 13, headColor: C.accent2 });
  card(s, 7.35, 5.15, 5.38, 1.6, { head: "Low-level action", body: "One of 12 approach poses (4 directions × 3 heights) or skip, after feasibility masking.", headSize: 16, bodySize: 12.5, headColor: C.accent2 });
}
// 13. Three ways to start the sequencer
{
  const s = content("System and formulation", "Three ways to start the sequencer",
    "From scratch: a random network that must discover a good order by itself. Fixed prior: Q = network − 6 × distance; it starts as nearest-first, but the 6 was hand-set, so it was retired. Imitation (DQfD, Hester et al. 2018): pretrain on 821 nearest-first decisions with a value loss and a large-margin loss, keep the demonstrations in replay and the margin on during fine-tuning. Every parameter stays learnable.");
  const opts = [
    ["v7 · from scratch", "Random network; exploration starts fully random (ε 1.0 → 0.05). Must discover a good order on its own. The reference for the ablation.", C.accent6, "current"],
    ["v6r · fixed prior (retired)", "Q = network − 6.0 × distance to gripper: starts as nearest-first. The weight was a hand-set estimate, so it was replaced by imitation.", C.accent3, "superseded"],
    ["v7i · imitation (DQfD)", "Pretrained on 821 nearest-first decisions (150 training trees): value loss + large-margin loss; demonstrations kept in replay and the margin kept on while fine-tuning.", C.accent1, "current"],
  ];
  opts.forEach((o, i) => {
    const x = MX + i * 4.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.45, w: 3.93, h: 3.45, rectRadius: 0.12, fill: { color: C.background2 }, line: { type: "none" } });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.25, y: 1.65, w: 1.5, h: 0.36, rectRadius: 0.08, fill: { color: o[2] }, line: { type: "none" } });
    T(s, o[3], { x: x + 0.25, y: 1.65, w: 1.5, h: 0.36, fontSize: 11, bold: true, color: C.background1, align: "center", valign: "middle" });
    T(s, o[0], { x: x + 0.25, y: 2.1, w: 3.45, h: 0.5, fontSize: 17, bold: true, color: C.text2 });
    T(s, o[1], { x: x + 0.25, y: 2.65, w: 3.45, h: 2.15, fontSize: 13.5 });
  });
  T(s, "Imitation start, offline checks before training", { x: MX, y: 5.15, w: 6, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
  stat(s, MX, 5.55, 2.6, "0.996", "agreement with nearest-first after pretraining (v7i seed 0; 0.25 before)");
  stat(s, MX + 3.0, 5.55, 2.6, "93–94%", "DQfD fine-tuning keeps nearest-first agreement on unseen trees (plain: 88–89%)", C.accent2);
  T(s, "Differences from the DQfD paper (stated in Methods): no n-step or L2 loss, uniform instead of prioritised replay, margin scaled to our reward (8.0), max over legal actions only, extra ranking examples from the known rule, 6,000 instead of 750,000 pretraining updates.",
    { x: 6.7, y: 5.2, w: 6.03, h: 1.6, fontSize: 12.5, color: C.accent3 });
}
// 14. Path planner
{
  const s = content("System and formulation", "How the path planner was chosen",
    "Planner choice came from benchmarks on generated trees: RRTConnect solved the same problems as the alternatives, planned fastest, gave the best expected time per pick and the only zero recheck-collision rate. Finer collision checking (0.001) removed colliding paths. The approach frame and gripper roll were benchmarked too. The 1 cm wood clearance and the nearest-posture IK goal came from later diagnostics. The real picker currently runs RRT* with 15 s planning; it should switch.");
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 }, fontSize: 12.5, align: "center" } });
  const c = (t, b) => ({ text: t, options: { fontSize: 13, color: HEX.dk1, bold: !!b, align: "center" } });
  s.addTable([
    [hdr("planner (15 trees, 142 problems)"), hdr("success"), hdr("plan time"), hdr("expected s / pick"), hdr("colliding paths")],
    [c("RRTConnect", 1), c("69%"), c("0.08 s"), c("20.9", 1), c("0%", 1)],
    [c("EST"), c("70%"), c("0.28 s"), c("22.3"), c("1%")],
  ], { x: MX, y: 1.5, w: 7.6, colW: [2.6, 1.1, 1.2, 1.5, 1.2], rowH: 0.46, border: { type: "solid", pt: 0.5, color: "D5DDD8" } });
  T(s, "A quick 4-planner benchmark first: the outcome was set by the problem, not the planner; RRTConnect fastest. All planner numbers on this slide are from env-v1 (methodology; re-measure planned).", { x: MX, y: 3.0, w: 7.6, h: 0.75, fontSize: 12, color: C.accent3 });
  const d = [
    ["Collision-check resolution 0.001", "colliding paths on recheck 12–25% → ~0–1%"],
    ["World frame, fingers horizontal", "77% plan success vs 69% (minimal rotation); trunk-side 76% vs 52%"],
    ["Nearest-posture IK goal", "closest of up to 12 IK solutions: plan success 71% → 98%"],
    ["1 cm clearance around wood", "plans never graze rigid wood; costs ~1 of 194 reachable fruit"],
  ];
  d.forEach((it, i) => {
    const y = 3.95 + i * 0.72;
    s.addShape(pres.shapes.OVAL, { x: MX, y: y + 0.1, w: 0.4, h: 0.4, fill: { color: C.accent2 }, line: { type: "none" } });
    T(s, it[0], { x: MX + 0.6, y, w: 3.6, h: 0.6, fontSize: 14, bold: true, color: C.text2, valign: "middle" });
    T(s, it[1], { x: MX + 4.25, y, w: 3.4, h: 0.6, fontSize: 12.5, valign: "middle" });
  });
  card(s, 8.6, 1.5, 4.13, 5.25, { head: "Why RRTConnect", body: "Single-query, bidirectional: grows trees from start and goal and connects them, fast in cluttered but open space like a canopy.\n\nSame success as the alternatives, the fastest plans (0.08 s), the best expected time per pick, and no colliding paths on recheck.\n\nTransfer note: the real picker currently uses RRT* with 15 s of planning (~15 s per pick); switching it to RRTConnect is part of the real-robot work.", bodySize: 13.5, headColor: C.accent2 });
}

// ═════════════════════════ SECTION 3 ═════════════════════════
pres.addSection({ title: "Simulator validity" });
{
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: "Simulator validity" });
  s.addText("03", { placeholder: "body" }); s.addText("Making the simulator trustworthy", { placeholder: "title" });
}
// 15. Validity story
{
  const s = content("Simulator validity", "Bugs found, fixed and now monitored",
    "Results before mid-October are obsolete: MoveIt's laterals were all 0.26 m long while Gazebo's were 0.15–0.30 m, so MoveIt had phantom wood and missing branch tips, and runs failed at random depending on the session. That was found from the MoveIt logs and fixed; a residual physical contact in Gazebo was removed with a 1 cm wood margin. Every run now logs per-tree health and raises alerts.");
  const steps = [
    ["Run stalls", "Wi-Fi changes broke ROS messaging; Gazebo froze after ~5–6 h", "loopback networking · guard · auto-restart supervisor"],
    ["Branch-length bug", "MoveIt laterals 0.26 m vs Gazebo 0.15–0.30 m; 0.8–20% of motions rejected by session", "true lengths in MoveIt (env-v3); old results re-measured"],
    ["Arm grazing wood", "zero-clearance plans; arm stuck shaking against rigid branches", "1 cm wood clearance in MoveIt (env-v4)"],
    ["Gripper vs fruit", "gripper resting against a neighbouring fruit after a grasp", "post-grasp retreat (env-v5, next)"],
  ];
  steps.forEach((st, i) => {
    const x = MX + i * 3.08;
    s.addShape(pres.shapes.OVAL, { x: x + 1.15, y: 1.45, w: 0.6, h: 0.6, fill: { color: i < 3 ? C.accent2 : C.accent1 }, line: { type: "none" } });
    T(s, String(i + 1), { x: x + 1.15, y: 1.45, w: 0.6, h: 0.6, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle" });
    if (i < 3) s.addShape(pres.shapes.LINE, { x: x + 1.85, y: 1.75, w: 2.25, h: 0, line: { color: C.accent3, width: 1.25, dashType: "dash" } });
    T(s, st[0], { x, y: 2.15, w: 2.9, h: 0.45, fontSize: 16, bold: true, color: C.text2, align: "center" });
    T(s, st[1], { x, y: 2.6, w: 2.9, h: 1.0, fontSize: 12.5, align: "center" });
    T(s, st[2], { x, y: 3.6, w: 2.9, h: 0.7, fontSize: 12.5, bold: true, color: i < 3 ? C.accent2 : C.accent1, align: "center" });
  });
  const rules = ["nearest", "quickest", "easiest", "lam0.5", "lam1.0", "keystone", "random"];
  s.addChart(pres.charts.BAR, [
    { name: "before margin (env-v3)", labels: rules, values: [6.9, 10.4, 6.3, 0.5, 3.6, 1.0, 2.1] },
    { name: "with 1 cm margin (env-v4)", labels: rules, values: [0.5, 0.3, 1.3, 0.8, 0.0, 1.8, 13.0] },
  ], chartBase({ x: MX, y: 4.45, w: 7.4, h: 2.45, barDir: "col", barGrouping: "clustered", chartColors: [HEX.accent3, HEX.accent2],
    title: "MoveIt motions rejected at start (%) per rule", showLegend: true, legendPos: "b", legendFontSize: 11, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMaxVal: 15 }));
  stat(s, 8.4, 4.6, 2.1, "25 → 7", "health alerts per 7-rule run (v3 → v4)", C.accent2, 32);
  stat(s, 10.6, 4.6, 2.13, "106 → 12", "failed plans on the worst tree", C.accent2, 32);
  T(s, "Random order still hits awkward poses (13%); the retreat targets this.", { x: 8.4, y: 6.3, w: 4.33, h: 0.55, fontSize: 12, color: C.accent3 });
}

// ═════════════════════════ SECTION 4 ═════════════════════════
pres.addSection({ title: "Results so far" });
{
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: "Results so far" });
  s.addText("04", { placeholder: "body" }); s.addText("Results so far", { placeholder: "title" });
}
// 16. Rules baseline R24
{
  const s = content("Results so far", "Heuristics: nearest-first is the rule to beat",
    "Seven picking orders on the 30 validation trees in env-v4, same 195 reachable fruit, one session. Nearest-first clears 78.8% within 214 s. Four other rules are statistically tied with it; easiest-first and random are clearly worse, so order matters, by about 4–6 points. This is the baseline every learned model is compared against.");
  const rules = ["nearest", "lam1.0", "lam0.5", "keystone", "quickest", "easiest", "random"];
  const vals = [78.8, 78.6, 77.3, 77.2, 76.4, 74.5, 73.2];
  s.addChart(pres.charts.BAR, [
    { name: "nearest-first", labels: rules, values: [78.8, 0, 0, 0, 0, 0, 0] },
    { name: "other rules", labels: rules, values: [0, 78.6, 77.3, 77.2, 76.4, 74.5, 73.2] },
  ], chartBase({ x: MX, y: 1.45, w: 6.8, h: 4.9, barDir: "col", barGrouping: "stacked", chartColors: [HEX.accent1, HEX.accent3],
    title: "Reachable fruit picked within 214 s (%), 30 validation trees", showLegend: false, showValue: true, dataLabelPosition: "inEnd", dataLabelColor: "FFFFFF", dataLabelFormatCode: "0.0;;;", valAxisMinVal: 60, valAxisMaxVal: 82 }));
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 }, fontSize: 12 } });
  const c = (t, b, col) => ({ text: t, options: { fontSize: 12.5, color: col || HEX.dk1, bold: !!b } });
  s.addTable([
    [hdr("rule"), hdr("vs nearest (paired, 95% CI)")],
    [c("lam1.0"), c("−0.2  (−3.6 to +3.2)")],
    [c("lam0.5"), c("−1.5  (−5.5 to +2.6)")],
    [c("keystone"), c("−1.6  (−4.6 to +1.3)")],
    [c("quickest"), c("−2.4  (−6.5 to +1.3)")],
    [c("easiest", 1), c("−4.3  (−8.8 to −0.1)", 1, HEX.accent5)],
    [c("random", 1), c("−5.6  (−8.7 to −2.3)", 1, HEX.accent5)],
  ], { x: 7.75, y: 1.5, w: 4.98, colW: [1.5, 3.48], rowH: 0.42, border: { type: "solid", pt: 0.5, color: "D5DDD8" } });
  s.addText(bullets([
    "214 s budget still valid: nearest-first reaches 80% at 217 s",
    "Same conclusion with the 4 flagged trees excluded",
    "Ledger R24 · env-v4 · 19 Oct 2026",
  ], 13), { x: 7.75, y: 4.75, w: 4.98, h: 1.6, isTextBox: true, margin: 0, valign: "top", color: C.text1 });
}
// 17. Lessons from v5/v6r (env-v3)
{
  const s = content("Results so far", "Lessons from the first learned sequencers (env-v3)",
    "Re-measured after the branch-length fix (env-v3, one session, models trained before the fix). The nearest-first prior made the learner far better than learning from scratch, but neither beat nearest-first, and both declined after about 2,000 decisions. Those three findings shaped v7: imitation instead of a hand-set prior, early stopping on snapshots, and a fair from-scratch reference in the same environment.");
  const labels = ["1,500", "2,000", "2,500", "3,000"];
  s.addChart(pres.charts.LINE, [
    { name: "v6r (nearest-first prior)", labels, values: [77.9, 80.5, 76.6, 75.3] },
    { name: "nearest-first", labels, values: [80.0, 80.0, 80.0, 80.0] },
  ], chartBase({ x: MX, y: 1.45, w: 6.6, h: 4.2, chartColors: [HEX.accent1, HEX.dk2], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 8,
    title: "v6r: reachable fruit within 214 s (%) by training decision", showLegend: true, legendPos: "b", legendFontSize: 11, valAxisMinVal: 70, valAxisMaxVal: 84, showValue: false }));
  T(s, "Validation trees, env-v3 (lateral fix, no margin). The flat line is nearest-first in the same session.", { x: MX, y: 5.75, w: 6.6, h: 0.6, fontSize: 11.5, color: C.accent3 });
  const f = [
    ["+4.5", "points: prior vs from scratch (v6r best − v5 best, CI +1.4 to +7.6)", C.accent2],
    ["+0.5", "points vs nearest-first (CI −2.4 to +3.6): a tie, not a win", C.accent1],
    ["≈2,000", "decisions: peak for both; later snapshots declined", C.accent6],
  ];
  f.forEach((it, i) => stat(s, 7.6, 1.5 + i * 1.75, 5.1, it[0], it[1], it[2]));
}
// 18. v7 vs v7i training
{
  const s = content("Results so far", "v7 and v7i in the final environment: training",
    "Both trained 2,500 decisions in env-v4 with snapshots every 250. Training-tree numbers include exploration and use random trees, so they cannot rank the methods; they show both learned stably, with no late decline this time: the best model by training reward is the last snapshot for both. A rough cross-check: nearest-first earned 42.1 reward per tree on 150 training trees; v7i ended at 41.9, v7 at 40.6.");
  const labels = ["0", "250", "500", "750", "1000", "1250", "1500", "1750", "2000", "2250"];
  s.addChart(pres.charts.LINE, [
    { name: "v7i (imitation + DQfD)", labels, values: [36.0, 37.0, 39.2, 40.8, 40.1, 39.8, 40.1, 40.6, 41.1, 41.4] },
    { name: "v7 (from scratch)", labels, values: [36.3, 36.6, 38.1, 39.9, 39.7, 39.0, 38.8, 39.3, 40.0, 40.5] },
    { name: "nearest-first (training trees)", labels, values: [42.1, 42.1, 42.1, 42.1, 42.1, 42.1, 42.1, 42.1, 42.1, 42.1] },
  ], chartBase({ x: MX, y: 1.45, w: 7.4, h: 4.6, chartColors: [HEX.accent1, HEX.accent6, HEX.accent3], lineSize: 2.25, lineDataSymbol: "none",
    title: "Training reward per tree (rolling mean of 100 trees) by decision", showLegend: true, legendPos: "b", legendFontSize: 11, valAxisMinVal: 34, valAxisMaxVal: 44 }));
  T(s, "Exploration: v7 starts fully random (1.0 → 0.05 by decision 750); v7i starts at 0.2 because it is pretrained.", { x: MX, y: 6.15, w: 7.4, h: 0.6, fontSize: 11.5, color: C.accent3 });
  stat(s, 8.5, 1.5, 4.2, "2,500 / 2,500", "decisions trained, both seeds 0 (v7i 20 Oct, v7 22 Oct)", C.text2);
  stat(s, 8.5, 3.25, 4.2, "last = best", "best-by-reward model is the final snapshot for both: no late decline", C.accent2);
  stat(s, 8.5, 5.0, 4.2, "≈ nearest", "rough training-tree cross-check: both near nearest-first's 42.1", C.accent1);
}
// 19. Evaluation results (filled from deck_results.json, written by make_deck_results.py)
{
  const fs = require("fs"), path = require("path");
  const RP = path.join(__dirname, "deck_results.json");
  const R = fs.existsSync(RP) ? JSON.parse(fs.readFileSync(RP, "utf8")) : { nearest: 78.8, n_done: 0, n_total: 13, rows: [] };
  const done = R.rows.filter((r) => r.done);
  const allTie = done.length > 0 && done.every((r) => r.lo <= 0 && r.hi >= 0);
  const s = content("Results so far", "Learned sequencers vs nearest-first: evaluation",
    `Evaluation on the same 30 validation trees as the rules, env-v4, paired against nearest-first (78.8%). ${R.n_done} of ${R.n_total} models finished when this deck was built. ` +
    "Results ledger R26. Red = significantly worse than nearest-first. v7's two significant deficits (1,000 and best) involve trees with severe simulator faults " +
    "(tree 9022: 82 failed plans; tree 9007: 74 failed plans); without those trees no learned model differs significantly from nearest-first. " +
    "v7i end of training (80.6%) is the highest of 13 values measured on the same trees, so it is biased upward (winner's curse); only the test trees can confirm it.");
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 }, fontSize: 11.5 } });
  const c = (t, o) => ({ text: t, options: Object.assign({ fontSize: 11.5, color: HEX.dk1 }, o || {}) });
  const fmt = (v) => (v > 0 ? "+" : v < 0 ? "\u2212" : "") + Math.abs(v).toFixed(1);
  const table = [[hdr("model (seed 0)"), hdr("cleared ≤ 214 s"), hdr("vs nearest-first (95% CI)"), hdr("trees better / worse / equal")]];
  table.push([c("nearest-first (rule, R24)", { bold: true }), c(R.nearest.toFixed(1) + "%", { bold: true }), c("\u2014"), c("\u2014")]);
  R.rows.forEach((r) => {
    if (r.done) {
      const sig = r.lo > 0 ? HEX.accent2 : (r.hi < 0 ? HEX.accent5 : HEX.dk1);
      table.push([c(r.label, { bold: true }), c(r.clear.toFixed(1) + "%"), c(`${fmt(r.diff)}  (${fmt(r.lo)} to ${fmt(r.hi)})`, { color: sig }), c(`${r.better} / ${r.worse} / ${r.equal}`)]);
    } else {
      table.push([c(r.label, { color: HEX.accent3 }), c(r.trees ? `running (${r.trees}/30)` : "pending", { color: HEX.accent3, italic: true }), c(""), c("")]);
    }
  });
  s.addTable(table, { x: MX, y: 1.45, w: 7.9, colW: [2.75, 1.45, 2.2, 1.5], rowH: 0.34, border: { type: "solid", pt: 0.5, color: "D5DDD8" } });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.75, y: 1.45, w: 3.98, h: 5.3, rectRadius: 0.12, fill: { color: C.text2 }, line: { type: "none" } });
  T(s, R.n_done === R.n_total ? "All 13 models evaluated" : `${R.n_done} of ${R.n_total} models evaluated`, { x: 9.0, y: 1.6, w: 3.5, h: 0.45, fontSize: 16, bold: true, color: C.accent1 });
  const msgs = [];
  if (R.n_done === R.n_total) {
    msgs.push("No learned sequencer beats nearest-first under full knowledge.");
    msgs.push("v7i (imitation start) is tied with it at every snapshot, from imitation only to the end of training.");
    msgs.push("v7 (from scratch) starts below and catches up by 2,000; its red rows involve simulator-fault trees.");
    msgs.push("The imitation start beats from scratch at the end of training: +4.3 (+1.6 to +7.2).");
  } else {
    if (done.length) msgs.push(allTie ? "Statistical tie with nearest-first so far: every interval includes zero." : "At least one model differs significantly from nearest-first (green = better, red = worse).");
    msgs.push("Pending models fill in when the deck is rebuilt.");
  }
  s.addText(bullets(msgs, 13.5).map((m) => { m.options.color = "FFFFFF"; return m; }), { x: 9.0, y: 2.15, w: 3.5, h: 4.4, isTextBox: true, margin: 0, valign: "top" });
}

// 19b. Snapshot curve (figure from orange_rl/analyze_eval_v4.py)
{
  const s = content("Results so far", "Does training help? Clearance by training snapshot",
    "Results ledger R26. Each point is one model on the 30 validation trees; the shaded band is the 95% interval of its paired difference from nearest-first. " +
    "Where a band covers the dashed line the model is tied with nearest-first. One training seed per method; seeds in env-v5 come next.");
  s.addImage({ path: require("path").join(__dirname, "snapshot_curve.png"), x: (W - 10.4) / 2, y: 1.35, w: 10.4, h: 10.4 * 1380 / 3690 });
  const take = [
    ["Imitation start", "at nearest-first's level from the start; fine-tuning adds no measurable gain"],
    ["From scratch", "below nearest-first early (−2.6 to −6.2), level by 2,000"],
    ["Decision B", "carry v7i forward: more seeds in env-v5, then perception (RQ3)"],
  ];
  const tw = (W - 2 * MX - 2 * 0.15) / 3;
  take.forEach((t, i) => card(s, MX + i * (tw + 0.15), 5.35, tw, 1.45, { head: t[0], body: t[1], compact: true, headSize: 14, bodySize: 12, headColor: C.accent2 }));
}

// ═════════════════════════ SECTION 5 ═════════════════════════
pres.addSection({ title: "Toward the real world" });
{
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: "Toward the real world" });
  s.addText("05", { placeholder: "body" }); s.addText("Toward the real world", { placeholder: "title" });
}
// 20. Sim-to-real
{
  const s = content("Toward the real world", "Transfer to the physical UR5e",
    "The simulator mirrors the real rig: same robot, planner family, gripper envelope, camera position and detector. The camera mount was chosen with the visibility model: at the robot base only up to 48% of reachable fruit are detectable (field of view), a fixed angled bracket 0.6 m left-behind with a 16:9 stream reaches 76%. RQ4 checks the time model on the real arm.");
  const items = [
    ["Same robot and planner", "UR5e + MoveIt; RRTConnect on the real picker too (it runs RRT* with 15 s today)"],
    ["Fixed global camera", "D435i on a fixed angled bracket, 0.6 m left-behind, 16:9 colour stream; never moved during operation"],
    ["Detector retraining", "YOLOv8 on a public labelled set plus own images of the artificial and the real tree, from the real mount"],
    ["Realistic motion rules", "1 cm clearance from wood; post-grasp retreat (env-v5) as real harvesters do"],
    ["Time model check (RQ4)", "~10 timed picks, carry, planning/execution, protective-stop recovery vs the simulated times"],
  ];
  items.forEach((it, i) => {
    const y = 1.45 + i * 1.06;
    s.addShape(pres.shapes.OVAL, { x: MX, y: y + 0.12, w: 0.55, h: 0.55, fill: { color: C.accent2 }, line: { type: "none" } });
    T(s, String(i + 1), { x: MX, y: y + 0.12, w: 0.55, h: 0.55, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" });
    T(s, it[0], { x: MX + 0.75, y, w: 2.9, h: 0.8, fontSize: 15, bold: true, color: C.text2, valign: "middle" });
    T(s, it[1], { x: MX + 3.65, y, w: 3.75, h: 0.8, fontSize: 12.5, valign: "middle" });
  });
  s.addChart(pres.charts.BAR, [
    { name: "detected", labels: ["at robot base", "0.6 m, tilt only", "1 m mount", "0.6 m, angled"], values: [48, 71, 74, 76] },
  ], chartBase({ x: 8.25, y: 1.45, w: 4.48, h: 4.3, barDir: "bar", chartColors: [HEX.accent2], title: "Reachable fruit detected (%) by camera mount", showLegend: false, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", valAxisMinVal: 0, valAxisMaxVal: 90 }));
  T(s, "Geometric visibility model, 150 trees, 35 leaves per fruit (ledger R18; provisional until calibrated on the real tree).", { x: 8.25, y: 5.85, w: 4.48, h: 0.9, fontSize: 11.5, color: C.accent3 });
}
// 21. Full knowledge -> perception
{
  const s = content("Toward the real world", "From full knowledge to camera-only knowledge",
    "Stage 1 (built and tested): the sequencer and the planner only know fruit the global camera detected. A foliage model (10 × 5 cm leaves, 35 per fruit) hides fruit; detection follows a visibility-dependent curve, decided once per view; positions carry noise. Touching an undetected fruit is a contact: the attempt fails (model A, strict). Stage 2: a wrist camera that segments oranges and branches, so even wood is only known once seen.");
  const col = (x, head, color, items) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.45, w: 3.85, h: 5.3, rectRadius: 0.12, fill: { color: C.background2 }, line: { type: "none" } });
    T(s, head, { x: x + 0.25, y: 1.6, w: 3.4, h: 0.55, fontSize: 17, bold: true, color });
    s.addText(bullets(items, 13), { x: x + 0.25, y: 2.25, w: 3.4, h: 4.4, isTextBox: true, margin: 0, valign: "top", color: C.text1 });
  };
  col(MX, "Full knowledge (now)", C.accent6, ["Every fruit position known exactly", "Planner knows all wood and all fruit", "Isolates the sequencing question (RQ2)", "Contacts impossible by design (1 cm wood margin)"]);
  col(MX + 4.1, "Stage 1: global camera", C.accent2, ["Foliage model hides fruit (rays to each fruit)", "Detection by visibility; position noise", "Fruit map grows as fruit are revealed", "Planner knows detected fruit only; wood assumed scanned", "Contact with an undetected fruit fails the attempt", "Smoke-tested end to end; full runs next, in the final environment"]);
  col(MX + 8.2, "Stage 2: wrist camera", C.accent1, ["Segmentation: orange + branch (incl. trunk)", "Wood known only once seen", "Contact costs as physical consequences: time of a protective stop, a lost fruit", "Where acting-to-see can pay off"]);
  for (let i = 0; i < 2; i++) s.addShape(pres.shapes.RIGHT_ARROW, { x: MX + 3.88 + i * 4.1, y: 3.85, w: 0.24, h: 0.45, fill: { color: C.accent3 }, line: { type: "none" } });
}

// ═════════════════════════ SECTION 6 ═════════════════════════
pres.addSection({ title: "Plan" });
{
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: "Plan" });
  s.addText("06", { placeholder: "body" }); s.addText("Plan to March 10", { placeholder: "title" });
}
// 22. Future evaluations / decision
{
  const s = content("Plan", "What comes next depends on tonight's evaluation",
    "Decision B, after the evaluation: if v7i beats nearest-first, RQ2 is positive and we train three seeds in the final environment. If it matches nearest-first but beats v7, imitation helps and RQ2 is written as a match; the weight moves to RQ3, where heuristics have no notion of hidden fruit or contacts. If neither, RQ2 is negative. If too close, finish second seeds first.");
  const br = [
    ["v7i > nearest-first", "Positive RQ2 → 3 seeds of v7i (+ v7 ablation) in env-v5, then test trees", C.accent2],
    ["v7i ≈ nearest, v7i > v7", "Imitation helps; learning matches the best rule → RQ2 as a match, focus on RQ3", C.accent1],
    ["neither beats nearest", "RQ2 negative → RQ3 carries the learning question", C.accent6],
    ["too close to call", "Finish seed 1 of both in env-v4 before choosing", C.accent3],
  ];
  br.forEach((b, i) => {
    const y = 1.45 + i * 1.0;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y, w: 3.4, h: 0.82, rectRadius: 0.1, fill: { color: b[2] }, line: { type: "none" } });
    T(s, b[0], { x: MX + 0.15, y, w: 3.1, h: 0.82, fontSize: 14, bold: true, color: C.background1, valign: "middle", align: "center" });
    T(s, b[1], { x: MX + 3.6, y, w: 4.0, h: 0.82, fontSize: 13, valign: "middle" });
  });
  T(s, "Then, whichever branch", { x: 8.45, y: 1.45, w: 4.3, h: 0.45, fontSize: 17, bold: true, color: C.text2 });
  s.addText(bullets([
    "env-v5: post-grasp retreat on; rules re-run; R25 collisions checked gone",
    "RQ3: rules under perception; chosen method trained under perception (1–3 seeds)",
    "Final tables on the 90 untouched test trees, full knowledge and perception",
    "RQ1 re-measured in the final environment",
    "RQ4 lab days on the real UR5e",
  ], 13.5), { x: 8.45, y: 1.95, w: 4.28, h: 4.8, isTextBox: true, margin: 0, valign: "top", color: C.text1 });
  T(s, "All runs are unattended under an auto-restart supervisor (Gazebo freezes ~every 5–6 h; the run resumes from the last checkpoint).", { x: MX, y: 5.65, w: 7.6, h: 0.9, fontSize: 12.5, color: C.accent3 });
}
// 23. Gantt
{
  const s = content("Plan", "Gantt chart: now to submission on March 10",
    "The machine-heavy RQ2/RQ3 runs fill the next three weeks and feed the mid-November draft. RQ4 lab work, the detector dataset and writing run in parallel because they do not need the simulator. December to February: supervisor feedback, the wrist-camera stage, a demonstration of the sequencer on the real UR5e, revisions, then final writing.");
  const D = (m, d) => (new Date(Date.UTC(m >= 10 ? 2026 : 2027, m - 1, d))).getTime() / 86400000;
  const start = D(10, 19), end = D(3, 14);
  const gx = 3.95, gw = W - MX - gx, gy = 1.5, rowH = 0.34;
  const X = (t) => gx + (t - start) / (end - start) * gw;
  const months = [[10, 19, "Oct"], [11, 1, "Nov"], [12, 1, "Dec"], [1, 1, "Jan"], [2, 1, "Feb"], [3, 1, "Mar"]];
  const tasks = [
    ["Evaluate v7i vs v7; decision B", [10, 22], [10, 24], C.accent1],
    ["env-v5 + rules re-run", [10, 24], [10, 27], C.accent1],
    ["RQ2: final seeds (+ ablation)", [10, 27], [11, 8], C.accent1],
    ["RQ3: perception rules + training", [10, 30], [11, 14], C.accent2],
    ["RQ1 re-measure", [11, 3], [11, 7], C.accent6],
    ["Test-tree runs", [11, 8], [11, 16], C.accent6],
    ["RQ4: real UR5e timing (lab)", [10, 28], [11, 11], C.accent4],
    ["Detector dataset + YOLO", [11, 2], [11, 27], C.accent4],
    ["Thesis draft", [10, 22], [11, 15], C.text2],
    ["Supervisor feedback", [11, 16], [12, 4], C.accent3],
    ["Wrist-camera stage", [12, 1], [1, 22], C.accent2],
    ["Sequencer on real UR5e (demo)", [1, 11], [2, 5], C.accent4],
    ["Revisions + extra analyses", [12, 5], [2, 12], C.text2],
    ["Final writing + proofreading", [2, 8], [3, 5], C.text2],
  ];
  const gh = tasks.length * rowH;
  months.forEach((m, i) => {
    const x = X(D(m[0], m[1]));
    if (i > 0) s.addShape(pres.shapes.LINE, { x, y: gy - 0.05, w: 0, h: gh + 0.15, line: { color: "D5DDD8", width: 0.75 } });
    const nx = i + 1 < months.length ? X(D(months[i + 1][0], months[i + 1][1])) : X(end);
    T(s, m[2], { x, y: gy - 0.38, w: nx - x, h: 0.3, fontSize: 12, bold: true, color: C.text2, align: "center" });
  });
  tasks.forEach((t, i) => {
    const y = gy + i * rowH;
    if (i % 2 === 0) s.addShape(pres.shapes.RECTANGLE, { x: MX, y, w: W - 2 * MX, h: rowH, fill: { color: "F6F8F7" }, line: { type: "none" } });
    T(s, t[0], { x: MX + 0.05, y, w: gx - MX - 0.15, h: rowH, fontSize: 11.5, valign: "middle", color: C.text1 });
    const x1 = X(D(t[1][0], t[1][1])), x2 = X(D(t[2][0], t[2][1]));
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x1, y: y + 0.06, w: Math.max(x2 - x1, 0.08), h: rowH - 0.12, rectRadius: 0.05, fill: { color: t[3] }, line: { type: "none" } });
  });
  const ms = [["Draft", [11, 15]], ["Submission", [3, 10]]];
  ms.forEach((m) => {
    const x = X(D(m[1][0], m[1][1]));
    s.addShape(pres.shapes.LINE, { x, y: gy - 0.05, w: 0, h: gh + 0.15, line: { color: C.accent5, width: 1.5, dashType: "dash" } });
    s.addShape(pres.shapes.DIAMOND, { x: x - 0.13, y: gy + gh + 0.12, w: 0.26, h: 0.26, fill: { color: C.accent5 }, line: { type: "none" } });
    const lab = m[0] + (m[0] === "Draft" ? " · 15 Nov" : " · 10 Mar"), left = m[0] !== "Draft";
    T(s, lab, { x: left ? x - 2.65 : x + 0.22, y: gy + gh + 0.1, w: 2.45, h: 0.3, fontSize: 12, bold: true, color: C.accent5, align: left ? "right" : "left", valign: "middle" });
  });
  const leg = [["RQ2", C.accent1], ["RQ3 / wrist", C.accent2], ["RQ1 / tests", C.accent6], ["real world", C.accent4], ["writing", C.text2]];
  leg.forEach((l, i) => {
    const x = MX + i * 1.55;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 6.75, w: 0.3, h: 0.18, rectRadius: 0.04, fill: { color: l[1] }, line: { type: "none" } });
    T(s, l[0], { x: x + 0.38, y: 6.7, w: 1.15, h: 0.28, fontSize: 11, color: C.text1, valign: "middle" });
  });
}
// 24. Risks + questions
{
  const s = content("Plan", "Risks, limitations and questions for you",
    "Risks: the learned sequencer may only match nearest-first with full knowledge; the remaining simulator artefacts; compute (no GPU, ~10 h per training run); timing of the real tree purchase for the detector work. Questions are where I need your steer.");
  T(s, "Risks and limitations", { x: MX, y: 1.4, w: 6, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
  const risks = [
    ["Small headroom", "Best rule per tree is only ~4 points above nearest-first with full knowledge"],
    ["Simulator artefacts", "Residual gripper–fruit contacts; health monitored, retreat in env-v5"],
    ["Compute", "No GPU; ~10 h per training run; Gazebo freezes every 5–6 h (auto-restart)"],
    ["Sim-to-real gaps", "Rigid branches, perfect wood knowledge in stage 1, uncalibrated foliage"],
    ["Low level", "One frozen pose selector, trained before the fixes; RQ1 to re-measure"],
  ];
  risks.forEach((r, i) => {
    const y = 1.95 + i * 0.95;
    T(s, r[0], { x: MX, y, w: 2.3, h: 0.8, fontSize: 14, bold: true, color: C.accent5, valign: "middle" });
    T(s, r[1], { x: MX + 2.35, y, w: 3.9, h: 0.8, fontSize: 12.5, valign: "middle" });
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.1, y: 1.4, w: 5.63, h: 5.35, rectRadius: 0.12, fill: { color: C.text2 }, line: { type: "none" } });
  T(s, "Questions for you", { x: 7.4, y: 1.55, w: 5.0, h: 0.5, fontSize: 18, bold: true, color: C.accent1 });
  s.addText(bullets([
    "If the learner matches but does not beat nearest-first with full knowledge, is a well-measured match an acceptable RQ2 outcome?",
    "Should the wrist-camera stage be core or an extension, given March 10?",
    "Is ~10 timed real picks enough for RQ4, and which real-robot demonstration would you like to see?",
    "Imitation of a heuristic (DQfD): any concerns about framing it as a contribution vs a training aid?",
    "Which venue suits a paper from RQ2/RQ3?",
  ], 13.5), { x: 7.4, y: 2.1, w: 5.1, h: 4.55, isTextBox: true, margin: 0, valign: "top", color: C.background1 });
}
// 25. Appendix: results index
{
  const s = content("Plan", "Appendix: which results are current",
    "All results before the 18 October fixes are obsolete for quoting; the ledger keeps them with their status. Current: R24 (rules, final env), R22 lessons (env-v3), R23 margin cost, R18/R16 camera and foliage (geometry, provisional), diagnostics R20/R21/R25. Every entry records date, environment version, folder and code commit.");
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 }, fontSize: 12 } });
  const c = (t, b, col) => ({ text: t, options: { fontSize: 12, color: col || HEX.dk1, bold: !!b } });
  s.addTable([
    [hdr("entry"), hdr("what"), hdr("environment"), hdr("use")],
    [c("R24", 1), c("7 rules on validation trees; nearest-first 78.8%"), c("env-v4 (final)"), c("current: baseline", 1, HEX.accent2)],
    [c("R23", 1), c("1 cm wood margin costs ~1 of 194 fruit, 3% of poses"), c("census"), c("current", 1, HEX.accent2)],
    [c("R22", 1), c("prior > scratch (+4.5); none beats nearest; drift after 2,000"), c("env-v3"), c("lessons (models pre-fix)")],
    [c("R18 / R16", 1), c("camera mount 76% detected; foliage visibility"), c("geometry"), c("provisional")],
    [c("R20 / R21 / R25", 1), c("branch-length bug; Gazebo contact; gripper–fruit"), c("diagnostics"), c("current (diagnostic)")],
    [c("R1–R19 (MoveIt)", 1), c("low level, planner, first rules and sequencers"), c("env-v1"), c("obsolete / re-measure", 1, HEX.accent5)],
  ], { x: MX, y: 1.5, w: W - 2 * MX, colW: [2.1, 5.9, 1.9, 2.233], rowH: 0.5, border: { type: "solid", pt: 0.5, color: "D5DDD8" } });
  T(s, "Environment versions: env-v1 (before 18 Oct) · env-v3 (branch lengths fixed) · env-v4 (+1 cm wood margin, current) · env-v5 (+ post-grasp retreat, next).", { x: MX, y: 5.35, w: W - 2 * MX, h: 0.6, fontSize: 13, color: C.text2 });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("written", OUT);
})();
