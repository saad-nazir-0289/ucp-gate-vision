const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, HeadingLevel, LevelFormat, BorderStyle, Footer, Header, PageNumber, PageBreak,
  TableOfContents,
} = require("docx");

const DIR = process.argv[2];
const OUT = process.argv[3];
const D = JSON.parse(fs.readFileSync(path.join(DIR, "data.json"), "utf8").replace(/Infinity/g, "1e9"));
const R = D.res;
const pct = (x) => `${Math.round(x * 100)}%`;
const k = (x) => `${Math.round(x / 1000)}k`;

const FONT = "Arial";
const W = 9026; // A4 content width in DXA with 1" margins
const INK = "191919", INK2 = "555555", ACCENT = "1F4E79", SHADE = "EAF1F8", HEAD = "D9E2EC";

// ---------- helpers
function runs(text, base = {}) {
  // **bold** markup
  const parts = text.split("**");
  return parts.map((t, i) => new TextRun({ text: t, bold: i % 2 === 1 || base.bold, italics: base.italics, size: base.size, color: base.color, font: FONT }));
}
const P = (text, opts = {}) => new Paragraph({ children: runs(text, opts), spacing: { after: 120, line: 276 }, alignment: opts.align });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text: t, font: FONT })] });
const B = (text, level = 0) => new Paragraph({ numbering: { reference: "bullets", level }, children: runs(text), spacing: { after: 60, line: 264 } });
let listInstance = 0;
function NL(items) {
  listInstance += 1;
  return items.map((t) => new Paragraph({ numbering: { reference: "steps", level: 0, instance: listInstance }, children: runs(t), spacing: { after: 60, line: 264 } }));
}
const CAPS = new Map();
const Caption = (t, keepNext = false) => { const p = new Paragraph({ keepNext, children: runs(t, { italics: true, size: 18, color: INK2 }), spacing: { before: keepNext ? 160 : 40, after: keepNext ? 80 : 200 } }); CAPS.set(p, t); return p; };
function Img(file, wpx, hpx, caption) {
  const ext = file.endsWith(".jpg") ? "jpg" : "png";
  const out = [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120 }, keepNext: true,
    children: [new ImageRun({ type: ext, data: fs.readFileSync(path.join(DIR, file)), transformation: { width: wpx, height: hpx },
      altText: { title: caption, description: caption, name: file } })] })];
  if (caption) out.push(Caption(caption));
  return out;
}
function Callout(lines, fill = SHADE) {
  return lines.map((t, i) => new Paragraph({
    children: runs(t),
    shading: { type: ShadingType.CLEAR, fill, color: "auto" },
    border: { left: { style: BorderStyle.SINGLE, size: 24, color: ACCENT, space: 8 } },
    spacing: { before: i === 0 ? 120 : 0, after: i === lines.length - 1 ? 200 : 0, line: 276 },
    indent: { left: 160, right: 160 },
  }));
}
const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
function Tbl(headers, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (text, w, isHead, fill) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: isHead ? { type: ShadingType.CLEAR, fill: HEAD, color: "auto" } : (fill ? { type: ShadingType.CLEAR, fill, color: "auto" } : undefined),
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: String(text).split("\n").map((line) => new Paragraph({ children: runs(line, { bold: isHead, size: opts.size || 18 }), spacing: { after: 0 } })),
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, widths[i], true)) }),
      ...rows.map((r, ri) => new TableRow({ children: r.map((c, i) => cell(c, widths[i], false, opts.highlight && opts.highlight.includes(ri) ? "FFF4CC" : undefined)) })),
    ],
  });
}
const Spacer = () => new Paragraph({ children: [], spacing: { after: 120 } });

// ---------- numbers
const S = (id) => R[id];
const fps = D.fps; const oat = D.oat; const comp = D.comp;
const cap = (name, hw) => comp[`${name}|${hw}|cap`].toFixed(1);
const ms = (name, hw) => Math.round(comp[`${name}|${hw}|ms`]).toLocaleString("en-US");
const SH = "1 camera per gate, today's pipeline", PRE = "1 camera per gate + heavy preprocessing", LANE = "Entry/exit pair cams (640 px input)";
const T = D.times; const TOLR = D.tolerance;
const TK = { S1: "S1 Reposition 1 cam per gate (test plan rows 5-7)", S2: "S2 + lighting trials (test plan rows 2-4)", S6: "S6 Entry/exit pair, existing model (campus stock)", S7: "S7 Pair: existing entry + new WDR exit cam", S9: "S9 Pair: dedicated ANPR cameras", SEQ: "Try S2 first, then move to pairs (S7)" };
const tw = (key) => `${Math.round(T[TK[key]].weeks_lo)}-${Math.round(T[TK[key]].weeks_hi)} wk`;
const tr = (key) => `${T[TK[key]].rounds_lo}-${T[TK[key]].rounds_hi}`;
const GPU_HOST = [230000, 330000];

// ======================================================================== content
const children = [];

// ---- title block
children.push(
  new Paragraph({ spacing: { before: 600, after: 120 }, children: [new TextRun({ text: "ANPR Camera Strategy", font: FONT, size: 52, bold: true, color: ACCENT })] }),
  new Paragraph({ spacing: { after: 240 }, children: [new TextRun({ text: "1 camera per gate (3 total) vs. an entry/exit camera pair per gate (6 total): accuracy, processing load, cash cost and time, with simulation and next steps", font: FONT, size: 28, color: INK2 })] }),
  P("**Project:** UCP Gate Vision (Campus ANPR)   **Date:** 17 December 2026   **Status:** decision input for the camera question raised in the Building A manual testing plan"),
  P("**Inputs:** repository state on all branches (main, msnupdated, hifza/*, afzaal/*), the two attached manual testing plans, CPU benchmarks run for this report, a calibrated simulation model, and Pakistani retail price listings (Dec 2026)."),
);
children.push(...Callout([
  "**How to read the numbers.** Accuracy figures for options other than today's setup come from a simulation, not from field tests. The model is calibrated to one anchor, the team's 33-vehicle daytime benchmark (cars about 90%, bikes about 36%). Its job is to rank the options and show where each one hits a physical limit. The pilot in section 9 is what confirms the ranking on real footage.",
]));

children.push(H1("1. Executive summary"));
children.push(P("The question is whether to keep one camera per gate (three in total) and fight image quality with positioning, lighting, zoom and preprocessing, or to give each gate a **pair of cameras: one aimed at entering vehicles and one aimed at exiting vehicles** (six in total). Repositioning costs no money, because university management does it, but every change takes a management round of calendar time. The short answer: **go to the entry/exit pair, and use the management rounds to mount pairs rather than to search for a better single-camera position**. Across 480 simulated single-camera positions none reaches the bike target, so that search costs weeks and still ends where it started. The pair reaches the target, and it does not slow the system down."));
children.push(Tbl(
  ["Option (3 gates)", "Bikes read\n(all-day avg)", "Cars read\n(all-day avg)", "Cash cost\n(PKR)", "Calendar time\n(mgmt rounds)", "Compute vs today"],
  [
    ["S0 Today: 1 camera per gate", pct(S("S0").bike_avg), pct(S("S0").car_avg), "0", "-", "1.0x"],
    ["S1 1 camera per gate, repositioned + settings", pct(S("S1").bike_avg), pct(S("S1").car_avg), "0 (mgmt time)", `${tw("S1")} (${tr("S1")})`, "1.0x"],
    ["S3 S1 + LED + heavy preprocessing", pct(S("S3").bike_avg), pct(S("S3").car_avg), `${k(S("S3").cost_lo)} - ${k(S("S3").cost_hi)}`, `${tw("S2")} (${tr("S2")})`, "2.1x"],
    ["S6 Entry/exit pair, existing model + LED on exit camera", pct(S("S6").bike_avg), pct(S("S6").car_avg), `${k(S("S6").cost_lo)} - ${k(S("S6").cost_hi)}`, `${tw("S6")} (${tr("S6")})`, "~1.0x"],
    ["S7 Pair: existing entry cam + new WDR exit cam", pct(S("S7").bike_avg), pct(S("S7").car_avg), `${k(S("S7").cost_lo)} - ${k(S("S7").cost_hi)}`, `${tw("S7")} (${tr("S7")})`, "~1.0x"],
    ["S9 Pair of dedicated ANPR cameras", pct(S("S9").bike_avg), pct(S("S9").car_avg), `${k(S("S9").cost_lo)} - ${k(S("S9").cost_hi)}`, `${tw("S9")} (${tr("S9")})`, "~1.0x"],
  ],
  [2826, 1000, 1000, 1300, 1600, 1300], { highlight: [3, 4] }));
children.push(Caption("Table 1. Headline comparison (simulated accuracy, weighted 55% day / 20% backlit / 25% night). Targets from PROJECT_SPEC: cars >90%, bikes >75%. Cash cost excludes labour (university management) and the GPU host (PKR 230-330k), which every option needs. Calendar time: section 7.2."));

children.push(H3("Key findings"));
children.push(
  B("**One camera per gate has three limits that no light or software can remove.** (1) A wide lens that must cover two lanes cannot be mounted closer than about 4.1 m, which caps bike plate characters at about 12-13 px, near the point where OCR fails. (2) It sees one direction of traffic from the front, and many bikes carry no front plate. (3) Vehicles in the other lane and parked bikes block the view. This is why S1-S3 stall at 44-50% for bikes, and zooming (S4) drops to 29%."),
  B("**An entry/exit pair removes all three limits.** The entry camera watches only entering traffic and the exit camera only exiting traffic, so each sees the rear plate of its own direction from 2-3 m. Simulated bike reads rise to 80-86% and cars to about 95%. Most of the gain comes from geometry, not from a better sensor. That is why even a pair of the existing model (S5/S6) beats any single-camera variant."),
  B("**Backlight can be fixed. Pixels and plate side cannot.** This refines section 2 of the Building A plan. Turning the camera to face inward, or tilting it so the bright exit is out of frame, removes most of the backlight problem. Where a camera must face the exit, about 450 lux of LED light on the plate shrinks the brightness gap enough for a normal sensor. Light does nothing for pixel count, rear-vs-front plates or occlusion."),
  B(`**Repositioning is free in cash but expensive in time, and it does not converge.** None of the 480 single-camera positions simulated (distance, height, facing, LED) reaches the targets; the best reaches ${pct(TOLR.single.best_bike)} for bikes. Working through the test plan\'s height, angle, distance and lighting rows takes ${tr("S2")} management rounds (${tw("S2")}) and ends near 44%. For a pair of existing cameras, ${pct(TOLR.pair_exist.pass_rate)} of positions pass, so expect 2-3 trial rounds; with WDR varifocal cameras, ${pct(TOLR.pair_vari.pass_rate)} pass, so the first mounting almost always works. Trying single-camera positions first and then moving to pairs costs ${tw("SEQ")} instead of ${tw("S7")}.`),
  B(`**Six cameras do not slow the system; heavy preprocessing does.** A frame from a pair camera is cheaper to process: about ${ms(LANE, "cpu_box")} ms vs ${ms(SH, "cpu_box")} ms on the same CPU, because vehicles are large enough for 640 px input and there are fewer per frame. So six pair cameras cost about the same compute as three single cameras. Super-resolution plus denoising on three cameras doubles compute (${ms(PRE, "cpu_box")} ms per frame) for about 5 points of bike accuracy.`),
  B(`**The real compute problem exists today, whatever the camera count.** On the team laptop the current pipeline can carry ${cap(SH, "cpu_laptop")} of a camera stream in real time; on a 4-core server CPU, ${cap(SH, "cpu_box")}. One mid-range GPU (RTX 5060 class, about PKR 100-128k for the card) carries an estimated ${cap(SH, "gpu")} single-camera or ${cap(LANE, "gpu")} pair-camera streams. The GPU is needed under every option.`),
  B("**At gates without a lane separator, choose varifocal cameras for the pair.** If entering and exiting traffic does not keep to its side, each pair camera must cover the full road and sit further back. A pair of the existing model then drops to about 71% for bikes; WDR varifocal pairs hold about 79-84%."),
  B("**The pair also helps Phase 2.** Because each camera watches one known direction, entry/exit inference becomes a configuration value instead of the fused scale-and-displacement estimate (DECISIONS.md #9 currently blocks it on broken tracks). That removes one of the project's biggest open risks."),
);
children.push(...Callout([
  "**Recommendation.** (1) This week, with no management round needed: audit camera settings and count, in existing footage, how many bikes carry front plates and how many pixels plates get. (2) Spend the first management round on a pilot pair at Building A, not on single-camera position trials: re-aim the existing camera at entering traffic and mount a second camera for exiting traffic (a spare campus unit, or one PKR 16-37k WDR varifocal). (3) If the pilot reads at least 75% of bikes, ask for the other two pairs in one round: S6 if existing units cope, otherwise S7 with WDR units as exit cameras (and at any gate without a lane separator). (4) Buy the GPU host now, since it is needed regardless.",
]));

// ---- 2. Reality check
// (no forced page break before section 2)
children.push(H1("2. Where the project actually stands"));
children.push(P("The README on main describes Phase 1 as done and shows only early clip results. The branches tell a more advanced and more sobering story. This analysis is built on the measured results below, not on the README."));
children.push(Tbl(
  ["Area", "What main's README says", "What the branches actually show"],
  [
    ["Pipeline code", "Phase 1 standalone pipeline; 2 test clips", "msnupdated is about 3,700 lines ahead and not merged: scoring tool (score_accuracy.py), unit tests, configurable plate filters, OCR candidate fixes, imgsz=1280, bus/truck classes, a Colab fine-tuning notebook"],
    ["Accuracy", "3 of 4 events correct on clip 2", "33-vehicle benchmark: 51.5% (first eval) -> 66.7% (V1) -> 60.6% reported / 72.7% rescored (V2). Cars 89-95%, bikes 29-36%"],
    ["Main failure", "Not identified", "Bikes. 4 of 5 never-read plates are bikes. Plates under about 24x10 px are discarded; the detector needs a vehicle about 300 px wide"],
    ["Plate geometry", "-", "Plate width is consistently 18-20% of vehicle width (detector sweep in DECISIONS.md)"],
    ["Speed", "1.3-1.4 s per frame on CPU", "Unchanged; no GPU yet (RTX 4090/5060 planned). Not reviewed against NFR-1 in DECISIONS.md"],
    ["Conditions covered", "-", "Daytime only. No night or rain footage. Building A plan: backlit exit gives silhouettes"],
    ["Ground truth", "-", "33 vehicles, coarse timestamps, no plate-size or direction labels (1 vehicle = +/-3%)"],
    ["Next planned step", "Phase 2", "Fine-tune the plate detector on Pakistani plates (DECISIONS.md #1-3), then fix tracker duplicates, then direction inference"],
  ],
  [1500, 2600, 4926]));
children.push(Caption("Table 2. Repository reality check (sources: msnupdated:docs/DECISIONS.md, docs/ACCURACY_REPORT_MSNUPDATED_33*.md, hifza/accuracy-eval:cv-service/docs/ACCURACY_REPORT.md, cv-service/README.md)."));
children.push(P("Two consequences shape the rest of this report. First, **cars are already near target in good conditions; the camera question is mainly a bike question**, plus backlit and night conditions that have not been measured. Second, the team's own detector sweep gives a hard physical anchor: below a certain number of pixels on the plate, nothing downstream recovers. The simulation is built on that anchor."));
children.push(...Img("site_backlit.jpg", 380, 211, "Figure 1. Building A (from the attached testing plan): the bright exit behind the bike turns rider and plate into a silhouette; parked bikes line the lane."));

// ---- 3. Physics
children.push(H1("3. What makes a plate readable, and which lever moves it"));
children.push(P("Every option on the table changes one or more of five physical factors. Seeing which factor each lever moves explains why some options stall and others do not."));
children.push(Tbl(
  ["Factor", "What limits it", "Reposition", "Lighting", "Optical zoom", "Preprocess", "Entry/exit pair", "Better camera"],
  [
    ["Pixels on characters", "Lens field of view and distance; one lens must cover 2 lanes", "Partly (only to 4.1 m)", "No", "Yes, but loses the 2nd lane", "Small (SR +15%)", "Yes (2-3 m, one direction)", "Yes (varifocal)"],
    ["Motion blur", "Exposure time x speed x pixels per metre", "No", "Yes (allows 1/500-1/1000 s)", "Worse", "Small", "Neutral", "Yes (sensitivity)"],
    ["Dynamic range (backlight)", "Bright exit vs dark plate in one frame", "Yes, if the opening is framed out", "Yes (~450 lux at plate)", "Partly", "Small (+6 dB, not clipped data)", "Yes (entry cams face inward)", "Yes (120 dB WDR)"],
    ["Plate on visible side", "Bikes often lack front plates", "No: 1 camera = 1 view direction", "No", "No", "No", "Yes (rear view of both directions)", "No"],
    ["Occlusion", "Other lane, parked bikes, rider body", "Slightly", "No", "No", "No", "Yes", "No"],
  ],
  [1250, 1700, 1000, 1000, 1000, 1000, 1076, 1000], { size: 16 }));
children.push(Caption("Table 3. Lever-by-factor matrix. Only the entry/exit pair moves all five factors; preprocessing moves none by much, because it cannot add information the sensor did not capture."));
children.push(P("The previous Building A note argued that lighting and position cannot fix the problem because the sensor's range is limited. That is right for a camera that keeps the bright exit in frame with nothing added. The numbers show two practical escapes: point the camera so the opening is out of frame, or add enough light to the plate. What really cannot be fixed with one camera per gate is the geometry: pixels, plate side and occlusion."));

// ---- 4. Options
children.push(H1("4. Options simulated"));
children.push(P("In S0-S4 each gate keeps one camera that sees both entering and exiting traffic. In S5-S9 each gate gets a pair: an **entry camera** placed to see the rear of entering vehicles (facing inward, so the bright exit is behind it) and an **exit camera** placed to see the rear of exiting vehicles. Each pair camera only needs to frame its own direction's half of the road, assuming traffic keeps to its side; section 5.5 tests what happens when it does not."));
children.push(Tbl(
  ["ID", "Option", "Cameras", "What changes"],
  [
    ["S0", "Today: 1 camera per gate", "3 existing", "Wide 4MP lens (~88 deg), inside the garage looking toward the bright exit, auto exposure, both lanes in view; closest approach ~4.5 m (calibrated)"],
    ["S1", "Reposition + settings", "3 existing", "Turned to face inward (bright exit behind the camera), lowered and moved to the 4.1 m two-lane minimum, fixed 1/500 s shutter, BLC/HLC on"],
    ["S2", "S1 + LED", "3 existing", "2 x 100 W LED floods per gate (~450 lux at plate height)"],
    ["S3", "S2 + heavy preprocessing", "3 existing", "CLAHE/gamma, super-resolution and deblur on plate crops"],
    ["S4", "S2 + optical zoom", "3 existing (if varifocal)", "Zoomed to ~40 deg: more pixels per plate, but the second lane falls out of frame"],
    ["S5", "Entry/exit pair, existing model", "3 existing + 3 from campus stock", "Pair per gate, 2.5-6 m from the plate, rear view; exit camera still faces the bright exit"],
    ["S6", "S5 + LED on exit lane", "as S5", "Exit camera tilted down to crop the opening + 100 W LED aimed at exiting plates"],
    ["S7", "Pair: existing entry + WDR exit", "3 existing + 3 new WDR varifocal", "Existing units become entry cameras (front-lit); 120 dB WDR varifocal units + LED as exit cameras (backlit side)"],
    ["S8", "Pair: 2 new WDR cams", "6 new", "4MP motorised varifocal, 120 dB WDR, set to ~40 deg, LED for exit cameras"],
    ["S9", "Pair: 2 ANPR cams", "6 new", "Narrow lens, IR strobe, 1/1000 s, 120 dB WDR"],
  ],
  [500, 1900, 1900, 4726]));
children.push(Caption("Table 4. Scenario definitions. Every scenario models 50/50 entry/exit traffic per gate, three conditions (normal day, backlit worst case, night) and cars and bikes separately."));

// ---- 5. Results
children.push(H1("5. Simulation results: accuracy"));
children.push(H2("5.1 Method in one paragraph"));
children.push(P("Each simulated vehicle drives through the camera's capture zone at a random speed (cars about 14 km/h, bikes about 19 km/h). For every processed frame (5 per second) the model computes four things: character height in pixels from lens, distance and mounting height; motion blur from speed, exposure time and pixel density; whether the scene's brightness range fits the camera's dynamic range; and sensor noise when a short shutter needs gain. A single-frame read probability comes from those factors. The best frame counts fully and the rest count partially (they are correlated), mirroring the pipeline's best-reading aggregator. The result is then multiplied by camera coverage, occlusion and whether a plate exists on the visible side. Two free parameters were fitted so that today's setup reproduces the benchmark: closest approach 4.5 m and bike character height 46 mm. The OCR threshold (10 px characters = 50% read) comes from the team's plate-size sweep. Appendix A lists every equation and parameter."));
children.push(H2("5.2 Accuracy by option and condition"));
children.push(...Img("c1_accuracy.png", 620, 293, "Figure 2. Simulated correct-read rate per option. Dashed line: car target 90%; dotted line: bike target 75%."));
const accRows = Object.keys(R).map((id) => [id, pct(R[id].day_car), pct(R[id].day_bike), pct(R[id].backlit_car), pct(R[id].backlit_bike), pct(R[id].night_car), pct(R[id].night_bike), pct(R[id].car_avg), pct(R[id].bike_avg)]);
children.push(Tbl(["ID", "Day car", "Day bike", "Backlit car", "Backlit bike", "Night car", "Night bike", "All-day car", "All-day bike"], accRows,
  [700, 1040, 1040, 1040, 1040, 1040, 1040, 1043, 1043], { highlight: [5, 6] }));
children.push(Caption("Table 5. Data behind Figure 2. S0 day values are the calibration anchor (benchmark: cars 89-95%, bikes 36%). Backlit and night columns are extrapolations: no backlit or night ground truth exists yet."));
children.push(H3("What the results say"));
children.push(
  B("**Today's setup collapses in backlight and at night** (cars 18% / 55%, bikes 2% / 8%), which matches the silhouettes in the Building A photos. Nothing in software changes that."),
  B("**Repositioning (S1) is the best free move.** With the exit behind the camera, backlight disappears: cars reach about 92% by day and in backlit hours, 87% at night. Bikes only reach 44%: exiting bikes are seen from the front, and two-lane coverage keeps plates small."),
  B("**Lighting (S2) adds almost nothing once the camera faces inward**, because backlight was already removed. Light earns its cost only for a camera that must face the exit, i.e. the exit camera of a pair (compare S5 and S6 in the backlit column: bikes 62% -> 84%)."),
  B("**Heavy preprocessing (S3) adds about 5 points for bikes** and doubles compute (section 6). It works on information that is already there; it cannot add a plate that is missing from view or not resolved."),
  B("**Optical zoom on the single camera (S4) is worse than not zooming**: plates get bigger, but half the road falls out of frame."),
  B("**All pair options (S5-S9) clear both targets in normal daylight.** They plateau at about 86% for bikes because what remains is rider occlusion and the detector/OCR ceiling. Spending more on cameras (S8, S9) does not move that plateau; fine-tuning the plate detector (already planned) does."),
);

children.push(H2("5.3 Why geometry dominates: pixels on the plate"));
children.push(...Img("c2_pixels_distance.png", 600, 311, "Figure 3. Character height on the plate vs. distance. The shaded area is unreachable for a wide-lens camera that must see both directions (8 m of road at ~88 deg needs at least 4.1 m distance)."));
children.push(P("A bike plate's characters, at the closest distance a camera covering both directions can reach, are about 12-13 px tall. That sits right on the steep part of the read curve, so small changes in angle, blur or a rider's leg flip the result. A camera watching one direction can come to about 2.3 m (17-18 px characters) or, with a varifocal lens set to about 40 deg, keep characters above 20 px out to 8 m. That headroom is what makes the pair's accuracy robust rather than lucky."));

children.push(H2("5.4 Motion blur: what lighting actually buys"));
children.push(...Img("c3_blur_shutter.png", 600, 282, "Figure 4. Motion blur at 4.5 m with the existing camera. Blur above a quarter of character height starts to cost reads."));
children.push(P("Under the garage's own light (about 120-400 lux), auto exposure settles around 1/60-1/200 s. That gives roughly 4-14 px of blur on a moving bike at 4.5 m, comparable to the character strokes. Fixing the shutter at 1/500-1/1000 s removes the blur but needs 2.5-16x more light, or gain, which adds noise. **This is the real value of LED lighting: it buys a short shutter without noise.** It is also why the camera settings audit (section 9) is the first step: many CCTV units ship with slow auto-shutter and heavy noise reduction (3D DNR) that smears moving characters."));

children.push(H2("5.5 How robust is the conclusion?"));
children.push(...Img("c7_sensitivity_frontplate.png", 600, 254, "Figure 5. The single most influential unknown: the share of bikes carrying a readable front plate."));
children.push(P("A single camera per gate sees one direction's bikes from the front, so its bike accuracy depends directly on how many bikes carry front plates. Even if nearly every bike had one, S1 would reach only about 64%, still short of the 75% target, because covering both directions also limits pixels. The table below changes other assumptions one at a time. The pair stays ahead in every case, by 27-47 points. The weakest case is traffic that does not keep to its side: each pair camera must then cover the full road and sit further back. A pair of the existing model then falls to about 71%, which is why gates without a lane separator should get varifocal pair cameras (S7/S8 hold 79-84% in that case)."));
children.push(Tbl(["Assumption changed (one at a time)", "S1: 1 cam per gate,\nrepositioned; bikes, day", "S6: entry/exit pair\nper gate; bikes, day", "Gap"],
  oat.map(([name, v]) => [name, `${v[0].toFixed(0)}%`, `${v[1].toFixed(0)}%`, `+${(v[1] - v[0]).toFixed(0)} pts`]),
  [4426, 1600, 1600, 1400]));
children.push(Caption("Table 6. One-at-a-time sensitivity. The decision does not hinge on any single uncertain parameter; the absolute percentages do."));

// ---- 6. Processing
children.push(H1("6. Processing trade-off: does adding cameras slow the system?"));
children.push(P("The concern is that six streams mean twice the processing. In practice processing cost scales with **vehicle-frames that must be analysed**, not with camera count, and a frame from a pair camera is much cheaper than one from a camera covering both directions."));
children.push(H2("6.1 Measured stage costs"));
children.push(P("The repository's own models were timed for this report on a 4-core Xeon (2.1 GHz) server CPU: Ultralytics YOLOv8n with the repo's yolov8n.pt, and PaddleOCR 3.x on plate-sized crops. The team laptop's figure is scaled so the current pipeline matches the 1.35 s/frame measured in the repo README (factor 2.6)."));
const bm = [
  ["Vehicle detection, full 2560x1440 frame, imgsz 640", "33 ms", "Enough for a pair camera (vehicle fills the frame)"],
  ["Vehicle detection, imgsz 1280 (current msnupdated default)", "100 ms", "Needed for a single wide camera per gate, where bikes are small"],
  ["Plate detection on one vehicle crop, imgsz 640 / 320", "45 / 17 ms", "Per vehicle per frame"],
  ["PaddleOCR on one plate crop", "~206 ms", "The dominant cost: about 70% of per-frame time"],
  ["CLAHE contrast enhancement, full frame / plate crop", "19 / 0.1 ms", "Cheap; worth keeping on crops"],
  ["Non-local-means denoise, plate crop / full frame", "66 ms / 2,817 ms", "Full-frame denoise is not viable in real time"],
  ["Super-resolution on a plate crop (Real-ESRGAN class)", "~300 ms (est.)", "Not measured; typical CPU figure for small crops"],
];
children.push(Tbl(["Stage", "CPU time", "Note"], bm, [4400, 1500, 3126]));
children.push(Caption("Table 7. Stage timings measured in this session (mean of 8+ runs after warm-up), except where marked est."));
children.push(H2("6.2 Per-frame cost and capacity"));
children.push(Tbl(["Pipeline", "Team laptop CPU", "4-core server CPU", "RTX 5060-class GPU (est.)"],
  [
    ["1 camera per gate, today's pipeline (imgsz 1280, ~2.2 vehicles/frame)", `${ms(SH, "cpu_laptop")} ms`, `${ms(SH, "cpu_box")} ms`, `${ms(SH, "gpu")} ms`],
    ["1 camera per gate + heavy preprocessing", `${ms(PRE, "cpu_laptop")} ms`, `${ms(PRE, "cpu_box")} ms`, `${ms(PRE, "gpu")} ms`],
    ["Entry/exit pair camera (imgsz 640, ~1.2 vehicles/frame)", `${ms(LANE, "cpu_laptop")} ms`, `${ms(LANE, "cpu_box")} ms`, `${ms(LANE, "gpu")} ms`],
  ], [3626, 1800, 1800, 1800]));
children.push(Caption("Table 8. Cost of one processed frame with vehicles present. GPU speed-ups (YOLO about 15x, OCR about 8x) are estimates until the GPU arrives."));
children.push(...Img("c4_capacity.png", 600, 275, "Figure 6. Camera streams one machine can carry at 70% load (5 processed frames/s per camera, lane busy 25% of the time, idle frames skipped by a motion check)."));
children.push(P(`**Reading Figure 6.** On the laptop the current pipeline keeps up with ${cap(SH, "cpu_laptop")} of a camera. With three cameras the load is about 5x capacity, so at peak the queue grows by roughly four seconds of work every second; after ten minutes of peak traffic the system would be about 40 minutes behind. In practice the operator would skip frames instead (next section), which costs accuracy. A server CPU barely carries one single-camera stream. A single mid-range GPU carries ${cap(SH, "gpu")} single-camera streams or ${cap(LANE, "gpu")} pair-camera streams, so **three pairs (six cameras) use about 25% of one GPU, the same as three single cameras**. Heavy preprocessing halves the GPU's capacity.`));
children.push(H2("6.3 The hidden cost of saving compute: frame skipping"));
children.push(...Img("c5_fps_tradeoff.png", 600, 268, "Figure 7. Simulated bike reads vs. frames processed per second per camera."));
children.push(P(`Running fewer frames per second to fit a weak CPU costs reads: today's setup drops from ${fps.S0[3].toFixed(0)}% to ${fps.S0[0].toFixed(0)}% bike reads at 1 fps, because a bike crosses the readable zone in about a second. Pair cameras are much less sensitive (${fps.S6[3].toFixed(0)}% -> ${fps.S6[0].toFixed(0)}%) because they have pixel headroom in every frame. Put differently: **better geometry makes the system cheaper to run, not more expensive.**`));
children.push(H2("6.4 Latency against NFR-1 (banned-vehicle alert within 2-3 s)"));
children.push(
  B("With a GPU, frame processing plus queueing is under 0.1 s for 3 or 6 cameras, which is negligible against the 2-3 s budget."),
  B("On CPU, NFR-1 cannot be met with any camera count: the queue is unstable (load above 100%)."),
  B("**Separate from camera count:** the pipeline only emits an event when a track ends, which adds the vehicle's remaining time in view plus about 1.5 s (track max-age). For banned vehicles, emit as soon as a read clears confidence and format checks, then update the event at track end."),
  B("Pairs add one cross-camera job: where lanes are not physically separated (Gates 2/3 per FRD), the same vehicle may appear in both cameras of a pair. A short-TTL dedup on plate text across a gate's two cameras (already planned in ARCHITECTURE.md 2.1) covers it at negligible cost."),
);

// ---- 7. Cost
children.push(H1("7. Cost: cash and time"));
children.push(P("Repositioning and mounting are done by university management, so they cost **no money, but each change costs a management round of calendar time**. Section 7.1 counts cash only; section 7.2 counts time."));
children.push(H2("7.1 Cash cost"));
children.push(Tbl(["Item", "Indicative price (PKR)", "Basis"],
  [
    ["4MP fixed-lens IP bullet (existing class)", "9,000 - 16,000", "PK retail band for 4MP IP bullets; campus may already hold spares (800+ cameras on site)"],
    ["4MP motorised varifocal, 120 dB true WDR", "16,000 - 37,000", "DS-2CD1641FWD-IZ about Rs 16k; DS-2CD2643G2-IZS about Rs 36-37k (Dec 2026 listings)"],
    ["Dedicated ANPR camera", "120,000 - 300,000", "Price on request locally; assumption, quote needed"],
    ["Materials for a NEW camera point (Cat6 run, PoE port share, bracket)", "5,000 - 12,000", "Assumption; only for the 3 extra camera points"],
    ["100 W LED flood + fitting hardware, per unit", "6,000 - 15,000", "Assumption"],
    ["Labour: repositioning, mounting, cabling, fitting lights", "0 cash", "Done by university management; costs time (section 7.2)"],
    ["GPU host (desktop + RTX 5060)", "230,000 - 330,000", "RTX 5060 card Rs 98-128k (Dec 2026 listings) + host PC; needed for every option"],
  ], [3400, 1800, 3826]));
children.push(Caption("Table 9. Unit prices. Treat as planning ranges; get two quotes before purchase."));
const costRows = Object.keys(R).map((id) => [id, `${k(R[id].cost_lo)} - ${k(R[id].cost_hi)}`, `${k(R[id].cost_lo + GPU_HOST[0])} - ${k(R[id].cost_hi + GPU_HOST[1])}`, pct(R[id].bike_avg),
  R[id].bike_avg > 0.36 && R[id].cost_hi > 0 ? `${Math.round(((R[id].cost_lo + R[id].cost_hi) / 2) / ((R[id].bike_avg - R.S0.bike_avg) * 100) / 1000)}k` : "-"]);
children.push(Tbl(["ID", "Cash: cameras + materials + light", "Incl. GPU host", "Bikes read (all-day)", "PKR per point of bike accuracy gained vs S0"], costRows, [700, 2200, 2000, 1900, 2226], { highlight: [5, 6] }));
children.push(Caption("Table 10. One-time cash cost for three gates (labour excluded: university management). Recurring costs (power, maintenance) are small and similar across options; S9 also adds vendor lock-in."));
children.push(...Img("c6_cost_accuracy.png", 600, 325, "Figure 8. Cost vs. simulated bike accuracy. Horizontal bars show the price range."));
children.push(P("In cash, the pair is cheap: **S6 costs about PKR 33-81k and S7 about PKR 81-192k for all three gates, plus the GPU host**, because labour is in-house and S6 reuses campus stock. S1 is free in cash but stalls far below target. S8 and S9 cost 1.5-10x more than S7 for the same simulated accuracy. Dedicated ANPR cameras become worth a look only if the pilot shows that existing-class sensors fail at night, where their IR strobe is the real advantage."));

children.push(H2("7.2 Time cost: management rounds"));
children.push(P("Every physical change (move a camera, change its height or angle, fit a light, mount a new camera) needs a request to university management and a wait. After each change the team records and scores at least 100 vehicles. The schedule therefore depends on **how many rounds an option needs**, which depends on how forgiving it is about exact mounting position."));
children.push(...Img("c9_position_tolerance.png", 600, 275, "Figure 9. Best and worst simulated bike accuracy at each mounting distance, across heights 2.2-4 m, LED on/off and facing/cropping choices (day and backlit hours)."));
children.push(Tbl(["Setup", "Mounting positions tried", "Share meeting targets (cars 90%, bikes 75%)", "Best bike result", "Expected trial rounds (3 positions per round)"],
  [
    ["1 camera per gate, existing model", "480", pct(TOLR.single.pass_rate), pct(TOLR.single.best_bike), "never converges"],
    ["Entry/exit pair, existing model", "480", pct(TOLR.pair_exist.pass_rate), pct(TOLR.pair_exist.best_bike), D.exp_rounds.pair_exist.toFixed(1)],
    ["Entry/exit pair, WDR varifocal", "480", pct(TOLR.pair_vari.pass_rate), pct(TOLR.pair_vari.best_bike), D.exp_rounds.pair_vari.toFixed(1)],
  ], [2400, 1300, 1900, 1300, 2126]));
children.push(Caption("Table 11. Position-tolerance simulation. Positions: closest distance 2.5-8 m, five heights, LED on/off, and facing inward/outward (single camera) or cropping the exit opening (pair). Trial rounds assume three positions are tested per round."));
children.push(P(`No single-camera position reaches the bike target, so the test plan's position and lighting rows cannot end in success. They can only find the least-bad position, at a cost of ${tr("S2")} rounds. A pair of the existing model reaches the target only when mounted close (about 2.5-4 m), so expect a few trial rounds. WDR varifocal cameras pass from almost any reasonable position, because zoom replaces walking the camera closer.`));
children.push(...Img("c8_time.png", 600, 275, "Figure 10. Calendar time until the final setup is in place, by route."));
children.push(Tbl(["Route", "Management rounds", "Calendar weeks", "Ends with bikes / cars"],
  Object.entries(T).map(([n, t]) => [n, `${t.rounds_lo}-${t.rounds_hi}`, `${Math.round(t.weeks_lo)}-${Math.round(t.weeks_hi)}`, `${pct(t.bike)} / ${pct(t.car)}`]),
  [4426, 1500, 1500, 1600]));
children.push(Caption("Table 12. Time model. Assumptions: 1-2 weeks per management round; 0.5 week to record and score after each round; new cameras take 1-2 weeks to procure (ANPR 3-6 weeks); the three gates are handled in parallel in the same round. S1 rounds follow the testing plan: 3 heights, 3 angles and 3 distances tested 1-3 per visit, plus a final mounting."));
children.push(P(`**The time argument is stronger than the cash argument.** The single-camera route spends ${tw("S1")} (${tw("S2")} with lighting trials) and still ends near 44% for bikes. If the team tries it first and then moves to pairs anyway, the total becomes ${tw("SEQ")}. Going straight to pairs takes ${tw("S6")} with existing cameras or ${tw("S7")} with WDR exit cameras. If management rounds take longer than 1-2 weeks, every figure scales up, and the gap between the routes widens because the single-camera route needs more rounds.`));

// ---- 8. Recommendation
children.push(H1("8. Recommendation and decision gates"));
children.push(...NL([
  "**Do the no-round things first, and measure.** Audit camera settings and measure existing footage (plate sizes, front-plate share). Neither needs a management round.",
  "**Spend the first management round on a pilot pair at the hardest gate**, Building A. Re-aim the existing camera at entering traffic (facing inward, exit behind it). Mount a second camera for exiting traffic, rear view, 2.5-4 m from the capture point, tilted to crop the opening, with one LED. Use a spare campus camera; if a WDR varifocal unit (PKR 16-37k) can be bought in time, put it on the exit side, since it is the forgiving choice.",
  "**Do not run the single-camera position trials** (test plan rows 5-7) as a separate phase. The simulation finds no single-camera position that passes, so those rounds delay the pair by weeks without changing the decision. Record the existing camera's before/after footage during the pilot instead.",
  "**Decide on numbers, not impressions.** If the pilot pair meets the gates in Table 13, request the other two pairs in one round: S6 if the existing-model exit camera passes, S7 if only the WDR unit passes. Use WDR varifocal exit cameras at any gate without a lane separator.",
  "**Buy the GPU host in parallel.** It is required for real-time operation under every option, and it unblocks the plate-detector fine-tuning already planned.",
]));
children.push(Tbl(["Gate metric (pilot lane, at least 100 vehicles incl. 50 bikes)", "Proceed if", "If it fails"],
  [
    ["Median character height on bike plates (px), from evidence crops", ">= 14 px", "Move closer or narrow the field of view (next round)"],
    ["Bike plates read correctly (day, incl. backlit hours)", ">= 75%", "Check blur/exposure first; then try the WDR unit"],
    ["Car plates read correctly (day, incl. backlit hours)", ">= 90%", "Same as above"],
    ["Bike plates read at night (with LED/IR)", ">= 60% (provisional)", "Add IR or LED; consider ANPR-class camera"],
    ["Processing load at 5 fps on the target machine", "< 70%", "GPU, or 640-px lane pipeline + motion gating"],
  ], [4600, 1800, 2626]));
children.push(Caption("Table 13. Pilot decision gates. These are also suggested values for the blank 'pass mark' in the manual testing plans."));

// ---- 9. Next steps
children.push(H1("9. Next steps"));
children.push(H2("Week 1: zero-cost measurements and settings"));
children.push(...NL([
  "**Camera settings audit (all 3 buildings).** Fix the shutter at 1/500 s (try 1/1000 s); enable BLC/HLC/WDR where offered and set the exposure region to the lane, not the opening. Confirm the RTSP main stream at full resolution, H.264/H.265 at 6-8 Mbps or more for 4MP, and I-frame interval at most 2x the frame rate. Turn 3D DNR down (it smears moving characters) and keep 20-25 fps. Record before/after clips.",
  "**Measure the existing footage, don't guess.** From the 33-vehicle runs and evidence crops, log for every vehicle: plate box width/height in px, which side was visible, and whether a bike had a front plate. This calibrates the single most influential unknown (Figure 5).",
  "**Get the camera inventory** already requested in the testing plan. Specifically: which of the 800+ units are varifocal, which have true WDR (not DWDR), minimum shutter, and whether any spares exist. That decides S6 vs S7.",
  "**Submit one management request for the Building A pilot pair** that covers everything at once: the existing camera re-aimed at entering traffic, the second camera's mounting point, height (2.4-3 m), aim, cable run and one LED. Bundling it into one round is the biggest time saving available.",
]));
children.push(H2("Weeks 2-3: pilot pair at Building A (one management round)"));
children.push(...NL([
  "After management mounts the pair, record both cameras over the same period so every vehicle is seen by its direction's camera. Keep a few hours of the old single-camera aim on record for comparison.",
  "Collect at least 100 vehicles including 50 bikes, in day and backlit hours. Label ground truth with exact timestamps, plate size in px and direction (the DECISIONS.md ground-truth gaps).",
  "Score both cameras with score_accuracy.py (use --coverage and --time-window 10, as in DECISIONS.md) and check the Table 13 gates.",
  "Record backlit hours with the exit camera's LED on and off (test plan rows 2-4).",
]));
children.push(H2("Weeks 2-4: software and hardware in parallel"));
children.push(
  B("**GPU host:** order an RTX 5060-class desktop. Until it arrives, run evaluation on Colab/Kaggle as planned for the fine-tune."),
  B("**Plate-detector fine-tune on Pakistani plates** (DECISIONS.md #1-3). It addresses the remaining bike plateau that no camera option removes."),
  B("**Pipeline changes that make pair cameras cheap:** a per-camera config with gate_id, camera role (entry/exit) and fixed direction; 640-px vehicle input for pair cameras; a motion gate that skips idle frames; early event emission for banned plates (NFR-1); cross-camera plate dedup per gate."),
  B("**Merge msnupdated into main** and update the README, so the team and reviewers work from the real state (66.7-72.7% benchmark, not the clip-2 anecdote)."),
);
children.push(H2("Weeks 4-8: rollout (one management round)"));
children.push(
  B("If the pilot passes: request the remaining two pairs (Buildings B and C) in a single round, S6 or S7, and re-run the benchmark per gate and per camera. If the pilot fails a gate, use the next round to adjust the pilot pair (Table 13 \"If it fails\" column) before rolling out."),
  B("Collect night footage at each gate (no night data exists yet) and decide on LED vs IR per gate."),
  B("Re-check compute on the GPU host with all six streams at peak traffic; confirm under 70% load."),
);

// ---- 10. Risks
children.push(H1("10. Risks and limitations of this analysis"));
children.push(
  B("**Simulation, not measurement.** One daytime anchor (33 vehicles, about +/-3% per vehicle) calibrates the model. Backlit and night figures are physics-based extrapolations. The pilot exists to replace them with data."),
  B("**Site geometry assumed, not surveyed.** Lane width 3.5 m, camera heights 2.4-3 m and distances come from the photos and typical ramps. Building A's curved ramp may force different positions; measure on site."),
  B("**Unknown camera model.** 'Existing' is modelled as a 4MP, about 88 deg fixed-lens camera with about 70 dB effective range. If the campus units are already varifocal or true WDR, S1 and S5 improve, but the two-lane and plate-side limits remain."),
  B("**GPU numbers are estimates.** CPU stage times were measured; GPU speed-ups are typical values for these model sizes, to confirm on the actual card."),
  B("**Prices move.** Retail listings in Pakistan change often and many say 'price on request'; quotes are needed."),
  B("**Gates without a lane separator.** If traffic does not keep to its side, each pair camera must cover the full road (simulated: existing-model pair drops to about 71% for bikes; use varifocal cameras there). A vehicle may be seen by both cameras of a pair; cross-camera dedup handles that."),
  B("**Management round time is an assumption.** 1-2 weeks per round is assumed; the time ranking holds for any value because the single-camera route always needs more rounds, but the absolute weeks scale with it."),
);

// ---- Appendix A
children.push(H1("Appendix A. Model equations and parameters"));
children.push(Tbl(["Quantity", "Formula / value", "Source"],
  [
    ["Pixels per metre at distance d", "PPM = sensor_px / (2 d tan(HFOV/2))", "Lens geometry"],
    ["Character height (px)", "PPM x h_char x cos(atan(mount_height / d))", "Geometry; h_char car 60 mm, bike 46 mm (fitted)"],
    ["Single-frame read (resolution)", "logistic((char_px - 10) / 2)", "Repo sweep: 55 px plate marginal, 93 px plate reliable"],
    ["Motion blur (px)", "speed x exposure x PPM x 0.55", "0.55 = share of motion across the image plane at 30-45 deg"],
    ["Blur factor", "1 / (1 + (blur / (0.75 char_px))^4)", "~0.99 at blur = char/4; 0.5 at 3/4 char"],
    ["Required dynamic range", "20 log10(L_bright / L_plate) + 18 dB", "18 dB keeps character contrast"],
    ["Exposure factor", "logistic((DR_camera - DR_required) / 4 dB)", "Existing ~70 dB; WDR/ANPR 120 dB"],
    ["Auto exposure time", "min(K / L_plate, 1/25 s); K = 2 (existing), 1 (WDR), 0.5 (ANPR)", "Gives ~1/60 s at 120 lux for existing cameras"],
    ["Fixed-shutter noise factor", "logistic((36 - gain_dB) / 5), gain = 20 log10(t_auto / t_fixed)", "Gain above ~36 dB destroys strokes"],
    ["Multi-frame combination", "1 - (1 - p_best) x PRODUCT over other frames of (1 - 0.35 p_i)", "Frames are correlated; mirrors best-reading aggregator"],
    ["Final per-vehicle probability", "p_read x ceiling x coverage x (1 - occlusion) x P(plate on visible side)", "Ceiling: cars 97.5%, bikes 96%"],
    ["Lighting levels", "Garage day 400 lux; backlit shade 60 lux vs exit 30,000 lux; night 40 lux + IR", "Typical values; lognormal spread per vehicle"],
    ["Front-plate share (bikes)", "35% (swept 5-95% in Figure 5)", "Assumption from the Building A note; measure it"],
    ["Occlusion", "1 camera per gate: car 4-5%, bike 18-22%; pair: car 2%, bike 10%", "Assumption (parked bikes, other lane, rider)"],
    ["Speeds at capture point", "Cars N(14, 4) km/h; bikes N(19, 6) km/h", "Assumption for a gate ramp"],
    ["Compute load", "rho = cams x fps x (duty x t_busy + (1 - duty) x t_idle); M/D/1 wait = rho / (2(1 - rho)) x t_busy", "fps 5, duty 25%, t_idle 2 ms with motion gating"],
    ["Condition weighting", "55% normal day, 20% backlit hours, 25% night", "Assumption for all-day averages"],
    ["Pair camera coverage", "Each camera frames its direction\'s half of the road (3.5 m + 1 m margin); full-road case tested in Table 6", "Assumes traffic keeps to its side"],
    ["Position tolerance", "Grid: distance 2.5-8 m x height 2.2-4 m x LED on/off x facing/cropping; pass = cars >= 90% and bikes >= 75% (day + backlit)", "Table 11"],
    ["Time model", "weeks = rounds x (1-2 wk management + 0.5 wk test) + procurement; expected trial rounds = 1 / (1 - (1 - p)^3)", "Table 12; p = share of positions passing"],
  ], [2300, 4126, 2600], { size: 16 }));
children.push(Caption("Table A1. Every equation and parameter used. The simulation scripts (sim.py, charts.py) are in docs/camera-strategy/ in the repository so any number can be re-run with different assumptions."));

children.push(H1("Appendix B. Sources"));
children.push(
  B("Repository: msnupdated:docs/DECISIONS.md (detector sweep, decisions 1-13); docs/ACCURACY_REPORT_MSNUPDATED_33.md and _V2.md; hifza/accuracy-eval:cv-service/docs/ACCURACY_REPORT.md; cv-service/README.md (CPU timing, footage 2560x1440 @ 20 fps); docs/PROJECT_SPEC.md, FRD.md, ARCHITECTURE.md (targets, NFR-1, lane separators)."),
  B("Attached: ANPR Manual Testing Plan (Buildings A-C) and ANPR Manual Testing Plan - Building A (site photos, observed failures)."),
  B("Benchmarks: run in this session on a 4-vCPU Intel Xeon @ 2.1 GHz with PyTorch 2.16 CPU, Ultralytics 8.4, PaddleOCR 3.8 (oneDNN disabled)."),
  B("Prices (accessed Dec 2026): powerhouseexpress.com.pk (Hikvision category, DS-2CD2643G2-IZS); w11stop.com (DS-2CD2643G2-IZS, DS-2CD1641FWD-I); qeemat.com.pk and zestrogaming.com (RTX 5060); hikvision.com (ANPR product pages, no local prices)."),
);

// move table captions above their tables, kept with the table
for (let i = 0; i < children.length - 1; i++) {
  if (children[i] instanceof Table && CAPS.has(children[i + 1])) {
    const cap = Caption(CAPS.get(children[i + 1]), true);
    children.splice(i, 2, cap, children[i]);
    i++;
  }
}
// ======================================================================== document
const doc = new Document({
  creator: "UCP Gate Vision team", title: "ANPR Camera Strategy: 1 camera vs an entry/exit pair per gate",
  styles: {
    default: { document: { run: { font: FONT, size: 21, color: INK } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 30, bold: true, font: FONT, color: ACCENT }, paragraph: { spacing: { before: 300, after: 140 }, outlineLevel: 0, keepNext: true } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 25, bold: true, font: FONT, color: INK }, paragraph: { spacing: { before: 220, after: 100 }, outlineLevel: 1, keepNext: true } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 22, bold: true, font: FONT, color: INK }, paragraph: { spacing: { before: 160, after: 80 }, outlineLevel: 2, keepNext: true } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [
      { level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } },
      { level: 1, format: LevelFormat.BULLET, text: "\u2013", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1080, hanging: 270 } } } } ] },
    { reference: "steps", levels: [
      { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } } ] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, right: 1440, bottom: 1300, left: 1440 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: "ANPR camera strategy: 1 camera vs an entry/exit pair per gate", font: FONT, size: 16, color: "888888" })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
      new TextRun({ text: "Page ", font: FONT, size: 16, color: "888888" }), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: "888888" })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT); });
