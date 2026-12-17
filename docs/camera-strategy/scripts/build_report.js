// Builds the short submission report. Usage: node build_report.js <charts_dir> <out.docx>
// Needs <charts_dir>/data_short.json + f1..f3 (short_report.py) and data.json (charts.py: time model).
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, HeadingLevel, LevelFormat, BorderStyle, Footer, Header, PageNumber,
} = require("docx");

const DIR = process.argv[2], OUT = process.argv[3];
const S = JSON.parse(fs.readFileSync(path.join(DIR, "data_short.json"), "utf8"));
const L = JSON.parse(fs.readFileSync(path.join(DIR, "data.json"), "utf8").replace(/Infinity/g, "1e9"));
const R = S.res, PR = S.proc, T = L.times, TOL = L.tolerance;
const pct = (x) => `${Math.round(x * 100)}%`;
const k = (x) => (x === 0 ? "0" : `${Math.round(x / 1000)}k`);
const cash = (id) => (R[id].cost_hi === 0 ? "0" : `${k(R[id].cost_lo)} - ${k(R[id].cost_hi)}`);
const load = (key) => Math.round(PR[key].cpu_box.total / 10);
const dLoad = (key) => { const d = Math.round((PR[key].cpu_box.total / PR.single.cpu_box.total - 1) * 100); return d === 0 ? "same" : `+${d}%`; };
const tr = (name) => { const t = T[name]; return [`${t.rounds_lo} - ${t.rounds_hi}`, `${Math.round(t.weeks_lo)} - ${Math.round(t.weeks_hi)}`, pct(t.bike)]; };
const TK = Object.keys(T);
const tkey = (prefix) => TK.find((x) => x.startsWith(prefix));

const FONT = "Arial", INK = "191919", INK2 = "555555", ACCENT = "1F4E79", SHADE = "EAF1F8", HEAD = "D9E2EC";

function runs(text, base = {}) {
  return text.split("**").map((t, i) => new TextRun({ text: t, bold: i % 2 === 1 || base.bold, italics: base.italics, size: base.size, color: base.color, font: FONT }));
}
const P = (text, opts = {}) => new Paragraph({ children: runs(text, opts), spacing: { after: 120, line: 276 }, keepNext: opts.keepNext });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })] });
const B = (text) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, children: runs(text), spacing: { after: 60, line: 264 } });
let inst = 0;
const NL = (items) => { inst += 1; return items.map((t) => new Paragraph({ numbering: { reference: "steps", level: 0, instance: inst }, children: runs(t), spacing: { after: 80, line: 264 } })); };
const Cap = (t) => new Paragraph({ keepNext: true, children: runs(t, { italics: true, size: 18, color: INK2 }), spacing: { before: 160, after: 80 } });
const Note = (t) => new Paragraph({ children: runs(t, { italics: true, size: 17, color: INK2 }), spacing: { before: 60, after: 200 } });
function Img(file, w, h, caption) {
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: fs.readFileSync(path.join(DIR, file)), transformation: { width: w, height: h },
        altText: { title: caption, description: caption, name: file } })] }),
    new Paragraph({ children: runs(caption, { italics: true, size: 18, color: INK2 }), spacing: { before: 40, after: 200 } }),
  ];
}
const bd = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: bd, bottom: bd, left: bd, right: bd };
function Tbl(headers, rows, widths, opts = {}) {
  const cell = (text, w, head, fill, bold) => new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: head ? { type: ShadingType.CLEAR, fill: HEAD, color: "auto" } : fill ? { type: ShadingType.CLEAR, fill, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: String(text).split("\n").map((line) => new Paragraph({ children: runs(line, { bold: head || bold, size: opts.size || 18 }), spacing: { after: 0 } })),
  });
  return new Table({
    width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA }, columnWidths: widths,
    rows: [
      ...(headers ? [new TableRow({ tableHeader: true, cantSplit: true, children: headers.map((h, i) => cell(h, widths[i], true)) })] : []),
      ...rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, widths[i], false,
        opts.highlight && opts.highlight.includes(ri) ? "FFF4CC" : (opts.firstColShade && i === 0 ? SHADE : undefined), opts.firstColBold && i === 0)) })),
    ],
  });
}
function Box(lines) {
  return lines.map((t, i) => new Paragraph({
    children: runs(t), shading: { type: ShadingType.CLEAR, fill: SHADE, color: "auto" },
    border: { left: { style: BorderStyle.SINGLE, size: 24, color: ACCENT, space: 8 } },
    spacing: { before: i === 0 ? 120 : 0, after: i === lines.length - 1 ? 200 : 60, line: 276 }, indent: { left: 160, right: 160 },
  }));
}

const C = [];
// ------------------------------------------------------------------ title block
C.push(new Paragraph({ children: [new TextRun({ text: "Technical Note", font: FONT, size: 36, bold: true, color: ACCENT })], spacing: { after: 60 } }));
C.push(new Paragraph({ children: [new TextRun({ text: "Automatic Number Plate Recognition (ANPR) System: camera configuration for readable motorbike plates", font: FONT, size: 24, color: INK2 })], spacing: { after: 200 } }));
C.push(Tbl(null, [
  ["Subject", "Choice of camera configuration at Gates A, B and C"],
  ["Date", "17 December 2026"],
  ["Reference", "Project Status Report, 13 November 2026"],
  ["Prepared by", "ANPR project team"],
  ["Status", "For decision"],
], [2000, 7026], { size: 19, firstColShade: true, firstColBold: true }));

// ------------------------------------------------------------------ 1 purpose
C.push(H1("1. Purpose"));
C.push(P("The Status Report of 13 November 2026 found that car plates are clear at all three buildings, but motorbike plates are generally unreadable. This note compares the ways to fix this and recommends one. It applies one constraint: **higher-resolution (\"heavy\") cameras are not to be used, because they increase processing.** Figures marked \"simulated\" come from a model calibrated on the team's own test results; everything else is measured or recorded."));

// ------------------------------------------------------------------ 2 evidence
C.push(H1("2. Evidence"));
C.push(Cap("Table 1. What has been observed or measured so far."));
C.push(Tbl(["Evidence", "Finding", "Source"], [
  ["Building A field log (Video 3, 35 vehicles)", "8 of 8 car plates clear; 0 of 26 bike plates legible", "Status Report, Appendix A"],
  ["Buildings B and C footage", "Car plates clear; one bike plate readable (Building B)", "Status Report, Section 3"],
  ["Team accuracy test (33 vehicles)", "Cars read correctly 89-95%; bikes 29-36%", "Team accuracy reports V1 and V2"],
  ["Plate detector size test", "A vehicle must be about 300 px wide (plate about 55 px) before reading works; plates under 24 x 10 px are discarded; bike-shaped crops fail first", "Team detector sweep (project decision log)"],
  ["Processing on current laptop", "1.3 - 1.4 s per frame, CPU only", "Team measurement"],
  ["Processing stages (this study)", "Vehicle detection 33 ms at 640 px input, 112 ms at 1280 px; plate OCR about 206 ms per plate; video decoding 7.0 ms per 4 MP frame, 12.1 ms per 8 MP frame", "Measured on a 4-core server CPU"],
], [2500, 4326, 2200]));
C.push(...Img("f1_plate_pixels.png", 600, 163, "Figure 1. Bike plates from the Status Report figures. The plate occupies only a few pixels of a frame that covers the whole road in both directions."));
C.push(P("**Cause.** Each gate has one wide-angle camera that must cover the full road width and both directions of traffic. Bike plates are small, so in that frame they fall below the size the plate detector needs (Table 1, row 4). The camera also sees half of the bikes from the front, where many carry no usable plate, and at Building A it faces the bright exit, which turns riders into silhouettes (Building A testing plan). **These are limits of what the camera captures; software and image processing cannot add detail that is not in the frame.**"));

// ------------------------------------------------------------------ 3 options
C.push(H1("3. Options assessed"));
C.push(P("Seven configurations were simulated for all three gates. Options A to E keep one camera per gate. Options F and G give each gate a pair: an **entry camera** that watches entering vehicles and an **exit camera** that watches exiting vehicles, each from behind and close up. Both pair options use the same 4 MP camera class as the existing cameras."));
C.push(Cap("Table 2. Options compared. Read rates are simulated all-day averages (55% day, 20% backlit, 25% night). Targets: cars above 90%, bikes above 75% (project specification). Processing: load per gate on a 4-core CPU, including video decoding (Section 4). Cash excludes labour, which university management provides, and the GPU machine, which every option needs."));
const row = (id, cams) => [R[id].label, cams, `${load(PROC_KEY[id])}% (${PROC_KEY[id] === "single" && id !== "S0" ? "same" : id === "S0" ? "base" : dLoad(PROC_KEY[id])})`, pct(R[id].avg_bike), pct(R[id].avg_car), cash(id)];
const PROC_KEY = { S0: "single", S1: "single", S2: "single", S3: "pre", H1: "8mp", S6: "pair", S7: "pair" };
const verdict = { S0: "No", S1: "No", S2: "No", S3: "No; excluded (processing)", H1: "No; excluded (heavy camera)", S6: "Yes: recommended", S7: "Yes: fallback" };
C.push(Tbl(["Option", "Cameras (3 gates)", "Load per gate", "Bikes read", "Cars read", "Cash, PKR", "Meets targets?"], [
  [...row("S0", "3 existing"), verdict.S0],
  [...row("S1", "3 existing, moved"), verdict.S1],
  [...row("S2", "3 existing + 6 LED lights"), verdict.S2],
  [...row("S3", "as C"), verdict.S3],
  [...row("H1", "3 new 8 MP + 6 LED"), verdict.H1],
  [...row("S6", "3 existing + 3 campus 4 MP + 3 LED"), verdict.S6],
  [...row("S7", "3 existing + 3 new 4 MP WDR + 3 LED"), verdict.S7],
], [1950, 1450, 1150, 700, 700, 1050, 2026], { highlight: [5, 6], size: 17 }));
C.push(...Img("f2_accuracy.png", 600, 286, "Figure 2. Simulated read rates per option (all-day average)."));
C.push(P("**Why the pair works.** Most of the gain comes from seeing every vehicle from behind: every bike carries a rear plate, while a usable front plate is assumed on only 35% of bikes. The exit camera faces inward with an LED, so it is not backlit, and each camera is close to its own lane. An 8 MP camera adds pixels, but it still sees half of the traffic from the front and stays at 53% for bikes. Even if every bike had a front plate, one camera per gate would reach only about 64% (simulated)."));

// ------------------------------------------------------------------ 4 processing
C.push(H1("4. Processing load"));
C.push(Cap("Table 3. Processing per gate, from measured stage timings (5 processed frames per second per camera, vehicles present 25% of the time, every 20 fps frame decoded)."));
C.push(Tbl(["Configuration", "Time per processed frame", "Load per gate (% of a 4-core CPU)", "Change vs today"], [
  ["1 camera per gate, 4 MP (today)", `${Math.round(PR.single.cpu_box.frame_ms)} ms`, `${load("single")}%`, "-"],
  ["1 camera + heavy preprocessing", `${Math.round(PR.pre.cpu_box.frame_ms).toLocaleString("en")} ms`, `${load("pre")}%`, dLoad("pre")],
  ["1 camera per gate, 8 MP", `${Math.round(PR["8mp"].cpu_box.frame_ms)} ms`, `${load("8mp")}%`, dLoad("8mp")],
  ["Entry/exit pair, 2 x 4 MP", `${Math.round(PR.pair.cpu_box.frame_ms)} ms per camera`, `${load("pair")}%`, dLoad("pair")],
], [3200, 1900, 2200, 1726], { highlight: [3] }));
C.push(...Img("f3_processing.png", 600, 216, "Figure 3. Processing needed per gate, split by stage (measured)."));
C.push(P(`A pair camera sees one direction close up, so vehicles are large in the frame. Vehicle detection can then run on a 640 px input (33 ms) instead of 1280 px (112 ms), and each frame holds fewer vehicles. The main added cost is decoding the second video stream. **Six pair cameras therefore need about the same processing as today's three cameras (${dLoad("pair")} per gate): less than 8 MP cameras (${dLoad("8mp")}) and far less than heavy preprocessing (${dLoad("pre")}).**`));
C.push(P("Under every option the current laptop cannot run three gates live, so a GPU machine is required regardless (PKR 230-330k). With one mid-range GPU (RTX 5060 class), detection and reading for six pair cameras would use about a quarter of its capacity (estimate; GPU speed not yet measured)."));

// ------------------------------------------------------------------ 5 cost and time
C.push(H1("5. Cost and time"));
C.push(P("Moving and mounting cameras is done by university management, so it costs no cash, but each change needs a request and a wait (assumed 1-2 weeks plus half a week of testing). The number of such rounds decides how long each route takes."));
C.push(Cap("Table 4. Simulated time to a final setup. Rounds = management requests needed."));
C.push(Tbl(["Route", "Management rounds", "Calendar weeks", "Bikes read at the end"], [
  ["Position and lighting trials, 1 camera per gate (B/C)", ...tr(tkey("S2"))],
  ["Entry/exit pair, campus 4 MP cameras (F)", ...tr(tkey("S6"))],
  ["Entry/exit pair with 4 MP WDR exit camera (G)", ...tr(tkey("S7"))],
  ["Trials first, then pairs", ...tr(tkey("Try"))],
], [4300, 1500, 1500, 1726], { highlight: [1, 2] }));
C.push(P(`Of 480 single-camera mounting positions simulated (distance, height, facing, with and without LED), **none** met both targets; the best reached ${pct(TOL.single.best_bike)} for bikes. For a pair, ${pct(TOL.pair_exist.pass_rate)} of positions passed with the campus 4 MP camera and ${pct(TOL.pair_vari.pass_rate)} with a 4 MP WDR varifocal exit camera. Single-camera trials therefore cost the most time and do not reach the target.`));

// ------------------------------------------------------------------ 6 conclusion
C.push(H1("6. Conclusion"));
C.push(...NL([
  "**Bike plates are unreadable because of how the single camera per gate is placed, not because of processing.** The field log (0 of 26 bike plates at Building A), the team's accuracy test (bikes 29-36%) and the detector size test all point to plates that are too small, often seen from the front, and backlit at Building A.",
  `**Options that keep one camera per gate do not reach the bike target.** Repositioning and LED lighting reach about ${pct(R.S2.avg_bike)}; heavy preprocessing (${pct(R.S3.avg_bike)}) and 8 MP cameras (${pct(R.H1.avg_bike)}) do little better and are excluded by the processing constraint.`,
  `**The no-heavy-camera constraint does not change the recommendation.** The entry/exit pair uses the same 4 MP camera class, reaches the targets (bikes ${Math.round(R.S6.avg_bike * 100)}-${pct(R.S7.avg_bike)}, cars ${pct(R.S6.avg_car)}, simulated) and needs about the same processing as today (${dLoad("pair")} per gate).`,
  `**Recommendation:** install an entry/exit pair at each gate using campus 4 MP cameras, with an LED on each exit camera (Option F, PKR ${cash("S6")} cash). Use a 4 MP WDR varifocal exit camera instead (Option G, PKR ${cash("S7")}) at any gate where the pilot falls short or traffic does not keep to its side of the road. A GPU machine (PKR 230-330k) is needed in every case.`,
]));

// ------------------------------------------------------------------ 7 next steps
C.push(H1("7. Next steps and requests"));
C.push(...NL([
  "**Camera details and settings (no management round).** Provide the make and model of the gate cameras (requested in the Status Report). Set shutter to 1/500 s and turn on backlight compensation/WDR. The team will count how many bikes carry a readable front plate in existing footage, the most influential assumption.",
  "**Pilot pair at Building A (one management round).** Re-aim the existing camera at entering traffic, mount a second campus 4 MP camera for exiting traffic 2.5-6 m from the plates, and fit one LED at the exit. Record at least 100 vehicles, including backlit hours.",
  "**Decision gate.** If the pilot reads at least 75% of bikes and 90% of cars, request the two remaining pairs in a single round. If not, fit a 4 MP WDR varifocal exit camera (Option G) and re-test.",
  "**In parallel:** procure the GPU machine and grant live feed access, so the system can be tested in real time.",
]));

// ------------------------------------------------------------------ appendix
C.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun({ text: "Appendix A. Assumptions and method", font: FONT })] }));
C.push(P("The simulation follows each vehicle through the camera's view and estimates, for every processed frame, the size of the plate characters in pixels, motion blur, glare from bright areas, and whether a plate is visible on the side facing the camera. It is calibrated so that today's setup reproduces the team's 33-vehicle test. Daytime results are therefore anchored to measurements; backlit and night results are physics-based estimates. The pilot in Section 7 is the check on real footage. Scripts are in the project repository (docs/camera-strategy/scripts)."));
C.push(Cap("Table A1. Assumptions."));
C.push(Tbl(["Item", "Value used", "Basis"], [
  ["\"Heavy\" camera", "Higher resolution than the current 4 MP streams, e.g. 8 MP (3840 x 2160)", "Interpretation of the constraint"],
  ["Existing cameras", "4 MP (2560 x 1440, 20 fps), wide lens about 88 degrees, about 70 dB dynamic range; model not yet known", "Recorded footage; Status Report Section 4"],
  ["8 MP camera", "Same lens angle; smaller pixels need about 2.25x more light; PKR 22-45k each", "Sensor geometry; price is an assumption, quote needed"],
  ["Plate character height", "Bikes 46 mm, cars 60 mm", "Fitted to the team's accuracy test"],
  ["Reading threshold", "50% chance of a correct read at about 10 px character height", "Consistent with the detector size test"],
  ["Bikes with a usable front plate", "35%", "Assumption; to be measured (Step 1)"],
  ["Speed at the gate", "Cars 14 km/h, bikes 19 km/h (average)", "Assumption"],
  ["Lane discipline", "Each pair camera covers one side of the road. If traffic does not keep to its side, F falls to about 71% for bikes; G holds about 79%", "Assumption; sensitivity tested"],
  ["Processing", "5 frames processed per second per camera; vehicles present 25% of the time; GPU 15x (detection) and 8x (OCR) faster than the 4-core CPU", "CPU timings measured; GPU factor estimated"],
  ["Management round", "1-2 weeks per request plus 0.5 week of testing", "Assumption"],
  ["Prices", "Pakistani retail listings, December 2026: 4 MP WDR varifocal PKR 16-37k, 100 W LED PKR 6-15k, new camera point materials PKR 5-12k", "Retail listings; quotes needed"],
], [2100, 4426, 2500], { size: 17 }));

const doc = new Document({
  creator: "ANPR project team", title: "ANPR camera configuration: technical note",
  styles: {
    default: { document: { run: { font: FONT, size: 21, color: INK } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 26, bold: true, font: FONT, color: ACCENT }, paragraph: { spacing: { before: 280, after: 120 }, outlineLevel: 0, keepNext: true } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "steps", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, right: 1440, bottom: 1300, left: 1440 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: "ANPR System: Camera Configuration Technical Note", font: FONT, size: 16, color: "888888" })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
      new TextRun({ text: "Page ", font: FONT, size: 16, color: "888888" }), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: "888888" })] })] }) },
    children: C,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(OUT, b); console.log("wrote", OUT); });
