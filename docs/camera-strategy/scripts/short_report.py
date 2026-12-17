"""Numbers + figures for the short (submission) report.
Usage: python short_report.py <status_report_media_dir> <outdir>
The media dir holds the frames extracted from ANPR_Status_Report_2.docx (13 Nov 2026)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
MEDIA, OUT = sys.argv[1], sys.argv[2]
sys.argv = sys.argv[:1]
import sim

os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b9b9b9"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK, "figure.dpi": 200,
})

# ------------------------------------------------------------------ measured inputs (this session)
DECODE_MS = {"4MP": 7.0, "8MP": 12.1}      # H.264 decode per frame, 2560x1440 vs 3840x2160, 4-vCPU Xeon
DET_8MP_EXTRA_MS = 119.7 - 112.2          # vehicle detector imgsz 1280 on an 8 MP vs 4 MP frame
STREAM_FPS = 20                            # recorded footage is 20 fps; every frame must be decoded
W = dict(day=0.55, backlit=0.20, night=0.25)

OPTS = [  # key, label, allowed?
    ("S0", "A. Today: 1 camera per gate", True),
    ("S1", "B. 1 per gate, repositioned + settings", True),
    ("S2", "C. B + LED light", True),
    ("S3", "D. C + heavy preprocessing", False),
    ("H1", "E. C with an 8 MP camera", False),
    ("S6", "F. Entry/exit pair, 4 MP (campus model) + LED", True),
    ("S7", "G. Pair: campus 4 MP entry + 4 MP WDR exit", True),
]
res = {}
for k, lab, ok in OPTS:
    sim.RNG = np.random.default_rng(7)
    r = sim.run_scenario(k, front_plate=0.35)
    for vt in ("car", "bike"):
        r[f"avg_{vt}"] = sum(W[c] * r[f"{c}_{vt}"] for c in W)
    r["cost_lo"], r["cost_hi"] = sim.cost(k)
    r["label"], r["allowed"] = lab, ok
    res[k] = r
    print(k, round(r["day_bike"], 3), round(r["avg_bike"], 3), round(r["avg_car"], 3), r["cost_lo"], r["cost_hi"])

# ------------------------------------------------------------------ processing per gate (4-core CPU basis)
def per_cam(kind, preproc=False, mp="4MP", hw="cpu_box", fps=5.0, duty=0.25):
    busy = sim.frame_cost_ms(kind, hw, preproc)
    base = sim.frame_cost_ms(kind, hw, False)
    if mp == "8MP":
        busy += DET_8MP_EXTRA_MS / (sim.GPU_SPEEDUP["yolo"] if hw == "gpu" else 1)
        base += DET_8MP_EXTRA_MS / (sim.GPU_SPEEDUP["yolo"] if hw == "gpu" else 1)
    infer = fps * (duty * base + (1 - duty) * sim.IDLE_MS)
    pre = fps * duty * (busy - base)
    dec = STREAM_FPS * DECODE_MS[mp]
    return dict(frame_ms=busy, infer=infer, pre=pre, decode=dec)

PROC = {}
for key, lab, kind, n, pre, mp in [
    ("single", "1 camera per gate (4 MP)", "shared", 1, False, "4MP"),
    ("pre", "1 camera + heavy preprocessing", "shared", 1, True, "4MP"),
    ("8mp", "1 camera per gate, 8 MP", "shared", 1, False, "8MP"),
    ("pair", "Entry/exit pair (2 x 4 MP)", "lane", 2, False, "4MP"),
]:
    out = {"label": lab, "cams": n}
    for hw in ("cpu_box", "gpu"):
        c = per_cam(kind, pre, mp, hw)
        out[hw] = {k: (v * n if k != "frame_ms" else v) for k, v in c.items()}
        out[hw]["total"] = out[hw]["infer"] + out[hw]["pre"] + out[hw]["decode"]
    PROC[key] = out
    print(key, {hw: round(out[hw]["total"]) for hw in ("cpu_box", "gpu")}, round(out["cpu_box"]["frame_ms"]))

json.dump(dict(res=res, proc=PROC, decode=DECODE_MS, det8=DET_8MP_EXTRA_MS),
          open(os.path.join(OUT, "data_short.json"), "w"), indent=1)

# ------------------------------------------------------------------ F1: evidence crops from the status report
crops = [
    ("bb43b15f42332b837d3326c3436b32a026b0856d.png", (1040, 378, 1150, 458), (1095, 415, 1110, 425),
     "Building A (Fig. 1)\nrear plate: unclear"),
    ("57d22bb54e207340d848f40cfdfbcc5008db040a.png", (842, 392, 952, 472), (880, 426, 915, 440),
     "Building C (Fig. 4)\nfront plate: unclear"),
    ("f20471dbf658f17dcd65333008ab19714ca9025e.png", (692, 275, 802, 355), (729, 309, 764, 321),
     "Building B (Fig. 3)\nfront plate: unclear"),
    ("d8f52533744f07a85dd130e0cdd2f21d8b8e9949.png", (257, 300, 367, 380), (290, 336, 333, 352),
     "Building B (Fig. 2)\nfront plate LEV 950: clear"),
]
fig, axs = plt.subplots(1, 4, figsize=(9.6, 2.6))
for ax, (f, box, plate, title) in zip(axs, crops):
    im = Image.open(os.path.join(MEDIA, f)).convert("RGB").crop(box)
    ax.imshow(im, interpolation="nearest")
    ax.add_patch(Rectangle((plate[0] - box[0] - 0.5, plate[1] - box[1] - 0.5), plate[2] - plate[0],
                           plate[3] - plate[1], fill=False, ec=ORANGE, lw=1.6))
    ax.set_title(title, fontsize=8.5, fontweight="normal", color=INK)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(True); s.set_color(GRID)
fig.text(0.01, 0.01, "Crops of the figures in the Status Report of 13 Nov 2026, enlarged without smoothing; verdicts as recorded there. "
         "Orange box = plate.", fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(os.path.join(OUT, "f1_plate_pixels.png")); plt.close(fig)

# ------------------------------------------------------------------ F2: simulated accuracy per option
fig, ax = plt.subplots(figsize=(8.6, 4.1))
keys = [k for k, _, _ in OPTS][::-1]
y = np.arange(len(keys))
for j, (vt, col, lab) in enumerate((("car", BLUE, "Cars"), ("bike", ORANGE, "Bikes"))):
    vals = [res[k][f"avg_{vt}"] * 100 for k in keys]
    bars = ax.barh(y + (0.2 if vt == "car" else -0.2), vals, 0.36, color=col, label=lab)
    for b, v, k in zip(bars, vals, keys):
        if not res[k]["allowed"]:
            b.set_hatch("////"); b.set_edgecolor("white"); b.set_linewidth(0)
        ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.0f}", va="center", fontsize=8, color=INK)
ax.axvline(90, color=BLUE, ls="--", lw=1); ax.axvline(75, color=ORANGE, ls=":", lw=1.2)
ax.text(91, -0.5, "car target 90%", fontsize=7.5, color=INK2, ha="left")
ax.text(74, -0.5, "bike target 75%", fontsize=7.5, color=INK2, ha="right")
ax.set_yticks(y)
ax.set_yticklabels([res[k]["label"] + ("  [excluded]" if not res[k]["allowed"] else "") for k in keys], fontsize=8.5)
ax.set_xlim(0, 105); ax.set_ylim(-0.7, len(keys) - 0.4)
ax.set_xlabel("Correct plate reads, all-day average (%)")
ax.set_title("Simulated read rate per option", loc="left", fontsize=10)
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=8.5)
fig.text(0.01, 0.005, "Hatched = excluded by the processing constraint. Simulated - model calibrated to the team's 33-vehicle benchmark; weights 55% day, 20% backlit, 25% night.",
         fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(os.path.join(OUT, "f2_accuracy.png")); plt.close(fig)

# ------------------------------------------------------------------ F3: processing per gate
fig, ax = plt.subplots(figsize=(8.6, 3.1))
order = ["pair", "8mp", "pre", "single"]
y = np.arange(len(order))
left = np.zeros(len(order))
for part, col, lab in (("infer", BLUE, "Detection + OCR"), ("pre", ORANGE, "Image preprocessing"),
                       ("decode", AQUA, "Video decoding")):
    vals = np.array([PROC[k]["cpu_box"][part] / 10 for k in order])  # ms per s -> % of the 4-core server
    ax.barh(y, vals, 0.55, left=left, color=col, label=lab, edgecolor="white", linewidth=1.5)
    left += vals
for yi, v in zip(y, left):
    ax.text(v + 1.5, yi, f"{v:.0f}%", va="center", fontsize=8.5, color=INK)
ax.set_yticks(y); ax.set_yticklabels([PROC[k]["label"] for k in order], fontsize=8.5)
ax.set_xlabel("Load per gate, % of one 4-core server CPU (5 processed frames/s, busy 25% of the time)")
ax.set_xlim(0, max(left) * 1.15)
ax.set_title("Processing needed per gate", loc="left", fontsize=10)
ax.legend(loc="lower right", frameon=False, fontsize=8)
fig.text(0.01, 0.005, "Measured stage timings (YOLOv8n, PaddleOCR, OpenCV/FFmpeg H.264 decode at 20 fps) on a 4-vCPU Xeon 2.1 GHz.",
         fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(os.path.join(OUT, "f3_processing.png")); plt.close(fig)
print("done")
