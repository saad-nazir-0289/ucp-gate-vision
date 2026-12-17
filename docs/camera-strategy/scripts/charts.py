"""Run sweeps + draw report charts. Usage: python charts.py <outdir>"""
import json, math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.argv = sys.argv[:2]
import sim

OUT = sys.argv[1] if len(sys.argv) > 1 else "charts"
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK, "figure.dpi": 200,
})
def footer(fig, text="Simulated - parametric model calibrated to the 33-vehicle benchmark; not a measurement."):
    fig.text(0.01, 0.005, text, fontsize=7.5, color=INK2, ha="left", va="bottom")

RES = {}
for sc in sim.SCEN_LABEL:
    sim.RNG = np.random.default_rng(7)
    r = sim.run_scenario(sc, front_plate=0.35)
    r["cost_lo"], r["cost_hi"] = sim.cost(sc)
    r["cams"] = sim.CAM_COUNT[sc]
    for hw in ("cpu_laptop", "cpu_box", "gpu"):
        L = sim.load(sim.CAM_COUNT[sc], sim.CAM_KIND[sc], hw, preproc=(sc == "S3"))
        r[f"rho_{hw}"] = L["rho"]; r[f"frame_ms_{hw}"] = L["per_frame_ms"]; r[f"lat_{hw}"] = L["frame_latency_s"]
    r["bike_avg"] = 0.55 * r["day_bike"] + 0.20 * r["backlit_bike"] + 0.25 * r["night_bike"]
    r["car_avg"] = 0.55 * r["day_car"] + 0.20 * r["backlit_car"] + 0.25 * r["night_car"]
    RES[sc] = r

# ---------- Chart 1: accuracy by scenario, 3 panels (day / backlit / night)
scs = list(sim.SCEN_LABEL)
labels = [sim.SCEN_LABEL[s] for s in scs]
fig, axes = plt.subplots(1, 3, figsize=(11, 5.2), sharey=True)
y = np.arange(len(scs))[::-1]
h = 0.36
for ax, cond, title in zip(axes, ("day", "backlit", "night"),
                           ("Normal daytime", "Backlit (Building A photos)", "Night")):
    car = [RES[s][f"{cond}_car"] * 100 for s in scs]
    bike = [RES[s][f"{cond}_bike"] * 100 for s in scs]
    ax.barh(y + h / 2 + 0.02, car, h, color=BLUE, label="Cars")
    ax.barh(y - h / 2 - 0.02, bike, h, color=ORANGE, label="Bikes")
    for yy, v in zip(y, car):
        ax.text(v + 1, yy + h / 2 + 0.02, f"{v:.0f}", va="center", fontsize=7.5, color=INK)
    for yy, v in zip(y, bike):
        ax.text(v + 1, yy - h / 2 - 0.02, f"{v:.0f}", va="center", fontsize=7.5, color=INK)
    ax.axvline(90, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.axvline(75, color=INK2, lw=1, ls=(0, (1, 2)))
    ax.set_xlim(0, 108); ax.set_ylim(-1.2, len(scs) - 0.4); ax.set_title(title, loc="left"); ax.set_xlabel("Correct plate reads (%)")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(y); axes[0].set_yticklabels(labels, fontsize=8.5)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, fontsize=8.5)
for ax in axes:
    ax.text(91, -0.95, "90", fontsize=7, color=INK2, ha="left")
    ax.text(74, -0.95, "75", fontsize=7, color=INK2, ha="right")
fig.text(0.99, 0.015, "dashed = car target 90%, dotted = bike target 75%", fontsize=7.5, color=INK2, ha="right")
fig.tight_layout(rect=(0, 0.035, 1, 0.96)); footer(fig)
fig.savefig(f"{OUT}/c1_accuracy.png"); plt.close(fig)

# ---------- Chart 2: character height on plate vs distance
d = np.linspace(1.5, 14, 300)
def charpx(cam_px, hfov, vt, height, dist):
    ppm = cam_px / (2 * dist * math.tan(math.radians(hfov / 2)))
    return ppm * sim.CHAR_H[vt] * np.cos(np.arctan(height / dist))
fig, ax = plt.subplots(figsize=(8.5, 4.4))
ax.plot(d, charpx(2560, 88, "car", 2.6, d), color=BLUE, lw=2)
ax.plot(d, charpx(2560, 88, "bike", 2.6, d), color=ORANGE, lw=2)
ax.plot(d, charpx(2688, 40, "bike", 2.6, d), color=AQUA, lw=2)
ax.axhline(sim.OCR_C50, color=INK2, lw=1, ls=(0, (3, 3)))
ax.axhline(sim.OCR_C50 + 2 * sim.OCR_S, color=INK2, lw=1, ls=(0, (1, 2)))
ax.text(13.9, sim.OCR_C50 + 0.4, "50% single-frame read", fontsize=7.5, color=INK2, ha="right")
ax.text(13.9, sim.OCR_C50 + 2 * sim.OCR_S + 0.4, "~88% single-frame read", fontsize=7.5, color=INK2, ha="right")
two_lane_min = 8.0 / (2 * math.tan(math.radians(44)))
one_lane_min = 4.5 / (2 * math.tan(math.radians(44)))
ax.axvspan(1.5, two_lane_min, color="#f2f2f2", zorder=0)
ax.text(two_lane_min - 0.1, 1.0, f"camera covering both directions: min {two_lane_min:.1f} m", fontsize=7.5, color=INK2, ha="right", va="bottom")
ax.axvline(one_lane_min, color=INK2, lw=0.8)
ax.text(one_lane_min + 0.1, 28, f"camera on one direction:\nmin {one_lane_min:.1f} m", fontsize=7.5, color=INK2, va="top")
ax.text(6.2, charpx(2560, 88, "car", 2.6, 6.2) + 1.0, "Car, existing 4MP wide lens", color=INK, fontsize=8)
ax.text(7.2, charpx(2560, 88, "bike", 2.6, 7.2) - 2.2, "Bike, existing wide lens", color=INK, fontsize=8)
ax.text(8.6, charpx(2688, 40, "bike", 2.6, 8.6) + 1.2, "Bike, 4MP varifocal set to 40°", color=INK, fontsize=8)
ax.set_ylim(0, 40); ax.set_xlim(1.5, 14)
ax.set_xlabel("Distance from camera to plate (m)"); ax.set_ylabel("Character height on plate (px)")
ax.set_title("Character height on the plate vs. distance", loc="left")
fig.tight_layout(rect=(0, 0.03, 1, 1)); footer(fig, "Geometry model: 2560/2688 px sensor width, camera 2.6 m high. Read thresholds from the repo's plate-size sweep.")
fig.savefig(f"{OUT}/c2_pixels_distance.png"); plt.close(fig)

# ---------- Chart 3: motion blur vs shutter
shutters = np.array([1/25, 1/50, 1/100, 1/250, 1/500, 1/1000, 1/2000])
lbl = ["1/25", "1/50", "1/100", "1/250", "1/500", "1/1000", "1/2000"]
ppm = 2560 / (2 * 4.5 * math.tan(math.radians(44)))
blur_bike = 19 / 3.6 * shutters * ppm * sim.MOTION_FRAC
blur_car = 14 / 3.6 * shutters * ppm * sim.MOTION_FRAC
bike_char = ppm * sim.CHAR_H["bike"] * math.cos(math.atan(2.6 / 4.5))
fig, ax = plt.subplots(figsize=(8.5, 4.0))
x = np.arange(len(shutters))
ax.bar(x - 0.2, blur_car, 0.38, color=BLUE, label="Car at 14 km/h")
ax.bar(x + 0.2, blur_bike, 0.38, color=ORANGE, label="Bike at 19 km/h")
for xi, v in zip(x, blur_bike):
    ax.text(xi + 0.2, v * 1.12, f"{v:.1f}", ha="center", fontsize=7.5, color=INK)
ax.axhline(bike_char / 4, color=INK2, lw=1, ls=(0, (3, 3)))
ax.text(6.45, bike_char / 4 * 1.12, f"blur = 1/4 of bike character height ({bike_char/4:.1f} px)", ha="right", fontsize=7.5, color=INK2)
ax.set_yscale("log"); ax.set_ylim(0.1, 60); ax.set_xticks(x); ax.set_xticklabels(lbl)
ax.set_xlabel("Exposure time (s)"); ax.set_ylabel("Motion blur (px, log scale)")
ax.set_title("Motion blur vs. exposure time (existing camera, 4.5 m)", loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper right"); ax.grid(axis="x", visible=False)
fig.tight_layout(rect=(0, 0.03, 1, 1)); footer(fig, "Geometry model. Shorter exposure needs more light or more gain (noise) - this is what lighting buys.")
fig.savefig(f"{OUT}/c3_blur_shutter.png"); plt.close(fig)

# ---------- Chart 4: processing capacity - camera streams one box can carry at 70% load
configs = [
    ("1 camera per gate, today's pipeline", "shared", False),
    ("1 camera per gate + heavy preprocessing", "shared", True),
    ("Entry/exit pair cams (640 px input)", "lane", False),
]
hws = [("cpu_laptop", "Team laptop CPU"), ("cpu_box", "4-core server CPU"), ("gpu", "RTX 5060-class GPU (est.)")]
cap = {}
fig, ax = plt.subplots(figsize=(8.5, 3.9))
yb = np.arange(len(configs))[::-1]
cols = [ORANGE, BLUE, AQUA]
for j, (hw, hwl) in enumerate(hws):
    vals = []
    for name, kind, pre in configs:
        rho1 = sim.load(1, kind, hw, preproc=pre)["rho"]
        vals.append(0.7 / rho1)
        cap[(name, hw)] = 0.7 / rho1
    ax.barh(yb + (1 - j) * 0.27, vals, 0.25, color=cols[j], label=hwl)
    for yy, v in zip(yb + (1 - j) * 0.27, vals):
        ax.text(v * 1.08, yy, f"{v:.1f}", va="center", fontsize=7.5, color=INK)
ax.set_xscale("log"); ax.set_xlim(0.05, 200)
ax.axvline(3, color=INK2, lw=1, ls=(0, (3, 3))); ax.axvline(6, color=INK2, lw=1, ls=(0, (1, 2)))
ax.text(3, -0.62, "3 cams", fontsize=7.5, color=INK2, ha="center"); ax.text(6, -0.62, "6 cams", fontsize=7.5, color=INK2, ha="center"); ax.set_ylim(-0.75, 2.45)
ax.set_yticks(yb); ax.set_yticklabels([c[0] for c in configs], fontsize=8.5)
ax.set_xlabel("Camera streams one machine can process at 70% load (log scale)")
ax.set_title("Camera streams one machine can carry", loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 1.0)); ax.grid(axis="y", visible=False)
fig.tight_layout(rect=(0, 0.03, 1, 1)); footer(fig, "YOLO + PaddleOCR CPU stage times measured in this session; laptop scaled to the repo's 1.35 s/frame; GPU estimated. 5 fps, 25% busy, motion-gated.")
fig.savefig(f"{OUT}/c4_capacity.png"); plt.close(fig)

# ---------- Chart 5: frame rate vs bike accuracy (frame-skip trade-off)
fps_list = [1, 2, 3, 5, 8, 12]
def bike_at_fps(sc, fps, cond="day"):
    vals = []
    for v in sim.views(sc):
        sim.RNG = np.random.default_rng(11)
        p, _ = sim.simulate_view("bike", cond, v["cam"], zone=v["zone"], height=v["height"],
                                 lanes_in_view=v["lanes_in_view"], plate_side=sim.side("bike", v["seen"]),
                                 bright_in_frame=v["bright"], shutter=v["shutter"], added_lux=v["added_lux"],
                                 occl=v["occl"]["bike"], preproc=v.get("preproc", False), fps=fps,
                                 interior_lux=v.get("interior"))
        vals.append(p)
    return float(np.mean(vals)) * 100
FPS = {sc: [bike_at_fps(sc, f) for f in fps_list] for sc in ("S0", "S1", "S6")}
fig, ax = plt.subplots(figsize=(8.5, 3.8))
for sc, col in zip(("S0", "S1", "S6"), (ORANGE, BLUE, AQUA)):
    ax.plot(fps_list, FPS[sc], color=col, lw=2, marker="o", ms=5)
    ax.text(12.3, FPS[sc][-1], sim.SCEN_LABEL[sc], va="center", fontsize=8, color=INK)
ax.set_xlim(0.5, 17.5); ax.set_ylim(0, 100)
ax.set_xticks(fps_list)
ax.set_xlabel("Frames processed per second per camera"); ax.set_ylabel("Bike plates read (%)")
ax.set_title("Bike read rate vs. frames processed per second", loc="left")
fig.tight_layout(rect=(0, 0.03, 1, 1)); footer(fig)
fig.savefig(f"{OUT}/c5_fps_tradeoff.png"); plt.close(fig)

# ---------- Chart 6: cost vs bike accuracy
fig, ax = plt.subplots(figsize=(8.5, 4.6))
for sc in scs:
    r = RES[sc]
    mid = (r["cost_lo"] + r["cost_hi"]) / 2 / 1000
    ax.errorbar(mid, r["bike_avg"] * 100, xerr=[[mid - r["cost_lo"] / 1000], [r["cost_hi"] / 1000 - mid]],
                fmt="o", color=BLUE, ms=7, ecolor="#9cc3ef", elinewidth=2, capsize=0,
                markeredgecolor="white", markeredgewidth=1.5)
    off = {"S2": (6, -11), "S3": (6, 4), "S4": (6, -4), "S5": (6, -10), "S6": (-8, 6), "S7": (6, 5), "S8": (6, -10), "S9": (-6, -12), "S0": (6, 3), "S1": (6, 4)}[sc]
    ax.annotate(sim.SCEN_LABEL[sc].split(" ", 1)[0], (mid, r["bike_avg"] * 100), xytext=off, textcoords="offset points",
                fontsize=8, color=INK, ha="left" if off[0] > 0 else "right")
ax.set_xscale("symlog", linthresh=50); ax.set_xlim(-5, 3000); ax.set_ylim(0, 100)
ax.axhline(75, color=INK2, lw=1, ls=(0, (1, 2))); ax.text(2900, 76.5, "bike target 75%", fontsize=7.5, color=INK2, ha="right")
ax.set_xlabel("One-time cash cost for 3 gates (PKR thousands; labour by university management; GPU host excluded)")
ax.set_ylabel("Bike plates read, all-day avg (%)")
ax.set_title("One-time cost vs. simulated bike accuracy", loc="left")
fig.tight_layout(rect=(0, 0.03, 1, 1)); footer(fig, "Simulated accuracy (55% day / 20% backlit / 25% night). Costs: Dec-2026 PK retail listings + assumptions; get quotes.")
fig.savefig(f"{OUT}/c6_cost_accuracy.png"); plt.close(fig)

# ---------- Chart 7: sensitivity to share of bikes with a front plate
fp = np.linspace(0.05, 0.95, 10)
SENS = {}
for sc in ("S1", "S6"):
    vals = []
    for f in fp:
        sim.RNG = np.random.default_rng(3)
        vals.append(sim.run_scenario(sc, front_plate=float(f))["day_bike"] * 100)
    SENS[sc] = vals
sim.FRONT_PLATE_BIKE = 0.35
fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.plot(fp * 100, SENS["S1"], color=BLUE, lw=2); ax.plot(fp * 100, SENS["S6"], color=AQUA, lw=2)
ax.text(96, SENS["S1"][-1], "S1 1 cam per gate, repositioned", va="center", fontsize=8, color=INK)
ax.text(96, SENS["S6"][-1] + 3, "S6 entry/exit pair per gate", va="center", fontsize=8, color=INK)
ax.axvline(35, color=INK2, lw=0.8, ls=(0, (3, 3))); ax.text(36, 8, "assumed 35%", fontsize=7.5, color=INK2)
ax.set_xlim(0, 125); ax.set_ylim(0, 100); ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_xlabel("Share of bikes carrying a readable FRONT plate (%)"); ax.set_ylabel("Bike plates read, day (%)")
ax.set_title("Sensitivity: share of bikes with a front plate", loc="left")
fig.tight_layout(rect=(0, 0.03, 1, 1)); footer(fig)
fig.savefig(f"{OUT}/c7_sensitivity_frontplate.png"); plt.close(fig)

# ---------- one-at-a-time sensitivity on the decision (S1 vs S6, day bikes)
base = dict(c50=sim.OCR_C50, occl=None)
tests = []
def run_pair():
    out = []
    for sc in ("S1", "S6"):
        sim.RNG = np.random.default_rng(5)
        out.append(sim.run_scenario(sc, front_plate=0.35)["day_bike"] * 100)
    return out
tests.append(("Baseline assumptions", run_pair()))
for c50 in (8.0, 12.0):
    sim.OCR_C50 = c50; tests.append((f"OCR needs {c50:.0f} px characters for 50% (base 10)", run_pair()))
sim.OCR_C50 = 10.0
old = sim.SPEED_KMH["bike"]
sim.SPEED_KMH["bike"] = (28, 8); tests.append(("Bikes 28 km/h at gate (base 19)", run_pair())); sim.SPEED_KMH["bike"] = old
oc = sim.SOFTWARE_CEIL["bike"]
sim.SOFTWARE_CEIL["bike"] = 0.85; tests.append(("Detector/OCR ceiling 85% for bikes (base 96%)", run_pair())); sim.SOFTWARE_CEIL["bike"] = oc
oh = sim.CHAR_H["bike"]
sim.CHAR_H["bike"] = 0.038; tests.append(("Bike characters 38 mm (base 46 mm)", run_pair())); sim.CHAR_H["bike"] = oh
sim.PAIR_LANES = 2; tests.append(("Traffic not kept to its side: each pair camera covers the full road", run_pair())); sim.PAIR_LANES = 1

# compute table extras
COMP = {}
for name, kind, pre in configs:
    for hw, _ in hws:
        COMP[f"{name}|{hw}|ms"] = sim.frame_cost_ms(kind, hw, pre)
        COMP[f"{name}|{hw}|cap"] = cap[(name, hw)]
lat = {}
for n in (3, 6):
    for kind in ("shared", "lane"):
        for hw, _ in hws:
            L = sim.load(n, kind, hw)
            lat[f"{n}|{kind}|{hw}"] = L
ungated = {f"{n}|{kind}|{hw}": sim.load(n, kind, hw, gated=False, duty=0.25) for n in (3, 6) for kind in ("shared", "lane") for hw, _ in hws}

json.dump(dict(res=RES, fps=dict(fps=fps_list, **FPS), sens_front=dict(fp=list(fp), **SENS), oat=tests,
               comp=COMP, lat=lat, ungated=ungated), open(f"{OUT}/data.json", "w"), indent=1, default=str)
print(json.dumps(tests, indent=0))
print({k: round(v, 2) for k, v in cap.items()} if False else "")
for k, v in COMP.items(): print(k, round(v, 1))
for k, v in lat.items(): print("lat", k, {a: round(b, 3) for a, b in v.items()})
for k, v in ungated.items(): print("ungated", k, round(v["rho"], 2))

# ======================================================================
# Position tolerance: how many mounting positions meet the targets?
# ======================================================================
TARGET_CAR, TARGET_BIKE = 0.90, 0.75
def gate_score(view_list, conds=("day", "backlit")):
    car = bike = 0.0
    for cond in conds:
        for vt in ("car", "bike"):
            ps = []
            for v in view_list:
                p, _ = sim.simulate_view(vt, cond, v["cam"], zone=v["zone"], height=v["height"],
                                         lanes_in_view=v["lanes"], plate_side=sim.side(vt, v["seen"]),
                                         bright_in_frame=v["bright"], shutter=v["shutter"], added_lux=v["lux"],
                                         occl=v["occl"][vt], interior_lux=v.get("interior"),
                                         headlight_glare=False)
                ps.append(p)
            if vt == "car": car += np.mean(ps) / len(conds)
            else: bike += np.mean(ps) / len(conds)
    return car, bike

sim.N = 1500
heights = [2.2, 2.6, 3.0, 3.5, 4.0]
nears = list(np.arange(2.5, 8.01, 0.5))
POS = {"single": [], "pair_exist": [], "pair_vari": []}
for near in nears:
    for h in heights:
        for led in (0, 450):
            # single camera per gate: try facing inward (exit behind) and facing the exit
            for inward in (True, False):
                oc = {"car": .04, "bike": .18}
                if inward:
                    vl = [dict(cam="EXIST", zone=(near + 4.5, near), height=h, lanes=2, seen="rear", bright=False, shutter=1/500, lux=led, occl=oc),
                          dict(cam="EXIST", zone=(near + 4.5, near), height=h, lanes=2, seen="front", bright=False, shutter=1/500, lux=led, occl=oc)]
                else:
                    vl = [dict(cam="EXIST", zone=(near + 4.5, near), height=h, lanes=2, seen="rear", bright=True, shutter=1/500, lux=led, occl=oc),
                          dict(cam="EXIST", zone=(near + 4.5, near), height=h, lanes=2, seen="front", bright=True, shutter=1/500, lux=led, occl=oc)]
                sim.RNG = np.random.default_rng(9)
                POS["single"].append((near, h, led, inward, *gate_score(vl)))
            # pair of existing cameras: exit camera either crops the opening or not
            for crop in (True, False):
                oc = {"car": .02, "bike": .10}
                vl = [dict(cam="EXIST", zone=(near + 3.5, near), height=h, lanes=1, seen="rear", bright=False, shutter=1/500, lux=0, occl=oc, interior=300),
                      dict(cam="EXIST", zone=(near + 3.5, near), height=h, lanes=1, seen="rear", bright=not crop, shutter=1/500, lux=led, occl=oc)]
                sim.RNG = np.random.default_rng(9)
                POS["pair_exist"].append((near, h, led, crop, *gate_score(vl)))
                vv = dict(sim.CAMERAS["VARI"])
                vl2 = [dict(cam=vv, zone=(near + 5, near), height=h, lanes=1, seen="rear", bright=False, shutter=1/800, lux=0, occl=oc, interior=300),
                       dict(cam=vv, zone=(near + 5, near), height=h, lanes=1, seen="rear", bright=not crop, shutter=1/800, lux=led, occl=oc)]
                sim.RNG = np.random.default_rng(9)
                POS["pair_vari"].append((near, h, led, crop, *gate_score(vl2)))
sim.N = 12000
def pass_rate(rows):
    ok = [r for r in rows if r[4] >= TARGET_CAR and r[5] >= TARGET_BIKE]
    return len(ok) / len(rows), max(r[5] for r in rows), max(r[4] for r in rows)
TOL = {k: pass_rate(v) for k, v in POS.items()}
print("TOLERANCE", TOL)

# ---------- Chart 9: best bike accuracy reachable at each mounting distance
fig, ax = plt.subplots(figsize=(8.5, 3.9))
for key, col, lab in (("single", ORANGE, "1 camera per gate (existing model), best height/facing/LED"),
                      ("pair_exist", BLUE, "Entry/exit pair, existing model"),
                      ("pair_vari", AQUA, "Entry/exit pair, WDR varifocal at 40°")):
    best = [max(r[5] for r in POS[key] if abs(r[0] - n) < 1e-6) * 100 for n in nears]
    worst = [min(r[5] for r in POS[key] if abs(r[0] - n) < 1e-6) * 100 for n in nears]
    ax.fill_between(nears, worst, best, color=col, alpha=0.18, linewidth=0)
    ax.plot(nears, best, color=col, lw=2)
    ax.text(8.1, best[-1], lab, fontsize=7.5, color=INK, va="center")
ax.axhline(75, color=INK2, lw=1, ls=(0, (1, 2))); ax.text(10.9, 71.5, "bike target 75%", fontsize=7.5, color=INK2, ha="right")
ax.set_xlim(2.4, 13.2); ax.set_ylim(0, 100)
ax.set_xlabel("Closest distance between camera and plate (m)"); ax.set_ylabel("Bike plates read, day + backlit (%)")
ax.set_title("Mounting tolerance: range of results across heights, facing and lighting", loc="left")
fig.tight_layout(rect=(0, 0.03, 1, 1)); footer(fig, "Simulated. Line = best setting at that distance; band = worst to best over height 2.2-4 m, LED on/off, facing/cropping choices.")
fig.savefig(f"{OUT}/c9_position_tolerance.png"); plt.close(fig)

# ======================================================================
# Time model: management rounds and calendar weeks
# ======================================================================
T_ROUND = (1.0, 2.0)   # weeks from request to university management until the change is done (assumption)
T_TEST = 0.5           # weeks to record >=100 vehicles and score them after each change
def exp_rounds(p, k=3):
    """Expected trial rounds if each round tests k positions and a fraction p of positions pass."""
    if p <= 0: return float("inf")
    return 1 / (1 - (1 - p) ** k)
pe = TOL["pair_exist"][0]; pv = TOL["pair_vari"][0]
TIME = {
    # name: (rounds_lo, rounds_hi, procurement_lo, procurement_hi, end-state option)
    "S1 Reposition 1 cam per gate (test plan rows 5-7)": (4, 10, 0, 0, "S1"),
    "S2 + lighting trials (test plan rows 2-4)": (5, 12, 0, 0.5, "S2"),
    "S6 Entry/exit pair, existing model (campus stock)": (1, 1 + math.ceil(exp_rounds(pe)), 0, 1, "S6"),
    "S7 Pair: existing entry + new WDR exit cam": (1, 1 + math.ceil(exp_rounds(pv)), 1, 2, "S7"),
    "S9 Pair: dedicated ANPR cameras": (1, 2, 3, 6, "S9"),
    "Try S2 first, then move to pairs (S7)": (5 + 1, 12 + 1 + math.ceil(exp_rounds(pv)), 1, 2, "S7"),
}
TIMES = {}
for name, (rl, rh, pl, ph, endsc) in TIME.items():
    lo = rl * (T_ROUND[0] + T_TEST) + pl
    hi = rh * (T_ROUND[1] + T_TEST) + ph
    TIMES[name] = dict(rounds_lo=rl, rounds_hi=rh, weeks_lo=lo, weeks_hi=hi, end=endsc,
                       bike=RES[endsc]["bike_avg"], car=RES[endsc]["car_avg"])
print("TIMES", json.dumps(TIMES, indent=0))

# ---------- Chart 8: calendar time per route
fig, ax = plt.subplots(figsize=(8.5, 3.9))
names = list(TIMES)[::-1]
for i, n in enumerate(names):
    t = TIMES[n]
    reach = t["bike"] >= TARGET_BIKE
    col = BLUE if reach else ORANGE
    ax.barh(i, t["weeks_hi"] - t["weeks_lo"], left=t["weeks_lo"], height=0.5, color=col)
    ax.text(t["weeks_hi"] + 0.4, i, f'{t["weeks_lo"]:.0f}-{t["weeks_hi"]:.0f} wk, {t["rounds_lo"]}-{t["rounds_hi"]} mgmt rounds -> bikes {t["bike"]*100:.0f}%',
            va="center", fontsize=7.5, color=INK)
ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
ax.set_xlim(0, 75); ax.set_xlabel("Calendar weeks until the final setup is in place (range)")
ax.set_title("Calendar time to the final setup", loc="left")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="ends at or above bike target (75%)"), Patch(color=ORANGE, label="ends below bike target")],
          frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.42))
ax.grid(axis="y", visible=False)
fig.tight_layout(rect=(0, 0.03, 1, 1)); footer(fig, "Assumes 1-2 weeks per management round + 0.5 week test per round; procurement of new cameras 1-2 weeks (ANPR 3-6). Gates done in parallel.")
fig.savefig(f"{OUT}/c8_time.png"); plt.close(fig)

D2 = json.load(open(f"{OUT}/data.json"))
D2["tolerance"] = {k: dict(pass_rate=v[0], best_bike=v[1], best_car=v[2]) for k, v in TOL.items()}
D2["times"] = TIMES
D2["exp_rounds"] = dict(pair_exist=exp_rounds(pe), pair_vari=exp_rounds(pv))
json.dump(D2, open(f"{OUT}/data.json", "w"), indent=1, default=str)
