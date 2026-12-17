"""ANPR camera-strategy simulation: 3 shared cameras vs 6 per-lane cameras.

Three models, all parametric and documented in the report appendix:
  1. Optics/accuracy Monte Carlo  (pixels-on-plate, blur, dynamic range, plate side, occlusion)
  2. Compute/latency model        (stage timings measured on CPU in this session)
  3. Cost model                   (indicative PKR ranges, Dec 2026 retail listings)
Calibrated so the baseline reproduces the repo's 33-vehicle daytime benchmark
(cars ~90%, bikes ~36%). Everything else is extrapolation from that anchor.
"""
from __future__ import annotations
import json, math, sys
import numpy as np

RNG = np.random.default_rng(20261217)
N = 12000  # simulated vehicles per (scenario, condition, type, direction)

# ---------------------------------------------------------------- constants
CHAR_H = {"car": 0.060, "bike": 0.046}      # character height on plate (m); bike plates are 2-row stacked
OCR_C50, OCR_S = 10.0, 2.0                   # char height (px) where one frame reads 50% (repo sweep: 55px plate marginal, 93px reliable)
S0_NEAR = 4.5                                # closest capture distance for today's cameras (calibrated)
SOFTWARE_CEIL = {"car": 0.975, "bike": 0.96} # detector+OCR ceiling even with perfect pixels
MOTION_FRAC = 0.55
PRE_SR = 1.15                                # super-resolution gain on effective char height (optimistic)                           # fraction of vehicle speed that moves across the image plane
PLATE_CONTRAST_DB = 18.0                     # extra DR needed to keep plate characters readable
SPEED_KMH = {"car": (14, 4), "bike": (19, 6)}  # mean, sd at the capture point
OTHER_FRAME_WEIGHT = 0.35                    # non-best frames are correlated with the best one

CAMERAS = {
    #            px    hfov  DR(dB) K(lux*s)  IR-equivalent lux at night
    "EXIST":   dict(px=2560, hfov=88, dr=70,  k=2.0, ir=60),
    "VARI":    dict(px=2688, hfov=40, dr=120, k=1.0, ir=150),   # 4MP motorised varifocal, true WDR
    # "heavy" camera: 8 MP (3840 px) on the same 1/2.7" sensor class -> pixels 2.25x smaller, needs ~2.25x light
    "EXIST8MP": dict(px=3840, hfov=88, dr=70,  k=4.5, ir=60),
    "ANPR":    dict(px=2688, hfov=28, dr=120, k=0.5, ir=700),   # dedicated ANPR cam w/ IR strobe
}

def logistic(x):
    return 1.0 / (1.0 + np.exp(-x))

# ---------------------------------------------------------------- one camera view
def simulate_view(vtype, cond, cam, *, zone, height, lanes_in_view, plate_side,
                  bright_in_frame, shutter, added_lux, occl, preproc=False, fps=5.0,
                  headlight_glare=False, interior_lux=None):
    """Return array of per-vehicle read probabilities for N vehicles."""
    c = CAMERAS[cam] if isinstance(cam, str) else cam
    n = N
    speed = np.clip(RNG.normal(*SPEED_KMH[vtype], n), 5, 40) / 3.6  # m/s
    d_far, d_near = zone
    # coverage: can the camera even see this lane at the capture distance?
    need_w = lanes_in_view * 3.5 + 1.0
    scene_w_mid = 2 * ((d_far + d_near) / 2) * math.tan(math.radians(c["hfov"] / 2))
    coverage = min(1.0, scene_w_mid / need_w)

    # lighting at the plate
    if cond in ("day", "backlit"):
        severe = cond == "backlit" and bright_in_frame
        base = interior_lux if interior_lux is not None else (60.0 if severe else 400.0)
        l_plate = RNG.lognormal(np.log(base), 0.35, n) + added_lux
        if bright_in_frame:
            l_bright = RNG.lognormal(np.log(30000 if severe else 8000), 0.5, n)
        else:
            l_bright = np.full(n, base * 4)
    else:  # night
        l_plate = RNG.lognormal(np.log(40), 0.35, n) + added_lux + c["ir"]
        l_bright = np.full(n, 400.0)  # ceiling lights / street light
        if headlight_glare:
            l_bright = np.full(n, 20000.0)
    need_dr = 20 * np.log10(np.maximum(l_bright / l_plate, 1.0)) + PLATE_CONTRAST_DB
    cam_dr = c["dr"] + (6 if preproc else 0)  # CLAHE/gamma recovers a little un-clipped range
    q_exp = logistic((cam_dr - need_dr) / 4.0)

    # exposure time: auto (capped 1/25 s) or fixed shutter with gain penalty
    t_auto = np.minimum(c["k"] / l_plate, 1 / 25)
    if shutter == "auto":
        t = t_auto
        q_noise = np.ones(n)
    else:
        t = np.full(n, shutter)
        gain_db = 20 * np.log10(np.maximum(t_auto / shutter, 1.0))
        q_noise = logistic((36 - gain_db) / 5.0)

    # walk the vehicle through the capture zone, frame by frame
    n_frames = np.maximum(1, np.round(fps * (d_far - d_near) / speed)).astype(int)
    max_f = n_frames.max()
    p_best = np.zeros(n)
    p_other = np.ones(n)
    frame_ps = []
    for i in range(max_f):
        frac = np.clip(np.where(n_frames > 1, i / np.maximum(n_frames - 1, 1), 1.0), 0, 1)
        d = d_far - (d_far - d_near) * frac
        ppm = c["px"] / (2 * d * math.tan(math.radians(c["hfov"] / 2)))
        elev = np.arctan(height / d)
        char_px = ppm * CHAR_H[vtype] * np.cos(elev)
        if preproc:
            char_px = char_px * PRE_SR  # super-resolution: modest, cannot invent strokes
        blur_px = speed * t * ppm * MOTION_FRAC * (0.75 if preproc else 1.0)
        q_blur = 1.0 / (1.0 + (blur_px / (0.75 * char_px)) ** 4)  # ~0.99 at blur=char/4, 0.5 at 3/4 char
        p = logistic((char_px - OCR_C50) / OCR_S) * q_blur * q_exp * q_noise
        p = np.where(i < n_frames, p, 0.0)
        frame_ps.append(p)
    P = np.stack(frame_ps)                    # frames x vehicles
    best = P.max(axis=0)
    rest = np.prod(1 - OTHER_FRAME_WEIGHT * P, axis=0) / np.maximum(1 - OTHER_FRAME_WEIGHT * best, 1e-9)
    p_read = 1 - (1 - best) * rest

    plate_avail = plate_side  # probability the plate on the visible side exists
    p_final = p_read * SOFTWARE_CEIL[vtype] * coverage * (1 - occl) * plate_avail
    return float(np.mean(p_final)), dict(coverage=coverage,
                                         char_px_near=float(np.median(char_px)),
                                         blur_px_near=float(np.median(blur_px)),
                                         q_exp=float(np.mean(q_exp)), q_noise=float(np.mean(q_noise)))

PAIR_LANES = 1           # road width (lanes) each pair camera must cover; 2 = traffic not kept to its side
FRONT_PLATE_BIKE = 0.35   # share of bikes that carry a usable FRONT plate (assumption; see sensitivity)

def side(vtype, seen):
    if seen == "rear":
        return 1.0
    return 1.0 if vtype == "car" else FRONT_PLATE_BIKE

# ---------------------------------------------------------------- scenarios
# Each scenario = list of camera views per gate; each view serves one direction.
# A shared camera appears twice (once per direction it sees).
def _z(zone, cam):
    """Pair-camera capture zone. If a camera must cover the full road (PAIR_LANES=2) it has to
    be mounted further back: shift the zone so the near edge respects the coverage minimum."""
    c = CAMERAS[cam] if isinstance(cam, str) else cam
    d_min = (PAIR_LANES * 3.5 + 1.0) / (2 * math.tan(math.radians(c["hfov"] / 2)))
    far, near = zone
    if near >= d_min:
        return zone
    return (far + d_min - near, d_min)

def views(sc):
    S = []
    if sc == "S0":   # today: 1 wide cam per gate, inside garage looking toward the bright exit
        common = dict(cam="EXIST", zone=(12, S0_NEAR), height=3.0, lanes_in_view=2, shutter="auto",
                      added_lux=0, occl={"car": .05, "bike": .22})
        S += [dict(dir="exit", seen="rear", bright=True, **common),
              dict(dir="entry", seen="front", bright=True, glare=True, **common)]
    elif sc == "S1":  # same 3 cams: settings fixed, moved closer, turned to face inward (exit behind cam)
        common = dict(cam="EXIST", zone=(8, 4.2), height=2.6, lanes_in_view=2, shutter=1/500,
                      added_lux=0, occl={"car": .04, "bike": .18})
        S += [dict(dir="entry", seen="rear", bright=False, **common),
              dict(dir="exit", seen="front", bright=False, glare=True, **common)]
    elif sc == "S2":  # S1 + 2x100 W LED floods per gate aimed at plate height
        common = dict(cam="EXIST", zone=(8, 4.2), height=2.6, lanes_in_view=2, shutter=1/500,
                      added_lux=450, occl={"car": .04, "bike": .18})
        S += [dict(dir="entry", seen="rear", bright=False, **common),
              dict(dir="exit", seen="front", bright=False, glare=True, **common)]
    elif sc == "S3":  # S2 + heavy preprocessing (CLAHE, super-res, deblur)
        common = dict(cam="EXIST", zone=(8, 4.2), height=2.6, lanes_in_view=2, shutter=1/500,
                      added_lux=450, occl={"car": .04, "bike": .18}, preproc=True)
        S += [dict(dir="entry", seen="rear", bright=False, **common),
              dict(dir="exit", seen="front", bright=False, glare=True, **common)]
    elif sc == "H1":  # S2 but the camera is replaced by an 8 MP ("heavy") camera, same lens angle
        common = dict(cam="EXIST8MP", zone=(8, 4.2), height=2.6, lanes_in_view=2, shutter=1/500,
                      added_lux=450, occl={"car": .04, "bike": .18})
        S += [dict(dir="entry", seen="rear", bright=False, **common),
              dict(dir="exit", seen="front", bright=False, glare=True, **common)]
    elif sc == "S4":  # optical zoom on 3 cams (if lens allows) to ~40 deg: plate pixels up, second lane lost
        common = dict(cam=dict(CAMERAS["EXIST"], hfov=40), zone=(8, 4.2), height=2.6, lanes_in_view=2,
                      shutter=1/500, added_lux=450, occl={"car": .04, "bike": .18})
        S += [dict(dir="entry", seen="rear", bright=False, **common),
              dict(dir="exit", seen="front", bright=False, glare=True, **common)]
    elif sc == "S5":  # 6 cams of the EXISTING model (campus stock), one per lane, rear view each
        S += [dict(dir="entry", cam="EXIST", zone=_z((6, 2.5), "EXIST"), height=2.4, lanes_in_view=PAIR_LANES, seen="rear",
                   bright=False, shutter=1/500, added_lux=0, occl={"car": .02, "bike": .10}, interior=300),
              dict(dir="exit", cam="EXIST", zone=_z((6, 2.5), "EXIST"), height=2.4, lanes_in_view=PAIR_LANES, seen="rear",
                   bright=True, shutter=1/500, added_lux=0, occl={"car": .02, "bike": .10})]
    elif sc == "S6":  # 6 cams existing model + LED flood on the backlit exit lane + exit cam tilted to crop the opening
        S += [dict(dir="entry", cam="EXIST", zone=_z((6, 2.5), "EXIST"), height=2.4, lanes_in_view=PAIR_LANES, seen="rear",
                   bright=False, shutter=1/500, added_lux=0, occl={"car": .02, "bike": .10}, interior=300),
              dict(dir="exit", cam="EXIST", zone=_z((6, 2.5), "EXIST"), height=3.0, lanes_in_view=PAIR_LANES, seen="rear",
                   bright=False, shutter=1/500, added_lux=450, occl={"car": .02, "bike": .10})]
    elif sc == "S7":  # hybrid: existing cam on entry lane + new WDR varifocal + LED on exit lane
        S += [dict(dir="entry", cam="EXIST", zone=_z((6, 2.5), "EXIST"), height=2.4, lanes_in_view=PAIR_LANES, seen="rear",
                   bright=False, shutter=1/500, added_lux=0, occl={"car": .02, "bike": .10}, interior=300),
              dict(dir="exit", cam="VARI", zone=_z((9, 4), "VARI"), height=3.0, lanes_in_view=PAIR_LANES, seen="rear",
                   bright=True, shutter=1/800, added_lux=450, occl={"car": .02, "bike": .10})]
    elif sc == "S8":  # 6 new WDR varifocal cams (one per lane) + LED on exit lanes
        S += [dict(dir="entry", cam="VARI", zone=_z((9, 4), "VARI"), height=2.6, lanes_in_view=PAIR_LANES, seen="rear",
                   bright=False, shutter=1/800, added_lux=0, occl={"car": .02, "bike": .10}, interior=300),
              dict(dir="exit", cam="VARI", zone=_z((9, 4), "VARI"), height=3.0, lanes_in_view=PAIR_LANES, seen="rear",
                   bright=True, shutter=1/800, added_lux=450, occl={"car": .02, "bike": .10})]
    elif sc == "S9":  # 6 dedicated ANPR cameras
        S += [dict(dir=d, cam="ANPR", zone=_z((13, 7), "ANPR"), height=2.8, lanes_in_view=PAIR_LANES, seen="rear",
                   bright=(d == "exit"), shutter=1/1000, added_lux=0, occl={"car": .02, "bike": .10},
                   interior=300 if d == "entry" else None) for d in ("entry", "exit")]
    return S

SCEN_LABEL = {
    "S0": "S0 Today: 1 camera per gate",
    "S1": "S1 1 per gate: repositioned",
    "S2": "S2 S1 + LED lighting",
    "S3": "S3 S2 + heavy preprocessing",
    "S4": "S4 S2 + optical zoom",
    "H1": "H1 S2 with an 8 MP camera",
    "S5": "S5 Pair per gate, existing model",
    "S6": "S6 S5 + LED on exit camera",
    "S7": "S7 Pair: existing entry + WDR exit",
    "S8": "S8 Pair: 2 new WDR cams per gate",
    "S9": "S9 Pair: 2 ANPR cams per gate",
}

def run_scenario(sc, front_plate=None):
    global FRONT_PLATE_BIKE
    if front_plate is not None:
        FRONT_PLATE_BIKE = front_plate
    out = {}
    for cond in ("day", "backlit", "night"):
        for vt in ("car", "bike"):
            ps = []
            for v in views(sc):
                p, _ = simulate_view(vt, cond, v["cam"], zone=v["zone"], height=v["height"],
                                     lanes_in_view=v["lanes_in_view"], plate_side=side(vt, v["seen"]),
                                     bright_in_frame=v["bright"], shutter=v["shutter"],
                                     added_lux=v["added_lux"], occl=v["occl"][vt],
                                     preproc=v.get("preproc", False),
                                     headlight_glare=v.get("glare", False) and cond == "night",
                                     interior_lux=v.get("interior"))
                ps.append(p)
            out[f"{cond}_{vt}"] = float(np.mean(ps))  # 50/50 entry/exit traffic
    return out

# ---------------------------------------------------------------- compute model
# Measured in this session on a 4-vCPU Xeon @2.1 GHz (ms):
MEAS = dict(veh1280=100.0, veh960=57.0, veh640=32.8, plate640=45.1, plate320=17.1, ocr=206.0,
            clahe_full=18.7, denoise_crop=65.9)
LAPTOP_FACTOR = 2.6   # team machine: repo measured 1.35 s/frame where this box models ~0.52 s
GPU_SPEEDUP = dict(yolo=15.0, ocr=8.0, pre=10.0)  # RTX 5060-class vs this CPU (estimate, not measured)
SR_CROP_CPU = 300.0   # super-resolution per plate crop on CPU (estimate)

def frame_cost_ms(kind, hw, preproc=False):
    """Cost of one processed frame with vehicles present."""
    if kind == "shared":
        veh, nveh, plate = MEAS["veh1280"], 2.2, MEAS["plate640"]
    else:  # per-lane camera: vehicles are big in frame -> 640 input is enough
        veh, nveh, plate = MEAS["veh640"], 1.2, MEAS["plate320"]
    ocr_calls = nveh * 0.7
    yolo = veh + nveh * plate
    ocr = ocr_calls * MEAS["ocr"]
    pre = 0.0
    if preproc:
        pre = MEAS["clahe_full"] + ocr_calls * (SR_CROP_CPU + MEAS["denoise_crop"])
    if hw == "cpu_box":
        return yolo + ocr + pre
    if hw == "cpu_laptop":
        return (yolo + ocr + pre) * LAPTOP_FACTOR
    if hw == "gpu":
        return yolo / GPU_SPEEDUP["yolo"] + ocr / GPU_SPEEDUP["ocr"] + pre / GPU_SPEEDUP["pre"]
    raise ValueError(hw)

IDLE_MS = 2.0  # motion check on an empty lane (downscaled frame diff)

def load(n_cams, kind, hw, fps=5.0, duty=0.25, gated=True, preproc=False):
    busy = frame_cost_ms(kind, hw, preproc)
    idle = IDLE_MS if gated else (MEAS["veh1280"] if kind == "shared" else MEAS["veh640"]) * \
        (LAPTOP_FACTOR if hw == "cpu_laptop" else 1 / GPU_SPEEDUP["yolo"] if hw == "gpu" else 1)
    per_cam_ms_per_s = fps * (duty * busy + (1 - duty) * idle)
    rho = n_cams * per_cam_ms_per_s / 1000.0
    service_s = busy / 1000.0
    if rho >= 1:
        wait = float("inf")
    else:
        wait = rho / (2 * (1 - rho)) * service_s  # M/D/1 mean queueing delay
    return dict(rho=rho, per_frame_ms=busy, queue_wait_s=wait, frame_latency_s=wait + service_s)

# ---------------------------------------------------------------- cost model (PKR, indicative)
PRICE = {  # (low, high) - CASH only. Mounting/repositioning labour is done by university
           # management: no cash cost, but it costs calendar time (see time model in charts.py).
    "cam_basic": (9000, 16000),        # 4MP fixed-lens IP bullet
    "cam_vari": (16000, 37000),        # 4MP motorised varifocal 120 dB WDR (e.g. DS-2CD1641FWD-IZ / DS-2CD2643G2-IZS)
    "cam_anpr": (120000, 300000),      # dedicated ANPR camera - price on request locally; assumption
    "cam_8mp":   (22_000, 45_000),   # 8 MP IP bullet, PK retail band (assumption; quote needed)
    "point_mat": (5000, 12000),        # materials for a NEW camera point: Cat6 run, PoE port share, bracket
    "led": (6000, 15000),              # 100 W LED flood + fitting hardware (fitting done by management)
    "gpu_pc": (230000, 330000),        # desktop with RTX 5060 (card ~PKR 100-128k)
}
def cost(sc):
    lo = hi = 0.0
    def add(item, qty):
        nonlocal lo, hi
        lo += PRICE[item][0] * qty; hi += PRICE[item][1] * qty
    if sc in ("S0", "S1"): pass                          # repositioning = management time only
    elif sc in ("S2", "S3", "S4"): add("led", 6)         # 2 floods per gate
    elif sc == "H1": add("led", 6); add("cam_8mp", 3)
    elif sc == "S5": add("point_mat", 3)                 # 3 extra cameras from campus stock
    elif sc == "S6": add("point_mat", 3); add("led", 3)
    elif sc == "S7": add("point_mat", 3); add("cam_vari", 3); add("led", 3)
    elif sc == "S8": add("point_mat", 3); add("cam_vari", 6); add("led", 3)
    elif sc == "S9": add("point_mat", 3); add("cam_anpr", 6)
    return lo, hi
CAM_COUNT = {"H1": 3, "S0": 3, "S1": 3, "S2": 3, "S3": 3, "S4": 3, "S5": 6, "S6": 6, "S7": 6, "S8": 6, "S9": 6}
CAM_KIND = {k: ("shared" if CAM_COUNT[k] == 3 else "lane") for k in CAM_COUNT}

if __name__ == "__main__":
    res = {}
    for sc in SCEN_LABEL:
        r = run_scenario(sc, front_plate=0.35)
        r["cost_lo"], r["cost_hi"] = cost(sc)
        r["cams"] = CAM_COUNT[sc]
        for hw in ("cpu_laptop", "cpu_box", "gpu"):
            L = load(CAM_COUNT[sc], CAM_KIND[sc], hw, preproc=(sc == "S3"))
            r[f"rho_{hw}"] = L["rho"]; r[f"lat_{hw}"] = L["frame_latency_s"]; r[f"frame_ms_{hw}"] = L["per_frame_ms"]
        res[sc] = r
        print(sc, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "results.json", "w"), indent=1)
