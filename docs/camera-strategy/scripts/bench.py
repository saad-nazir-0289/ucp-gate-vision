import time, json, os, sys
import numpy as np, cv2, torch
from ultralytics import YOLO
import ultralytics
torch.set_num_threads(4)
assets = os.path.join(os.path.dirname(ultralytics.__file__), "assets")
img = cv2.imread(os.path.join(assets, "bus.jpg"))
frame = cv2.resize(img, (2560, 1440))
m = YOLO(sys.argv[1])
def t(fn, n=8, warm=2):
    for _ in range(warm): fn()
    s=time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter()-s)/n*1000
res = {}
for sz in (640, 960, 1280):
    res[f"vehicle_det_imgsz{sz}_ms"] = t(lambda: m.predict(frame, imgsz=sz, classes=[2,3,5,7], verbose=False, device="cpu"))
crop = cv2.resize(img, (600, 600))
res["plate_det_on_vehicle_crop_imgsz640_ms"] = t(lambda: m.predict(crop, imgsz=640, verbose=False, device="cpu"))
res["plate_det_on_vehicle_crop_imgsz320_ms"] = t(lambda: m.predict(crop, imgsz=320, verbose=False, device="cpu"))
# preprocessing costs
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
res["clahe_full_frame_ms"] = t(lambda: clahe.apply(gray), n=20)
pc = cv2.resize(img, (60, 30))
res["clahe_plate_crop_ms"] = t(lambda: clahe.apply(cv2.cvtColor(pc, cv2.COLOR_BGR2GRAY)), n=200)
res["bicubic_x4_plate_crop_ms"] = t(lambda: cv2.resize(pc, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC), n=200)
res["nlmeans_denoise_plate_crop_ms"] = t(lambda: cv2.fastNlMeansDenoisingColored(cv2.resize(pc,(240,120)), None, 5,5,7,21), n=20)
res["nlmeans_denoise_full_frame_ms"] = t(lambda: cv2.fastNlMeansDenoising(gray, None, 7, 7, 21), n=2, warm=1)
res["decode_resize_full_frame_ms"] = t(lambda: cv2.resize(frame, (1280,720)), n=50)
print(json.dumps({k: round(v,1) for k,v in res.items()}, indent=1))
