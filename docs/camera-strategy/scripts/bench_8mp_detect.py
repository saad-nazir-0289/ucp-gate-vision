# Vehicle-detector time on a 4 MP vs 8 MP frame. Usage: python bench_8mp_detect.py <yolov8n.pt>
import time, json, os, sys, cv2, torch, ultralytics
from ultralytics import YOLO
torch.set_num_threads(4)
img=cv2.imread(os.path.join(os.path.dirname(ultralytics.__file__),"assets","bus.jpg"))
m=YOLO(sys.argv[1]); res={}
for w,h,sz in ((2560,1440,1280),(3840,2160,1280),(3840,2160,1920)):
    f=cv2.resize(img,(w,h))
    for _ in range(2): m.predict(f,imgsz=sz,classes=[2,3,5,7],verbose=False,device="cpu")
    t=time.perf_counter()
    for _ in range(8): m.predict(f,imgsz=sz,classes=[2,3,5,7],verbose=False,device="cpu")
    res[f"{w}x{h}_imgsz{sz}_ms"]=round((time.perf_counter()-t)/8*1000,1)
print(json.dumps(res))
