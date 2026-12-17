# H.264 decode cost per frame, 4 MP vs 8 MP. Make test clips first (run in an empty folder):
#   for s in 2560x1440:8M 3840x2160:16M; do ffmpeg -f lavfi -i "testsrc2=size=${s%%:*}:rate=20,noise=alls=12:allf=t" -t 10 -c:v libx264 -preset veryfast -b:v ${s##*:} -g 40 v_${s%%:*}.mp4; done
import cv2, time, json, sys, os
cv2.setNumThreads(4)
res={}
for s in ("2560x1440","3840x2160"):
    cap=cv2.VideoCapture(f"v_{s}.mp4"); n=0; t=time.perf_counter()
    while True:
        ok,f=cap.read()
        if not ok: break
        n+=1
    res[f"decode_{s}_ms_per_frame"]=round((time.perf_counter()-t)/n*1000,1)
    cap=cv2.VideoCapture(f"v_{s}.mp4"); ok,f=cap.read()
    t=time.perf_counter()
    for _ in range(50): cv2.resize(f,(1280,720))
    res[f"resize_{s}_to_1280_ms"]=round((time.perf_counter()-t)/50*1000,2)
print(json.dumps(res))
