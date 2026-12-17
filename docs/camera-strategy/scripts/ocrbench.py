import time, json, numpy as np, cv2
from paddleocr import PaddleOCR
ocr = PaddleOCR(lang="en", use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=True, enable_mkldnn=False)
# synthetic plate crop: white plate with black text
def plate(w,h,txt):
    im = np.full((h,w,3),235,np.uint8)
    cv2.putText(im, txt, (int(w*0.06), int(h*0.72)), cv2.FONT_HERSHEY_SIMPLEX, h/42, (0,0,0), max(1,h//18))
    return im
res={}
for (w,h) in [(60,30),(93,46),(200,100)]:
    im=plate(w,h,"LEA 1234")
    for _ in range(2): ocr.predict(im)
    s=time.perf_counter(); n=6
    for _ in range(n): out=ocr.predict(im)
    res[f"paddleocr_full_{w}x{h}_ms"]=round((time.perf_counter()-s)/n*1000,1)
    r=out[0]; res[f"read_{w}x{h}"]=list(r["rec_texts"]) if "rec_texts" in r else str(r)[:80]
print(json.dumps(res,indent=1))
