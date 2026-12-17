# Camera strategy: 3 shared cameras vs 6 per-lane cameras

Decision report on whether to fix plate-reading quality with repositioning, lighting,
zoom and preprocessing on the existing 3 cameras, or to move to 6 per-lane cameras.

- **Report:** [`ANPR_Camera_Strategy_3_vs_6_Cameras.docx`](ANPR_Camera_Strategy_3_vs_6_Cameras.docx)
- **Charts and simulation output:** [`charts/`](charts/) (`data.json` holds every number in the report)
- **Scripts:** [`scripts/`](scripts/)

## Important caveat

Accuracy figures other than today's setup are **simulated**. The model in `scripts/sim.py`
is calibrated to the 33-vehicle daytime benchmark on the `msnupdated` branch (cars ~90%,
bikes ~36%). Backlit and night numbers are extrapolations. The single-lane pilot in section 9
of the report is what confirms or rejects the ranking on real footage.

## Re-running

Python 3.10+ with numpy and matplotlib; Node with the `docx` package.

```bash
cd docs/camera-strategy/scripts
python charts.py ../charts           # runs the simulation and redraws all charts + data.json
node build_doc.js ../charts ../ANPR_Camera_Strategy_3_vs_6_Cameras.docx
```

Change assumptions (front-plate share, occlusion, camera specs, prices) at the top of `sim.py`.
`bench.py <path-to-yolov8n.pt>` and `ocrbench.py` reproduce the CPU stage timings (need
ultralytics / paddleocr installed).
