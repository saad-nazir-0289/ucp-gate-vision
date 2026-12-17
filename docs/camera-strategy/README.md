# ANPR camera configuration: technical note

Short decision note on how to make motorbike plates readable at Gates A, B and C, under the
constraint that higher-resolution ("heavy") cameras are not used because they add processing.
It compares one camera per gate (repositioning, LED lighting, heavy preprocessing, 8 MP cameras)
with an entry/exit pair of 4 MP cameras per gate, on accuracy, processing load, cash and time.

- **Report:** [`ANPR_Camera_Configuration_Technical_Note.docx`](ANPR_Camera_Configuration_Technical_Note.docx)
- **Figures and numbers:** [`charts/`](charts/) (`f1`-`f3` and `data_short.json` are used in the note;
  `data.json` holds the time model and position-tolerance results; `c1`-`c9` are supporting charts)
- **Scripts:** [`scripts/`](scripts/)

## Important caveat

Accuracy figures other than today's setup are **simulated**. The model in `scripts/sim.py` is
calibrated to the team's 33-vehicle daytime benchmark (cars ~90%, bikes ~36%). Backlit and night
numbers are extrapolations. The Building A pilot pair (section 7 of the note) is the check on real
footage. Processing timings were measured on a 4-vCPU server CPU; GPU speed-ups are estimates.

## Re-running

Python 3.10+ with numpy, matplotlib and Pillow; Node with the `docx` package.

```bash
cd docs/camera-strategy/scripts
python charts.py ../charts                         # sweeps, time model, supporting charts, data.json
python short_report.py <status_report_media> ../charts   # options, processing per gate, f1-f3, data_short.json
node build_report.js ../charts ../ANPR_Camera_Configuration_Technical_Note.docx
```

`<status_report_media>` is the folder of images extracted from the 13 Nov 2026 status report
(`pandoc --extract-media`). Assumptions (front-plate share, camera specs, prices) are at the top
of `sim.py`. `bench.py <path-to-yolov8n.pt>` and `ocrbench.py` reproduce the CPU stage timings.
