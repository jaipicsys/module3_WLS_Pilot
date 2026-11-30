# Run your tracker + Re-ID on a different video (YOLOv8n person detector, station ROI)

This runs **your current tracking code, unchanged**, on one video and gives you an **output video** to judge it by eye.
Nothing in the tracking or Re-ID logic was added or changed. These five files are copies of the ones in your `python_backend_1.zip` (check with `sha256sum`, first 12 characters):
```
109d8afbd8da  person_tracking.py
367d2d7e0c48  track_people_osnet_frozen.py   <- the Re-ID logic
9b1c7cdd2915  export_osnet.py
403674a582f6  config_utils.py
39296da39a51  config.json   (your app config, as it is)
```
The only new code is `run_video.py` (reads the video, gives every frame to `PersonTracker`, draws the overlay and writes the files).

## 1. Install and get the models
- `pip install ultralytics torch opencv-python numpy scipy` (same versions as your app).
- YOLOv8n: run once `python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"`; it downloads `yolov8n.pt`. Put it in `models/` (or run from the folder where it was downloaded).
- OSNet: `config_yolov8n.json` already points to your `osnet_x1_0_msmt17.pt` (same path as in your app). On another machine, add `--reid-model /path/osnet_x1_0_msmt17.pt`.

## 2. Run
```
python run_video.py --video new_video.mp4 --config config_yolov8n.json --roi "x1,y1 x2,y2 x3,y3 x4,y4 ..."
```
- `config_yolov8n.json` = **your tracking settings exactly** (max_ids 12, frozen gallery, learn_s 240, swap settings ...). Only 3 lines differ, because YOLOv8n is a COCO model: `person_model: yolov8n.pt`, `person_classes: ["person"]`, `non_operator_classes: []` (it has no Inspection_Person).
- `--roi` = the station polygon **in pixels of THIS video** (the program prints the video size). Everybody **inside** the ROI is tracked and drawn (box centre or feet inside, same rule as the app); the ROI is drawn in yellow. A list in a file also works: `--roi-file roi.json` with `[[x,y], [x,y], ...]`. Without `--roi` the whole frame is used.
- Quick test first: add `--max-frames 300`. Smaller video: `--scale 0.5`. CPU only: `--device cpu`.
- To also see people OUTSIDE the ROI (thin box, "(out)"), set `"show_outside_roi": true` in the tracking block. That only changes the drawing.

## 3. What you get (folder `results_<video name>/`)
- **`<video>_tracked.mp4`**: the output video to watch
- `tracking_runtime/cam1_<time>_events.txt`: every NEW / RELINK / MOVE / SWAP / UNLABEL / UNKNOWN decision with its frame number
- `tracking_runtime/cam1_<time>_tracks.txt`: one row per box per frame
- `run_info.json`: the command and every tracker setting that was used

## 4. How to read the video
- **Top left**: `tracker frame N`, the same N as in the events and tracks files, so you can jump from a line in the events file to that moment.
- **Under each box**: the ID (P1, P2 ...), `d(P2)=0.16` = how far the person looks from their own ID (green = at most 0.22, orange = worse), `next P3=0.19` = the closest other ID. A grey `?` box has no ID yet and shows which ID is closest and what it needs (`needs <= 0.22`).
- **Yellow text** under a box (about 3 s): the reason an ID was just given or changed (NEW, RELINK, MOVE, SWAP ...).
- **Top right**: table of all IDs; **bottom**: the latest events.

What to check while watching:
1. Does the same person keep the same ID through the whole video?
2. When someone walks out and comes back or is hidden, do they get the **same** ID back (RELINK) or a new one?
3. Every MOVE, SWAP or UNLABEL line is a moment to look at: was the correction right?
4. Do two different people ever share an ID, or does one person get two IDs? Count the P-IDs at the end against the real number of people.
5. `UNKNOWN` / `?` for a long time = nobody passed the match threshold.

## Please keep in mind
- The Re-ID thresholds (for example 0.22) were tuned on your packing clip with your uniforms and camera. On another video they may be too strict or too loose; this run shows you exactly that, which is the point of the test.
- YOLOv8n is a smaller, general model: expect more missed or partly detected people than your custom detector.
- The ID set is closed: at most `max_ids` = 12 people get an ID.
- This is a visual check, **not an accuracy number**. A number (IDF1 and so on) needs a ground truth for some seconds of the video.

## Self-test (no models needed)
`python selftest.py` runs the REAL tracker and ID manager with simple stand-ins for the detector and the OSNet encoder (coloured rectangles) and checks the wiring: IDs, the same ID after leaving and returning, the ROI, your config and the YOLOv8n config. It does not test your models.
