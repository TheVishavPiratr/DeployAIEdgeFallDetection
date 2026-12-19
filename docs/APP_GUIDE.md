# Fall Detection Models

Fall detection for a webcam, an IP camera (RTSP/HTTP) or a video file. The project runs on a GPU (CUDA) and offers two ways to detect a fall:

1. **YOLO detector.** A YOLOv11 model looks at single frames and outputs `fallen` / `sitting` / `standing` boxes. The default is `melihuzunoglu/human-fall-detection`.
2. **Skeleton classifier.** A YOLO pose model finds 17 body keypoints for each person. Each person is tracked across frames, and a 2-second window of keypoints is classified by a GRU, an ST-GCN or TSSTG.

Either way, a fall score goes through the same alarm logic. Each alarm beeps, adds a row to `events.csv`, and saves a snapshot and a short video clip.

---

## 0. Home Monitor: several cameras and rooms (new)

```powershell
python monitor_app.py              # add cameras on the "Cameras" screen
python monitor_app.py --fullscreen # kiosk mode
```

This is a simple app for everyday users, with no graphs or numbers.
- **Rooms:** a live tile for each camera, showing *All good · 1 person*, *Empty*, *Camera offline* or *Fall detected*.
- **Alerts:** the history of falls, each with a photo and a clip.
- **Cameras:** add a camera, choose its room, test the connection.
- **Settings:** sensitivity *Low / Normal / High*, alarm sound, saving clips.

When someone falls, an alert card covers the whole window and a sound repeats until someone presses **I'm on it** or **False alarm**.

How it works:

```
all cameras ─► newest frame each
   ├─ cameras using a body-movement model ─► ONE YOLO pose model, batched (TensorRT on Jetson)
   │     ─► ByteTrack per camera ─► per person: skeleton window ─► that camera's GRU / ST-GCN / TSSTG
   └─ cameras using a YOLO fall detector ─► one batch per detector ─► ByteTrack ─► "fallen" score
   ─► hold / re-arm per person, ≤ 1 alert per camera per 20 s
   ─► photo + clip (5 s before / 5 s after) + row in data/alerts.db + full-screen alert
```

**Choosing a model for each camera.** On the Cameras screen, *Fall detection model* lists every usable model in `models/` by its file name, e.g. `app3_eye_stgcn.pt`. Generic names keep their folder, e.g. `hf_fall/best.pt`. A line under the menu says what kind of model it is and how it tested. **Automatic** (the default) uses `app3_eye_stgcn` for eye-level cameras and `app3_high_stgcn` for ceiling cameras.

The list hides pose models, backups, duplicate files and models without a fall class. A model you add to `models/` appears after the app restarts.

Each model is loaded only once and shared by every camera that uses it. Changing a camera's model takes effect within a second, without reconnecting the camera. If a camera's model file goes missing, only that camera shows "Model problem".

| File | Role |
|---|---|
| `monitor_app.py` | Entry point |
| `monitor/config.py` | Cameras, rooms, settings → `data/monitor.json`; sensitivity levels |
| `monitor/camera.py` | One reader thread per camera: reconnects, keeps the newest frame, GStreamer hardware decoding on Jetson, loops video files |
| `monitor/models.py` | Finds the usable fall models and lists them by file name, with test notes |
| `monitor/engine.py` | Per-camera models, batched inference, tracking, alarms, clips |
| `monitor/events.py` | Alert history (SQLite), clip writer, copies of false alarms for retraining |
| `monitor/faces.py` | Person recognition: people register, face matching, background face worker |
| `monitor/app.py` | The PySide6 screens |

### Person recognition (who fell)

Register people on the **People** screen: type a name, then take 3–5 photos from a camera (the preview boxes the faces it can see) or add photos from files. The room tiles then say *"All good · Ravi + 1 other"*, and alerts say **"Ravi may have fallen"**.

This needs two OpenCV face models in **`models/face/`**, both free for commercial use. They are already downloaded on this PC:

| File | Download | Licence |
|---|---|---|
| `face_detection_yunet_2023mar.onnx` (232 KB) | https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet | MIT |
| `face_recognition_sface_2021dec.onnx` (38.7 MB) | https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface | Apache 2.0 |

How it works:
- Faces are matched on a **separate CPU thread**, so recognition never slows fall detection.
- The app identifies people **while they move around**, and the tracker keeps the name on that person. That matters because someone who has fallen often faces the floor.
- A name is only locked after **2 agreeing looks**. Each look must reach a similarity of 0.40 and lead the second-best person by 0.08.
- On GMDCSA24 (4 people, 720p), single looks were named correctly 39 times out of 41 named, and 20 of 61 faces were left unnamed.
- Anyone it isn't sure about stays **"Someone"**, so a fall is never missed because of recognition.
- If the person is recognised within 2 minutes after the alert, the alert is updated with their name.
- Face photos (112×112 crops) and their fingerprints are stored only on this device, in `data/people/`. Recognition can be turned off in Settings.
| `tools/export_tensorrt.py` | Builds the TensorRT engine on the Jetson |

On a Jetson, see **[JETSON.md](../JETSON.md)**.

---

## 1. Project layout

```
FallDetectionModels/
├── live_fall_detection.py      CLI live detector + shared core (sources, RTSP, alarm logic, clips)
├── fall_detection_gui.py       Tk desktop GUI + the Engine that the Qt app also uses
├── fall_detection_qt.py        PySide6 "Bento" dashboard (main GUI)
├── skeleton_models.py          GRU / ST-GCN / TSSTG networks, pose tracker, verify()
├── test_human_fall_detection.py  offline benchmark on labelled datasets
├── requirements.txt
├── assets/fonts/               Inter + JetBrains Mono (used by the Qt dashboard)
├── models/                     all weights (scanned automatically by the GUIs)
│   ├── pretrained/
│   │   ├── hf_fall/best.pt         YOLO fallen/sitting/standing detector (Hugging Face)
│   │   ├── tsstg/tsstg-model.pth   TSSTG two-stream ST-GCN (7 action classes)
│   │   ├── yolo11n.pt, yolov8n.pt  plain COCO detectors (no fall class -> hidden in GUI)
│   │   └── yolov8n-pose.pt         pose model
│   ├── trained/                    our own models
│   │   ├── app1_yolo11n_fall.pt    YOLO11n fine-tuned for falls
│   │   ├── app2b_gru.pt / app2b_stgcn.pt         binary fall / no-fall skeleton classifiers
│   │   └── app3_{eye,high}_{gru,stgcn}.pt        multi-class, per camera height (eye level / high)
│   └── ultralytics__yolo11-pose/   yolo11{n,s,m}-pose.pt  (pose models for skeleton mode)
└── results/
    ├── human-fall-detection-all/   offline benchmark: summary.json, per_video.csv, run.log, score cache
    └── live/                       events.csv, snapshots/*.jpg, clips/*.mp4 (written on alarms)
```

### How the files depend on each other

```
fall_detection_qt.py ──► fall_detection_gui.py (Engine, Settings, discover_models)
                                  │
                                  ├──► live_fall_detection.py (open_source, LiveCapture,
                                  │       FallDetector, ClipWriter, draw, RTSP helpers)
                                  └──► skeleton_models.py (SkeletonClassifier, PoseSequencer)

test_human_fall_detection.py   (standalone; writes results/<model>/summary.json,
                                which the GUIs read to show "how well this model tested")
```

---

## 2. Setup

The project expects Windows, Python 3.13 and an NVIDIA GPU with a driver that supports CUDA 12.6 or newer.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # -> 2.14.1+cu126 True
```

Notes from `requirements.txt`:
- Keep `opencv-python==4.12.0.88`. Version 5.1 segfaults when decoding AVI/MP4 on Windows.
- If torch fails to load `c10.dll`, install the MSVC runtime (`vc_redist.x64.exe`).
- The code runs on the CPU when there is no GPU, but much more slowly.

---

## 3. How to run

### 3.1 Dashboard (recommended)

```powershell
python fall_detection_qt.py
```

| Area | What it does |
|---|---|
| Top bar | Model selector (fall detectors and skeleton classifiers found under `models/`), hardware badge, clock. Hover a model to see its offline test results. |
| Left | Source (**Webcam**, **File** or **Stream** URL), Start / Stop, thresholds, preferences (mirror, portrait rotation, FP16, save clips, play at real speed), quick actions |
| Centre | Annotated video with a HUD, a KPI strip (fall score, people in view, FPS, inference ms, alarms) and a confidence-over-time chart |
| Right | Alarm status with hold timer and **Acknowledge**, per-class confidence gauge, and tabs: Session / System (GPU load, memory, temperature) / Alarms / Activity |

Keys: **Space** starts or stops, **A** acknowledges an alarm. An alarm stays latched until you acknowledge it.

### 3.2 Classic Tk GUI

```powershell
python fall_detection_gui.py
```

It has the same engine and features as the dashboard, in a simpler Tk window.

### 3.3 Command line (no GUI or headless)

```powershell
python live_fall_detection.py                                   # webcam 0
python live_fall_detection.py --source 1                        # second webcam
python live_fall_detection.py --source rtsp://user:pass@192.168.1.20:554/stream
python live_fall_detection.py --source 192.168.1.20:554/stream1 --transport udp
python live_fall_detection.py --source video.avi --no-show --save out.mp4   # headless
python live_fall_detection.py --model models\pretrained\hf_fall\best.pt   # see note in §8
```

Window keys: `q`/`Esc` quits, `s` saves a snapshot, `p` pauses (files only).

| Option | Default | Meaning |
|---|---|---|
| `--thresh` | 0.5 | Fall confidence that counts as "fallen" |
| `--hold` | 0.5 s | How long the score must stay above `thresh` before an alarm |
| `--cooldown` | 10 s | Minimum time between alarms |
| `--reset` | 2 s | Time the person must be "not fallen" before the next alarm can fire |
| `--pre` / `--post` | 5 s / 5 s | Seconds of video saved before / after the alarm in the clip |
| `--conf` / `--show-conf` | 0.05 / 0.30 | Lowest YOLO box confidence kept / drawn |
| `--imgsz` | 640 | Inference image size |
| `--no-clips`, `--no-beep`, `--realtime`, `--no-reconnect`, `--width/--height` | | Self-explanatory switches |

### 3.4 Offline benchmark

```powershell
python test_human_fall_detection.py --out results\human-fall-detection-all     # full test set
python test_human_fall_detection.py --limit 3                                 # quick smoke test
python test_human_fall_detection.py --thresh 0.4 --min-frames 5               # re-score from cache (instant)
```

### 3.5 Check the skeleton models

```powershell
python skeleton_models.py
```

This rebuilds each `app2b`/`app3` network, runs it on the saved validation windows, and prints accuracy or F1 next to the value stored in the checkpoint. It needs `datasets_completed/_combined_training_windows`.

---

## 4. Detection pipeline

### 4.1 Getting frames: `live_fall_detection.open_source`

- **Webcam (`"0"`, `"1"` …):** opened through DirectShow on Windows. Width and height can be set.
- **Stream URL:** `rtsp://`, `rtsps://`, `http://` and `rtmp://` work, as does a bare `ip:port/path`, which is treated as RTSP. Before connecting, the code:
  - percent-encodes the username and password, so characters like `@ : / # ?` in a password don't break the URL;
  - does a 3-second TCP reachability check, so a wrong IP or port fails quickly with a clear message;
  - probes RTSP itself (OPTIONS/DESCRIBE with Digest/Basic auth), recognises the camera vendor (Dahua/CP PLUS, Hikvision, TP-Link Tapo, Reolink) and suggests the right stream path;
  - tries TCP first and then UDP, with 8-second open and read timeouts.

  A wrong password raises `StreamAuthError` and is **never retried**, because these cameras lock the account after a few failed logins.
- **Video file:** read normally. With "real speed" on, playback runs at the file's FPS. Otherwise it runs as fast as the GPU allows.

Live sources are wrapped in `LiveCapture`. A background thread reads frames and keeps only the **newest** one, so slow inference never builds up lag. If the stream drops, it reconnects with back-off (1 s doubling up to 15 s).

Each frame can then be **rotated** (portrait mode, so the model sees an upright person) and **mirrored**.

### 4.2a YOLO detector mode

1. `model.predict(frame)` runs at `imgsz=640` with box confidence ≥ 0.05, in FP16 on CUDA if enabled.
2. Classes whose name contains "fall" (but not "nonfall", "no_fall" and so on) are the fall classes.
3. **Fall score** = the highest confidence of any fall-class box in the frame.

### 4.2b Skeleton mode (pose + classifier)

1. A YOLO **pose** model gives a box and 17 COCO keypoints `(x, y, conf)` for each person.
2. `PoseSequencer` tracks people across frames with greedy IoU matching (IoU > 0.3, up to 8 tracks, dropped after 1 s unseen). It samples each track's keypoints at a fixed rate: **15 fps** for app2b/app3 and **25 fps** for TSSTG.
3. Once a track holds **30 samples** (2 s for app2b/app3), the window is classified, then re-classified with every new sample:
   - **app2b / app3** (`GRUNet`, `STGCNNet`): the window is centred on the mean hip position and scaled by the median box size. Joints with conf < 0.2 are set to 0. Input shape `(N, 3, 30, 17)`.
   - **TSSTG** (`TSSTGNet`): 14 joints (13 COCO joints plus a neck computed from the shoulders), normalised to [-1, 1], with a second "motion" stream of frame-to-frame differences. It has 7 classes; *Fall Down* is the fall class.
4. **Fall score** = the highest fall probability over all tracked people. Each person is drawn with their skeleton and top class.

`SkeletonClassifier` loads any of these checkpoints through the same interface (`.classes`, `.fall_classes`, `.thr`, `.predict`). The architectures were rebuilt from the weight shapes, because the checkpoints contain only weights.

### 4.3 Alarm logic: `FallDetector`

```
score ≥ thresh            → "suspect" (hold timer starts; progress = held / hold)
held ≥ hold seconds       → "ALARM"   (only if armed and cooldown has passed), afterwards "FALL"
score < thresh for reset s → re-armed  → one fall = one alarm
```

All thresholds can be changed while the GUI is running, and take effect on the next frame.

### 4.4 What an alarm does

- Saves a **snapshot**: `results/live/snapshots/fall_YYYYMMDD_HHMMSS.jpg`
- Saves a **clip**: `results/live/clips/fall_YYYYMMDD_HHMMSS.mp4`. It holds the last `pre` seconds, kept in a JPEG ring buffer, plus the next `post` seconds. The clip FPS is capped at 60 because MPEG-4 can't encode faster.
- Appends a row to **`results/live/events.csv`** with columns `wall_time, source, stream_time_s, fallen_conf, snapshot, clip`. Stream passwords are masked as `***`.
- Beeps (CLI), or turns the GUI status red and adds a row to the Alarms tab.
- Manual snapshots are saved as `manual_*.jpg`.

---

## 5. How the GUIs pick up models

`discover_models()` scans `models/` recursively for `.pt`, `.pth`, `.onnx`, `.engine` and `.torchscript` files and sorts them into three groups:

| Group | How it is recognised | Shown as |
|---|---|---|
| Fall detector | Ultralytics checkpoint whose class names contain "fall" | `[YOLO detector]` |
| Skeleton classifier | Plain state dict containing `arch` + `state` (app2b/app3) or `pts_stream` (TSSTG) | `[GRU]`, `[ST-GCN]`, `[TSSTG]` |
| Pose model | Ultralytics checkpoint with "pose" in the file name | Used as the pose model for skeleton classifiers (prefers `yolo11s-pose`) |

The following are **hidden**:
- files in a folder whose name starts with `_` (backups);
- files byte-identical to another model;
- detectors with no fall class (plain COCO models such as `yolo11n.pt`);
- anything inside `.cache`.

To add a model, drop the file into `models/` and press **Rescan**.

For each fall detector, the GUIs also look for `results/*/summary.json` files whose `settings.model` matches. If there is one, they show the largest test run's accuracy, F1 and other metrics in the model tooltip.

---

## 6. Offline benchmark: `test_human_fall_detection.py`

**Datasets.** These are read from `datasets_completed/` next to the scripts, using the split files:

| Dataset | Split used |
|---|---|
| le2i | `le2i/splits/le2i_split.csv`, `split == test` |
| urfd | `urfd/splits/urfd_test.csv` (all 70); fall start from `urfall-cam0-falls.csv` |
| caucafall, gmdcsa24, mcf | `mcf/splits/extra_split.csv`, `split == val` |

**Steps:**
1. Runs the detector on every `--stride`-th frame (default 2), in batches of 16. For each frame it stores the highest `fallen`, `sitting` and `standing` confidences in `results/<run>/scores/stride{S}_img{I}/<video>.npz`. That cache makes re-scoring with new thresholds instant; `--no-cache` forces a recompute.
2. A video is called a **FALL** when the fall score stays ≥ `--thresh` for `--min-frames` sampled frames in a row (default 3).
3. The "sustained score" (the highest value of the rolling minimum over `min-frames`) is used for AUC.
4. Writes:
   - `per_video.csv`: one row per video: `label, video_score, pred, alarm_frame, latency_s, correct`, …
   - `summary.json`: the settings, plus accuracy, precision, recall, specificity, F1, AUC, median latency and early alarms for each dataset and overall. It also reports the **oracle threshold**, the threshold that would give the best F1. That threshold is tuned on the test set, so treat it as optimistic.

### Latest results (`results/human-fall-detection-all`, 199 videos)

These use `thresh 0.5`, `min-frames 3`, `stride 2`, `imgsz 640`, FP16.

| Dataset | Videos | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| urfd | 70 | 0.71 | 0.97 | 0.82 | 0.88 |
| le2i | 26 | 0.88 | 0.79 | 0.83 | 0.75 |
| mcf | 40 (falls only) | 1.00 | 0.68 | 0.81 | – |
| caucafall | 20 | 0.71 | 0.50 | 0.59 | 0.78 |
| gmdcsa24 | 43 | 0.18 | 0.10 | 0.13 | 0.44 |
| **Overall** | **199** | **0.76** | **0.65** | **0.70** | **0.74** |

What the results show:
- The model **fails on gmdcsa24**: an AUC of 0.44 is no better than chance.
- **0.5 is too high** for this model. The oracle threshold is about **0.09**, which gives F1 0.81.
- On mcf, the median latency is negative (alarms before the annotated fall start). This is because of 23 "early alarms" on that dataset's annotations.

---

## 7. Output files

| Path | Written by | Read by | Safe to delete? |
|---|---|---|---|
| `results/live/events.csv` | Alarms (GUI and CLI) | "events.csv" button (opens it) | Yes, it is recreated with its header |
| `results/live/snapshots/*.jpg` | Alarms / Snapshot button | Double-click in the Alarms list | Yes |
| `results/live/clips/*.mp4` | Alarms (if "Save alarm clips" is on) | "Open clip" button | Yes. These are the bulk of the disk use |
| `results/<run>/summary.json` | Benchmark | GUI model tooltip | Deleting it removes the tooltip metrics |
| `results/<run>/per_video.csv`, `run.log` | Benchmark | Nobody (for you to read) | Yes |
| `results/<run>/scores/**/*.npz` | Benchmark | Benchmark cache | Yes, but the next benchmark run is then slow |
| `__pycache__/` | Python | Python | Yes, it is rebuilt automatically |

---

## 8. Known issues and gotchas

- **The default model path is missing.** `live_fall_detection.py`, `test_human_fall_detection.py` and the Tk GUI default to `models/melihuzunoglu__human-fall-detection/best.pt`, which no longer exists. The same fallen/sitting/standing detector is most likely `models/pretrained/hf_fall/best.pt` (not verified). Pass `--model` (CLI and benchmark) or pick it in the GUI model menu. Alternatively, restore the folder, or update `DEFAULT_MODEL` in `live_fall_detection.py` and `test_human_fall_detection.py`.

  Because `summary.json` stores the old path, the GUIs won't match the benchmark results to `hf_fall/best.pt` until that path is fixed or the benchmark is re-run.
- **The datasets are not in the project folder.** The benchmark and `skeleton_models.verify()` expect `datasets_completed/` next to the scripts, but there isn't one. The GUI's File browser starts in `D:\FallDetectionDatasets\processed`.
- **Pose models must have "pose" in the file name,** or they will be treated as detectors.
- **Portrait mode:** if the rotation changes while running, the code resets the tracker and the pre-alarm buffer, and closes any clip still being written. This is on purpose.
- **Windows-specific code:** webcams open through DirectShow and the beep uses `winsound`. On other systems the code falls back to the default backend and a terminal bell.
