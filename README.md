# Edge AI Fall Detection

Real-time fall detection from a webcam, an IP camera (RTSP) or a video file, built to run on a laptop GPU or an NVIDIA Jetson.

The project includes:

- **7 trained fall models**: a fine-tuned YOLO11n detector and six skeleton classifiers (GRU and ST-GCN), trained on public fall datasets.
- **A home-monitoring app** (`monitor_app.py`): several cameras and rooms, full-screen fall alerts with a photo and a video clip, and optional face recognition to show *who* fell.
- **A dashboard, a CLI and an offline benchmark** for comparing models on labelled videos.

For how to use the apps, see **[docs/APP_GUIDE.md](docs/APP_GUIDE.md)**. For deploying on a Jetson, see **[JETSON.md](JETSON.md)**.

---

## How it works

```
camera frame ─► YOLO pose (17 COCO keypoints per person) ─► tracker
            ─► 2-second skeleton window per person (30 frames @ 15 fps)
            ─► GRU / ST-GCN classifier ─► fall score ─► alarm logic ─► alert + snapshot + clip
```

There is also a second path: a YOLO detector that labels each frame `Fall` / `NonFall` directly.

---

## The trained models (`models/trained/`)

| File | Approach | Classes | Camera | Size |
|---|---|---|---|---|
| `app1_yolo11n_fall.pt` | YOLO11n detector, fine-tuned | Fall / NonFall | any | 5.5 MB |
| `app2b_gru.pt` | Pose + GRU | fall / no fall | any | 0.8 MB |
| `app2b_stgcn.pt` | Pose + ST-GCN | fall / no fall | any | 1.1 MB |
| `app3_high_gru.pt` | Pose + GRU | 9 activities | high (ceiling / CCTV) | 0.8 MB |
| `app3_high_stgcn.pt` | Pose + ST-GCN | 9 activities | high (ceiling / CCTV) | 1.1 MB |
| `app3_eye_gru.pt` | Pose + GRU | 9 activities | eye level | 0.8 MB |
| `app3_eye_stgcn.pt` | Pose + ST-GCN | 9 activities | eye level | 1.1 MB |

The 9 activity classes are: `normal, fall, fallen, sit_down, sitting, lie_down, lying, stand_up, crouch`.

---

## How the models were trained

All training ran on one **NVIDIA RTX 4060 Laptop GPU (8 GB)** with PyTorch 2.14 (CUDA 12.6), Ultralytics 8.4 and mixed precision (AMP). Every run used **seed 42**.

### Datasets (all public)

| Dataset | Camera | Used for |
|---|---|---|
| Le2i | high (wall-mounted) | App 2B / App 3-high: train + val; **held-out test split (26 videos)** |
| MCF (Multiple Cameras Fall) | high | train + val |
| CAUCAFall | high | train + val |
| GMDCSA-24 | eye level | train + val (split by subject) |
| NTU RGB+D 60 (2D skeletons, action A43 "falling") | eye level | App 3-eye train + val |
| URFD (cam0) | eye level | **held-out test only (70 videos)** |
| Roboflow *fall_detection v2* (CC BY 4.0) | URFD depth frames | App 1 (3,144 train / 899 val / 449 test images) |

Frame-level activity labels for App 3 come from **OmniFall**.

**Rule:** the Le2i test split and URFD were never used for training, for choosing a checkpoint or for tuning a threshold. They were only used in the final evaluation.

### Skeleton pipeline (App 2B and App 3)

1. **Keypoint extraction.** `yolov8n-pose` (imgsz 640, conf 0.1, FP16) runs on every video. Each person is tracked, and their keypoints are resampled to an exact **15 fps** grid.
2. **Windows.** Each sample is a **2-second window** of shape `(3, 30, 17)`: x, y and confidence for 17 COCO joints over 30 frames. It is centred on the mean hip position and scaled by the person's box size. Joints with confidence below 0.2 are zeroed. Training windows are taken every 3 frames (0.2 s).
3. **Augmentation**, run on the GPU at each step:
   - left/right mirror;
   - ±15° rotation;
   - 0.8–1.2× scaling;
   - 0.6–1.1× vertical squash, to imitate different camera heights;
   - coordinate jitter;
   - hiding 5% of the joints at random.
4. **Networks**
   - **GRU:** Linear(51→128) + LayerNorm, then a 2-layer GRU (hidden size 128), dropout 0.3.
   - **ST-GCN:** 5 spatial-temporal graph-convolution blocks (32→32→64→64→128 channels, temporal kernel 9, stride 2 in blocks 3 and 5) on the COCO skeleton graph, then global pooling and dropout 0.3.
5. **Optimisation:** AdamW (lr 1e-3, weight decay 1e-2), OneCycle LR schedule, batch size 256, up to 40 epochs.
6. **Checkpoint selection.** This is done on **video-level F1 on the validation videos**, not on window accuracy. After every epoch, every validation video is scored with stride-1 windows, the way the live system runs. The alarm threshold is tuned on the validation set, and the epoch with the best video F1 is kept. Ties are broken by the lower false-alarm rate. Training stops early when F1 stops improving.

**App 2B (binary).** A window is labelled *fall* if it contains the annotated fall onset, and *no fall* if it ends before the onset or comes from a non-fall (ADL) video. Windows of a person lying on the floor after the fall are left out. The loss is `BCEWithLogitsLoss` with `pos_weight` = negatives/positives. Early-stopping patience is 12 epochs.

**App 3 (multi-class, one model per camera height).** Two independent models:
- **high:** trained on Le2i, MCF and CAUCAFall (22,007 training windows);
- **eye:** trained on GMDCSA-24 and NTU-60 (18,069 training windows).

The loss is cross-entropy with class weights √(1/frequency) and label smoothing 0.05. Early-stopping patience is 10 epochs. The output feeds a **state machine** that raises an alarm when P(fall) ≥ `thr_fall` for `k` steps in a row. Its parameters (`thr_fall` ∈ {0.3 … 0.8}, `k` ∈ {1, 3, 5}, and an optional "fallen/lying" confirmation) were grid-searched on the validation set.

### App 1: YOLO11n detector

The COCO-pretrained `yolo11n.pt` was fine-tuned on the Roboflow *fall_detection v2* dataset:

| Setting | Value |
|---|---|
| Epochs | up to 100, early-stopping patience 15 (best at epoch 71) |
| Image size / batch | 640 / 16 |
| Optimizer | AdamW, lr0 0.00167, momentum 0.937, weight decay 5e-4, 3 warm-up epochs |
| Augmentation | Ultralytics defaults: mosaic (off for the last 10 epochs), horizontal flip 0.5, HSV, scale 0.5, translate 0.1, RandAugment, random erasing 0.4 |
| Other | AMP, RAM cache, deterministic |

### Training code and logs (`training/`)

| Path | Contents |
|---|---|
| `training/src/data_prep/` | dataset download, train/val/test splits, skeleton extraction (`extract_skeletons.py`), NTU-60 conversion |
| `training/src/approaches/app1_train.py` | YOLO11n fine-tuning |
| `training/src/approaches/app2b_pose_stgcn.py` | App 2B: window building, GRU / ST-GCN training, evaluation |
| `training/src/approaches/app3_camera_multiclass.py` | App 3: per-camera multi-class models and the state machine |
| `training/configs/` | tuned alarm rules (JSON) and tracker config |
| `training/logs/` | per-epoch training logs, the YOLO `results.csv`, and test-set summary CSVs |

```bash
cd training
python src/data_prep/extract_skeletons.py                                # pose tracks at 15 fps
python src/approaches/app2b_pose_stgcn.py build && python src/approaches/app2b_pose_stgcn.py train --arch gru
python src/approaches/app3_camera_multiclass.py build --group high
python src/approaches/app3_camera_multiclass.py train --group high --arch stgcn
python src/approaches/app3_camera_multiclass.py eval --group high        # held-out test
```

The scripts read datasets from `training/data/raw/` (not included). `download_datasets.py` needs Kaggle and Roboflow API keys in `training/.env`.

---

## Best training scores

### Validation (the checkpoint stored in each `.pt` file)

The numbers are **video-level**: a fall video counts as caught if an alarm fires at or after the fall starts, and a false alarm is any alarm on a non-fall video.

| Model | Best epoch | Val videos (falls) | Precision | Recall | **F1** | False-alarm rate on ADL | Mean alert delay | Window acc. | Alarm threshold |
|---|---|---|---|---|---|---|---|---|---|
| `app2b_gru` | 15 | 123 (86) | 0.865 | 0.895 | **0.880** | 0.24 | 1.42 s | – | 0.8 |
| `app2b_stgcn` | 16 | 123 (86) | 0.806 | 0.965 | **0.878** | 0.51 | 1.73 s | – | 0.5 |
| `app3_high_gru` | 18 | 80 (65) | 0.913 | 0.969 | **0.940** | 0.40 | 3.04 s | 0.686 | 0.4 |
| `app3_high_stgcn` | 22 | 80 (65) | 0.939 | 0.954 | **0.947** | 0.20 | 1.02 s | 0.661 | 0.3 |
| `app3_eye_gru` | 14 | 2002 (296) | 0.894 | 0.801 | **0.845** | 0.016 | 0.49 s | 0.909 | 0.5 |
| `app3_eye_stgcn` | 22 | 2002 (296) | 0.921 | 0.784 | **0.847** | 0.012 | 0.42 s | 0.874 | 0.5 |

**App 1, YOLO11n** (Roboflow validation images, best epoch):

| Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|
| 0.980 | 0.994 | **0.993** | **0.742** |

### Held-out test (never seen during training)

| Model | Le2i test, 26 videos (high camera) | URFD, 70 videos (eye level) |
|---|---|---|
| `app3_high_gru` | **F1 0.927**: 19/19 falls, 3/7 false alarms | – |
| `app2b_stgcn` | F1 0.927: 19/19 falls, 3/7 false alarms | F1 0.526 |
| `app2b_gru` | F1 0.923: 18/19 falls, 2/7 false alarms | F1 0.585 |
| `app3_high_stgcn` | F1 0.905: 19/19 falls, 4/7 false alarms | – |
| `app3_eye_gru` | – | F1 0.606: 20/30 falls, 16/40 false alarms |
| `app3_eye_stgcn` | – | F1 0.571: 20/30 falls, 20/40 false alarms |
| `app1_yolo11n_fall` | F1 0.711 | F1 0.342 |

### What the results show

- **High (ceiling or CCTV) cameras work well.** The App 3 high models caught every fall in the Le2i test split, with F1 of 0.90–0.93.
- **Eye-level cameras are the weak point.** Most of the public fall data is filmed from above. The eye-level model learned mainly from NTU-60, which is recorded in a lab, so it transfers poorly to URFD (F1 about 0.6).
- **The YOLO11n detector overfits.** It scores mAP@50 = 0.99 on its own dataset, but every Roboflow image turned out to be a URFD *depth* frame. On colour video it reaches only F1 0.34–0.71. Image-level scores did not predict video-level performance, which is why the skeleton models were selected by **video-level** validation F1.
- **Default models:** the app uses `app3_high_stgcn` for ceiling cameras and `app3_eye_stgcn` for eye-level cameras. They were picked because they won on *validation*. Picking by test score would leak the test set, and the test differences are only 1–3 videos.

---

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux / Jetson: source .venv/bin/activate
pip install -r requirements.txt  # Jetson: requirements-jetson.txt
```

The trained models are included in the repo. The following third-party weights are **not** included; download them into `models/`:

| Path | Source |
|---|---|
| `models/ultralytics__yolo11-pose/yolo11{n,s,m}-pose.pt` | [Ultralytics YOLO11-pose](https://docs.ultralytics.com/tasks/pose/) |
| `models/pretrained/yolov8n-pose.pt` | [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/) |
| `models/face/face_detection_yunet_2023mar.onnx`, `face_recognition_sface_2021dec.onnx` | [OpenCV Zoo](https://github.com/opencv/opencv_zoo) (optional, for person recognition) |
| `models/pretrained/tsstg/tsstg-model.pth` | TSSTG (optional, for comparison) |

## Run

```bash
python monitor_app.py                       # home-monitoring app (multi-camera)
python fall_detection_qt.py                 # dashboard
python live_fall_detection.py --source 0    # command line, webcam 0
python skeleton_models.py                   # re-check the skeleton checkpoints
```

## Acknowledgements

Datasets: Le2i, URFD, MCF, CAUCAFall, GMDCSA-24, NTU RGB+D 60, UP-Fall, OmniFall labels and Roboflow *fall_detection v2*. Base models: Ultralytics YOLO, OpenCV YuNet/SFace and TSSTG. Each one belongs to its authors and is under its own licence.
