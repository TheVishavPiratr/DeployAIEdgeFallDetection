# Running Home Monitor on a Jetson

This guide assumes a **Jetson AGX Orin 64 GB** running **JetPack 6.x** (Ubuntu 22.04, Python 3.10, CUDA 12.6, TensorRT 10). The app also runs unchanged on a Windows or Linux PC with an NVIDIA GPU.

> I wrote these steps without access to a Jetson, so they haven't been run on one yet. Do step 4 first: it checks the things most likely to differ on your board.

## What changes on the Jetson

| | PC | Jetson |
|---|---|---|
| Pose model | `yolo11s-pose.pt` (PyTorch, FP16) | `yolo11s-pose.engine` (TensorRT FP16, batched). Picked up automatically. |
| IP camera decoding | FFmpeg on the CPU | GStreamer + `nvv4l2decoder` hardware decoder, if JetPack's OpenCV is used. Otherwise FFmpeg on the CPU. |
| Webcams | DirectShow | V4L2 (`/dev/video0` is webcam `0`) |
| Screen | window | `--fullscreen` kiosk, started at login |

## 1. Prepare the board

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip libopenblas-dev libxcb-cursor0 git
sudo nvpmodel -m 0          # MAXN power mode
sudo jetson_clocks          # max clocks (resets on reboot; run_monitor.sh re-applies it)
```

To let `run_monitor.sh` apply `jetson_clocks` at each start without a password prompt:
```bash
echo "$USER ALL=(root) NOPASSWD: /usr/bin/jetson_clocks" | sudo tee /etc/sudoers.d/jetson_clocks
```

## 2. Copy the project

Copy these from the PC: `monitor/`, `monitor_app.py`, `live_fall_detection.py`, `skeleton_models.py`, `tools/`, `assets/`, `requirements-jetson.txt`, and `models/`.

You only need these models from `models/`:
- `models/ultralytics__yolo11-pose/yolo11s-pose.pt`
- `models/trained/app3_eye_stgcn.pt`
- `models/trained/app3_high_stgcn.pt`
- `models/face/` (both `.onnx` files, for person recognition; they run on the CPU and work unchanged on the Jetson)
- `data/people/`, if you already registered people on the PC

Don't copy `.venv/` (it is Windows-only) or `results/`.

## 3. Python environment

```bash
cd ~/FallDetectionModels
python3 -m venv --system-site-packages .venv   # keeps JetPack's OpenCV (GStreamer) and TensorRT visible
source .venv/bin/activate
pip install -U pip

# PyTorch for Jetson: NVIDIA's own wheels, NOT the ones on pypi.org.
# Check the current index URL for your JetPack in NVIDIA's "PyTorch for Jetson" docs / jetson-ai-lab.
pip install torch torchvision --index-url https://pypi.jetson-ai-lab.io/jp6/cu126

pip install -r requirements-jetson.txt

# Ultralytics pulls in pip's OpenCV, which has no GStreamer. Remove it so JetPack's OpenCV is used:
pip uninstall -y opencv-python opencv-python-headless
```

## 4. Check the setup (do this first)

```bash
python - <<'EOF'
import torch, cv2, tensorrt, PySide6
print("torch", torch.__version__, "CUDA", torch.cuda.is_available())
print("opencv", cv2.__version__, "GStreamer", any("GStreamer" in l and "YES" in l for l in cv2.getBuildInformation().splitlines()))
print("tensorrt", tensorrt.__version__, "PySide6", PySide6.__version__)
EOF
```

You want `CUDA True`, `GStreamer True`, and all imports working.

| If… | Fix |
|---|---|
| `CUDA False` | The torch wheel came from pypi.org. Reinstall it from NVIDIA's Jetson index (step 3). |
| `GStreamer False` | pip's OpenCV is still installed (`pip list \| grep opencv`). The app still works, but IP cameras are decoded on the CPU, which limits how many cameras you can run. |
| `import tensorrt` fails | `sudo apt install python3-libnvinfer`. The venv must be created with `--system-site-packages`. |
| pip finds no PySide6 wheel | Newer PySide6 aarch64 wheels need a newer glibc than Ubuntu 22.04 has. Try `pip install "PySide6<6.8"`. If none installs, tell me and I'll add a browser-based screen instead. |
| Qt error "could not load the Qt platform plugin xcb" | `sudo apt install libxcb-cursor0 libxkbcommon-x11-0` |

## 5. Build the TensorRT engine (once, on the Jetson)

```bash
python tools/export_tensorrt.py --batch 8
```

This takes 5–15 minutes. It writes `models/ultralytics__yolo11-pose/yolo11s-pose.engine` and prints roughly how many cameras the board can handle at 15 fps. Use a `--batch` at least as large as your number of cameras. Rebuild the engine after any JetPack or TensorRT upgrade.

## 6. Run

```bash
python monitor_app.py              # window
python monitor_app.py --fullscreen # kiosk
```

Add cameras on the **Cameras** screen:

| Camera | What to enter |
|---|---|
| USB webcam | Webcam 0, 1, … (`/dev/video0`, …) |
| IP camera | `rtsp://user:password@192.168.1.20:554/stream1`. Common paths: Hikvision `/Streaming/Channels/101`, Dahua / CP PLUS `/cam/realmonitor?channel=1&subtype=0`, Tapo `/stream1`, Reolink `/h264Preview_01_main`. |
| Advanced | `gst:` followed by your own GStreamer pipeline ending in `appsink`, e.g. for a CSI camera: `gst:nvarguscamerasrc ! video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1 ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1` |

For IP cameras, the camera's **sub-stream** (e.g. Hikvision `/Streaming/Channels/102`, Dahua `subtype=1`) is usually 640×360 or 704×576. That is plenty for fall detection and much lighter to decode.

## 7. Start automatically at login

```bash
chmod +x tools/jetson/run_monitor.sh
mkdir -p ~/.config/autostart
cat > ~/.config/autostart/home-monitor.desktop <<EOF
[Desktop Entry]
Type=Application
Name=Home Monitor
Exec=$PWD/tools/jetson/run_monitor.sh
X-GNOME-Autostart-enabled=true
EOF
```

Also turn on automatic login (Settings → Users), so the monitor comes back on its own after a power cut.

## Where things are stored

| Path | What |
|---|---|
| `data/monitor.json` | Cameras, rooms, settings |
| `data/alerts.db` | Alert history |
| `data/alerts/YYYY-MM-DD/` | Photo and clip of each alert (about 1–3 MB per alert) |
| `data/false_alarms/` | Copies of clips marked "False alarm", to use for retraining later |
| `data/people/` | Registered people: face crops and fingerprints (private, stays on the device) |
