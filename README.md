# Conveyor Belt Real-Time Monitoring System

A computer vision system that watches a factory CCTV conveyor belt feed and reports three live metrics:

1. **Objects Passed** — Total count (with per-class breakdown) across a virtual tripwire.
2. **Object Speed** — Live speed (`cm/s` and `px/s`) of each tracked item on the belt.
3. **Belt Speed** — Live speed (`cm/s` and `px/s`) of the conveyor belt surface itself, with `RUNNING` / `SLOWING` / `STOPPED` status.

---

## Project Structure

| File | Purpose |
| :--- | :--- |
| [`train.ipynb`](train.ipynb) | Prepares `dataset_recycle` (plus 80 synthetic multi-object/touching-object samples) and fine-tunes YOLO11n into `conveyor_best.pt`. |
| [`conveyor_sim.py`](conveyor_sim.py) | Simulates a realistic 480×640 CCTV conveyor feed (`conveyor_feed.mp4`) and ground truth (`conveyor_gt.json`) with touching objects, belt stops, and changing light. |
| [`conveyor_monitor.py`](conveyor_monitor.py) | Real-time detection, multi-object tracking, tripwire counting, and illumination-invariant belt speed estimation with a live HUD. |
| [`verify_conveyor.py`](verify_conveyor.py) | Runs `conveyor_monitor.py` on `conveyor_feed.mp4`, compares against `conveyor_gt.json`, and saves annotated snapshots (`out_touching.jpg`, `out_stopped.jpg`, `out_lighting.jpg`). |
| `conveyor_best.pt` | Pre-trained YOLO11n weights for the 5 classes (`cardboard`, `glass`, `metal`, `paper`, `plastic`). |

---

## Quick Start

### 1. Run Live with the OpenCV HUD (Simulated CCTV Feed)
```powershell
python conveyor_monitor.py --source sim --display
```
Press `q` to quit the live window.

### 2. Run on a Video File or Webcam / CCTV Stream
```powershell
# On a video file
python conveyor_monitor.py --source conveyor_feed.mp4 --display

# On a live webcam / camera index 0
python conveyor_monitor.py --source 0 --display
```

### 3. Run the Quantitative Benchmark
```powershell
python verify_conveyor.py
```
Outputs `conveyor_output.mp4`, `conveyor_telemetry.json`, benchmark metrics, and 3 verification snapshots.

### 4. (Optional) Regenerate the Simulated Feed or Retrain
- Regenerate `conveyor_feed.mp4` and `conveyor_gt.json` (~7 s):
  ```powershell
  python conveyor_sim.py
  ```
- Retrain `conveyor_best.pt` (~31 min on CPU): open and run [`train.ipynb`](train.ipynb).

---

## How Factory Edge Cases Are Handled

- **Touching & Clustered Objects**: `train.ipynb` augments `dataset_recycle` with synthetic touching/clustered multi-object scenes, mosaic, and mixup so YOLO11n separates adjacent items into distinct bounding boxes instead of merging them into one blob.
- **Belt Slowing & Complete Stops**: `ConveyorTracker` uses a hysteresis tripwire (`prev_y < counting_line_y <= curr_y`) keyed by unique `track_id`, preventing double-counting when an object stops directly on the counting line. Speeds below `4.0 px/s` clamp cleanly to `0.0`.
- **Changing Lighting & Shadows**: `BeltSpeedEstimator` masks out all detected objects (with a 16 px margin) and measures bare-belt motion using **CLAHE + Lucas-Kanade optical flow** and **Difference-of-Gaussians (DoG) phase correlation**, making belt speed estimation invariant to global brightness shifts and overhead flicker.
- **Per-Object Speed Stability**: `Track.update` computes velocity over an 8-frame sliding window and tracks the unclipped bounding-box edge when objects enter or exit the frame.

---

## Observed Results (CPU Benchmark)

- **Detector Validation (`conveyor_best.pt`)**: `mAP50 = 0.993`, `mAP50-95 = 0.753`, `Precision = 0.924`, `Recall = 0.974`
- **Processing Speed**: `9.72 FPS` on CPU (~86 s for the 840-frame, 28 s feed)
- **Passed Count**: `18 / 20`
- **Belt Speed MAE (overall)**: `2.45 px/s` (`0.61 cm/s`)
- **Belt Speed during Stop**: `mean = 0.00 px/s`, `max = 0.00 px/s`
- **Belt Speed MAE (changing light & shadow)**: `3.37 px/s` (`0.84 cm/s`)
- **Object Speed MAE**: `37.67 px/s` (`9.42 cm/s`)
