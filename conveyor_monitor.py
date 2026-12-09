"""Real-time Factory Conveyor Belt Monitoring System.

Computes three live metrics from a CCTV camera feed, video file, or live simulator:
1. Total objects passed (with hysteresis tripwire counting + per-class breakdown).
2. Live speed of each tracked object (px/s and cm/s).
3. Live speed of the conveyor belt itself (illumination-invariant bare-belt optical flow
   + phase correlation, immune to empty belts, touching objects, stops, and flickering light).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

DEFAULT_PX_PER_CM = 4.0


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    class_id: int
    class_name: str

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)


@dataclass
class Track:
    track_id: int
    class_id: int
    class_name: str
    bbox: tuple[float, float, float, float]
    cx: float
    cy: float
    vx: float = 0.0
    vy: float = 0.0
    speed_px_s: float = 0.0
    age: int = 1
    missed: int = 0
    counted: bool = False
    history: deque = field(default_factory=lambda: deque(maxlen=10))

    def update(self, det: Detection, dt: float, frame_h: int = 640) -> None:
        ncx, ncy = det.center
        self.history.append((ncx, ncy, det.y1, det.y2))
        if dt > 0 and len(self.history) >= 2:
            # Use sliding window (up to 8 frames back) to suppress 1-frame bbox jitter
            k = min(len(self.history) - 1, 8)
            ox, oy, oy1, oy2 = self.history[-1 - k]
            span = k * dt
            inst_vx = (ncx - ox) / span
            # If clipped at top or bottom border, track the unclipped edge
            if det.y1 <= 4.0 and oy1 <= 4.0:
                inst_vy = (det.y2 - oy2) / span
            elif det.y2 >= frame_h - 4.0 and oy2 >= frame_h - 4.0:
                inst_vy = (det.y1 - oy1) / span
            else:
                inst_vy = (ncy - oy) / span

            if self.age <= 1:
                self.vx, self.vy = inst_vx, inst_vy
            else:
                alpha = 0.25
                self.vx = alpha * inst_vx + (1.0 - alpha) * self.vx
                self.vy = alpha * inst_vy + (1.0 - alpha) * self.vy

            raw_speed = math.hypot(self.vx, self.vy)
            self.speed_px_s = 0.0 if raw_speed < 4.0 else raw_speed
        self.cx = ncx
        self.cy = ncy
        self.bbox = (det.x1, det.y1, det.x2, det.y2)
        self.class_id = det.class_id
        self.class_name = det.class_name
        self.age += 1
        self.missed = 0


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


class ConveyorTracker:
    """Multi-object tracker with hysteresis tripwire counting."""

    def __init__(self, counting_line_y: int = 380, max_missed: int = 8) -> None:
        self.counting_line_y = counting_line_y
        self.max_missed = max_missed
        self.next_id = 1
        self.tracks: dict[int, Track] = {}
        self.passed_count = 0
        self.class_counts: dict[str, int] = {}
        self.just_counted_timer = 0

    def update(self, detections: list[Detection], dt: float) -> list[Track]:
        if self.just_counted_timer > 0:
            self.just_counted_timer -= 1

        # Match existing tracks to detections using IoU + centroid proximity
        unmatched_tracks = set(self.tracks.keys())
        unmatched_dets = set(range(len(detections)))
        pairs: list[tuple[float, int, int]] = []

        for tid, tr in self.tracks.items():
            # Predict slight forward position
            pred_cx = tr.cx + tr.vx * dt
            pred_cy = tr.cy + tr.vy * dt
            for di, det in enumerate(detections):
                dcx, dcy = det.center
                dist = math.hypot(dcx - pred_cx, dcy - pred_cy)
                iou_val = _iou(tr.bbox, (det.x1, det.y1, det.x2, det.y2))
                if iou_val > 0.15 or dist < 75.0:
                    score = iou_val * 2.0 - dist / 150.0
                    pairs.append((score, tid, di))

        pairs.sort(reverse=True, key=lambda x: x[0])
        for _, tid, di in pairs:
            if tid not in unmatched_tracks or di not in unmatched_dets:
                continue
            tr = self.tracks[tid]
            prev_y = tr.cy
            tr.update(detections[di], dt)
            # Hysteresis tripwire: only count once when crossing downward
            if not tr.counted and prev_y < self.counting_line_y <= tr.cy:
                tr.counted = True
                self.passed_count += 1
                self.class_counts[tr.class_name] = self.class_counts.get(tr.class_name, 0) + 1
                self.just_counted_timer = 8
            unmatched_tracks.remove(tid)
            unmatched_dets.remove(di)

        # Age out unmatched tracks
        for tid in list(unmatched_tracks):
            tr = self.tracks[tid]
            tr.missed += 1
            tr.speed_px_s *= 0.85
            if tr.missed > self.max_missed:
                del self.tracks[tid]

        # Spawn new tracks
        for di in unmatched_dets:
            det = detections[di]
            cx, cy = det.center
            tr = Track(
                track_id=self.next_id,
                class_id=det.class_id,
                class_name=det.class_name,
                bbox=(det.x1, det.y1, det.x2, det.y2),
                cx=cx,
                cy=cy,
                counted=(cy >= self.counting_line_y + 25),
            )
            tr.history.append((cx, cy, det.y1, det.y2))
            self.tracks[self.next_id] = tr
            self.next_id += 1

        return list(self.tracks.values())


class BeltSpeedEstimator:
    """Illumination-invariant bare-belt speed estimator.

    Masks out all detected objects and uses CLAHE-normalized Lucas-Kanade
    optical flow on bare-belt texture points, cross-checked with high-pass
    phase correlation. Immune to flickering lights, shadows, and stops.
    """

    def __init__(self, belt_x1: int = 52, belt_x2: int = 434) -> None:
        self.belt_x1 = belt_x1
        self.belt_x2 = belt_x2
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self.prev_norm: Optional[np.ndarray] = None
        self.prev_dog: Optional[np.ndarray] = None
        self.prev_pts: Optional[np.ndarray] = None
        self.speed_px_s = 0.0
        self._hann: Optional[np.ndarray] = None

    def _preprocess(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        norm = self.clahe.apply(gray)
        # Difference-of-Gaussians removes global illumination/flicker
        blur_s = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0)
        blur_l = cv2.GaussianBlur(gray.astype(np.float32), (21, 21), 0)
        dog = blur_s - blur_l
        return norm, dog

    def _bare_belt_mask(self, shape: tuple[int, int], detections: list[Detection]) -> np.ndarray:
        h, w = shape
        mask = np.zeros((h, w), dtype=np.uint8)
        x1 = max(0, self.belt_x1)
        x2 = min(w, self.belt_x2)
        mask[12 : h - 12, x1:x2] = 255
        for det in detections:
            bx1 = max(0, int(det.x1) - 16)
            by1 = max(0, int(det.y1) - 16)
            bx2 = min(w, int(det.x2) + 16)
            by2 = min(h, int(det.y2) + 16)
            mask[by1:by2, bx1:bx2] = 0
        return mask

    def update(self, frame_bgr: np.ndarray, detections: list[Detection], dt: float) -> float:
        norm, dog = self._preprocess(frame_bgr)
        h, w = norm.shape
        mask = self._bare_belt_mask((h, w), detections)

        if self.prev_norm is None or dt <= 0:
            self.prev_norm = norm
            self.prev_dog = dog
            self.prev_pts = cv2.goodFeaturesToTrack(
                norm, maxCorners=120, qualityLevel=0.01, minDistance=14, mask=mask
            )
            return 0.0

        dy_estimates: list[float] = []

        # 1. Sparse LK Optical Flow on bare-belt texture points
        if self.prev_pts is not None and len(self.prev_pts) >= 8:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_norm,
                norm,
                self.prev_pts,
                None,
                winSize=(21, 21),
                maxLevel=3,
            )
            if next_pts is not None and status is not None:
                good_mask = status.ravel() == 1
                p0 = self.prev_pts[good_mask].reshape(-1, 2)
                p1 = next_pts[good_mask].reshape(-1, 2)
                if len(p0) >= 6:
                    disp = p1 - p0
                    # Belt moves vertically along y; reject horizontal outliers
                    valid = (np.abs(disp[:, 0]) < 5.0) & (disp[:, 1] >= -3.0)
                    if np.count_nonzero(valid) >= 5:
                        med_dy = float(np.median(disp[valid, 1]))
                        dy_estimates.append(med_dy)

        # 2. High-pass Phase Correlation on bare-belt region (when >=35% belt visible)
        belt_area = max(1, (self.belt_x2 - self.belt_x1) * (h - 24))
        visible_ratio = float(np.count_nonzero(mask)) / belt_area
        if visible_ratio >= 0.35 and self.prev_dog is not None:
            roi_prev = self.prev_dog[:, self.belt_x1 : self.belt_x2].copy()
            roi_curr = dog[:, self.belt_x1 : self.belt_x2].copy()
            roi_mask = mask[:, self.belt_x1 : self.belt_x2] == 0
            roi_prev[roi_mask] = 0.0
            roi_curr[roi_mask] = 0.0
            if self._hann is None or self._hann.shape != roi_curr.shape:
                self._hann = cv2.createHanningWindow(
                    (roi_curr.shape[1], roi_curr.shape[0]), cv2.CV_32F
                )
            shift, response = cv2.phaseCorrelate(roi_prev, roi_curr, window=self._hann)
            if response > 0.08 and abs(shift[0]) < 5.0 and shift[1] >= -3.0:
                dy_estimates.append(float(shift[1]))

        # Combine estimates
        if dy_estimates:
            dy = float(np.median(dy_estimates))
            inst_speed = max(0.0, dy / dt)
            alpha = 0.30
            self.speed_px_s = alpha * inst_speed + (1.0 - alpha) * self.speed_px_s
        else:
            self.speed_px_s *= 0.80

        if self.speed_px_s < 4.0:
            self.speed_px_s = 0.0

        # Refresh state & corners
        self.prev_norm = norm
        self.prev_dog = dog
        self.prev_pts = cv2.goodFeaturesToTrack(
            norm, maxCorners=120, qualityLevel=0.01, minDistance=14, mask=mask
        )
        return self.speed_px_s


def draw_hud(
    frame: np.ndarray,
    tracks: list[Track],
    passed_count: int,
    class_counts: dict[str, int],
    belt_speed_px_s: float,
    counting_line_y: int,
    just_counted: bool,
    px_per_cm: float = DEFAULT_PX_PER_CM,
) -> np.ndarray:
    """Render clean plant-manager telemetry HUD onto the frame."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    # Counting line
    line_color = (0, 255, 120) if just_counted else (0, 200, 255)
    cv2.line(vis, (46, counting_line_y), (w - 40, counting_line_y), line_color, 2)
    cv2.putText(
        vis,
        "COUNT LINE",
        (52, counting_line_y - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        line_color,
        1,
        cv2.LINE_AA,
    )

    # Tracked objects & per-object speed
    for tr in tracks:
        if tr.missed > 2:
            continue
        x1, y1, x2, y2 = map(int, tr.bbox)
        color = (80, 255, 120) if tr.counted else (255, 200, 40)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.circle(vis, (int(tr.cx), int(tr.cy)), 4, (0, 255, 255), -1)
        spd_cm = tr.speed_px_s / px_per_cm
        label = f"#{tr.track_id} {tr.class_name} | {spd_cm:.1f} cm/s"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ly = max(18, y1 - 4)
        cv2.rectangle(vis, (x1, ly - th - 4), (x1 + tw + 6, ly + 2), (20, 20, 20), -1)
        cv2.putText(vis, label, (x1 + 3, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    # Top dashboard panel (3 live numbers)
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, 96), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.82, vis, 0.18, 0, vis)

    belt_cm = belt_speed_px_s / px_per_cm
    if belt_speed_px_s < 4.0:
        status_txt, status_col = "STOPPED", (60, 80, 255)
    elif belt_speed_px_s < 80.0:
        status_txt, status_col = "SLOWING", (0, 200, 255)
    else:
        status_txt, status_col = "RUNNING", (80, 255, 120)

    cv2.putText(vis, f"1. PASSED: {passed_count}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        vis,
        f"3. BELT: {belt_cm:.1f} cm/s ({belt_speed_px_s:.0f} px/s)",
        (12, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (120, 230, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(vis, status_txt, (w - 95, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, status_col, 2, cv2.LINE_AA)

    # 2. Active object speeds summary
    active_strs = [
        f"#{t.track_id}:{t.speed_px_s / px_per_cm:.0f}"
        for t in sorted(tracks, key=lambda x: x.track_id)
        if t.missed <= 1
    ]
    obj_line = "2. OBJ (cm/s): " + (", ".join(active_strs[:4]) if active_strs else "none")
    cv2.putText(vis, obj_line, (12, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)

    return vis


def run_monitor(
    source: str = "conveyor_feed.mp4",
    weights: str = "conveyor_best.pt",
    output_video: str = "conveyor_output.mp4",
    output_log: str = "conveyor_telemetry.json",
    display: bool = False,
    conf: float = 0.35,
    px_per_cm: float = DEFAULT_PX_PER_CM,
) -> dict:
    """Run real-time detection, tracking, and belt-speed monitoring."""
    model = YOLO(weights)
    counting_line_y = 380
    tracker = ConveyorTracker(counting_line_y=counting_line_y)
    belt_est = BeltSpeedEstimator()

    use_sim = source.lower() == "sim"
    if use_sim:
        from conveyor_sim import ConveyorSimulator

        sim = ConveyorSimulator(counting_line_y=counting_line_y)
        fps = sim.fps
        width, height = sim.width, sim.height
        total_sim_frames = int(28.0 * fps)
    else:
        src_val: int | str = int(source) if source.isdigit() else source
        cap = cv2.VideoCapture(src_val)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 480)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 640)

    writer = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    telemetry: list[dict] = []
    dt = 1.0 / fps
    frame_idx = 0
    t_start = time.perf_counter()

    while True:
        if use_sim:
            if frame_idx >= total_sim_frames:
                break
            frame, _ = sim.step()
        else:
            ok, frame = cap.read()
            if not ok:
                break

        res = model.predict(frame, imgsz=416, conf=conf, iou=0.45, verbose=False)[0]
        detections: list[Detection] = []
        if res.boxes is not None:
            for box in res.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cid = int(box.cls[0].item())
                cname = model.names[cid]
                detections.append(Detection(x1, y1, x2, y2, float(box.conf[0].item()), cid, cname))

        belt_speed = belt_est.update(frame, detections, dt)
        tracks = tracker.update(detections, dt)

        vis = draw_hud(
            frame,
            tracks,
            tracker.passed_count,
            tracker.class_counts,
            belt_speed,
            counting_line_y,
            tracker.just_counted_timer > 0,
            px_per_cm=px_per_cm,
        )
        writer.write(vis)

        telemetry.append(
            {
                "frame": frame_idx,
                "time_s": round(frame_idx * dt, 3),
                "passed_count": tracker.passed_count,
                "belt_speed_px_s": round(belt_speed, 2),
                "belt_speed_cm_s": round(belt_speed / px_per_cm, 2),
                "objects": [
                    {
                        "id": t.track_id,
                        "class": t.class_name,
                        "speed_px_s": round(t.speed_px_s, 2),
                        "speed_cm_s": round(t.speed_px_s / px_per_cm, 2),
                    }
                    for t in tracks
                    if t.missed == 0
                ],
            }
        )

        if display:
            cv2.imshow("Conveyor Plant Monitor", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1

    elapsed = time.perf_counter() - t_start
    writer.release()
    if not use_sim:
        cap.release()
    if display:
        cv2.destroyAllWindows()

    summary = {
        "frames_processed": frame_idx,
        "processing_fps": round(frame_idx / max(1e-6, elapsed), 2),
        "final_passed_count": tracker.passed_count,
        "class_counts": tracker.class_counts,
        "frames": telemetry,
    }
    Path(output_log).write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time Factory Conveyor Monitor")
    parser.add_argument("--source", default="conveyor_feed.mp4", help="'sim', video path, or camera index")
    parser.add_argument("--weights", default="conveyor_best.pt", help="YOLO weights path")
    parser.add_argument("--output", default="conveyor_output.mp4", help="Annotated output video")
    parser.add_argument("--log", default="conveyor_telemetry.json", help="Telemetry JSON output")
    parser.add_argument("--display", action="store_true", help="Show live OpenCV window")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    args = parser.parse_args()

    res = run_monitor(
        source=args.source,
        weights=args.weights,
        output_video=args.output,
        output_log=args.log,
        display=args.display,
        conf=args.conf,
    )
    print(
        f"Processed {res['frames_processed']} frames @ {res['processing_fps']} FPS | "
        f"Total Passed: {res['final_passed_count']} | Classes: {res['class_counts']}"
    )
