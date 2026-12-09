"""Realistic factory CCTV conveyor belt simulator.

Generates a synthetic-yet-authentic video feed (and live frame generator) using
real conveyor belt texture and real recycling objects from ``dataset_recycle``.
Simulates factory edge cases:
- Objects touching / clustered with uneven spacing
- Belt slowing down, stopping completely (0 px/s), and restarting
- Changing illumination (flickering overhead lights, dimming, passing shadows)
"""

from __future__ import annotations

import glob
import json
import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generator, Iterable

import cv2
import numpy as np

CLASS_NAMES = ("cardboard", "glass", "metal", "paper", "plastic")

# Calibration constant for the simulated 480x640 CCTV view:
# Belt inner width is ~380 px representing ~0.95 m -> 400 px/m (4.0 px/cm).
DEFAULT_PX_PER_CM = 4.0


@dataclass
class SimObject:
    """An object riding on the simulated conveyor belt."""

    obj_id: int
    class_id: int
    class_name: str
    crop_bgr: np.ndarray
    alpha: np.ndarray  # float32 [0, 1], shape (H, W, 1)
    x: float  # center x in pixels
    y: float  # center y in pixels
    w: int
    h: int
    counted_gt: bool = False


@dataclass
class BeltSchedule:
    """Piecewise speed & lighting profile over simulation time (seconds)."""

    @staticmethod
    def belt_speed_px_s(t: float) -> float:
        """Return true belt speed in pixels/second at time t."""
        if t < 5.0:
            return 120.0
        if t < 10.0:
            # Steady while touching objects pass
            return 120.0
        if t < 12.0:
            # Smooth deceleration from 120 -> 0
            frac = (t - 10.0) / 2.0
            return 120.0 * 0.5 * (1.0 + math.cos(math.pi * frac))
        if t < 14.5:
            # Complete belt stop (2.5 seconds)
            return 0.0
        if t < 16.5:
            # Smooth acceleration from 0 -> 135
            frac = (t - 14.5) / 2.0
            return 135.0 * 0.5 * (1.0 - math.cos(math.pi * frac))
        if t < 22.0:
            # Lighting change phase at steady 135 px/s
            return 135.0
        # Final ramp up to fast speed 175 px/s
        if t < 23.5:
            frac = (t - 22.0) / 1.5
            return 135.0 + 40.0 * frac
        return 175.0

    @staticmethod
    def lighting_params(t: float) -> tuple[float, float, float]:
        """Return (gain, beta, shadow_strength) for time t."""
        if 16.5 <= t < 22.0:
            # Flicker + gradual dip + passing shadow
            flicker = 1.0 + 0.14 * math.sin(2.0 * math.pi * 3.5 * t)
            dip = -28.0 * math.sin(math.pi * (t - 16.5) / 5.5)
            shadow = 0.35 if (18.0 <= t <= 20.5) else 0.0
            return flicker, dip, shadow
        if t >= 22.0:
            # Mild ambient drift
            return 1.0 + 0.06 * math.sin(t * 2.0), 6.0 * math.cos(t), 0.0
        return 1.0, 0.0, 0.0


def _extract_belt_tile(dataset_dir: Path, width: int = 480, height: int = 640) -> np.ndarray:
    """Build a seamless, tileable conveyor belt background from dataset_recycle."""
    sample_path = dataset_dir / "cardboard" / "images" / "img_000107.jpg"
    if sample_path.exists():
        img = cv2.imread(str(sample_path))
        if img is not None and img.shape[0] >= 360 and img.shape[1] >= 480:
            # Top 320 rows of img_000107.jpg are bare conveyor belt + side rails
            strip = img[40:320, :480].copy()
            # Make vertically seamless by cross-fading flipped strip
            flipped = cv2.flip(strip, 0)
            tile = np.vstack([strip, flipped])
            tile = cv2.resize(tile, (width, height), interpolation=cv2.INTER_LINEAR)
            # Add subtle wear/seam markers so belt texture is crisp for tracking
            rng = np.random.default_rng(42)
            noise = rng.normal(0, 3.0, size=(height, width, 1)).astype(np.float32)
            tile = np.clip(tile.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            # Subtle horizontal belt seam every 320 px
            for sy in (160, 480):
                cv2.line(tile, (52, sy), (width - 42, sy), (52, 56, 58), 2)
            return tile

    # Procedural fallback if dataset image is missing
    tile = np.full((height, width, 3), (48, 52, 54), dtype=np.uint8)
    tile[:, :45] = (110, 110, 110)
    tile[:, width - 40 :] = (90, 95, 100)
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 5.0, size=(height, width, 1)).astype(np.float32)
    tile = np.clip(tile.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return tile


def _load_object_bank(
    dataset_dir: Path, max_per_class: int = 12, scale: float = 0.42
) -> dict[int, list[tuple[np.ndarray, np.ndarray]]]:
    """Load and segment object crops from dataset_recycle using YOLO labels."""
    bank: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {i: [] for i in range(len(CLASS_NAMES))}

    for cid, cname in enumerate(CLASS_NAMES):
        img_paths = sorted(glob.glob(str(dataset_dir / cname / "images" / "*.jpg")))
        for img_p in img_paths[:max_per_class]:
            lbl_p = Path(img_p).parent.parent / "labels" / (Path(img_p).stem + ".txt")
            if not lbl_p.exists():
                continue
            img = cv2.imread(img_p)
            if img is None:
                continue
            ih, iw = img.shape[:2]
            lines = [ln.strip() for ln in lbl_p.read_text().splitlines() if ln.strip()]
            if not lines:
                continue
            parts = lines[0].split()
            _, xc, yc, bw, bh = map(float, parts[:5])
            x1 = max(0, int((xc - bw / 2) * iw))
            y1 = max(0, int((yc - bh / 2) * ih))
            x2 = min(iw, int((xc + bw / 2) * iw))
            y2 = min(ih, int((yc + bh / 2) * ih))
            if x2 - x1 < 30 or y2 - y1 < 30:
                continue

            crop = img[y1:y2, x1:x2]
            new_w = max(36, int(crop.shape[1] * scale))
            new_h = max(36, int(crop.shape[0] * scale))
            # Keep objects reasonable size so multiple fit side-by-side & touching
            if max(new_w, new_h) > 165:
                ratio = 165.0 / max(new_w, new_h)
                new_w = max(36, int(new_w * ratio))
                new_h = max(36, int(new_h * ratio))
            crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

            # Soft foreground mask: objects differ from dark belt (~50,55,58)
            belt_ref = np.array([50.0, 55.0, 58.0], dtype=np.float32)
            diff = np.linalg.norm(crop.astype(np.float32) - belt_ref, axis=2)
            fg = np.clip((diff - 14.0) / 22.0, 0.0, 1.0)
            # Combine with elliptical inner core so transparent glass/plastic stays solid
            yy, xx = np.ogrid[:new_h, :new_w]
            cy, cx = new_h / 2.0, new_w / 2.0
            ell = ((xx - cx) / (new_w * 0.48)) ** 2 + ((yy - cy) / (new_h * 0.48)) ** 2
            core = np.clip(1.0 - (ell - 0.55) / 0.45, 0.0, 1.0).astype(np.float32)
            alpha = np.maximum(fg, core * 0.85)
            # Feather outer 4 pixels cleanly to 0
            border = np.clip(1.0 - ell, 0.0, 1.0).astype(np.float32)
            alpha = cv2.GaussianBlur(alpha * (border > 0.02).astype(np.float32), (7, 7), 1.5)
            alpha = np.clip(alpha, 0.0, 1.0)[..., None].astype(np.float32)

            bank[cid].append((crop, alpha))
    return bank


def _composite_object(frame: np.ndarray, obj: SimObject) -> None:
    """Alpha-blend an object onto the conveyor frame in-place."""
    fh, fw = frame.shape[:2]
    x1 = int(round(obj.x - obj.w / 2.0))
    y1 = int(round(obj.y - obj.h / 2.0))
    x2 = x1 + obj.w
    y2 = y1 + obj.h

    if x2 <= 0 or y2 <= 0 or x1 >= fw or y1 >= fh:
        return

    cx1 = max(0, -x1)
    cy1 = max(0, -y1)
    cx2 = obj.w - max(0, x2 - fw)
    cy2 = obj.h - max(0, y2 - fh)

    fx1, fy1 = max(0, x1), max(0, y1)
    fx2, fy2 = min(fw, x2), min(fh, y2)

    roi = frame[fy1:fy2, fx1:fx2].astype(np.float32)
    crop = obj.crop_bgr[cy1:cy2, cx1:cx2].astype(np.float32)
    alpha = obj.alpha[cy1:cy2, cx1:cx2]
    blended = crop * alpha + roi * (1.0 - alpha)
    frame[fy1:fy2, fx1:fx2] = np.clip(blended, 0, 255).astype(np.uint8)


class ConveyorSimulator:
    """Generates frames of a realistic factory conveyor belt with ground truth."""

    def __init__(
        self,
        dataset_dir: str | Path = "dataset_recycle",
        width: int = 480,
        height: int = 640,
        fps: float = 30.0,
        counting_line_y: int = 380,
        seed: int = 2026,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.width = width
        self.height = height
        self.fps = fps
        self.counting_line_y = counting_line_y
        self.rng = random.Random(seed)

        self.belt_tile = _extract_belt_tile(self.dataset_dir, width, height)
        self.bank = _load_object_bank(self.dataset_dir)
        self.belt_offset_y = 0.0
        self.time_s = 0.0
        self.next_obj_id = 1
        self.passed_count_gt = 0
        self.active_objects: list[SimObject] = []

        # Pre-planned spawn schedule: (spawn_time_s, [(class_id, x_center, y_offset)])
        self._spawn_events = self._build_spawn_events()
        self._spawn_idx = 0

    def _build_spawn_events(self) -> list[tuple[float, list[tuple[int, float, float]]]]:
        """Create a deterministic mix of spaced, touching, and clustered items."""
        events: list[tuple[float, list[tuple[int, float, float]]]] = [
            # Phase 1: Normal uneven spacing
            (0.3, [(4, 240.0, 0.0)]),
            (1.9, [(0, 190.0, 0.0)]),
            (3.4, [(2, 295.0, 0.0)]),
            # Phase 2: Touching pairs & clustered items (5s - 10s)
            (5.1, [(1, 185.0, 0.0), (4, 285.0, 12.0)]),  # side-by-side touching
            (6.8, [(0, 240.0, 0.0), (3, 248.0, -95.0)]),  # nose-to-tail touching
            (8.7, [(2, 165.0, 0.0), (1, 255.0, 5.0), (4, 330.0, -10.0)]),  # 3-item cluster
            # Phase 3: Object approaching counting line right as belt stops (10s - 16.5s)
            (10.2, [(0, 235.0, 0.0)]),
            (15.2, [(2, 275.0, 0.0)]),
            # Phase 4: Changing lighting & shadows (16.5s - 22s)
            (17.0, [(4, 200.0, 0.0), (1, 295.0, -15.0)]),
            (19.2, [(3, 235.0, 0.0)]),
            (21.0, [(0, 210.0, 0.0), (2, 290.0, 8.0)]),
            # Phase 5: Fast belt & mixed spacing (22s - 28s)
            (22.8, [(1, 245.0, 0.0)]),
            (24.2, [(4, 180.0, 0.0), (0, 285.0, -8.0)]),
            (25.8, [(2, 230.0, 0.0)]),
        ]
        return events

    def _spawn_item(self, cid: int, x: float, y_offset: float) -> None:
        choices = self.bank.get(cid, [])
        if not choices:
            return
        crop, alpha = self.rng.choice(choices)
        h, w = crop.shape[:2]
        obj = SimObject(
            obj_id=self.next_obj_id,
            class_id=cid,
            class_name=CLASS_NAMES[cid],
            crop_bgr=crop,
            alpha=alpha,
            x=float(np.clip(x, 60 + w / 2, self.width - 50 - w / 2)),
            y=-h / 2.0 + y_offset,
            w=w,
            h=h,
        )
        self.next_obj_id += 1
        self.active_objects.append(obj)

    def step(self) -> tuple[np.ndarray, dict]:
        """Advance simulation by 1/fps seconds and return (frame_bgr, ground_truth)."""
        dt = 1.0 / self.fps
        speed = BeltSchedule.belt_speed_px_s(self.time_s)
        dy = speed * dt
        self.belt_offset_y = (self.belt_offset_y + dy) % self.height

        # Spawn scheduled objects
        while self._spawn_idx < len(self._spawn_events) and self.time_s >= self._spawn_events[self._spawn_idx][0]:
            _, items = self._spawn_events[self._spawn_idx]
            for cid, x_pos, y_off in items:
                self._spawn_item(cid, x_pos, y_off)
            self._spawn_idx += 1

        # Roll belt background (keep side rails stationary for realism!)
        shift = int(round(self.belt_offset_y))
        frame = self.belt_tile.copy()
        belt_x1, belt_x2 = 46, self.width - 40
        frame[:, belt_x1:belt_x2] = np.roll(self.belt_tile[:, belt_x1:belt_x2], shift=shift, axis=0)

        # Move objects with belt & composite them
        remaining: list[SimObject] = []
        gt_objects = []
        for obj in self.active_objects:
            obj.y += dy
            if not obj.counted_gt and obj.y >= self.counting_line_y:
                obj.counted_gt = True
                self.passed_count_gt += 1
            if obj.y - obj.h / 2.0 < self.height + 20:
                _composite_object(frame, obj)
                remaining.append(obj)
                if 0 < obj.y < self.height:
                    gt_objects.append(
                        {
                            "id": obj.obj_id,
                            "class": obj.class_name,
                            "x": round(obj.x, 1),
                            "y": round(obj.y, 1),
                            "speed_px_s": round(speed, 2),
                        }
                    )
        self.active_objects = remaining

        # Apply lighting changes (gain, offset, passing shadow)
        gain, beta, shadow = BeltSchedule.lighting_params(self.time_s)
        if gain != 1.0 or beta != 0.0:
            frame = np.clip(frame.astype(np.float32) * gain + beta, 0, 255).astype(np.uint8)
        if shadow > 0.0:
            # Diagonal passing shadow band across the belt
            sy_center = int(((self.time_s - 18.0) / 2.5) * self.height)
            y1 = max(0, sy_center - 70)
            y2 = min(self.height, sy_center + 70)
            if y2 > y1:
                frame[y1:y2] = (frame[y1:y2].astype(np.float32) * (1.0 - shadow)).astype(np.uint8)

        gt = {
            "time_s": round(self.time_s, 3),
            "belt_speed_px_s": round(speed, 2),
            "belt_speed_cm_s": round(speed / DEFAULT_PX_PER_CM, 2),
            "passed_count": self.passed_count_gt,
            "objects": gt_objects,
        }
        self.time_s += dt
        return frame, gt

    def generate_video(
        self,
        output_video: str | Path = "conveyor_feed.mp4",
        output_gt: str | Path = "conveyor_gt.json",
        duration_s: float = 28.0,
    ) -> tuple[Path, Path]:
        """Render the full simulated CCTV feed to MP4 and save ground truth JSON."""
        out_vid = Path(output_video)
        out_gt = Path(output_gt)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_vid), fourcc, self.fps, (self.width, self.height))

        total_frames = int(round(duration_s * self.fps))
        gt_frames = []
        for _ in range(total_frames):
            frame, gt = self.step()
            writer.write(frame)
            gt_frames.append(gt)
        writer.release()

        out_gt.write_text(json.dumps({"fps": self.fps, "frames": gt_frames}, indent=2))
        return out_vid, out_gt


if __name__ == "__main__":
    sim = ConveyorSimulator()
    vid_path, gt_path = sim.generate_video()
    print(f"Generated {vid_path} and {gt_path} (total GT passed: {sim.passed_count_gt})")
