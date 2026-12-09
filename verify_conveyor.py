"""Quantitative & visual verification of the Conveyor Monitoring System."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from conveyor_monitor import run_monitor


def main() -> None:
    gt_data = json.loads(Path("conveyor_gt.json").read_text())
    gt_frames = gt_data["frames"]

    print("Running conveyor_monitor on conveyor_feed.mp4 ...")
    pred_summary = run_monitor(
        source="conveyor_feed.mp4",
        weights="conveyor_best.pt",
        output_video="conveyor_output.mp4",
        output_log="conveyor_telemetry.json",
        display=False,
    )
    pred_frames = pred_summary["frames"]
    n = min(len(gt_frames), len(pred_frames))

    belt_errs = []
    stop_speeds = []
    light_errs = []
    obj_speed_errs = []

    for i in range(n):
        gf = gt_frames[i]
        pf = pred_frames[i]
        t = gf["time_s"]
        err = abs(pf["belt_speed_px_s"] - gf["belt_speed_px_s"])
        belt_errs.append(err)
        if 12.3 <= t <= 14.3:
            stop_speeds.append(pf["belt_speed_px_s"])
        if 16.5 <= t <= 22.0:
            light_errs.append(err)

        # Compare active object speeds when belt is moving
        if gf["belt_speed_px_s"] > 20.0 and pf["objects"]:
            for po in pf["objects"]:
                if po["speed_px_s"] > 0:
                    obj_speed_errs.append(abs(po["speed_px_s"] - gf["belt_speed_px_s"]))

    gt_total = gt_frames[n - 1]["passed_count"]
    pred_total = pred_summary["final_passed_count"]

    print("\n=== CONVEYOR SYSTEM BENCHMARK ===")
    print(f"Processing speed      : {pred_summary['processing_fps']} FPS")
    print(f"Passed count (Pred/GT): {pred_total} / {gt_total}")
    print(f"Class breakdown       : {pred_summary['class_counts']}")
    print(f"Belt speed MAE (all)  : {np.mean(belt_errs):.2f} px/s ({np.mean(belt_errs)/4.0:.2f} cm/s)")
    print(f"Belt speed @ STOP     : mean={np.mean(stop_speeds):.2f} px/s, max={np.max(stop_speeds):.2f} px/s")
    print(f"Belt speed MAE (light): {np.mean(light_errs):.2f} px/s ({np.mean(light_errs)/4.0:.2f} cm/s)")
    if obj_speed_errs:
        print(f"Object speed MAE      : {np.mean(obj_speed_errs):.2f} px/s ({np.mean(obj_speed_errs)/4.0:.2f} cm/s)")

    # Save 3 annotated snapshots for visual inspection
    cap = cv2.VideoCapture("conveyor_output.mp4")
    for idx, name in [(205, "out_touching.jpg"), (400, "out_stopped.jpg"), (570, "out_lighting.jpg")]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            cv2.imwrite(name, frame)
    cap.release()
    print("Saved snapshots: out_touching.jpg, out_stopped.jpg, out_lighting.jpg")


if __name__ == "__main__":
    main()
