#!/usr/bin/env python3
"""Segment the white cage boxes in one video (YOLO26s-seg, class white_box).

Usage (splash environment, see splash/requirements.txt): segment.py VIDEO --out DIR
Writes <DIR>/frames.jsonl: per frame the outline (in 640x360 pixels) and confidence of every box found.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

MODEL = Path(__file__).resolve().parent / "model/whitebox-seg.pt"
SIZE = np.array([640, 360])
TRAINING_SIZE = 960


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=MODEL)
    parser.add_argument("--conf", type=float, default=0.5, help="lowest detection confidence to keep")
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    capture = cv2.VideoCapture(str(args.video))
    args.out.mkdir(parents=True, exist_ok=True)
    frames = found = 0
    with (args.out / "frames.jsonl").open("w") as output:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = model.predict(frame, imgsz=TRAINING_SIZE, conf=args.conf, verbose=False)[0]
            boxes = [] if result.masks is None else [
                (cv2.approxPolyDP((outline * SIZE).astype(np.float32), 1.0, True).round().astype(int).ravel().tolist(),
                 round(float(conf), 3))
                for outline, conf in zip(result.masks.xyn, result.boxes.conf) if len(outline) > 2]
            output.write(json.dumps({"frame": frames, "poly": [p for p, _ in boxes], "conf": [c for _, c in boxes]},
                                    separators=(",", ":")) + "\n")
            frames += 1
            found += len(boxes)
            if frames % 500 == 0:
                print(f"frame {frames}", flush=True)
    print(f"Processing complete: {frames} frames, {found} boxes -> {args.out}")


if __name__ == "__main__":
    main()
