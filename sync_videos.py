#!/usr/bin/env python3
"""Measure when the dog video started on the drone video's timeline, from the drone itself.

The drone flies through the dog camera's view. Both cameras are localized in the same map, so
for any assumed start time the drone's pixel in each dog frame is predicted; the start time is
the one that puts the predictions on the dark specks actually seen against the sky.
Needs stream_viewer/scene.json (poses of both cameras). Usage (engine python): sync_videos.py
"""
import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import stream_viewer as viewer
from paths import CALIB, DOG_VIDEO

GUESS_S = viewer.DOG_START_S
SEARCH_S = 15.0
HIT_PX = 30.0


def specks(gray: np.ndarray) -> np.ndarray:
    """(n, 2) centres of small dark blobs on bright sky."""
    contrast = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    mask = ((contrast > 30) & (background > 150)).astype(np.uint8)
    _, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    small = (stats[:, 4] >= 4) & (stats[:, 4] <= 500) & (stats[:, 2] <= 45) & (stats[:, 3] <= 30)
    return centres[small]


def main() -> None:
    scene = json.loads((viewer.OUT / "scene.json").read_text())
    lens = json.loads((CALIB / "go2_camera.json").read_text())["raw_lens"]
    K, distortion = np.array(lens["K"]), np.array(lens["distortion"])
    drone = np.array(scene["cameras"]["drone"]["poses"])
    dog = np.array(scene["cameras"]["dog"]["poses"])
    rotation = Rotation.from_quat(dog[:, 4:8]).as_matrix()

    def predict(start):
        """pixel of the drone in every dog pose (nan when unknown or out of view)."""
        wall = dog[:, 0] + start
        position = np.stack([np.interp(wall, drone[:, 0], drone[:, k], left=np.nan, right=np.nan)
                             for k in (1, 2, 3)], 1)
        camera = np.einsum("nij,nj->ni", rotation, position - dog[:, 1:4])
        uv = camera @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        seen = (camera[:, 2] > 0) & np.all((uv > 0) & (uv < [1280, 720]), axis=1)
        return np.where(seen[:, None], uv, np.nan)

    starts = np.arange(GUESS_S - SEARCH_S, GUESS_S + SEARCH_S + 0.05, 0.1)
    predictions = np.stack([predict(s) for s in starts])
    candidates = np.flatnonzero(np.isfinite(predictions[..., 0]).any(0))[::3]

    times = viewer.frame_times(DOG_VIDEO)
    wanted = {int(np.argmin(np.abs(times - dog[i, 0]))): i for i in candidates}
    found = {}
    capture = cv2.VideoCapture(str(DOG_VIDEO))
    for frame in range(max(wanted) + 1):
        ok, image = capture.read()
        if not ok:
            break
        if frame in wanted:
            gray = cv2.cvtColor(cv2.undistort(image, K, distortion), cv2.COLOR_BGR2GRAY)
            points = specks(gray)
            if len(points):
                found[wanted[frame]] = points

    def errors(k):
        return np.array([np.min(np.linalg.norm(points - predictions[k, i], axis=1))
                         for i, points in found.items() if np.isfinite(predictions[k, i, 0])])

    # truncated cost per examined frame: frames that stop predicting the drone do not help
    gain = np.array([np.sum(np.maximum(0, 1 - (errors(k) / HIT_PX) ** 2)) for k in range(len(starts))])
    best = int(np.argmax(gain))
    error = errors(best)
    hits = error < HIT_PX
    print(f"examined {len(found)} dog frames with specks")
    for label, k in (("assumed", int(np.argmin(np.abs(starts - GUESS_S)))), ("best", best)):
        e = errors(k)
        print(f"{label}: dog starts {starts[k]:.1f} s after the drone, {np.sum(e < HIT_PX)} frames within "
              f"{HIT_PX:.0f} px, their median {np.median(e[e < HIT_PX]) if np.any(e < HIT_PX) else float('nan'):.1f} px")
    others = gain[np.abs(starts - starts[best]) > 2]
    print(f"score {gain[best]:.1f}; best score more than 2 s away {others.max():.1f}; "
          f"{hits.sum()} matching frames")


if __name__ == "__main__":
    main()
