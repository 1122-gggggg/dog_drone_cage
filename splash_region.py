#!/usr/bin/env python3
"""Where splashes can be in the robot-dog frames: near the white cage boxes of the 3D map.

The box positions are those the drone saw, the camera poses the dog's own, both from stream_viewer/
(build_viewer.py). Around every box stands an upright cylinder on the water; a pixel may show splash
if its view ray passes through one. Splash elsewhere is taken to be sun glare.

Usage (engine python): splash_region.py [--radius 2.5]
Writes <DATA>/splash/dog_region.npz for splash_detect.py --region.
"""
import argparse
import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from build_viewer import LENS_FILES, OUT, WATER_Z, frame_times
from paths import CALIB, DATA, DOG_VIDEO

SIZE = (160, 90)  # of the mask; splash_detect.py scales it to its frames
SPRAY_M = 0.6  # splashes reach this high above the water


def pixel_rays() -> np.ndarray:
    """(pixels, 3) view rays of the mask pixels in the camera frame."""
    lens = json.loads((CALIB / LENS_FILES["dog"]).read_text())
    u, v = np.meshgrid(np.arange(SIZE[0]) + 0.5, np.arange(SIZE[1]) + 0.5)
    pixels = np.column_stack([u.ravel(), v.ravel()]).reshape(-1, 1, 2) * lens["image_width"] / SIZE[0]
    flat = cv2.undistortPoints(pixels, np.array(lens["raw_lens"]["K"]), np.array(lens["raw_lens"]["distortion"]))[:, 0]
    return np.column_stack([flat, np.ones(len(flat))])


def through_cylinders(centre, rays, boxes, radius) -> np.ndarray:
    """Which rays from `centre` (ENU) pass through the cylinder of any box."""
    with np.errstate(divide="ignore"):
        low, high = (WATER_Z - centre[2]) / rays[:, 2], (WATER_Z + SPRAY_M - centre[2]) / rays[:, 2]
    enter, leave = np.maximum(np.minimum(low, high), 0), np.maximum(low, high)  # between the two heights
    a = np.sum(rays[:, :2] ** 2, axis=1)
    hit = np.zeros(len(rays), bool)
    for box in boxes:
        offset = centre[:2] - box
        b = rays[:, :2] @ offset
        disc = b**2 - a * (offset @ offset - radius**2)
        root = np.sqrt(np.maximum(disc, 0))
        hit |= (disc > 0) & (np.maximum(enter, (-b - root) / a) < np.minimum(leave, (-b + root) / a))
    return hit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--radius", type=float, default=2.5, help="metres around a box")
    args = parser.parse_args()
    boxes = np.array([box["centre"] for box in json.loads((OUT / "boxes.json").read_text())["map"]])
    rays = pixel_rays()
    poses = np.array(json.loads((OUT / "scene.json").read_text())["cameras"]["dog"]["poses"])
    masks = []
    for t in frame_times(DOG_VIDEO):
        pose = poses[np.argmin(np.abs(poses[:, 0] - t))]
        world = Rotation.from_quat(pose[4:8]).inv().apply(rays)
        masks.append(through_cylinders(pose[1:4], world, boxes, args.radius))
    masks = np.array(masks)
    out = DATA / "splash/dog_region.npz"
    np.savez_compressed(out, bits=np.packbits(masks, axis=1), size=SIZE)
    print(f"{len(boxes)} boxes, radius {args.radius} m: {masks.mean():.0%} of the pixels may show splash -> {out}")


if __name__ == "__main__":
    main()
