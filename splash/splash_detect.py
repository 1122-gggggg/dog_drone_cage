#!/usr/bin/env python3
"""Splash detection and feeding probability on one video (RF-DETR segmentation of net cage and splash).

Usage (splash environment, see splash/requirements.txt): splash_detect.py VIDEO --out DIR [--filter-glare]
Writes <DIR>/flow_info.csv (raw splash features), flow_prob.csv (their probabilities),
overlay.mp4 (640x360 preview) and frames.jsonl (per frame: feeding probability and splash
outline in 640x360 pixels, for the viewer).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from rfdetr import RFDETRSegPreview

from features import MODEL, load_tables, measure, probabilities, stocking_factor

SIZE = (640, 360)


def filter_glare(frame_bgr, splash_mask):
    """Exclude dense clusters of near-white glints at the 640x360 inference size."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    bright = cv2.inRange(hsv, (0, 0, 245), (179, 15, 255))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    area = stats[:, cv2.CC_STAT_AREA]
    # Ignore isolated pixels and large solid objects such as white floats.
    # Cap each glint's contribution at 15 pixels so a few large spots cannot dominate.
    weights = np.minimum(1.0, 15.0 / np.maximum(area, 1)).astype(np.float32)
    weights[(area < 2) | (area >= 260)] = 0
    weights[0] = 0
    glints = weights[labels] * splash_mask
    density = cv2.boxFilter(glints, cv2.CV_32F, (101, 101), normalize=False, borderType=cv2.BORDER_CONSTANT)
    dense = (glints > 0) & (density >= 185)
    if not dense.any():
        return splash_mask

    # The model includes the water between highlights in the same splash region.
    distance = cv2.distanceTransform((~dense).astype(np.uint8), cv2.DIST_L2, 5)
    return splash_mask & (distance > 34)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=MODEL / "checkpoint_best_total.pth")
    parser.add_argument("--start-frame", type=int, default=0, help="ignore splashes before this frame")
    parser.add_argument("--filter-glare", action="store_true", help="suppress dense sun glints")
    # pool information
    parser.add_argument("--box-size", type=float, default=7 * 7, help="net cage area, m^2")
    parser.add_argument("--fish-num", type=float, default=2500)
    parser.add_argument("--fish-size", type=float, default=0.4)
    args = parser.parse_args()
    stocking = stocking_factor(args.box_size, args.fish_num, args.fish_size)

    model = RFDETRSegPreview(pretrain_weights=str(args.checkpoint), device="cuda" if torch.cuda.is_available() else "cpu")
    model.optimize_for_inference(compile=False, dtype=torch.float32)

    attention_lut, bin_edges_tables, cdf_tables = load_tables()

    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    args.out.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(args.out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, SIZE)
    outlines = (args.out / "frames.jsonl").open("w")

    box_pixels, flow_pixels, intensity, densities, distances, num_splashes = [], [], [], [], [], []
    intensity_prob, density_prob, num_prob, cdf_arry = [], [], [], []
    glare_pixels_removed = []
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_resized = cv2.resize(frame, SIZE, interpolation=cv2.INTER_LINEAR)
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
        result = model.predict(frame_rgb, threshold=0.3)
        h, w = frame_resized.shape[:2]

        # class 0: net cage, class 1: splash
        idx_0 = result.class_id == 0
        box_mask = np.any(result.mask[idx_0], axis=0) if np.any(idx_0) else np.zeros((h, w), dtype=bool)
        idx_1 = result.class_id == 1

        splash_mask = np.zeros((h, w), dtype=bool)
        if np.any(idx_1) and frame_count >= args.start_frame:
            splash_mask = np.any(result.mask[idx_1], axis=0)
        if args.filter_glare:
            raw_pixels = int(splash_mask.sum())
            if raw_pixels:
                splash_mask = filter_glare(frame_resized, splash_mask)
            glare_pixels_removed.append(raw_pixels - int(splash_mask.sum()))
        box_nor = 0.0
        features = (0, 0, 0, 0, 0, 0)  # box pixels, flow ratio, intensity, density, distance, count
        if splash_mask.any() and box_mask.any():
            box_nor = args.box_size / np.sum(box_mask)
            flow, density, p, pixels, num_splash, dis = measure(splash_mask, gray, np.sum(box_mask), attention_lut,
                                                               args.box_size, stocking)
            features = (pixels, flow, p, density, dis, num_splash)
        else:
            splash_mask = np.zeros((h, w), dtype=bool)
        for values, value in zip((box_pixels, flow_pixels, intensity, densities, distances, num_splashes), features):
            values.append(value)

        of_intensity, of_density, of_num, feeding = probabilities(
            (flow_pixels[-1], densities[-1], intensity[-1], box_pixels[-1], num_splashes[-1], distances[-1]),
            bin_edges_tables, cdf_tables)
        intensity_prob.append(of_intensity)
        density_prob.append(of_density)
        num_prob.append(of_num)
        cdf_arry.append(feeding)

        overlay = np.zeros_like(frame_resized)
        polygons = []
        if splash_mask.any():
            score = float(cdf_arry[-1] / 2)
            overlay[splash_mask] = [int((1 - score) * 255), 0, int(score * 255)]
            contours, _ = cv2.findContours(splash_mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            polygons = [cv2.approxPolyDP(c, 1.0, True).reshape(-1).tolist() for c in contours]
        outlines.write(json.dumps({"frame": frame_count, "prob": round(float(cdf_arry[-1]), 4), "poly": polygons},
                                  separators=(",", ":")) + "\n")

        frame_overlay = cv2.addWeighted(frame_resized, 1.0, overlay, 0.5, 0)
        cv2.putText(frame_overlay, f"Frame: {frame_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(frame_overlay, f"Pixel m^2: {box_nor:.5f}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(frame_overlay, f"feeding prob: {cdf_arry[-1]:.4f}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        out.write(frame_overlay)
        frame_count += 1
        if frame_count % 500 == 0:
            print(f"frame {frame_count}", flush=True)

    cap.release()
    out.release()
    outlines.close()

    info = pd.DataFrame({
        "flow_pixels_ratio": flow_pixels,
        "splash_density": densities,
        "splash_intensity": intensity,
        "box_pixels": box_pixels,
        "num_splashes": num_splashes,
        "mask_distance": distances,
    })
    if args.filter_glare:
        info["glare_pixels_removed"] = glare_pixels_removed
    info.to_csv(args.out / "flow_info.csv", index=False)
    pd.DataFrame({
        "splash_intensity": intensity_prob,
        "splash_density": density_prob,
        "num_splashes": num_prob,
        "feed_prob": cdf_arry,
    }).to_csv(args.out / "flow_prob.csv", index=False)
    print(f"Processing complete: {frame_count} frames -> {args.out}")


if __name__ == "__main__":
    main()
