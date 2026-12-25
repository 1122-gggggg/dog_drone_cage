#!/usr/bin/env python3
"""Localize the drone or the robot-dog video in the drone map with wulai-sfm-localization.

export-site (that camera as query camera) -> import (rebuilds the BoQ bank) -> the `direct`
two-rate localizer (BoQ + EDM + KLT), fed at the video's frame rate as in deployment.
Frames are undistorted with each camera's own lens model (dog: go2_driver, drone: ANAFI board).
Writes <DATA>/<camera>/frames.jsonl (poses in the map frame) and summary.json.

The dog cannot be matched from deck height against the high drone views, so `dog` is localized
in a map built from its own video; align_dog.py then places that map in the drone map.

Usage (engine python, after mapping): localize.py drone|dog
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from paths import CALIB, DATA, DOG_VIDEO, DRONE_VIDEO, EDM, WULAI

CAMERAS = {  # video, lens file (raw_lens = measured model at image_width x image_height), map run, site, label
    "drone": (DRONE_VIDEO, "drone_camera.json", "out/cage/run", "cage_drone", "drone map"),
    "dog": (DOG_VIDEO, "go2_camera.json", "out_dog/dog/run", "cage_dogmap", "dog map"),
}
for folder in ("控制介面程式", "控制介面程式/operator_interface", "定位演算法/deploy_code/sfm_direct_deploy",
               "定位演算法/deploy_code/sfm_direct_deploy/vendor", "定位演算法/deploy_code/sfm_glomap_deploy"):
    sys.path.insert(0, str(WULAI / folder))

from direct_localizer_adapter import DirectTrackerAdapter  # noqa: E402
from direct_map import DirectMapAssets  # noqa: E402
from direct_profile import load_direct_profile  # noqa: E402
from live_provider import LiveMapEDMProvider  # noqa: E402
from local_site_assets import LocalSitePackageProvider  # noqa: E402
from site_profile import load_site_profile  # noqa: E402


def installed_site(name: str) -> Path:
    """Export the finished map for one query camera and import it the way the UI does."""
    _, lens_file, map_run, site_id, label = CAMERAS[name]
    export = DATA / "site_export"
    if not (export / site_id).is_dir():
        command = [str(WULAI / "mapping/run.sh"), "export-site", str(DATA / map_run), "--out", str(export),
                   "--site-id", site_id, "--display-name", f"cage 11/05 ({label})"]
        if name == "dog":
            command += ["--query-intrinsics", str(CALIB / lens_file)]
        subprocess.run(command, check=True)
    imported = LocalSitePackageProvider(WULAI / "地圖檔/場域").import_folder(export / site_id)
    return imported.profile_path


def main() -> None:
    name = sys.argv[1]
    video, lens_file = CAMERAS[name][:2]
    site = load_site_profile(installed_site(name))
    profile_path = site.localizer_profile
    assets = DirectMapAssets.load(site.localization_bundle)
    profile = load_direct_profile(profile_path)
    lens = json.loads((CALIB / lens_file).read_text())
    query = json.loads(profile_path.read_text())["intrinsics"]
    query_K = np.array(query["K"])
    size = (int(query["image_width"]), int(query["image_height"]))
    print(f"query camera {size} K={np.round(query_K, 1).tolist()}", flush=True)

    provider = LiveMapEDMProvider(
        assets, profile, edm_repo=EDM, edm_checkpoint=EDM / "weights/edm_outdoor.ckpt",
        boq_weights=WULAI / "執行環境/models/boq/resnet50_16384.pth", cache_dir=DATA / name / "cache",
    )
    # the runtime only admits torch from its "audited" site-packages; this env borrows torch
    provider.audited_edm_site_packages = Path(torch.__file__).resolve().parents[1]
    localizer = DirectTrackerAdapter(assets, profile, provider)
    localizer.ensure_models()

    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    raw_K = np.array(lens["raw_lens"]["K"])
    raw_K[:2] *= width / lens["image_width"]
    maps = cv2.initUndistortRectifyMap(raw_K, np.array(lens["raw_lens"]["distortion"]), None, query_K, size,
                                       cv2.CV_16SC2)
    records, modes = [], Counter()
    start = time.monotonic()
    index = 0
    try:
        while True:
            delay = start + index / fps - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            ok, frame = capture.read()
            if not ok:
                break
            frame = cv2.remap(frame, *maps, cv2.INTER_LINEAR)
            pose = localizer.localize_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), time.monotonic())
            info = localizer.last_info
            record = {
                "frame": index, "t": index / fps, "status": info.get("direct_status"), "mode": info.get("mode"),
                "inliers": int(info.get("inliers", 0)), "map_inliers": int(info.get("map_inliers", 0)),
                "reloc_status": info.get("reloc_status"), "refs": list(info.get("refs") or ()),
                "center": None if pose is None else [pose.x, pose.y, pose.z],
                "R_cam_from_world": info.get("camera_axes_world") if pose is not None else None,
            }
            records.append(record)
            modes[record["mode"]] += 1
            if index % 500 == 0:
                print(f"frame {index} {record['mode']} inliers={record['inliers']}", flush=True)
            index += 1
    finally:
        localizer.close()

    out = DATA / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    summary = {
        "video": video.name, "frames": len(records), "fps": fps, "modes": dict(modes),
        "pose_fraction": sum(r["center"] is not None for r in records) / max(len(records), 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
