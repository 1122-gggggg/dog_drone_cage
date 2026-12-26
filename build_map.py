#!/usr/bin/env python3
"""Build the drone or the robot-dog map, with DMap (arXiv 2612.35478) for the camera poses.

The mapping engine (wulai-sfm-localization) extracts the keyframes; DMap (VGGT-Omega) solves
their poses with the camera's fixed intrinsics, in the place of the engine's GlueMap stage; the
engine then finds that model complete and continues: EDM retriangulation, MegaLoc bank and, for
the drone, the dense cloud. Writes <DATA>/out/cage (drone) or <DATA>/out_dog/dog (dog).

Usage (engine python): build_map.py drone|dog --dmap <dmap venv>/bin/dmap --weights <dir>

--like MODEL gives the map the same overall size as an earlier map of the same video, so that
the localizer's thresholds in map units (max_jump_u) mean the same distance.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pycolmap

from paths import CALIB, DATA, DOG_VIDEO, DRONE_VIDEO, WULAI

sys.path.insert(0, str(WULAI / "mapping/pipeline/src"))
from sfm_diagnosis.site_pipeline.intrinsics import calibration_matrix_for_resolution  # noqa: E402

CAMERAS = {  # video, lens file, output folder, run name, extra engine options
    "drone": (DRONE_VIDEO, "drone_camera.json", "out", "cage", ["--dense"]),
    "dog": (DOG_VIDEO, "go2_camera.json", "out_dog", "dog", []),
}


def map_scale(model) -> float:
    """The size measure export-site stores in the localizer profile."""
    centres = np.array([im.projection_center() for im in model.images.values() if im.has_pose])
    return float(2.0 * np.percentile(np.linalg.norm(centres - np.median(centres, axis=0), axis=1), 95))


def dmap_model(run: Path, dmap: str, weights: Path, like: Path | None) -> None:
    """Solve the run's keyframes with DMap and write the model where the engine expects its poses."""
    images = run / "artifacts/keyframes/images"
    keyframes = {row["output_name"]: row for row in map(
        json.loads, (run / "artifacts/keyframes/keyframes.jsonl").read_text().splitlines())}
    height, width = cv2.imread(str(images / next(iter(keyframes)))).shape[:2]
    K = calibration_matrix_for_resolution(json.loads((run / "inputs/intrinsics.json").read_text()),
                                          target_size=(width, height))

    work = run / "artifacts/mapping/dmap"
    if not (work / "sparse/0/images.bin").is_file():
        cameras = run / "inputs/dmap_cameras.txt"
        cameras.write_text(f"1 PINHOLE {width} {height} {K[0, 0]} {K[1, 1]} {K[0, 2]} {K[1, 2]}\n")
        subprocess.run([dmap, "reconstruct", str(images), "--out", str(work), "--weights", str(weights.resolve()),
                        "--model", "vggt-omega", "--intrinsics", str(cameras), "--sequential"], check=True)

    model = pycolmap.Reconstruction(str(work / "sparse/0"))
    registered = {im.name for im in model.images.values() if im.has_pose}
    unknown = registered - keyframes.keys()
    assert not unknown, f"DMap images that are not keyframes: {sorted(unknown)[:3]}"
    missing = sorted(keyframes.keys() - registered)

    # the engine keeps POSE_ONLY keyframes (hover, pure rotation) out of the points
    for image in list(model.images.values()):
        if keyframes[image.name]["mapping_mode"] != "POSE_ONLY":
            continue
        for index, point in enumerate(image.points2D):
            # deleting can drop a whole two-view point, so look the observation up again
            if point.has_point3D() and model.images[image.image_id].points2D[index].has_point3D():
                model.delete_observation(image.image_id, index)

    factor = 1.0
    if like:
        factor = map_scale(pycolmap.Reconstruction(str(like))) / map_scale(model)
        model.transform(pycolmap.Sim3d(factor, pycolmap.Rotation3d(), np.zeros(3)))

    output = run / "artifacts/mapping/direct/model"
    output.mkdir(parents=True, exist_ok=True)
    model.write(str(output))
    print(f"DMap: {len(registered)} of {len(keyframes)} keyframes registered, {len(model.points3D)} points, "
          f"rescaled by {factor:.4f} -> {output}", flush=True)
    if missing:
        print("not registered: " + ", ".join(missing))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("camera", choices=CAMERAS)
    parser.add_argument("--dmap", default="dmap", help="the dmap command")
    parser.add_argument("--weights", type=Path, required=True, help="DMap weights folder")
    parser.add_argument("--like", type=Path, help="COLMAP model whose overall size to copy")
    args = parser.parse_args()
    video, lens_file, folder, name, options = CAMERAS[args.camera]

    videos = DATA / "mapping_videos" / args.camera  # the engine maps every video of a folder
    videos.mkdir(parents=True, exist_ok=True)
    link = videos / video.name
    if not link.exists():
        link.symlink_to(video.resolve(strict=True))
    engine = [str(WULAI / "mapping/run.sh"), str(videos), "--intrinsics", str(CALIB / lens_file),
              "--out", str(DATA / folder), "--name", name, "--no-pack", *options]
    run = DATA / folder / name / "run"
    if not (run / "products/FINAL_RECEIPT.json").is_file():
        subprocess.run([*engine, "--dry-run"], check=True)  # keyframes only
        dmap_model(run, args.dmap, args.weights, args.like)
    subprocess.run(engine, check=True)


if __name__ == "__main__":
    main()
