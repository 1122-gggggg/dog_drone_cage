#!/usr/bin/env python3
"""Build the data stream_viewer.py plays: cloud, camera poses on one clock, web-ready videos, splash.

Map: DMap camera poses + the engine's EDM points and MVSFormer++ dense cloud of P2560256
(build_map.py). Camera poses: the engine's `direct` localizer (localize.py); the dog is localized in
a map of its own video and moved into the drone map with align_dog.py. The drone map is put in
East/North/Up metres with the drone GPS track, Z = 0 on the water. White cage boxes:
cage_seg/segment.py results in <DATA>/boxes/<camera>; the drone's give every physical box its place
and number on the map, and each camera's detections are matched to those numbers. Splash:
splash/splash_detect.py results in <DATA>/splash/<camera>, analysed (pens.py) only inside the two net
pens marked in calib/pens.json (before marking: the two nearest the dog), with the feeding advice of
feeding.py.

Usage (engine python): build_viewer.py   (writes stream_viewer/)
"""
import gzip
import json
import struct
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

import feeding
import pens
from paths import CALIB, DATA, DOG_MODEL, DOG_VIDEO, DRONE_MODEL, DRONE_VIDEO, ROOT

OUT = ROOT / "stream_viewer"
# Water surface under the levelled map, whose Z = 0 is about the float tops: the height at which
# the splashes seen by the drone and by the dog agree best (and roughly one float below the tops).
WATER_Z = -0.3
SPLASH_RANGE_M = 25.0  # rays that graze the water farther out than this are too uncertain to place
# Middle height of a white box: drone detections cast to it land closest to the white boxes of the
# dense cloud (median 0.26 m).
BOX_Z = 0.0
BOX_GATE_PX = 40  # of 640x360: how far a detection may be from where its map box projects
LENS_FILES = {"drone": "drone_camera.json", "dog": "go2_camera.json"}
WEB_CLOUD_M = 0.01  # coordinate step of the clouds the browser loads
DENSE_PLY = DATA / "out/cage/run/products/map/dense/dense.ply"
# The drone file is stamped at the start (14:42:59). The dog video's start on that timeline is
# measured by sync_videos.py from the drone flying through the dog's view (its file stamp,
# taken when recording stopped, suggests 56 s).
DRONE_CLOCK = "14:42:59"
DOG_START_S = 54.3
VOXEL_M = 0.025


def gps_track() -> np.ndarray:
    """(n, 3) latitude, longitude, altitude per drone video frame (Parrot metadata stream)."""
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(DRONE_VIDEO), "-map", "0:1", "-c", "copy",
                                   "-f", "data", "-"])
    record = np.frombuffer(raw, np.dtype([("id", ">u2"), ("len", ">u2"), ("ground", ">i4"), ("lat", ">i4"),
                                          ("lon", ">i4"), ("alt", ">i4"), ("rest", "V96")]))
    assert np.all(record["id"] == 0x5033), "unexpected Parrot metadata version"
    return np.stack([record["lat"] / 2**22, record["lon"] / 2**22, (record["alt"] >> 8) / 256], 1)


def umeyama(source, target):
    ms, mt = source.mean(0), target.mean(0)
    a, b = source - ms, target - mt
    u, d, vt = np.linalg.svd(b.T @ a / len(source))
    sign = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    R = u @ np.diag(sign) @ vt
    scale = (d * sign).sum() / a.var(0).sum()
    return scale, R, mt - scale * R @ ms


def dense_cloud():
    """Memory-mapped dense.ply records (double xyz, uchar rgb) in map units."""
    with open(DENSE_PLY, "rb") as handle:
        head = handle.read(1024)
    start = head.index(b"end_header\n") + len(b"end_header\n")
    return np.memmap(DENSE_PLY, np.dtype([("p", "<f8", 3), ("c", "u1", 3)]), "r", offset=start)


def align_map(model, cloud):
    """scale, R, t taking map coordinates to ENU metres with the water at Z = 0."""
    track = gps_track()
    lat0, lon0 = track[:, :2].mean(0)
    enu = np.stack([(track[:, 1] - lon0) * 111320 * np.cos(np.radians(lat0)),
                    (track[:, 0] - lat0) * 110750, track[:, 2]], 1)
    images = [im for im in model.images.values() if im.has_pose]
    C = np.array([im.projection_center() for im in images])
    G = enu[[int(Path(im.name).stem.split("_")[1]) for im in images]]
    keep = np.ones(len(C), bool)
    for _ in range(5):
        scale, R, t = umeyama(C[keep], G[keep])
        residual = np.linalg.norm(scale * C @ R.T + t - G, axis=1)
        keep = residual < max(2.5 * np.median(residual), 1.0)
    print(f"GPS alignment: {scale:.3f} m/unit, median residual {np.median(residual):.2f} m")

    # level on the water: the dominant near-horizontal plane of the dense cloud
    sample = scale * np.asarray(cloud["p"][::400]) @ R.T + t
    centre = np.median(scale * C @ R.T + t, 0)
    sample = sample[np.linalg.norm(sample[:, :2] - centre[:2], axis=1) < 25]
    rng = np.random.default_rng(0)
    best = None
    for _ in range(2000):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n) + 1e-12
        if abs(n[2]) < 0.9:
            continue
        inliers = np.abs((sample - a) @ n) < 0.12
        if best is None or inliers.sum() > best.sum():
            best = inliers
    origin = sample[best].mean(0)
    normal = np.linalg.svd(sample[best] - origin, full_matrices=False)[2][2]
    normal *= np.sign(normal[2])
    axis = np.cross(normal, [0, 0, 1.0])
    level = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.arccos(np.clip(normal[2], -1, 1))).as_matrix()
    shift = np.array([origin[0], origin[1], 0]) - level @ origin
    print(f"water plane: {best.mean():.0%} of the near cloud, tilt vs GPS up "
          f"{np.degrees(np.arccos(normal[2])):.2f} deg")
    return scale, level @ R, level @ t + shift


def write_cloud(cloud, scale, R, t, centre) -> int:
    """Crop to the site, keep one point per voxel, store as float PLY."""
    points, colours = [], []
    for start in range(0, len(cloud), 2_000_000):
        chunk = cloud[start:start + 2_000_000]
        P = (scale * chunk["p"] @ R.T + t).astype(np.float32)
        keep = (np.hypot(P[:, 0] - centre[0], P[:, 1] - centre[1]) < 60) & (P[:, 2] > -0.5) & (P[:, 2] < 6)
        P, C = P[keep], chunk["c"][keep]
        _, first = np.unique(np.floor(P / VOXEL_M).astype(np.int32), axis=0, return_index=True)
        points.append(P[first])
        colours.append(C[first])
    P, C = np.concatenate(points), np.concatenate(colours)
    _, first = np.unique(np.floor(P / VOXEL_M).astype(np.int32), axis=0, return_index=True)
    return write_ply(OUT / "cloud.ply", P[first], C[first])


def write_ply(path: Path, points, colours) -> int:
    data = np.zeros(len(points), [("p", "<f4", 3), ("c", "u1", 3)])
    data["p"], data["c"] = points, colours
    with open(path, "wb") as handle:
        handle.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(data)}\nproperty float x\n"
                     "property float y\nproperty float z\nproperty uchar red\nproperty uchar green\n"
                     "property uchar blue\nend_header\n".encode())
        data.tofile(handle)
    return len(data)


def write_dog_cloud(scale, R, t) -> int:
    """The dog video's own map points, moved into ENU, in one colour, for checking the alignment."""
    model = pycolmap.Reconstruction(str(DOG_MODEL))
    P = scale * np.array([p.xyz for p in model.points3D.values() if p.track.length() >= 3]) @ R.T + t
    centres = np.array([im.projection_center() for im in model.images.values() if im.has_pose])
    centre = np.median(scale * centres @ R.T + t, 0)
    # monocular depth is meaningless on the far water and shore
    P = P[(np.linalg.norm(P[:, :2] - centre[:2], axis=1) < 10) & (P[:, 2] > -0.5) & (P[:, 2] < 2.5)]
    return write_ply(OUT / "dog_cloud.ply", P, (255, 40, 230))


def frame_times(video: Path) -> np.ndarray:
    """Presentation time of every frame (the Android recording has a variable frame rate)."""
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "packet=pts_time", "-of", "csv=p=0", str(video)], text=True)
    times = np.sort(np.array([float(line.strip(",")) for line in out.split() if line.strip(",") != "N/A"]))
    return times - times[0]


def walk_track(poses: list) -> list:
    """Steady the deck camera's per-frame poses and add [gait metres, speed m/s] to each row."""
    rows = np.array(poses)
    time, centre, quat = rows[:, 0], rows[:, 1:4].copy(), rows[:, 4:8].copy()
    motion = np.zeros((len(rows), 2))
    gait_total = 0.0
    starts = np.r_[0, np.flatnonzero(np.diff(time) > 1.0) + 1, len(rows)]  # never filter across a dropout
    for a, b in zip(starts[:-1], starts[1:]):
        if b - a < 3:
            continue
        centre[a:b] = gaussian_filter1d(median_filter(centre[a:b], size=(9, 1), mode="nearest"), 3, axis=0,
                                        mode="nearest")
        flips = np.cumprod(np.r_[1, np.where(np.sum(quat[a + 1:b] * quat[a:b - 1], 1) < 0, -1, 1)])
        q = gaussian_filter1d(quat[a:b] * flips[:, None], 3, axis=0, mode="nearest")
        quat[a:b] = q / np.linalg.norm(q, axis=1, keepdims=True)
        forward = Rotation.from_quat(quat[a:b]).as_matrix()[:, 2]  # camera axis in ENU
        heading = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
        dt = np.maximum(np.gradient(time[a:b]), 1e-3)
        speed = gaussian_filter1d(np.linalg.norm(np.gradient(centre[a:b, :2], axis=0), axis=1) / dt, 5)
        turn = gaussian_filter1d(np.abs(np.gradient(heading)) / dt, 5)
        # dead bands keep the legs still while it only sways with the boat
        stepping = np.where(speed > 0.06, speed, 0.0) + np.where(turn > 0.25, 0.25 * turn, 0.0)
        motion[a:b, 0] = gait_total + np.cumsum(stepping * dt)
        motion[a:b, 1] = stepping
        gait_total = motion[b - 1, 0]
    return np.round(np.column_stack([time, centre, quat, motion]), 5).tolist()


def camera_track(name: str, site_id: str, video: Path, scale, R, t) -> dict:
    """Localizer poses in ENU: rows [time in own video, centre, quaternion of cam-from-ENU]."""
    times = frame_times(video)
    poses = []
    for line in (DATA / name / "frames.jsonl").read_text().splitlines():
        record = json.loads(line)
        # relocalization seed frames report a centre but no attitude
        if record["R_cam_from_world"] is None or record["frame"] >= len(times):
            continue
        centre = scale * R @ record["center"] + t
        rotation = np.array(record["R_cam_from_world"]) @ R.T
        poses.append([round(float(times[record["frame"]]), 3), *np.round(centre, 3).tolist(),
                      *np.round(Rotation.from_matrix(rotation).as_quat(), 5).tolist()])
    summary = json.loads((DATA / name / "summary.json").read_text())
    K = json.loads((DATA / "site_export" / site_id / "localization/direct_localizer_profile.json")
                   .read_text())["intrinsics"]
    print(f"{name}: {len(poses)} of {summary['frames']} frames localized, modes {summary['modes']}")
    return {"poses": poses, "tan": [K["image_width"] / 2 / K["K"][0][0], K["image_height"] / 2 / K["K"][1][1]],
            "frames": summary["frames"], "duration": round(float(times[-1]), 2)}


def cast_outlines(name: str, times: np.ndarray, outlines: list, poses: list, height: float) -> list:
    """Each frame's image outlines cast from its camera pose to a height over the water, as
    east/north rings; outlines that reach the horizon or lie too far to be placed are left out."""
    lens = json.loads((CALIB / LENS_FILES[name]).read_text())
    K, distortion = np.array(lens["raw_lens"]["K"]), np.array(lens["raw_lens"]["distortion"])
    pose = np.array([row[:8] for row in poses])
    rotations = Rotation.from_quat(pose[:, 4:8]).inv()  # ENU from camera
    cast = []
    for t, frame in zip(times, outlines):
        i = min(int(np.searchsorted(pose[:, 0], t)), len(pose) - 1)
        if i and t - pose[i - 1, 0] < pose[i, 0] - t:
            i -= 1
        rings = []
        if abs(pose[i, 0] - t) <= 0.5:
            centre, rotation = pose[i, 1:4], rotations[i]
            for outline in frame:
                if len(outline) < 6:
                    continue
                # outline pixels are of the 640x360 frame; the lens model is at its own image width
                pixels = np.array(outline, float).reshape(-1, 1, 2) * lens["image_width"] / 640
                flat = cv2.undistortPoints(pixels, K, distortion)[:, 0]
                rays = rotation.apply(np.column_stack([flat, np.ones(len(flat))]))
                if np.any(rays[:, 2] > -1e-3):
                    continue
                points = centre[:2] + (height - centre[2]) / rays[:, 2:] * rays[:, :2]
                if np.all(np.linalg.norm(points - centre[:2], axis=1) < SPLASH_RANGE_M):
                    rings.append(np.round(points, 2).ravel().tolist())
        cast.append(rings)
    return cast


def box_detections(name: str, video: Path) -> tuple:
    """Frame times of one video and the outlines of the white boxes detected in each frame."""
    times = frame_times(video)
    rows = [json.loads(line) for line in (DATA / "boxes" / name / "frames.jsonl").read_text().splitlines()]
    rows = rows[:len(times)]
    return times[:len(rows)], [r["poly"] for r in rows]


def map_boxes(cast: list) -> list:
    """The white boxes of the site, one per physical box, from where the drone's detections fall on
    the map: centre and footprint, numbered from 1 north to south, then west to east."""
    rings = [np.reshape(r, (-1, 2)) for frame in cast for r in frame]
    centres = np.array([r.mean(0) for r in rings])
    cells, cell_of, count = np.unique(np.round(centres / 0.4).astype(int), axis=0, return_inverse=True,
                                      return_counts=True)
    often = np.array([centres[cell_of == i].mean(0) for i in range(len(cells)) if count[i] > 40])
    box_of = fcluster(linkage(often, "single"), 0.7, criterion="distance")
    marks = np.array([often[box_of == k].mean(0) for k in np.unique(box_of)])
    marks = marks[np.lexsort((marks[:, 0], -np.round(marks[:, 1])))]
    boxes = []
    for mark in marks:
        members = np.flatnonzero(np.linalg.norm(centres - mark, axis=1) < 0.7)
        members = members[::max(len(members) // 300, 1)]
        # footprint: the ground that at least half of the sightings cover, on a 5 cm grid around the box
        cover = np.zeros((80, 80), np.int32)
        for i in members:
            one = np.zeros((80, 80), np.uint8)
            cv2.fillPoly(one, [np.round((rings[i] - mark) / 0.05 + 40).astype(np.int32)], 1)
            cover += one
        contours, _ = cv2.findContours((cover * 2 >= len(members)).astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        footprint = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 1.0, True)[:, 0]
        boxes.append({"number": len(boxes) + 1, "centre": np.round(mark, 2).tolist(),
                      "ring": np.round((footprint - 40) * 0.05 + mark, 2).ravel().tolist()})
    return boxes


def identify(name: str, times: np.ndarray, outlines: list, poses: list, boxes: list) -> tuple:
    """Per frame and outline the number of the map box it shows, 0 if none; and per frame the turn
    of the camera that the matched boxes ask for, or None. The map boxes are projected into the
    camera's picture; with two or more matched, the camera is turned to fit them and the frame
    matched again, which takes up the error of its pose."""
    lens = json.loads((CALIB / LENS_FILES[name]).read_text())
    K, distortion = np.array(lens["raw_lens"]["K"]), np.array(lens["raw_lens"]["distortion"])
    scale = lens["image_width"] / 640
    points = np.array([[*box["centre"], BOX_Z] for box in boxes])
    pose = np.array([row[:8] for row in poses])
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    numbers, turns = [], []
    for t, frame in zip(times, outlines):
        found = [0] * len(frame)
        numbers.append(found)
        turns.append(None)
        i = min(int(np.searchsorted(pose[:, 0], t)), len(pose) - 1)
        if i and t - pose[i - 1, 0] < pose[i, 0] - t:
            i -= 1
        if not frame or abs(pose[i, 0] - t) > 0.5:
            continue
        cam = Rotation.from_quat(pose[i, 4:8]).apply(points - pose[i, 1:4])
        ahead = np.flatnonzero((cam[:, 2] > 0.5) & (np.abs(cam[:, 0]) < 1.2 * cam[:, 2])
                               & (np.abs(cam[:, 1]) < cam[:, 2]))
        if not len(ahead):
            continue
        extents = np.array([[np.min(np.reshape(o, (-1, 2)), 0), np.max(np.reshape(o, (-1, 2)), 0)] for o in frame])
        seen = extents.mean(1)
        gate = np.maximum(BOX_GATE_PX, 0.5 * np.linalg.norm(extents[:, 1] - extents[:, 0], axis=1))
        turn = Rotation.identity()
        for share in (1.0, 0.6):
            projected = cv2.projectPoints(turn.apply(cam[ahead]), np.zeros(3), np.zeros(3), K, distortion)[0][:, 0]
            apart = cdist(seen, projected / scale)
            a, b = linear_sum_assignment(np.where(apart < share * gate[:, None], apart, 1e6))
            close = apart[a, b] < share * gate[a]
            a, b = a[close], b[close]
            if len(a) < 2 or share < 1:
                break
            flat = cv2.undistortPoints((seen[a] * scale).reshape(-1, 1, 2), K, distortion)[:, 0]
            turn, _ = Rotation.align_vectors(unit(np.column_stack([flat, np.ones(len(a))])), unit(cam[ahead][b]))
            turns[-1] = turn
        for outline, box in zip(a, b):
            found[outline] = int(ahead[box]) + 1
    return numbers, turns


def web_video(source: Path, out: Path) -> None:
    """A small copy for the browser, made once. Every frame keeps its time (the viewer looks its
    data up by frame time; the dog recording has a variable frame rate), the index comes first and
    a key frame every 24 frames keeps seeking quick."""
    if out.is_file():
        return
    part = out.with_suffix(".part.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source), "-map", "0:v:0", "-vf", "scale=960:-2",
                    "-fps_mode", "passthrough", "-enc_time_base", "1:90000", "-video_track_timescale", "90000",
                    "-c:v", "libx264",
                    "-preset", "slow", "-crf", "28", "-g", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(part)], check=True)
    part.rename(out)


def pack_cloud(ply: Path) -> bytes:
    """A cloud written by write_ply, small for the web: point count and coordinate step, then column
    by column the x, y, z of the points (16-bit, each the difference from the point before) and their
    colours. Sorted into 0.5 m tiles so that the differences are small."""
    raw = ply.read_bytes()
    data = np.frombuffer(raw, np.dtype([("p", "<f4", 3), ("c", "u1", 3)]), offset=raw.index(b"end_header\n") + 11)
    steps = np.round(data["p"] / WEB_CLOUD_M).astype(np.int32)
    assert np.abs(steps).max() < 32768, f"{ply.name} reaches too far for 16-bit coordinates"
    order = np.lexsort((steps[:, 0], steps[:, 1] // 50, steps[:, 0] // 50))
    # the differences may wrap around 16 bits; the running sum in 16 bits restores the coordinates
    moves = np.diff(steps[order], axis=0, prepend=0).astype(np.int16)
    return struct.pack("<If", len(data), WEB_CLOUD_M) + moves.T.tobytes() + data["c"][order].T.tobytes()


def write_web_data() -> None:
    """The gzipped files the page loads (static hosts send files as they are)."""
    for name in ("scene.json", "pens.json", "boxes.json"):
        (OUT / f"{name}.gz").write_bytes(gzip.compress((OUT / name).read_bytes(), 9, mtime=0))
    for name in ("cloud", "dog_cloud"):
        (OUT / f"{name}.bin.gz").write_bytes(gzip.compress(pack_cloud(OUT / f"{name}.ply"), 9, mtime=0))


def prepare() -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / "ground.png").unlink(missing_ok=True)
    for name, source in (("drone", DRONE_VIDEO), ("dog", DOG_VIDEO)):
        web_video(source, OUT / f"{name}.mp4")

    model = pycolmap.Reconstruction(str(DRONE_MODEL))
    cloud = dense_cloud()
    scale, R, t = align_map(model, cloud)
    centre = np.median(np.array([p.xyz for p in model.points3D.values()]), 0) @ R.T * scale + t
    count = write_cloud(cloud, scale, R, t, centre)
    print(f"cloud: {count} points of {len(cloud)}")
    dog = json.loads((DATA / "dog_to_drone_map.json").read_text())  # dog map -> drone map
    dog_scale = scale * dog["scale"]
    dog_R, dog_t = R @ dog["rotation"], scale * R @ dog["translation"] + t
    print(f"dog cloud: {write_dog_cloud(dog_scale, dog_R, dog_t)} points")
    dog_track = camera_track("dog", "cage_dogmap", DOG_VIDEO, dog_scale, dog_R, dog_t)
    dog_track["poses"] = walk_track(dog_track["poses"])
    scene = {
        "clock": DRONE_CLOCK, "focus": np.round(centre, 1).tolist(),
        "cameras": {
            "drone": {**camera_track("drone", "cage_drone", DRONE_VIDEO, scale, R, t), "start": 0.0},
            "dog": {**dog_track, "start": DOG_START_S},
        },
        "map_to_enu": {"scale": scale, "rotation": R.tolist(), "translation": t.tolist()},
    }
    videos = (("drone", DRONE_VIDEO), ("dog", DOG_VIDEO))
    seen = {name: box_detections(name, video) for name, video in videos}
    found = map_boxes(cast_outlines("drone", *seen["drone"], scene["cameras"]["drone"]["poses"], BOX_Z))
    marked = pens.load_pens(found, scene["cameras"]["dog"]["poses"])
    wanted = {number for pen in marked for number in pen["boxes"]}
    boxes = {"map": [box for box in found if box["number"] in wanted]}
    splash = {"pens": [{"boxes": pen["boxes"], "ring": pen["ring"]} for pen in marked]}
    for name, video in videos:
        times, outlines = seen[name]
        poses = scene["cameras"][name]["poses"]
        numbers, turns = identify(name, times, outlines, poses, found)
        kept = [[i for i, number in enumerate(frame) if number in wanted] for frame in numbers]
        boxes[name] = {"t": np.round(times, 3).tolist(),
                       "poly": [[frame[i] for i in keep] for frame, keep in zip(outlines, kept)],
                       "id": [[frame[i] for i in keep] for frame, keep in zip(numbers, kept)]}
        start = datetime.strptime(f"2026-11-05 {DRONE_CLOCK}", "%Y-%m-%d %H:%M:%S") \
            + timedelta(seconds=scene["cameras"][name]["start"])
        lens = json.loads((CALIB / LENS_FILES[name]).read_text())
        track = pens.analyse(name, video, times, poses, turns, marked, lens, WATER_Z, start)
        track["ground"] = cast_outlines(name, np.array(track["t"]), track["poly"], poses, WATER_Z)
        splash[name] = track
    starts = {name: camera["start"] for name, camera in scene["cameras"].items()}
    length = max(int(splash[name]["t"][-1] + starts[name]) for name, _ in videos) + 1
    for name, _ in videos:
        splash[name]["feeding"] = [feeding.decide(splash[name], starts[name], k, length) for k in range(len(marked))]
    splash["rule"] = feeding.RULE
    scene["water_z"], scene["box_z"] = WATER_Z, BOX_Z
    (OUT / "scene.json").write_text(json.dumps(scene) + "\n")
    (OUT / "pens.json").write_text(json.dumps(splash, separators=(",", ":")) + "\n")
    (OUT / "boxes.json").write_text(json.dumps(boxes, separators=(",", ":")) + "\n")
    write_web_data()


if __name__ == "__main__":
    prepare()
