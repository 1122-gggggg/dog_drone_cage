#!/usr/bin/env python3
"""Place the dog video's own map inside the drone map, using floats seen by both cameras.

The localizer cannot match deck-height views against the drone views, so the dog is localized
in a map of its own video (localize.py dog). This fits the 7-parameter similarity between the
two maps: float tops picked by hand in a few dog frames are matched to float tops picked in
drone frames (colour and layout), then the fit is refined on reprojection error.
Writes <DATA>/dog_to_drone_map.json (X_drone_map = scale * rotation @ X_dog_map + translation)
and <DATA>/dog_alignment/*.jpg, the drone floats drawn over dog frames, for checking by eye.

Usage (engine python, after localize.py drone and dog): align_dog.py
"""
import itertools
import json

import cv2
import numpy as np
import pycolmap
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial.transform import Rotation

import stream_viewer as viewer
from paths import CALIB, DATA, DOG_MODEL, DOG_VIDEO, DRONE_MODEL
# float top centres in 1920x1080 drone video frames undistorted with DRONE_PICK_K
DRONE_PICK_K = np.array([[1440.7, 0, 1006.2], [0, 1437.3, 538.1], [0, 0, 1]])
DRONE_PICKS = {  # video frame -> {float label: pixel}; "_w" and g_end are white/green, the rest black
    3744: {"feed_w1": (1231, 392), "feed_w2": (1380, 667)},
    4080: {"feed_w1": (845, 490), "feed_w2": (1157, 680), "a1": (508, 312), "a2": (55, 533),
           "a3": (869, 129), "a4": (1029, 120), "a5": (1374, 279), "a6": (1794, 471),
           "a7": (1850, 640), "a8": (1650, 960), "a9": (320, 1040), "a10": (20, 760)},
    2880: {"c_w1": (1015, 180), "c_w2": (1196, 185), "d_w1": (1702, 214), "d_w2": (1840, 218),
           "e_w1": (977, 537), "e_w2": (1276, 558), "f_w1": (150, 532), "f_w2": (548, 545), "g_end": (1105, 314),
           "p1": (262, 299), "p2": (583, 303), "p3": (778, 302), "p4": (1435, 325), "p5": (1620, 332),
           "p6": (127, 163), "p7": (765, 175), "p8": (830, 100), "p9": (698, 275), "p10": (650, 355),
           "p11": (1328, 195), "p12": (1508, 290), "p13": (1555, 385), "p14": (1680, 580), "p15": (355, 850),
           "p16": (470, 1000), "p17": (110, 985), "p18": (1125, 1000), "p19": (1745, 1030)},
}
# float top centres in 1280x720 dog video frames undistorted with the go2 K: (u, v, white/green)
DOG_PICKS = {
    700: [(515, 415, True), (762, 427, True), (130, 397, True), (45, 394, True), (828, 383, True),
          (288, 403, False), (590, 378, False), (505, 381, False), (1120, 388, False), (60, 510, False)],
    2: [(388, 418, True), (125, 401, True), (985, 385, True), (1117, 393, True), (1228, 463, True),
        (808, 430, False), (808, 395, False), (250, 362, False), (715, 388, False), (900, 394, False)],
    4200: [(695, 453, True), (1025, 461, True), (678, 392, True), (806, 393, True),
           (590, 381, False), (880, 388, False), (515, 397, False), (795, 405, False), (290, 432, False)],
}
POSE_FRAME = {2: 3}  # tracking starts 0.2 s after frame 2; the dog is standing still
CHECK_FRAMES = (300, 3200)  # not used by the fit


def poses_of(name: str) -> dict:
    lines = (DATA / name / "frames.jsonl").read_text().splitlines()
    return {record["frame"]: record for record in map(json.loads, lines)}


def is_white(label: str) -> bool:
    return "_w" in label or label == "g_end"


def drone_floats(scale, R, t):
    """labels and (n, 3) float tops in ENU; single-view floats are put on the float-top plane."""
    poses = poses_of("drone")
    rays = {}
    for frame, picks in DRONE_PICKS.items():
        record = poses[frame]
        centre = scale * R @ record["center"] + t
        rotation = np.array(record["R_cam_from_world"]) @ R.T
        for label, uv in picks.items():
            d = rotation.T @ np.linalg.solve(DRONE_PICK_K, [*uv, 1])
            rays.setdefault(label, []).append((centre, d / np.linalg.norm(d)))
    floats = {}
    for label, seen in rays.items():
        if len(seen) > 1:
            A = sum(np.eye(3) - np.outer(d, d) for _, d in seen)
            floats[label] = np.linalg.solve(A, sum((np.eye(3) - np.outer(d, d)) @ C for C, d in seen))
    height = float(np.mean([X[2] for X in floats.values()]))
    for label, ((C, d), *rest) in rays.items():
        if not rest:
            floats[label] = C + d * (height - C[2]) / d[2]
    return list(floats), np.array(list(floats.values()))


def initial_fit(labels, F, poses, K):
    """Best of all white-pair hypotheses: (scale, rotation, translation) from dog map to ENU."""
    model = pycolmap.Reconstruction(str(DOG_MODEL))
    P = np.array([p.xyz for p in model.points3D.values()])
    dog = []  # (frame, white, xyz in the dog map), depth from the map points under each pick
    for frame, picks in DOG_PICKS.items():
        record = poses[POSE_FRAME.get(frame, frame)]
        R, C = np.array(record["R_cam_from_world"]), np.array(record["center"])
        cam = (P - C) @ R.T
        cam = cam[cam[:, 2] > 0.01]
        uv = cam @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        for u, v, white in picks:
            near = np.linalg.norm(uv - (u, v + 8), axis=1) < 14
            if near.sum() >= 3:
                depth = np.percentile(cam[near, 2], 35)
                dog.append((frame, white, C + R.T @ (np.linalg.solve(K, [u, v, 1]) * depth)))
    frames = np.array([d[0] for d in dog])
    white = np.array([d[1] for d in dog])
    X = np.array([d[2] for d in dog])
    centres = np.array([r["center"] for r in poses.values() if r["center"] is not None])

    # the floats all sit on the water: their plane gives the vertical
    inliers = np.ones(len(X), bool)
    for _ in range(5):
        mean = X[inliers].mean(0)
        n = np.linalg.svd(X[inliers] - mean)[2][2]
        residual = np.abs((X - mean) @ n)
        inliers = residual < max(2 * np.median(residual), 1e-6)
    n *= np.sign(np.median((centres - mean) @ n))
    height = np.median((centres - mean) @ n)
    a = np.cross(n, [1.0, 0, 0])
    a /= np.linalg.norm(a)
    level = np.stack([a, np.cross(n, a), n])
    Y = (X - mean) @ level.T

    white_F = np.array([is_white(k) for k in labels])
    same = white[:, None] == white_F[None]
    drone_pairs = [(i, j) for i, j in itertools.permutations(np.flatnonzero(white_F), 2)
                   if np.linalg.norm(F[i, :2] - F[j, :2]) < 8]
    dog_pairs = [(i, j) for i, j in itertools.combinations(np.flatnonzero(white), 2) if frames[i] == frames[j]]
    ranges = np.array([np.linalg.norm(x - np.array(poses[POSE_FRAME.get(f, f)]["center"])) for f, x in zip(frames, X)])

    def score(s, turn, shift):
        distance = np.linalg.norm((s * Y[:, :2] @ turn.T + shift)[:, None] - F[None, :, :2], axis=2)
        total = 0.0
        for frame in DOG_PICKS:
            idx = np.flatnonzero(frames == frame)
            tolerance = 0.5 + 0.08 * s * ranges[idx]  # depth degrades with range
            gain = np.where(same[idx], np.maximum(0, 1 - (distance[idx] / tolerance[:, None]) ** 2), 0)
            total += gain[linear_sum_assignment(-gain)].sum()
        return total

    best = None
    for (i, j), (a_, b_) in itertools.product(dog_pairs, drone_pairs):
        dy, df = Y[j, :2] - Y[i, :2], F[b_, :2] - F[a_, :2]
        s = np.linalg.norm(df) / np.linalg.norm(dy)
        if not 0.45 < s * height < 1.8:  # lens above the water on a low boat deck
            continue
        yaw = np.arctan2(df[1], df[0]) - np.arctan2(dy[1], dy[0])
        turn = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        shift = F[a_, :2] - s * turn @ Y[i, :2]
        total = score(s, turn, shift)
        if best is None or total > best[0]:
            best = total, s, yaw, shift
    _, s, yaw, shift = best
    R = Rotation.from_euler("z", yaw).as_matrix() @ level
    return s, R, np.array([*shift, F[:, 2].mean()]) - s * R @ mean


def main() -> None:
    model = pycolmap.Reconstruction(str(DRONE_MODEL))
    map_scale, map_R, map_t = viewer.align_map(model, viewer.dense_cloud())
    labels, F = drone_floats(map_scale, map_R, map_t)
    white_F = np.array([is_white(k) for k in labels])
    lens = json.loads((CALIB / "go2_camera.json").read_text())["raw_lens"]
    K, distortion = np.array(lens["K"]), np.array(lens["distortion"])
    poses = poses_of("dog")
    s, R, t = initial_fit(labels, F, poses, K)

    def project(s, R, t, frame, X):
        record = poses[POSE_FRAME.get(frame, frame)]
        cam = ((X - t) @ R / s - np.array(record["center"])) @ np.array(record["R_cam_from_world"]).T
        uv = cam @ K.T
        z = uv[:, 2:]
        return np.where(z > 0, uv[:, :2] / np.where(z > 0, z, 1), 1e6)

    def assign(tol):
        matched = []  # (frame, pick pixel, float index, pixel error)
        for frame, picks in DOG_PICKS.items():
            uv = np.array([p[:2] for p in picks], float)
            white = np.array([p[2] for p in picks])
            distance = np.linalg.norm(uv[:, None] - project(s, R, t, frame, F)[None], axis=2)
            gain = np.where(white[:, None] == white_F[None], np.maximum(0, 1 - (distance / tol) ** 2), 0)
            matched += [(frame, uv[i], j, distance[i, j])
                        for i, j in zip(*linear_sum_assignment(-gain)) if gain[i, j] > 0]
        return matched

    for tol in (90, 60, 45, 35, 30, 30):
        matched = assign(tol)

        def residual(p):
            s_, R_, t_ = np.exp(p[0]), Rotation.from_rotvec(p[1:4]).as_matrix() @ R, p[4:]
            pixel = [(project(s_, R_, t_, frame, F[j:j + 1])[0] - uv) / 6 for frame, uv, j, _ in matched]
            # weak prior that keeps the water plane level
            return np.r_[np.ravel(pixel), (R_.T @ [0, 0, 1.0] - R.T @ [0, 0, 1.0]) / np.radians(1)]

        p = least_squares(residual, np.r_[np.log(s), 0, 0, 0, t], loss="soft_l1").x
        s, R, t = float(np.exp(p[0])), Rotation.from_rotvec(p[1:4]).as_matrix() @ R, p[4:]

    error = np.array([m[3] for m in assign(30)])
    print(f"dog alignment: {len(error)} of {sum(map(len, DOG_PICKS.values()))} picked floats matched, "
          f"reprojection median {np.median(error):.1f} px, p90 {np.percentile(error, 90):.1f} px")
    # store relative to the drone map itself, so it does not depend on the GPS/water levelling
    (DATA / "dog_to_drone_map.json").write_text(json.dumps({
        "scale": s / map_scale, "rotation": (map_R.T @ R).tolist(),
        "translation": (map_R.T @ (t - map_t) / map_scale).tolist(),
        "matched_floats": len(error), "reprojection_median_px": round(float(np.median(error)), 1),
    }, indent=1) + "\n")

    checks = DATA / "dog_alignment"
    checks.mkdir(exist_ok=True)
    capture = cv2.VideoCapture(str(DOG_VIDEO))
    wanted = {*DOG_PICKS, *CHECK_FRAMES}
    for frame in range(max(wanted) + 1):
        ok, image = capture.read()
        if not ok:
            break
        if frame not in wanted:
            continue
        image = cv2.undistort(image, K, distortion)
        for uv, label, white in zip(project(s, R, t, frame, F), labels, white_F):
            if 0 <= uv[0] < 1280 and 0 <= uv[1] < 720:
                point, colour = tuple(uv.astype(int)), (0, 255, 255) if white else (255, 0, 255)
                cv2.drawMarker(image, point, colour, cv2.MARKER_CROSS, 16, 2)
                cv2.putText(image, label, (point[0] + 4, point[1] - 6), 0, 0.45, colour, 1)
        cv2.imwrite(str(checks / f"frame_{frame:05d}.jpg"), image)


if __name__ == "__main__":
    main()
