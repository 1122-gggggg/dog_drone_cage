"""Splash and feeding in the two net pens nearest the robot dog, for one camera at a time.

A pen is the water around the pair of white boxes at its middle. Its outline is put into each
camera's picture with the camera's pose; the splash inside it (from splash/splash_detect.py) is
scored with the measures of splash/features.py, taking the pen as the net cage whose known area
turns pixels into square metres. Used by build_viewer.py.
"""
import json
import subprocess
import sys
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from paths import DATA, ROOT
from splash.features import NAMES, load_tables, measure, probabilities, stocking_factor

PEN_M = (6.4, 7.0)  # along the line of its two boxes, across it (measured in the dense cloud)
PEN_AREA = 49.0  # m^2 the splash model assumes for one net cage
SPRAY_M = 0.3  # splashes reach this high above the water
MIN_VISIBLE = 0.5  # of a pen has to be in the picture for the camera to score it
SIZE, MASK = (640, 360), (320, 180)  # frames the outlines are given in; of the pen masks


def nearest_pens(boxes: list, dog_poses: list) -> list:
    """The two pens (pairs of boxes that are each other's nearest) closest to the dog."""
    centres = np.array([box["centre"] for box in boxes])
    apart = cdist(centres, centres)
    np.fill_diagonal(apart, np.inf)
    partner = apart.argmin(1)
    pairs = [(i, j) for i, j in enumerate(partner) if i < j and partner[j] == i]
    dog = np.median(np.array([row[1:3] for row in dog_poses]), axis=0)
    pairs.sort(key=lambda pair: np.linalg.norm(centres[list(pair)].mean(0) - dog))
    pens = []
    for i, j in sorted(pairs[:2]):
        middle = (centres[i] + centres[j]) / 2
        along = (centres[j] - centres[i]) / np.linalg.norm(centres[j] - centres[i])
        across = np.array([-along[1], along[0]])
        corners = [middle + u * PEN_M[0] / 2 * along + v * PEN_M[1] / 2 * across
                   for u, v in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        pens.append({"boxes": [boxes[i]["number"], boxes[j]["number"]], "middle": middle,
                     "axes": np.array([along, across]), "ring": np.round(np.ravel(corners), 2).tolist()})
    return pens


class View:
    """One camera: which pixels of a frame show a pen, given where the camera is."""

    def __init__(self, lens: dict, water_z: float):
        self.K = np.array(lens["raw_lens"]["K"])
        self.distortion = np.array(lens["raw_lens"]["distortion"])
        self.scale = lens["image_width"] / SIZE[0]
        self.water_z = water_z
        u, v = np.meshgrid(np.arange(MASK[0]) + 0.5, np.arange(MASK[1]) + 0.5)
        pixels = np.column_stack([u.ravel(), v.ravel()]).reshape(-1, 1, 2) * lens["image_width"] / MASK[0]
        flat = cv2.undistortPoints(pixels, self.K, self.distortion)[:, 0]
        self.rays = np.column_stack([flat, np.ones(len(flat))])

    def visible(self, pen: dict, rotation: Rotation, centre: np.ndarray) -> float:
        """The share of the pen's water that lies inside the picture."""
        steps = np.linspace(-0.5, 0.5, 15)
        u, v = np.meshgrid(steps * PEN_M[0], steps * PEN_M[1])
        water = pen["middle"] + np.column_stack([u.ravel(), v.ravel()]) @ pen["axes"]
        cam = rotation.apply(np.column_stack([water, np.full(len(water), self.water_z)]) - centre)
        ahead = (cam[:, 2] > 0.3) & (np.abs(cam[:, 0]) < 1.2 * cam[:, 2]) & (np.abs(cam[:, 1]) < cam[:, 2])
        if not ahead.any():
            return 0.0
        pixels = cv2.projectPoints(cam[ahead], np.zeros(3), np.zeros(3), self.K, self.distortion)[0][:, 0] / self.scale
        return np.sum(np.all((pixels >= 0) & (pixels < SIZE), axis=1)) / len(water)

    def masks(self, pen: dict, world_rays: np.ndarray, centre: np.ndarray):
        """(water, water and spray) masks of the pen at the size of a frame."""
        inside = []
        for height in (self.water_z, self.water_z + SPRAY_M):
            with np.errstate(divide="ignore", invalid="ignore"):
                reach = (height - centre[2]) / world_rays[:, 2]
                offset = centre[:2] + reach[:, None] * world_rays[:, :2] - pen["middle"]
                local = offset @ pen["axes"].T
                inside.append((reach > 0) & np.all(np.abs(local) <= np.array(PEN_M) / 2, axis=1))
        full = lambda flat: cv2.resize(flat.reshape(MASK[1], MASK[0]).astype(np.uint8), SIZE,
                                       interpolation=cv2.INTER_NEAREST).astype(bool)
        water = full(inside[0])
        return water, water | full(inside[1])


def outlines(mask: np.ndarray, tolerance: float = 1.0) -> list:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.approxPolyDP(c, tolerance, True).reshape(-1).tolist() for c in contours]


def events(folder, shown: list, times: np.ndarray, start: datetime) -> dict:
    """Feeding peaks, pauses and shocks (splash/feeding_class.py) over the frames that show the pen."""
    if not shown:
        return {"peaks": [], "not_feeding": [], "shock": []}
    fps = (len(times) - 1) / (times[-1] - times[0])
    subprocess.run([sys.executable, str(ROOT / "splash/feeding_class.py"), str(folder), "--fps", str(fps),
                    "--start-time", start.strftime("%Y-%m-%d %H:%M:%S")], check=True, stdout=subprocess.DEVNULL)
    found = json.loads((folder / "summary.json").read_text())
    return {key: [round(float(times[shown[f]]), 3) for f in found[key]] for key in ("peaks", "not_feeding", "shock")}


def analyse(name: str, video, times: np.ndarray, poses: list, turns: list, pens: list, lens: dict,
            water_z: float, start: datetime) -> dict:
    """What one camera saw of the pens: per frame the splash outline inside them and, per pen, its
    outline, feeding probability with parts and splash count (null where the pen is out of view).
    `turns` are per frame the correction of the camera's attitude, or None."""
    view = View(lens, water_z)
    attention, bin_edges, cdf_tables = load_tables()
    stocking = stocking_factor(PEN_AREA)
    rows = [json.loads(line) for line in (DATA / "splash" / name / "frames.jsonl").read_text().splitlines()]
    count = min(len(rows), len(times))
    times = times[:count]
    pose = np.array([row[:8] for row in poses])
    turned = np.array([i for i, turn in enumerate(turns[:count]) if turn is not None])
    splashes = []
    per_pen = [{"area": [], "prob": [], "parts": [], "count": [], "measures": [], "scores": [], "shown": []}
               for _ in pens]
    cap = cv2.VideoCapture(str(video))
    for f in range(count):
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"{video} ends at frame {f}")
        i = int(np.argmin(np.abs(pose[:, 0] - times[f])))
        rotation = Rotation.from_quat(pose[i, 4:8])
        if len(turned):
            rotation = turns[turned[np.argmin(np.abs(turned - f))]] * rotation
        centre = pose[i, 1:4]
        near = abs(pose[i, 0] - times[f]) <= 0.5
        seen = [near and view.visible(pen, rotation, centre) >= MIN_VISIBLE for pen in pens]
        splash = np.zeros((SIZE[1], SIZE[0]), np.uint8)
        if rows[f]["poly"]:
            cv2.fillPoly(splash, [np.array(p, np.int32).reshape(-1, 2) for p in rows[f]["poly"]], 1)
        splash = splash.astype(bool)
        kept = np.zeros_like(splash)
        gray = world_rays = None
        if any(seen):
            gray = cv2.cvtColor(cv2.resize(frame, SIZE, interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
            world_rays = rotation.inv().apply(view.rays)
        for pen, result, shown in zip(pens, per_pen, seen):
            if not shown:
                result["area"].append([])
                result["prob"].append(None)
                result["parts"].append(None)
                result["count"].append(None)
                continue
            water, region = view.masks(pen, world_rays, centre)
            inside = splash & region
            kept |= inside
            measures = measure(inside, gray, int(water.sum()), attention, PEN_AREA, stocking)
            scores = probabilities(measures, bin_edges, cdf_tables)
            result["area"].append(outlines(water, 2.0))
            result["prob"].append(round(float(scores[3]), 4))
            result["parts"].append([round(float(s), 3) for s in scores[:3]])
            result["count"].append(int(measures[4]))
            result["measures"].append(measures)
            result["scores"].append(scores)
            result["shown"].append(f)
        splashes.append(outlines(kept))
    cap.release()

    for pen, result in zip(pens, per_pen):
        folder = DATA / "pens" / name / f"{pen['boxes'][0]}-{pen['boxes'][1]}"
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(result.pop("measures"), columns=NAMES).to_csv(folder / "flow_info.csv", index=False)
        pd.DataFrame(result.pop("scores"), columns=["splash_intensity", "splash_density", "num_splashes", "feed_prob"]
                     ).to_csv(folder / "flow_prob.csv", index=False)
        shown = result.pop("shown")
        result.update(events(folder, shown, times, start))
        mean = np.mean([p for p in result["prob"] if p is not None]) if shown else float("nan")
        print(f"{name} pen #{pen['boxes'][0]}-#{pen['boxes'][1]}: in view {len(shown)} of {count} frames, "
              f"mean feeding probability {mean:.2f}, {len(result['peaks'])} peaks")
    return {"t": np.round(times, 3).tolist(), "poly": splashes, "pens": per_pen}
