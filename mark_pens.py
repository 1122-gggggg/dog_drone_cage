#!/usr/bin/env python3
"""Mark the two net pens by hand on a top view of the map.

Usage (engine python, after build_viewer.py):
  mark_pens.py DIR           writes DIR/topview.png (the dense cloud from straight above, the dog's
                             side at the bottom) and DIR/topview.json, a labelme file that starts
                             with the pens now in use; an existing topview.json is kept
  mark_pens.py DIR --apply   takes the polygons labelled 箱網1 and 箱網2 from DIR/topview.json into
                             calib/pens.json; then run build_viewer.py again
Edit with: labelme DIR/topview.png --labels 箱網1,箱網2
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from build_viewer import OUT, dense_cloud
from pens import MARKED

PPM = 60  # pixels per metre
SPAN_M = 24.0  # of the square view
NAMES = ("箱網1", "箱網2")
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def view_of(pens: list, dog: np.ndarray) -> dict:
    """Centre and image axes of the top view: along the pen grid, the dog's side down."""
    rings = [np.reshape(pen["ring"], (-1, 2)) for pen in pens]
    centre = np.mean([ring.mean(0) for ring in rings], axis=0)
    side = rings[0][1] - rings[0][0]
    side /= np.linalg.norm(side)
    axes = [side, -side, np.array([-side[1], side[0]]), np.array([side[1], -side[0]])]
    down = max(axes, key=lambda axis: axis @ (dog - centre))
    # seen from above, "right" is "down" turned a quarter turn counter-clockwise
    right = np.array([-down[1], down[0]])
    return {"centre": centre.tolist(), "right": right.tolist(), "down": down.tolist(), "ppm": PPM,
            "size": int(SPAN_M * PPM)}


def to_pixels(xy: np.ndarray, view: dict) -> np.ndarray:
    return (xy - view["centre"]) @ np.array([view["right"], view["down"]]).T * view["ppm"] + view["size"] / 2


def to_metres(pixels: np.ndarray, view: dict) -> np.ndarray:
    return (pixels - view["size"] / 2) / view["ppm"] @ np.array([view["right"], view["down"]]) + view["centre"]


def render(view: dict, scene: dict) -> np.ndarray:
    """The highest point of the dense cloud over every pixel (RGB)."""
    size, to_enu = view["size"], scene["map_to_enu"]
    R, t = np.array(to_enu["rotation"]), np.array(to_enu["translation"])
    cloud = dense_cloud()
    height = np.full(size * size, -np.inf)
    image = np.zeros((size * size, 3), np.uint8)
    for start in range(0, len(cloud), 2_000_000):
        chunk = cloud[start:start + 2_000_000]
        points = to_enu["scale"] * chunk["p"] @ R.T + t
        pixels = np.floor(to_pixels(points[:, :2], view)).astype(int)
        keep = np.all((pixels >= 0) & (pixels < size - 1), axis=1) & (np.abs(points[:, 2]) < 1.0)
        z, colour, pixels = points[keep, 2], chunk["c"][keep], pixels[keep]
        order = np.argsort(z)  # later writes win
        z, colour, pixels = z[order], colour[order], pixels[order]
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):  # points as 2x2 pixels
            at = (pixels[:, 1] + dy) * size + pixels[:, 0] + dx
            higher = z >= height[at]
            height[at[higher]], image[at[higher]] = z[higher], colour[higher]
    image = image.reshape(size, size, 3)
    holes = ((height.reshape(size, size) == -np.inf) * 255).astype(np.uint8)
    return cv2.inpaint(image, holes, 3, cv2.INPAINT_TELEA)


def prepare(folder: Path) -> None:
    scene = json.loads((OUT / "scene.json").read_text())
    splash = json.loads((OUT / "pens.json").read_text())
    boxes = json.loads((OUT / "boxes.json").read_text())["map"]
    dog = np.median(np.array([row[1:3] for row in scene["cameras"]["dog"]["poses"]]), axis=0)
    view = view_of(splash["pens"], dog)
    folder.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(render(view, scene))
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT, 26)
    for box in boxes:
        x, y = to_pixels(np.array(box["centre"]), view)
        draw.text((x + 22, y), f"#{box['number']}", font=font, fill=(255, 230, 60), anchor="lm", stroke_width=3,
                  stroke_fill=(0, 0, 0))
    draw.text((view["size"] / 2, view["size"] - 30), "↓ 機器狗／船在這一側", font=font, fill=(255, 255, 255),
              anchor="mm", stroke_width=3, stroke_fill=(0, 0, 0))
    image.save(folder / "topview.png")
    (folder / "topview_view.json").write_text(json.dumps(view) + "\n")
    marks = folder / "topview.json"
    if marks.is_file():
        print(f"kept the marks already in {marks}")
        return
    shapes = [{"label": name, "points": to_pixels(np.reshape(pen["ring"], (-1, 2)), view).tolist(),
               "group_id": None, "description": "", "shape_type": "polygon", "flags": {}, "mask": None}
              for name, pen in zip(NAMES, splash["pens"])]
    marks.write_text(json.dumps({"version": "5.5.0", "flags": {}, "shapes": shapes, "imagePath": "topview.png",
                                 "imageData": None, "imageHeight": view["size"], "imageWidth": view["size"]},
                                ensure_ascii=False, indent=2))
    print(f"top view and current pens -> {folder}")


def apply(folder: Path) -> None:
    view = json.loads((folder / "topview_view.json").read_text())
    shapes = json.loads((folder / "topview.json").read_text())["shapes"]
    pens = []
    for name in NAMES:
        found = [shape for shape in shapes if shape["label"] == name]
        assert len(found) == 1, f"expected one shape labelled {name}, found {len(found)}"
        points = np.array(found[0]["points"], float)
        if found[0]["shape_type"] == "rectangle":
            (x0, y0), (x1, y1) = points
            points = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        ring = to_metres(points, view)
        pens.append({"name": name, "ring": np.round(ring, 2).ravel().tolist()})
        print(f"{name}: {len(ring)} corners, {cv2.contourArea(ring.astype(np.float32)):.1f} m^2")
    MARKED.write_text(json.dumps({"pens": pens}, ensure_ascii=False, indent=2) + "\n")
    print(f"-> {MARKED}; run build_viewer.py")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    (apply if args.apply else prepare)(args.dir)


if __name__ == "__main__":
    main()
