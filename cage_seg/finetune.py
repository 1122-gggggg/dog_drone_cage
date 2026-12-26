#!/usr/bin/env python3
"""Fine-tune the white box model on frames annotated with labelme.

Usage (splash environment): finetune.py LABELS --out DIR [--holdout NAME ...]

LABELS holds the images with their labelme .json files (polygon or rectangle, label white_box).
An image without a .json is left out, unless negatives.txt in LABELS lists its name: then it is
trained on as a picture without any box. Frames that show boxes but were not annotated must not
be listed there. With --holdout the named images are kept out of training and both the old and
the new model are scored on them; without it all images are trained on.
Writes the YOLO dataset and the new model (DIR/model.pt).
"""
import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

BASE = Path(__file__).resolve().parent / "model/whitebox-seg.pt"
SIZE = 1280  # the boxes seen from deck height are small


def yolo_lines(annotation: Path) -> list:
    """labelme shapes as YOLO segmentation rows of class 0, coordinates as fractions of the image."""
    data = json.loads(annotation.read_text())
    lines = []
    for shape in data["shapes"]:
        assert shape["label"] == "white_box", f"{annotation.name}: unknown label {shape['label']}"
        points = shape["points"]
        if shape["shape_type"] == "rectangle":
            (x0, y0), (x1, y1) = points
            points = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        else:
            assert shape["shape_type"] == "polygon", f"{annotation.name}: unsupported {shape['shape_type']}"
        values = [f"{min(max(v / size, 0), 1):.6f}" for x, y in points
                  for v, size in ((x, data["imageWidth"]), (y, data["imageHeight"]))]
        lines.append("0 " + " ".join(values))
    return lines


def build_dataset(labels: Path, out: Path, holdout: set) -> Path:
    listed = labels / "negatives.txt"
    negatives = set(listed.read_text().split()) if listed.is_file() else set()
    if out.exists():
        shutil.rmtree(out)
    counts = {"train": [0, 0], "val": [0, 0]}
    for image in sorted(labels.glob("*.jpg")):
        annotation = image.with_suffix(".json")
        if not annotation.is_file() and image.stem not in negatives:
            continue
        split = "val" if image.stem in holdout else "train"
        lines = yolo_lines(annotation) if annotation.is_file() else []
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, out / "images" / split / image.name)
        (out / "labels" / split / f"{image.stem}.txt").write_text("".join(line + "\n" for line in lines))
        counts[split][0] += 1
        counts[split][1] += len(lines)
    print("dataset: " + ", ".join(f"{split} {images} images / {boxes} boxes" for split, (images, boxes) in counts.items()))
    data = out / "data.yaml"
    data.write_text(f"path: {out}\ntrain: images/train\nval: images/{'val' if holdout else 'train'}\nnames:\n  0: white_box\n")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holdout", nargs="*", default=[], help="image names (without .jpg) kept for scoring")
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--epochs", type=int, default=150)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    data = build_dataset(args.labels.resolve(), out / "dataset", set(args.holdout))
    model = YOLO(str(args.base))
    model.train(data=str(data), epochs=args.epochs, imgsz=SIZE, batch=8, degrees=5.0, patience=0, val=False,
                project=str(out), name="train", exist_ok=True, plots=False, seed=0)
    shutil.copy2(out / "train/weights/last.pt", out / "model.pt")
    if args.holdout:
        for name, weights in (("old", args.base), ("new", out / "model.pt")):
            scores = YOLO(str(weights)).val(data=str(data), imgsz=SIZE, split="val", project=str(out),
                                             name=f"val_{name}", exist_ok=True, plots=False, verbose=False)
            print(f"held-out {name}: mask precision {scores.seg.mp:.2f} recall {scores.seg.mr:.2f} "
                  f"mAP50 {scores.seg.map50:.2f} mAP50-95 {scores.seg.map:.2f}")


if __name__ == "__main__":
    main()
