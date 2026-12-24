"""Convert VisDrone-MOT train/val to a 5-class YOLO detection dataset.

Usage: python util/convert_yolo.py --src data --out datasets/visdrone5
       python util/convert_yolo.py --out datasets/visdrone5_1280 --max-side 1280
"""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["pedestrian", "car", "van", "truck", "bus"]
CAT_TO_CLASS = {1: 0, 4: 1, 5: 2, 6: 3, 9: 4}  # VisDrone category -> YOLO class


def read_annotations(path):
    """Return {frame: [(left, top, width, height, score, category), ...]}."""
    frames = defaultdict(list)
    for line in path.read_text().splitlines():
        if line.strip():
            v = [int(x) for x in line.split(",")[:10]]
            frames[v[0]].append(tuple(v[2:8]))
    return frames


def convert_frame(img, boxes):
    """Mask ignored/excluded regions and return (image, YOLO label lines)."""
    H, W = img.shape[:2]
    masked = img.copy()
    keep, labels = [], []
    for left, top, w, h, score, cat in boxes:
        x1, y1 = max(left, 0), max(top, 0)
        x2, y2 = min(left + w, W), min(top + h, H)
        if x2 <= x1 or y2 <= y1:
            continue
        if score != 0 and cat in CAT_TO_CLASS:
            keep.append((x1, y1, x2, y2))
            labels.append(f"{CAT_TO_CLASS[cat]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                          f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        else:
            masked[y1:y2, x1:x2] = 114
    # Restore labelled objects that a mask painted over
    for x1, y1, x2, y2 in keep:
        masked[y1:y2, x1:x2] = img[y1:y2, x1:x2]
    return masked, labels


def draw_preview(img, labels, path):
    H, W = img.shape[:2]
    img = img.copy()
    for line in labels:
        c, x, y, w, h = map(float, line.split())
        p1 = (int((x - w / 2) * W), int((y - h / 2) * H))
        p2 = (int((x + w / 2) * W), int((y + h / 2) * H))
        cv2.rectangle(img, p1, p2, (0, 255, 0), 1)
        cv2.putText(img, CLASSES[int(c)], p1, 0, 0.4, (0, 255, 0), 1)
    cv2.imwrite(str(path), img)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("datasets/visdrone5"))
    ap.add_argument("--stride", type=int, default=5, help="keep every Nth frame")
    ap.add_argument("--max-side", type=int, help="shrink images whose longer side is larger (labels are unaffected)")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists: delete it or choose another --out")

    for split in ("train", "val"):
        ann_files = sorted((args.src / split / "annotations").glob("*.txt"))
        if not ann_files:
            raise SystemExit(f"No annotations found in {args.src / split}")
        for sub in ("images", "labels", "preview"):
            (args.out / sub / split).mkdir(parents=True)
        n_img = n_box = 0
        for ann in ann_files:
            frames = read_annotations(ann)
            paths = sorted((args.src / split / "sequences" / ann.stem).glob("*.jpg"))
            for i, p in enumerate(paths[::args.stride]):
                img, labels = convert_frame(cv2.imread(str(p)), frames.get(int(p.stem), []))
                if args.max_side and max(img.shape[:2]) > args.max_side:
                    k = args.max_side / max(img.shape[:2])
                    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                name = f"{ann.stem}_{p.stem}"
                cv2.imwrite(str(args.out / "images" / split / f"{name}.jpg"), img)
                (args.out / "labels" / split / f"{name}.txt").write_text("\n".join(labels))
                if i == 0:  # one preview per sequence
                    draw_preview(img, labels, args.out / "preview" / split / f"{name}.jpg")
                n_img += 1
                n_box += len(labels)
        print(f"{split}: {n_img} images, {n_box} boxes")

    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names}")


if __name__ == "__main__":
    main()