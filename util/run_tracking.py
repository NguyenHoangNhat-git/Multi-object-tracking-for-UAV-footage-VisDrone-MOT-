"""Run a YOLO model + tracker on every sequence of a VisDrone-MOT split.

Writes one MOT-style text file per sequence (frame,id,x,y,w,h,conf,class), the
settings used, and the end-to-end speed.

Baseline (COCO-pretrained, no fine-tuning):
    python util/run_tracking.py --name baseline_lowthr --model yolo26n.pt --coco \
            --conf 0.05 --high-thresh 0.1 --low-thresh 0.05 --new-thresh 0.1
Fine-tuned model:
    python util/run_tracking.py --name ft_best_lowthr --model runs/detect/train/weights/best.pt \
            --conf 0.05 --high-thresh 0.1 --low-thresh 0.05 --new-thresh 0.1
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml
import ultralytics
from ultralytics import YOLO

# COCO class id -> our class id (0 pedestrian, 1 car, 2 van, 3 truck, 4 bus). COCO has no "van".
COCO_TO_OURS = {0: 0, 2: 1, 7: 3, 5: 4}


def make_tracker_yaml(args, out_dir):
    if args.tracker_yaml:
        return args.tracker_yaml
    default = (
        Path(ultralytics.__file__).parent / "cfg" / "trackers" / f"{args.tracker}.yaml"
    )
    cfg = yaml.safe_load(default.read_text())
    for key, value in (
        ("track_high_thresh", args.high_thresh),
        ("track_low_thresh", args.low_thresh),
        ("new_track_thresh", args.new_thresh),
        ("track_buffer", args.buffer),
    ):
        if value is not None:
            cfg[key] = value
    if args.tracker == "botsort":
        cfg["gmc_method"] = args.gmc
        cfg["with_reid"] = args.reid
    path = out_dir / "tracker.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--name", required=True, help="run name, used as folder name")
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument(
        "--coco", action="store_true", help="model uses COCO classes: remap to ours"
    )
    ap.add_argument("--split", default="val")
    ap.add_argument("--src", type=Path, default=Path("data"))
    ap.add_argument("--tracker", default="botsort", choices=["botsort", "bytetrack"])
    ap.add_argument(
        "--tracker-yaml", help="custom tracker yaml (overrides --tracker/--gmc/--reid)"
    )
    ap.add_argument(
        "--gmc", default="sparseOptFlow", help="sparseOptFlow, orb, ecc or none"
    )
    ap.add_argument("--reid", action="store_true", help="BoT-SORT appearance matching")
    ap.add_argument(
        "--high-thresh", type=float, help="tracker: first-stage score (default 0.25)"
    )
    ap.add_argument(
        "--low-thresh", type=float, help="tracker: second-stage score (default 0.1)"
    )
    ap.add_argument(
        "--new-thresh",
        type=float,
        help="tracker: min score to START a track (default 0.25)",
    )
    ap.add_argument(
        "--buffer", type=int, help="tracker: frames a lost track is kept (default 30)"
    )
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument(
        "--conf",
        type=float,
        default=0.1,
        help="low on purpose: trackers use low scores",
    )
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-seqs", type=int, help="debug: only the first N sequences")
    args = ap.parse_args()

    if args.low_thresh is not None and args.conf > args.low_thresh:
        print(
            f"Note: --conf {args.conf} is above --low-thresh {args.low_thresh}, so the detector removes those boxes first"
        )
    out = Path("runs/track") / args.name
    if out.exists():
        raise SystemExit(f"{out} already exists: delete it or pick another --name")
    (out / "preds").mkdir(parents=True)
    tracker_yaml = make_tracker_yaml(args, out)

    model = YOLO(args.model)
    model.predict(
        np.zeros((args.imgsz, args.imgsz, 3), np.uint8),
        imgsz=args.imgsz,
        device=args.device,
        verbose=False,
    )  # warm-up, so speed isn't skewed
    classes = list(COCO_TO_OURS) if args.coco else None

    seqs = sorted((args.src / args.split / "sequences").iterdir())[: args.max_seqs]
    n_frames, t_total = 0, 0.0
    for seq in seqs:
        rows, n = [], 0
        # persist=True: on a folder of images every file has a new path, and with persist=False
        # Ultralytics would reset the tracker on every frame. A fresh predictor per sequence
        # gives a fresh tracker, so state is not carried over between sequences.
        model.predictor = None
        t0 = time.perf_counter()
        for r in model.track(
            source=str(seq),
            stream=True,
            persist=True,
            tracker=tracker_yaml,
            imgsz=args.imgsz,
            conf=args.conf,
            classes=classes,
            device=args.device,
            verbose=False,
        ):
            n += 1
            if r.boxes is None or r.boxes.id is None:
                continue
            frame = int(Path(r.path).stem)
            xyxy = r.boxes.xyxy.cpu().numpy()
            for (x1, y1, x2, y2), i, c, k in zip(
                xyxy,
                r.boxes.id.int().tolist(),
                r.boxes.conf.tolist(),
                r.boxes.cls.int().tolist(),
            ):
                k = COCO_TO_OURS[k] if args.coco else k
                rows.append(
                    f"{frame},{i},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{c:.4f},{k}"
                )
        dt = time.perf_counter() - t0
        (out / "preds" / f"{seq.name}.txt").write_text("\n".join(rows))
        n_frames, t_total = n_frames + n, t_total + dt
        n_ids = len({row.split(",")[1] for row in rows})
        print(
            f"{seq.name}: {n} frames, {len(rows)} boxes, {n_ids} track IDs, {n / dt:.1f} FPS"
        )

    fps = n_frames / t_total
    (out / "config.json").write_text(
        json.dumps(
            {
                **{k: str(v) for k, v in vars(args).items()},
                "ultralytics": ultralytics.__version__,
                "tracker_yaml_used": tracker_yaml,
                "fps_end_to_end": round(fps, 2),
            },
            indent=1,
        )
    )
    print(f"Done: {n_frames} frames, {fps:.1f} FPS end to end -> {out}")


if __name__ == "__main__":
    main()
