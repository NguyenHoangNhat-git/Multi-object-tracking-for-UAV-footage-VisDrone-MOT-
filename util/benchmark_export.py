"""Time detector-only inference (preprocess + model + postprocess, no tracker) for several model files
on the same frames, e.g. a PyTorch .pt against its ONNX export.

Usage:
  python util/benchmark_export.py --models runs/detect/train/weights/best.pt runs/detect/train/weights/best.onnx \
      --imgsz 960 --device 0 cpu --out runs/benchmark_960.csv
"""

import torch
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


def load_frames(src, n):
    paths = sorted(src.glob("*/*.jpg"))
    paths = paths[:: max(1, len(paths) // n)][:n]
    return [cv2.imread(str(p)) for p in paths]


def bench(model_path, frames, imgsz, device, warmup):
    model = YOLO(model_path, task="detect")
    kw = dict(imgsz=imgsz, conf=0.05, device=device, verbose=False)
    for f in frames[:warmup]:
        model.predict(f, **kw)
    times, parts = [], []
    for f in frames:
        t0 = time.perf_counter()
        r = model.predict(f, **kw)[0]
        times.append(time.perf_counter() - t0)
        parts.append(r.speed)  # ms: preprocess, inference, postprocess
    p = pd.DataFrame(parts).mean()
    return {
        "model": Path(model_path).name,
        "size_MB": round(Path(model_path).stat().st_size / 1e6, 1),
        "imgsz": imgsz,
        "device": device,
        "ms_per_frame": round(np.mean(times) * 1e3, 1),
        "FPS": round(1 / np.mean(times), 1),
        "preprocess_ms": round(p["preprocess"], 1),
        "inference_ms": round(p["inference"], 1),
        "postprocess_ms": round(p["postprocess"], 1),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", nargs="+", default=["0"], help="e.g. 0 cpu")
    ap.add_argument("--src", type=Path, default=Path("data/val/sequences"))
    ap.add_argument("--n", type=int, default=200, help="number of frames timed")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--out", type=Path, default=Path("runs/benchmark.csv"))
    args = ap.parse_args()

    frames = load_frames(args.src, args.n + args.warmup)
    rows = [
        bench(
            m, frames[: args.warmup] + frames[args.warmup :], args.imgsz, d, args.warmup
        )
        for d in args.device
        for m in args.models
    ]
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
