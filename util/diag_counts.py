"""Compare ground-truth and predicted box counts per class and sequence.

Usage: python util/diag_counts.py --run runs/track/finetuned_best_botsort_gmc
"""
import argparse
from pathlib import Path

import pandas as pd

NAMES = {1: "pedestrian", 4: "car", 5: "van", 6: "truck", 9: "bus"}
PRED_NAMES = dict(enumerate(["pedestrian", "car", "van", "truck", "bus"]))
GT_COLS = "frame id x y w h score cat trunc occ".split()
ap = argparse.ArgumentParser()
ap.add_argument("--run", type=Path, required=True)
ap.add_argument("--src", type=Path, default=Path("data"))
ap.add_argument("--split", default="val")
args = ap.parse_args()

rows = []
for f in sorted((args.src / args.split / "annotations").glob("*.txt")):
    gt = pd.read_csv(f, header=None, usecols=range(10), names=GT_COLS)
    gt = gt[gt.score != 0]
    p = args.run / "preds" / f.name
    pred = pd.read_csv(p, header=None) if p.exists() and p.stat().st_size else pd.DataFrame(columns=range(8))
    for cat, name in NAMES.items():
        rows.append({"seq": f.stem, "class": name, "gt_boxes": int((gt.cat == cat).sum()),
                     "pred_boxes": int((pred[7] == list(PRED_NAMES)[list(NAMES).index(cat)]).sum())})
d = pd.DataFrame(rows)
print(d.pivot(index="seq", columns="class", values=["gt_boxes", "pred_boxes"]).to_string())
print("\nTotals")
print(d.groupby("class")[["gt_boxes", "pred_boxes"]].sum().to_string())
