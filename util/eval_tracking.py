"""Evaluate tracking predictions per class and per sequence with TrackEval (HOTA, CLEAR, IDF1).

Usage: python util/eval_tracking.py --run runs/track/baseline_lowthr --skip-classes van
       python util/eval_tracking.py --run runs/track/ft_best_lowthr

Protocol (so results are comparable across runs):
 - Each class is evaluated separately, and the table also gives the mean over classes.
 - Predictions inside ignored regions (category 0 / score 0) are dropped
   (>50% of the box inside), as are predictions that overlap (IoU>0.5) a ground-truth
   object of a class we do not evaluate (people, motor, bicycle, ...) or a --skip-classes class.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import trackeval

CLASSES = {"pedestrian": 1, "car": 4, "van": 5, "truck": 6, "bus": 9}  # name -> VisDrone category
OUR_ID = {n: i for i, n in enumerate(CLASSES)}
COLS = "frame id x y w h score cat trunc occ".split()


def read_gt(path):
    return pd.read_csv(path, header=None, usecols=range(10), names=COLS)


def read_pred(path):
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns="frame id x y w h conf cls".split())
    return pd.read_csv(path, header=None, names="frame id x y w h conf cls".split())


def intersection(a, b):
    """a: (N,4) xywh, b: (M,4) xywh -> (N,M) intersection area."""
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    w = np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None])
    h = np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None])
    return np.clip(w, 0, None) * np.clip(h, 0, None)


def filter_preds(pred, gt, dont_care_cats):
    """Drop predictions that fall in ignore regions or on objects we do not evaluate."""
    region = gt[(gt.cat == 0) | (gt.score == 0)]
    other = gt[gt.cat.isin(dont_care_cats) & (gt.score != 0)]
    keep = np.ones(len(pred), bool)
    for frame, idx in pred.groupby("frame").indices.items():
        p = pred.iloc[idx][["x", "y", "w", "h"]].to_numpy(float)
        area = p[:, 2] * p[:, 3]
        bad = np.zeros(len(p), bool)
        r = region[region.frame == frame][["x", "y", "w", "h"]].to_numpy(float)
        if len(r):  # share of the predicted box covered by any ignore region
            bad |= (intersection(p, r) / area[:, None]).max(1) > 0.5
        o = other[other.frame == frame][["x", "y", "w", "h"]].to_numpy(float)
        if len(o):
            inter = intersection(p, o)
            iou = inter / (area[:, None] + (o[:, 2] * o[:, 3])[None] - inter)
            bad |= iou.max(1) > 0.5
        keep[idx] = ~bad
    return pred[keep]


def evaluate_class(name, seqs, run, tmp, dont_care_cats):
    gt_dir, tr_dir = tmp / "gt", tmp / "trackers" / "run" / "data"
    shutil.rmtree(tmp, ignore_errors=True)
    tr_dir.mkdir(parents=True)
    seq_info = {}
    for seq, gt in seqs.items():
        g = gt[(gt.cat == CLASSES[name]) & (gt.score != 0)]
        if g.empty:
            continue  # class absent in this sequence
        (gt_dir / seq / "gt").mkdir(parents=True)
        g.assign(a=1, b=1, c=1)[["frame", "id", "x", "y", "w", "h", "a", "b", "c"]].to_csv(
            gt_dir / seq / "gt" / "gt.txt", header=False, index=False)
        p = read_pred(run / "preds" / f"{seq}.txt")
        p = filter_preds(p[p.cls == OUR_ID[name]], gt, dont_care_cats)
        p.assign(a=-1, b=-1, c=-1)[["frame", "id", "x", "y", "w", "h", "conf", "a", "b", "c"]].to_csv(
            tr_dir / f"{seq}.txt", header=False, index=False)
        seq_info[seq] = int(gt.frame.max())
    if not seq_info:
        return None
    ds = trackeval.datasets.MotChallenge2DBox({
        "GT_FOLDER": str(gt_dir), "TRACKERS_FOLDER": str(tmp / "trackers"), "SKIP_SPLIT_FOL": True,
        "TRACKERS_TO_EVAL": ["run"], "SEQ_INFO": seq_info, "DO_PREPROC": False, "PRINT_CONFIG": False,
        "OUTPUT_FOLDER": None, "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt"})
    ev = trackeval.Evaluator({"PRINT_CONFIG": False, "PRINT_RESULTS": False, "OUTPUT_SUMMARY": False,
                              "OUTPUT_DETAILED": False, "PLOT_CURVES": False, "TIME_PROGRESS": False,
                              "LOG_ON_ERROR": None})
    cfg = {"PRINT_CONFIG": False}
    metrics = [trackeval.metrics.HOTA(cfg), trackeval.metrics.CLEAR(cfg), trackeval.metrics.Identity(cfg)]
    res, _ = ev.evaluate([ds], metrics)
    res = res["MotChallenge2DBox"]["run"]
    rows = {}
    for key, r in res.items():
        r = r["pedestrian"]  # TrackEval's internal class label; ours is `name`
        rows[key] = {"HOTA": r["HOTA"]["HOTA"].mean() * 100, "DetA": r["HOTA"]["DetA"].mean() * 100,
                     "AssA": r["HOTA"]["AssA"].mean() * 100, "IDF1": r["Identity"]["IDF1"] * 100,
                     "MOTA": r["CLEAR"]["MOTA"] * 100, "IDSW": int(r["CLEAR"]["IDSW"])}
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--src", type=Path, default=Path("data"))
    ap.add_argument("--skip-classes", nargs="*", default=[], help="classes not to evaluate (e.g. van for COCO models)")
    args = ap.parse_args()

    eval_classes = [c for c in CLASSES if c not in args.skip_classes]
    if not eval_classes:
        raise SystemExit("Nothing to evaluate")
    kept = {CLASSES[c] for c in eval_classes}
    # Everything that is not an evaluated class counts as "don't care" (people, motor, ... and skipped classes)
    dont_care = [c for c in range(1, 12) if c not in kept]
    seqs = {p.stem: read_gt(p) for p in sorted((args.src / args.split / "annotations").glob("*.txt"))
            if (args.run / "preds" / p.name).exists()}
    print(f"Evaluating {len(seqs)} sequences, classes: {eval_classes}")

    tmp = args.run / "_eval_tmp"
    combined, per_seq = {}, []
    for name in eval_classes:
        rows = evaluate_class(name, seqs, args.run, tmp, dont_care)
        if rows is None:
            continue
        combined[name] = rows.pop("COMBINED_SEQ")
        per_seq += [{"class": name, "seq": s, **v} for s, v in rows.items()]
    shutil.rmtree(tmp, ignore_errors=True)

    table = pd.DataFrame(combined).T
    table.loc["MEAN"] = table.mean()
    table.loc["MEAN", "IDSW"] = table.drop("MEAN").IDSW.sum()  # ID switches are summed, not averaged
    table = table.round(1).astype({"IDSW": int})
    table.to_csv(args.run / "results.csv")
    pd.DataFrame(per_seq).round(1).to_csv(args.run / "per_sequence.csv", index=False)
    print(table.to_string())
    print(f"\nSaved {args.run / 'results.csv'} and per_sequence.csv")


if __name__ == "__main__":
    main()
