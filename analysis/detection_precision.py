"""
Control measurement of chapter 5 (aggregation of uncertainty scores): what share of low-confidence detections
lies on a real object.

Model: loop-0 checkpoint of the main experiment (<checkpoints>/<prefix>_BADGE_L00.pt; loop 0 is shared by all strategies:
same start set and test set, SPLIT_SEED=42).
Data: the whole common test set (2000 images) of KITTI and BDD100K.
Detections: predict with conf=0.1, imgsz=640 (NMS and other settings: Ultralytics defaults).
Hit: the detection has IoU >= 0.5 with at least one ground-truth box of the same class (no one-to-one matching:
this measures the share of detections lying on a real object, not precision in the mAP sense).
Confidence bins: [0.1, 0.3) and [0.3, 1].

Ultralytics version: the thesis table was computed with 8.4.228, the version of the main experiment (the version
the strategies ran with). The detections depend on the version: with the same weights, 8.4.14 returns about 60% more
detections in [0.1, 0.3) and gives other hit rates. The script therefore refuses another version unless
--any-ultralytics is given. The device does not matter (CPU and GPU give the same counts).

Output: table-5-1 in results/tables (or --tables) and a printed summary.

  python analysis/detection_precision.py --datasets <dir> --checkpoints <dir> [--lang pl]
"""
import argparse
from pathlib import Path

import numpy as np

import common as C

CONF_MIN, CONF_SPLIT, IOU_HIT = 0.1, 0.3, 0.5
BINS = [("bin_low", CONF_MIN, CONF_SPLIT), ("bin_high", CONF_SPLIT, 1.01)]
PRE = {"KITTI": "KITTI", "BDD100K": "BDD"}
FOLDER = {"KITTI": "kitti_yolo", "BDD100K": "bdd_yolo"}


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def load_gt(lbl, w, h):
    """Ground-truth classes and boxes (xyxy, pixels) from a YOLO label file."""
    if not lbl.exists() or lbl.stat().st_size == 0:
        return np.zeros(0), np.zeros((0, 4))
    gt = np.loadtxt(lbl, ndmin=2)
    box = np.c_[(gt[:, 1] - gt[:, 3] / 2) * w, (gt[:, 2] - gt[:, 4] / 2) * h,
                (gt[:, 1] + gt[:, 3] / 2) * w, (gt[:, 2] + gt[:, 4] / 2) * h]
    return gt[:, 0], box


def measure(ds, checkpoints):
    from ultralytics import YOLO
    files = (C.splits_dir(ds, "Random") / "test.txt").read_text().split()
    data = C.DATASETS_DIR / FOLDER[ds]
    model = YOLO(str(checkpoints / f"{PRE[ds]}_BADGE_L00.pt"))
    conf_all, hit_all = [], []
    for f in files:
        r = model.predict(str(data / "images" / f), conf=CONF_MIN, imgsz=640, verbose=False)[0]
        h, w = r.orig_shape
        gcls, gbox = load_gt(data / "labels" / (Path(f).stem + ".txt"), w, h)
        b = r.boxes.xyxy.cpu().numpy(); c = r.boxes.conf.cpu().numpy(); k = r.boxes.cls.cpu().numpy()
        if len(b) == 0:
            continue
        hit = np.zeros(len(b), bool)
        if len(gbox):
            hit = ((iou(b, gbox) >= IOU_HIT) & (k[:, None] == gcls[None, :])).any(axis=1)
        conf_all.append(c); hit_all.append(hit)
    conf_all, hit_all = np.concatenate(conf_all), np.concatenate(hit_all)
    rows = []
    for key, lo, hi in BINS:
        m = (conf_all >= lo) & (conf_all < hi)
        n, t = int(m.sum()), int(hit_all[m].sum())
        rows.append([ds, C.text(key), len(files), n, t, round(t / max(n, 1), 3)])
        print(f"{ds:8s} {C.text(key):8s} images {len(files)}  detections {n:6d}  hits {t:6d}  rate {t / max(n, 1):.3f}")
    return rows


def main(checkpoints):
    C.write_table("5-1", measure("KITTI", checkpoints) + measure("BDD100K", checkpoints))


if __name__ == "__main__":
    p = C.add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--checkpoints", type=Path, default=C.REPO / "checkpoints",
                   help="directory with the main-experiment checkpoints (default ./checkpoints)")
    p.add_argument("--any-ultralytics", action="store_true",
                   help="allow an Ultralytics version other than the one of the main experiment")
    args = p.parse_args()
    C.apply_common_args(args)
    import sys
    import ultralytics
    sys.path.insert(0, str(C.REPO))
    from al_detection import config
    if ultralytics.__version__ != config.REQUIRED_ULTRALYTICS and not args.any_ultralytics:
        raise SystemExit(f"Ultralytics {ultralytics.__version__} installed, table 5.1 was computed with "
                         f"{config.REQUIRED_ULTRALYTICS} (or pass --any-ultralytics)")
    main(args.checkpoints)
