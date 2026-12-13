"""
Evaluation of trained checkpoints on test sets outside the active learning loop (no further training).

Targets (--targets):
  bdd_val    official BDD100K validation set (10 000 images); clean for all strategies (the 20k subset is from train)
  kitti_test KITTI test set with SPLIT_SEED=42 (2000 images); for the BDD100K models a foreign dataset
  argoverse  Argoverse-HD validation set, every N-th frame of each sequence (default every 10th); a third domain

Every checkpoint (source dataset x strategy x run x loop) is evaluated on every target, so one table gives both
in-domain evaluation and transfer between domains. Output: <out>/eval_<target>.csv (rows are appended; rows already
computed are skipped, so the script can be interrupted and resumed). The thesis results are in results/external/.

Classes: all targets use the ontology 0 Car, 1 Truck, 2 Pedestrian, 3 Cyclist, 4 Tram. A class absent from a target
(e.g. Tram in Argoverse) has AP = NaN and does not enter the means. Columns:
  mAP50_present  mean over the classes present in the target (Ultralytics' map50)
  mAP50_CTP      mean of Car/Truck/Pedestrian, the only classes defined the same way in all three datasets
                 (Cyclist in Argoverse = box of the bicycle only, without the rider; Tram only in KITTI/BDD100K)

Checkpoints are looked up as
  <runs>/<run>/train/<dataset>/<strategy>_loop_<n>/weights/best.pt   (output of scripts/run_experiment.py)
  <checkpoints>/<prefix>_<strategy>_L<nn>.pt                          (released checkpoints of the main
                                                                       experiment, prefix KITTI/BDD)
Column "run" of the thesis results: main, replica (repetition of BADGE on KITTI) and coreset_ignoring_labeled_set
(CoreSet with the embedding bug, thesis section 6.5).

Examples:
  python scripts/evaluate_external.py --prepare bdd_val argoverse            # build the targets (once)
  python scripts/evaluate_external.py --targets bdd_val kitti_test --runs-names main --loops 0 4 8 12 16 20 24
  python scripts/evaluate_external.py --list                                 # show available checkpoints
"""
import argparse
import csv
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
CLASS_NAMES = {0: "Car", 1: "Truck", 2: "Pedestrian", 3: "Cyclist", 4: "Tram"}
CTP = ["Car", "Truck", "Pedestrian"]
STRATEGIES = ["Random", "LeastConfidence", "Entropy", "CoreSet", "BADGE", "Consistency"]
CKPT_NAME = {"LeastConfidence": "LeastConf"}   # abbreviation used in the released checkpoint names
PREFIX = {"KITTI": "KITTI", "BDD100K": "BDD"}
SOURCE_DATASETS = ["BDD100K", "KITTI"]

# Mappings to the common ontology. BDD100K exactly as in prepare_bdd100k.py (bus->Car, rider/bike/motor->Cyclist).
BDD_CLASS_MAP = {"car": 0, "bus": 0, "truck": 1, "person": 2, "rider": 3, "bike": 3, "motor": 3, "train": 4}
# Argoverse-HD categories: person0 bicycle1 car2 motorcycle3 bus4 truck5 traffic_light6 stop_sign7
ARGO_CLASS_MAP = {0: 2, 1: 3, 2: 0, 3: 3, 4: 0, 5: 1}

DATASETS = REPO / "datasets"   # set from the command line


def eval_dir():
    return DATASETS / "eval"


# ── Preparing the targets ────────────────────────────────────────────────────────
def _link_or_copy(src: Path, dst: Path):
    if dst.exists():
        return
    try:
        os.link(src, dst)   # hard link: no extra disk space
    except OSError:
        shutil.copy2(src, dst)


def _write_list(name, image_paths):
    lst = eval_dir() / name / "images.txt"
    lst.parent.mkdir(parents=True, exist_ok=True)
    lst.write_text("\n".join(str(p) for p in image_paths) + "\n", encoding="utf-8")
    return lst


def prepare_bdd_val():
    raw = DATASETS / "bdd_raw"
    js = raw / "bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_val.json"
    img_src = raw / "bdd100k/bdd100k/images/100k/val"
    out_img, out_lbl = eval_dir() / "bdd_val/images", eval_dir() / "bdd_val/labels"
    out_img.mkdir(parents=True, exist_ok=True); out_lbl.mkdir(parents=True, exist_ok=True)
    paths = []
    for item in json.loads(js.read_text(encoding="utf-8")):
        src = img_src / item["name"]
        if not src.exists():
            continue
        lines = []
        for lab in item.get("labels") or []:
            if "box2d" not in lab or lab["category"] not in BDD_CLASS_MAP:
                continue
            b = lab["box2d"]; x1, y1, x2, y2 = float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])
            w, h = (x2 - x1) / 1280.0, (y2 - y1) / 720.0
            if w <= 0 or h <= 0:
                continue
            lines.append(f"{BDD_CLASS_MAP[lab['category']]} {(x1 + x2) / 2560.0:.6f} {(y1 + y2) / 1440.0:.6f} {w:.6f} {h:.6f}")
        dst = out_img / item["name"]
        _link_or_copy(src, dst)
        (out_lbl / (Path(item["name"]).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        paths.append(dst)
    return _write_list("bdd_val", paths)


def prepare_kitti_test():
    """KITTI test set with SPLIT_SEED=42 (identical in all runs of the main experiment)."""
    names = (REPO / "splits/main/KITTI_Random/test.txt").read_text().split()
    img_dir = DATASETS / "kitti_yolo/images"
    return _write_list("kitti_test", [img_dir / n for n in names])


def prepare_argoverse(every=10):
    """
    Expected layout (Argoverse-HD-Full package extracted to <datasets>/argoverse_raw/):
      Argoverse-HD/annotations/val.json
      Argoverse-1.1/tracking/<sequence>/ring_front_center/*.jpg
    Takes every `every`-th frame of each sequence (neighbouring video frames are nearly identical).
    """
    raw = DATASETS / "argoverse_raw"
    js = next(raw.rglob("Argoverse-HD/annotations/val.json"), None)
    if js is None:
        raise SystemExit(f"Argoverse-HD/annotations/val.json not found in {raw}")
    a = json.loads(js.read_text(encoding="utf-8"))
    tracking = js.parents[2] / "Argoverse-1.1" / "tracking"
    W, H = 1920.0, 1200.0
    boxes = defaultdict(list)
    for an in a["annotations"]:
        c = ARGO_CLASS_MAP.get(an["category_id"])
        if c is None or an.get("iscrowd") or an.get("ignore"):   # crowd boxes skipped, as in Ultralytics' COCO converter
            continue
        x, y, w, h = an["bbox"]
        if w <= 0 or h <= 0:
            continue
        boxes[an["image_id"]].append(f"{c} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
    by_seq = defaultdict(list)
    for img in a["images"]:
        by_seq[img["sid"]].append(img)
    out_img, out_lbl = eval_dir() / "argoverse/images", eval_dir() / "argoverse/labels"
    out_img.mkdir(parents=True, exist_ok=True); out_lbl.mkdir(parents=True, exist_ok=True)
    paths, missing = [], 0
    for sid, imgs in sorted(by_seq.items()):
        for img in sorted(imgs, key=lambda i: i["id"])[::every]:
            src = tracking / a["seq_dirs"][sid] / img["name"]
            if not src.exists():
                missing += 1
                continue
            stem = f"s{sid:03d}_{Path(img['name']).stem}"   # frame names repeat across sequences
            dst = out_img / f"{stem}.jpg"
            _link_or_copy(src, dst)
            lines = boxes.get(img["id"], [])
            (out_lbl / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            paths.append(dst)
    if missing:
        print(f"  WARNING: {missing} annotated frames not found on disk")
    return _write_list("argoverse", paths)


PREPARERS = {"bdd_val": prepare_bdd_val, "kitti_test": prepare_kitti_test, "argoverse": prepare_argoverse}


def target_yaml(name):
    lst = eval_dir() / name / "images.txt"
    if not lst.exists():
        print(f"[{name}] preparing the target...")
        lst = PREPARERS[name]()
    y = eval_dir() / name / "data.yaml"
    names = "\n".join(f"  {k}: {v}" for k, v in CLASS_NAMES.items())
    y.write_text(f"path: {eval_dir() / name}\ntrain: {lst}\nval: {lst}\nnames:\n{names}\n", encoding="utf-8")
    return y, lst


# ── Checkpoints ──────────────────────────────────────────────────────────────────
def find_checkpoint(runs, ckpts, ds, strat, run, loop):
    p = runs / run / "train" / ds / f"{strat}_loop_{loop}" / "weights" / "best.pt"
    if p.exists():
        return p
    if run != "main":   # released checkpoints belong to the main experiment
        return None
    p = ckpts / f"{PREFIX[ds]}_{CKPT_NAME.get(strat, strat)}_L{loop:02d}.pt"
    return p if p.exists() else None


def train_size(runs, ds, strat, run, loop):
    for f in [runs / run / f"results_{ds}_{strat}.csv", REPO / "results" / run / f"results_{ds}_{strat}.csv"]:
        if f.exists():
            for r in csv.DictReader(open(f)):
                if int(r["Loop"]) == loop:
                    return int(r["Train_Size"])
    return ""


# ── Evaluation ───────────────────────────────────────────────────────────────────
FIELDS = ["source", "strategy", "run", "loop", "train_size", "target", "n_images",
          "mAP50_present", "mAP50_CTP"] + [f"AP50_{n}" for n in CLASS_NAMES.values()] + ["checkpoint"]


def evaluate(pt, yaml_path, workers, batch, tmp):
    from ultralytics import YOLO
    m = YOLO(str(pt)).val(data=str(yaml_path), imgsz=640, batch=batch, device=0, workers=workers,
                          verbose=False, plots=False, project=str(tmp), name="val", exist_ok=True)
    ap = {n: float("nan") for n in CLASS_NAMES.values()}
    for i, c in enumerate(m.box.ap_class_index):   # only classes present in the target labels
        if int(c) in CLASS_NAMES:
            ap[CLASS_NAMES[int(c)]] = float(m.box.ap50[i])
    return float(m.box.map50), ap


def main():
    global DATASETS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--targets", nargs="+", default=["bdd_val", "kitti_test"], choices=list(PREPARERS))
    p.add_argument("--sources", nargs="+", default=SOURCE_DATASETS, choices=SOURCE_DATASETS)
    p.add_argument("--strategies", nargs="+", default=STRATEGIES, choices=STRATEGIES)
    p.add_argument("--runs-names", nargs="+", default=["main"], help="runs to evaluate (directories in --runs)")
    p.add_argument("--loops", nargs="+", type=int, default=[24])
    p.add_argument("--runs", type=Path, default=REPO / "runs", help="output directory of run_experiment.py")
    p.add_argument("--checkpoints", type=Path, default=REPO / "checkpoints", help="released checkpoints")
    p.add_argument("--datasets-dir", type=Path, default=REPO / "datasets")
    p.add_argument("--out", type=Path, default=REPO / "runs" / "external")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--prepare", nargs="+", choices=list(PREPARERS), help="only prepare the targets")
    p.add_argument("--list", action="store_true", help="list the available checkpoints and exit")
    args = p.parse_args()
    DATASETS = args.datasets_dir

    if args.prepare:
        for t in args.prepare:
            target_yaml(t)
        return

    jobs = []
    for ds in args.sources:
        for run in args.runs_names:
            for s in args.strategies:
                for L in args.loops:
                    pt = find_checkpoint(args.runs, args.checkpoints, ds, s, run, L)
                    if pt is not None:
                        jobs.append((ds, s, run, L, pt))
    print(f"Checkpoints: {len(jobs)}")
    for ds, s, run, L, pt in jobs:
        print(f"  {ds:8s} {s:16s} {run:8s} L{L:02d}  {pt}")
    if args.list or not jobs:
        return

    args.out.mkdir(parents=True, exist_ok=True)
    for t in args.targets:
        yaml_path, lst = target_yaml(t)
        n_images = sum(1 for l in lst.read_text(encoding="utf-8").splitlines() if l.strip())
        out = args.out / f"eval_{t}.csv"
        done = set()
        if out.exists():
            done = {(r["source"], r["strategy"], r["run"], r["loop"]) for r in csv.DictReader(open(out, encoding="utf-8"))}
        else:
            with open(out, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(FIELDS)
        for i, (ds, s, run, L, pt) in enumerate(jobs, 1):
            if (ds, s, run, str(L)) in done:
                continue
            m50, ap = evaluate(pt, yaml_path, args.workers, args.batch, args.out / "tmp")
            ctp = np.nanmean([ap[c] for c in CTP])
            with open(out, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([ds, s, run, L, train_size(args.runs, ds, s, run, L), t, n_images,
                                        f"{m50:.5f}", f"{ctp:.5f}"]
                                       + [f"{ap[n]:.5f}" for n in CLASS_NAMES.values()] + [pt.name])
            print(f"[{t} {i}/{len(jobs)}] {ds} {s} {run} L{L:02d}: mAP50 {m50:.4f} | CTP {ctp:.4f}")
        print(f"Saved: {out}")


if __name__ == "__main__":
    sys.exit(main())
