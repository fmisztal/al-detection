"""
Dataset statistics of chapter 6 (experiment configuration).

Reproduces the test/start/pool split exactly as al_detection.data.setup_files with SPLIT_SEED=42 (main experiment)
and checks it against the lists saved by the BADGE run. Counts images and objects per class in each part and in
the external evaluation sets (<datasets>/eval/), and for BDD100K also the scene attributes (time of day, weather,
scene type) from the official label file.

Output: table-6-1 (counts) and table-6-2 (BDD100K attributes) in results/tables (or --tables).

  python analysis/dataset_stats.py --datasets <dir> [--lang pl]
"""
import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path

import common as C
from common import CLASSES

SPLIT_SEED, TEST_SIZE, INIT_PCT = 42, 2000, 0.02


def split_files(ds_dir: Path):
    """Same algorithm as data_utils.setup_files (sorted list, random.Random(seed).shuffle)."""
    img, lbl = ds_dir / "images", ds_dir / "labels"
    files = []
    for f in os.listdir(lbl):
        if not f.endswith(".txt"):
            continue
        for ext in (".jpg", ".png"):
            if (img / (f[:-4] + ext)).exists():
                files.append(f[:-4] + ext)
                break
    files.sort()
    random.Random(SPLIT_SEED).shuffle(files)
    test, rest = files[:TEST_SIZE], files[TEST_SIZE:]
    k = max(1, int(len(rest) * INIT_PCT))
    return files, test, rest[:k], rest[k:]


def count(label_paths):
    obj, img, empty = Counter(), Counter(), 0
    for p in label_paths:
        cls = [int(l.split()[0]) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
        empty += not cls
        obj.update(cls)
        img.update(set(cls))
    return obj, img, empty


def row(dataset, part, n_img, obj, img, empty):
    r = [dataset, part, n_img, sum(obj.values()), round(sum(obj.values()) / n_img, 2), empty]
    for c in range(len(CLASSES)):
        r += [obj[c], img[c]]
    return r


def main():
    rows = []
    bdd_test = None
    for ds, folder in [("KITTI", "kitti_yolo"), ("BDD100K", "bdd_yolo")]:
        d = C.DATASETS_DIR / folder
        allf, test, start, pool = split_files(d)
        run = C.splits_dir(ds, "BADGE")
        run_test = set((run / "test.txt").read_text().split())
        run_start = set((run / "train_loop_00.txt").read_text().split())
        assert run_test == set(test) and run_start == set(start), f"{ds}: split differs from the saved run lists"
        if ds == "BDD100K":
            bdd_test = set(test)
        for part, names in [("whole", allf), ("test", test), ("start", start), ("pool_part", pool)]:
            lp = [d / "labels" / (n.rsplit(".", 1)[0] + ".txt") for n in names]
            rows.append(row(ds, C.text(part), len(names), *count(lp)))
    for target, name in [("bdd_val", "bdd_val"), ("argoverse", "argoverse_val")]:
        # images.txt lists the evaluation images (written by scripts/evaluate_external.py); only file names are
        # used, so the list stays valid when the datasets directory is moved.
        base = C.DATASETS_DIR / "eval" / target
        names = [Path(l.replace("\\", "/")).name
                 for l in (base / "images.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        lp = [base / "labels" / (Path(n).stem + ".txt") for n in names]
        rows.append(row(C.text(name), C.text("external_eval"), len(names), *count(lp)))
    C.write_table("6-1", rows)

    # Scene attributes of BDD100K (official image tags): the 20 000-image subset and its test set
    bdd_json = C.DATASETS_DIR / "bdd_raw/bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_train.json"
    att = {it["name"]: it.get("attributes", {}) for it in json.loads(bdd_json.read_text(encoding="utf-8"))}
    subset = sorted(os.listdir(C.DATASETS_DIR / "bdd_yolo/images"))
    arows = []
    for key in ["timeofday", "weather", "scene"]:
        for part, names in [("subset", subset), ("test", [n for n in subset if n in bdd_test]),
                            ("full_train", list(att))]:
            c = Counter(att[n].get(key) for n in names)
            for val, k in c.most_common():
                arows.append([key, C.text(part), val, k, round(100 * k / len(names), 1)])
    C.write_table("6-2", arows)


if __name__ == "__main__":
    C.apply_common_args(C.add_common_args(argparse.ArgumentParser(description=__doc__)).parse_args())
    main()
