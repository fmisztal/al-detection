"""
Build the 20 000-image BDD100K subset used in the thesis, in YOLO format with the five common classes.

Input (download from https://bdd-data.berkeley.edu/, "100K Images" and "Labels"; layout as unpacked):
  <raw>/bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_train.json
  <raw>/bdd100k/bdd100k/images/100k/train/**/*.jpg
Output:
  <out>/images/*.jpg   copies of the subset images
  <out>/labels/*.txt   YOLO labels (one file per image, possibly empty)

The subset is the list in data/bdd100k_subset.txt (the 20 000 images of the thesis). Without --subset the original
selection procedure is used instead: the label list shuffled with random.seed(42), first 20 000 images present on
disk; it gives the same subset only with the same set of downloaded images.

Class mapping: car, bus -> 0 Car; truck -> 1; person -> 2 Pedestrian; rider, bike, motor -> 3 Cyclist; train -> 4 Tram.

  python scripts/prepare_bdd100k.py --raw datasets/bdd_raw --out datasets/bdd_yolo
"""
import argparse
import json
import random
import shutil
from pathlib import Path

from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
LIMIT_IMAGES = 20000
IMG_W, IMG_H = 1280.0, 720.0
CLASS_MAP = {
    "car": 0, "bus": 0,
    "truck": 1,
    "person": 2,
    "rider": 3, "bike": 3, "motor": 3,
    "train": 4,
}


def yolo_lines(item):
    lines = []
    for label in item.get("labels", []):
        if "box2d" not in label or label["category"] not in CLASS_MAP:
            continue
        b = label["box2d"]
        x1, y1, x2, y2 = float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])
        w, h = (x2 - x1) / IMG_W, (y2 - y1) / IMG_H
        cx, cy = (x1 + (x2 - x1) / 2.0) / IMG_W, (y1 + (y2 - y1) / 2.0) / IMG_H
        lines.append(f"{CLASS_MAP[label['category']]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def convert(raw: Path, out: Path, subset_file):
    json_file = raw / "bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_train.json"
    images_dir = raw / "bdd100k/bdd100k/images/100k/train"
    (out / "labels").mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(parents=True, exist_ok=True)

    print("Loading the BDD100K label file...")
    with open(json_file, "r") as f:
        data = json.load(f)
    print("Indexing the images on disk...")
    available = {p.name: p for p in images_dir.rglob("*.jpg")}

    if subset_file:
        wanted = set(Path(subset_file).read_text().split())
        items = [it for it in data if it["name"] in wanted]
        missing = wanted - {it["name"] for it in items if it["name"] in available}
        if missing:
            raise SystemExit(f"{len(missing)} images of the subset are missing on disk, e.g. {sorted(missing)[:3]}")
    else:
        random.seed(42)
        random.shuffle(data)
        items = [it for it in data if it["name"] in available][:LIMIT_IMAGES]

    for item in tqdm(items):
        name = item["name"]
        (out / "labels" / name.replace(".jpg", ".txt")).write_text("\n".join(yolo_lines(item)))
        shutil.copy2(available[name], out / "images" / name)
    print(f"Done: {len(items)} images in {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=Path("datasets/bdd_raw"))
    p.add_argument("--out", type=Path, default=Path("datasets/bdd_yolo"))
    p.add_argument("--subset", default=str(REPO / "data" / "bdd100k_subset.txt"),
                   help="list of the subset images ('' = original seeded selection)")
    a = p.parse_args()
    convert(a.raw, a.out, a.subset or None)
