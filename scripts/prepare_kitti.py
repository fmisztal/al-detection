"""
Convert the KITTI 2D object detection training set (7481 images) to YOLO format with the five common classes.

Input (download from https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d):
  <raw>/images/*.png   left colour images (data_object_image_2/training/image_2)
  <raw>/labels/*.txt   labels (data_object_label_2/training/label_2)
Output:
  <out>/images/*.png   hard links (or copies) of the images
  <out>/labels/*.txt   YOLO labels: class x_center y_center width height (normalised)

Class mapping: Car, Van -> 0 Car; Truck -> 1; Pedestrian, Person_sitting -> 2 Pedestrian; Cyclist -> 3; Tram -> 4.
DontCare and Misc are dropped. Images without any kept object get no label file and are therefore not used.

  python scripts/prepare_kitti.py --raw datasets/kitti_raw --out datasets/kitti_yolo
"""
import argparse
import os
import shutil
from pathlib import Path

import cv2
from tqdm import tqdm

CLASS_MAP = {
    "Car": 0, "Van": 0,
    "Truck": 1,
    "Pedestrian": 2, "Person_sitting": 2,
    "Cyclist": 3,
    "Tram": 4,
}


def convert(raw: Path, out: Path):
    raw_images, raw_labels = raw / "images", raw / "labels"
    out_images, out_labels = out / "images", out / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    for filename in tqdm(sorted(f for f in os.listdir(raw_labels) if f.endswith(".txt"))):
        img_path = raw_images / filename.replace(".txt", ".png")
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        height, width, _ = img.shape

        yolo_lines = []
        for line in (raw_labels / filename).read_text().splitlines():
            parts = line.strip().split()
            if not parts or parts[0] not in CLASS_MAP:
                continue
            # KITTI box: left, top, right, bottom in pixels
            x1, y1, x2, y2 = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
            dw, dh = 1.0 / width, 1.0 / height
            w, h = x2 - x1, y2 - y1
            x_center, y_center = x1 + w / 2.0, y1 + h / 2.0
            yolo_lines.append(f"{CLASS_MAP[parts[0]]} {x_center * dw:.6f} {y_center * dh:.6f} {w * dw:.6f} {h * dh:.6f}")

        if yolo_lines:
            (out_labels / filename).write_text("\n".join(yolo_lines))
            dst = out_images / img_path.name
            if not dst.exists():
                try:
                    os.link(img_path, dst)
                except OSError:
                    shutil.copy2(img_path, dst)
    print(f"Done: {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=Path("datasets/kitti_raw"))
    p.add_argument("--out", type=Path, default=Path("datasets/kitti_yolo"))
    a = p.parse_args()
    convert(a.raw, a.out)
