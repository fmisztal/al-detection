"""
Oracle: YOLO11n trained once on all non-test images (start set + whole pool) under the same protocol as the
active learning loop: 50 epochs from the COCO weights, then 20 epochs of fine-tuning from best.pt (batch 8,
imgsz 640), evaluated on the same test set (SPLIT_SEED=42, 2000 images). The result after both stages is saved.

Output (in --out, default runs/oracle; same layout as results/oracle and splits/oracle):
  oracle_<dataset>.csv          stage, train_size, epochs_total, mAP50 (all and per class)
  splits/<dataset>/             test.txt, train.txt
The thesis results are in results/oracle/. On BDD100K the oracle is saturated; on KITTI it is still improving
in the last epoch, so it is only a reference point, not an upper bound.

  python scripts/oracle_baseline.py [--datasets KITTI BDD100K]
"""
import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from al_detection import config, data  # noqa: E402
from al_detection.engine import _WORKERS  # noqa: E402



def _per_class(metrics, num_classes):
    out = [0.0] * num_classes
    if hasattr(metrics.box, "ap_class_index") and hasattr(metrics.box, "ap50"):
        for i, class_idx in enumerate(metrics.box.ap_class_index):
            if int(class_idx) < num_classes:
                out[int(class_idx)] = float(metrics.box.ap50[i])
    return out


def run_oracle(dataset_cfg, out_dir):
    from ultralytics import YOLO
    name = dataset_cfg["name"]
    print(f"\n{'=' * 55}\nORACLE: {name}\n{'=' * 55}")
    train_set, pool_set, test_set = data.setup_files(dataset_cfg)
    if len(test_set) != config.TEST_SET_SIZE or not pool_set:
        raise SystemExit(f"No data found in {dataset_cfg['lbl_dir']}")
    all_train = sorted(train_set + pool_set)   # order does not matter for training, but is reproducible

    test_md5 = hashlib.md5("\n".join(sorted(test_set)).encode()).hexdigest()[:8]
    print(f"Train (oracle): {len(all_train)} | Test: {len(test_set)} | MD5(sorted test): {test_md5}")
    splits_dir = out_dir / "splits" / name
    splits_dir.mkdir(parents=True, exist_ok=True)
    (splits_dir / "test.txt").write_text("\n".join(test_set) + "\n")
    (splits_dir / "train.txt").write_text("\n".join(all_train) + "\n")

    yaml_file = data.create_yaml(all_train, test_set, dataset_cfg, out_dir / "work" / name)
    project_dir = (out_dir / "train" / name).absolute()
    class_names = list(dataset_cfg["classes"].values())

    rows, total_epochs = [], 0
    stages = [("cold", config.BASE_WEIGHTS, config.EPOCHS_INITIAL),
              ("ft", str(project_dir / "oracle_cold" / "weights" / "best.pt"), config.EPOCHS_FINETUNE)]
    for stage, weights, epochs in stages:
        model = YOLO(weights)
        model.train(data=yaml_file, epochs=epochs, imgsz=config.IMGSZ, batch=config.BATCH,
                    project=str(project_dir), name=f"oracle_{stage}",
                    exist_ok=True, verbose=False, device=config.DEVICE, workers=_WORKERS)
        metrics = model.val(data=yaml_file, verbose=False, device=config.DEVICE)
        total_epochs += epochs
        m50 = float(metrics.box.map50)
        print(f"  [{stage}] total epochs {total_epochs}: mAP50 = {m50:.4f}")
        rows.append([stage, len(all_train), total_epochs, m50] + _per_class(metrics, len(class_names)))

    out_csv = out_dir / f"oracle_{name}.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "train_size", "epochs_total", "mAP50_All"] + [f"mAP50_{c}" for c in class_names])
        w.writerows(rows)
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["KITTI", "BDD100K"], choices=list(config.DATASET_FOLDERS))
    p.add_argument("--datasets-dir", type=Path, default=Path(os.environ.get("DATASETS_DIR", REPO / "datasets")))
    p.add_argument("--out", type=Path, default=REPO / "runs" / "oracle")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for ds in a.datasets:
        run_oracle(config.dataset_config(ds, a.datasets_dir), a.out)
