"""The active learning loop: train, evaluate, select, repeat."""
import csv
import platform
from pathlib import Path

from ultralytics import YOLO

from . import config, data, strategies

# On Windows, dataloader workers are spawned processes with a large start-up cost; on Linux they are forked.
_WORKERS = 0 if platform.system() == "Windows" else 4


def count_objects_in_set(file_list, lbl_dir):
    total_objects = 0
    for img_file in file_list:
        lbl_path = lbl_dir / (img_file.rsplit(".", 1)[0] + ".txt")
        if lbl_path.exists():
            with open(lbl_path, "r") as f:
                total_objects += sum(1 for line in f if line.strip())
    return total_objects


def run_experiment(strategy_name, strategy_fn, dataset_cfg, out_dir="runs/main"):
    """
    Run TOTAL_LOOPS loops of one strategy on one dataset.

    Writes into out_dir (same layout as results/<run>/ and splits/<run>/ of the repository):
      results_<dataset>_<strategy>.csv          one row per loop: labeled-set size, objects, mAP50 (all, per class)
      splits/<dataset>_<strategy>/              test.txt and the labeled set after every loop (train_loop_XX.txt)
      train/<dataset>/<strategy>_loop_<n>/      Ultralytics training directories (weights/best.pt of every loop)
      work/<dataset>_<strategy>/                temporary image lists and dataset YAML
    """
    name = dataset_cfg["name"]
    print(f"\n{'=' * 50}\nEXPERIMENT: {strategy_name} | DATASET: {name}\n{'=' * 50}")
    out_dir = Path(out_dir)
    work_dir = out_dir / "work" / f"{name}_{strategy_name}"
    strategies.WORK_DIR = work_dir

    train_set, pool_set, test_set = data.setup_files(dataset_cfg)
    step_count = max(1, int((len(train_set) + len(pool_set)) * config.STEP_SIZE_PCT))

    project_dir = (out_dir / "train" / name).absolute()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"results_{name}_{strategy_name}.csv"

    splits_dir = out_dir / "splits" / f"{name}_{strategy_name}"
    splits_dir.mkdir(parents=True, exist_ok=True)
    (splits_dir / "test.txt").write_text("\n".join(test_set) + "\n")

    class_names = list(dataset_cfg["classes"].values())
    num_classes = len(class_names)
    with open(csv_path, mode="w", newline="") as file:
        csv.writer(file).writerow(["Loop", "Train_Size", "Objects_Count", "mAP50_All"]
                                  + [f"mAP50_{c}" for c in class_names])

    model_path = config.BASE_WEIGHTS
    for loop in range(config.TOTAL_LOOPS):
        obj_count = count_objects_in_set(train_set, dataset_cfg["lbl_dir"])
        print(f"\n--- LOOP {loop + 1}/{config.TOTAL_LOOPS} | images: {len(train_set)} (objects: {obj_count}) ---")

        yaml_file = data.create_yaml(train_set, test_set, dataset_cfg, work_dir)
        (splits_dir / f"train_loop_{loop:02d}.txt").write_text("\n".join(train_set) + "\n")

        if loop > 0:   # fine-tune from the best weights of the previous loop
            model_path = str(project_dir / f"{strategy_name}_loop_{loop - 1}" / "weights" / "best.pt")

        model = YOLO(model_path)
        epochs = 2 if config.DEBUG_MODE else (config.EPOCHS_INITIAL if loop == 0 else config.EPOCHS_FINETUNE)
        model.train(
            data=yaml_file, epochs=epochs, imgsz=config.IMGSZ, batch=config.BATCH,
            project=str(project_dir), name=f"{strategy_name}_loop_{loop}",
            exist_ok=True, verbose=False, device=config.DEVICE, workers=_WORKERS,
        )

        # Note: best.pt is chosen by Ultralytics on the validation set given in the YAML, i.e. the test set.
        metrics = model.val(data=yaml_file, verbose=False, device=config.DEVICE)
        all_map50 = metrics.box.map50
        maps_per_class = [0.0] * num_classes
        if hasattr(metrics.box, "ap_class_index") and hasattr(metrics.box, "ap50"):
            for i, class_idx in enumerate(metrics.box.ap_class_index):
                if class_idx < num_classes:
                    maps_per_class[class_idx] = metrics.box.ap50[i]
        print(f"--> mAP50 (all classes): {all_map50:.4f}")

        with open(csv_path, mode="a", newline="") as file:
            csv.writer(file).writerow([loop, len(train_set), obj_count, all_map50] + maps_per_class)

        if loop < config.TOTAL_LOOPS - 1:
            new_samples, remaining_pool = strategy_fn(
                model, pool_set, step_count, img_dir=dataset_cfg["img_dir"], train_set=train_set,
            )
            train_set.extend(new_samples)
            pool_set = remaining_pool
            print(f"--> added {len(new_samples)} images to the labeled set")

    print(f"\nFinished: {strategy_name} on {name}. Results: {csv_path}")
    return csv_path
