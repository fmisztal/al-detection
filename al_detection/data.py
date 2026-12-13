"""Dataset split and the YAML file consumed by Ultralytics."""
import os
import random
from pathlib import Path

import yaml

from . import config


def setup_files(dataset_cfg):
    """
    Split the images that have a label file into (start set, pool, test set).

    The file list is sorted and shuffled with random.Random(SPLIT_SEED), so every strategy gets the same
    test set and start set. The first TEST_SET_SIZE images form the test set, the next INITIAL_SIZE_PCT
    of the remaining ones the start set, the rest the unlabeled pool.
    """
    all_files = []
    lbl_dir = dataset_cfg["lbl_dir"]
    img_dir = dataset_cfg["img_dir"]

    if not lbl_dir.exists():
        print(f"ERROR: directory does not exist: {lbl_dir}")
        return [], [], []

    for lbl_file in os.listdir(lbl_dir):
        if not lbl_file.endswith(".txt"):
            continue
        # BDD100K images are JPG, KITTI images PNG
        img_file_jpg = lbl_file.replace(".txt", ".jpg")
        img_file_png = lbl_file.replace(".txt", ".png")
        if (img_dir / img_file_jpg).exists():
            all_files.append(img_file_jpg)
        elif (img_dir / img_file_png).exists():
            all_files.append(img_file_png)

    all_files.sort()  # os.listdir does not guarantee any order
    random.Random(config.SPLIT_SEED).shuffle(all_files)

    if config.DEBUG_MODE:
        all_files = all_files[:config.DEBUG_LIMIT]
        test_size = int(len(all_files) * 0.2)
    else:
        test_size = config.TEST_SET_SIZE

    test_files = all_files[:test_size]
    remaining = all_files[test_size:]

    init_count = max(1, int(len(remaining) * config.INITIAL_SIZE_PCT))
    train_files = remaining[:init_count]
    pool_files = remaining[init_count:]

    return train_files, pool_files, test_files


def create_yaml(train_list, test_list, dataset_cfg, work_dir):
    """Write the train/val image lists and the dataset YAML into work_dir; return the YAML path."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    train_txt = (work_dir / "train_list.txt").absolute()
    val_txt = (work_dir / "val_list.txt").absolute()

    with open(train_txt, "w") as f:
        for img in train_list:
            f.write(str((dataset_cfg["img_dir"] / img).absolute()) + "\n")

    with open(val_txt, "w") as f:
        for img in test_list:
            f.write(str((dataset_cfg["img_dir"] / img).absolute()) + "\n")

    data = {
        "path": str(dataset_cfg["base_dir"].absolute()),
        "train": str(train_txt),
        "val": str(val_txt),
        "names": dataset_cfg["classes"],
    }
    yaml_path = (work_dir / "current_config.yaml").absolute()
    with open(yaml_path, "w") as f:
        yaml.dump(data, f)
    return str(yaml_path)
