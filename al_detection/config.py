"""
Protocol of the main experiment (all six strategies, both datasets).

The values are module attributes so that scripts can override them (e.g. scripts/run_experiment.py --debug);
the engine and the strategies read them at call time.
"""
from pathlib import Path

# --- Active learning loop ---
TOTAL_LOOPS = 25          # loop 0 (start set) + 24 acquisition rounds
INITIAL_SIZE_PCT = 0.02   # start set: 2% of the non-test images
STEP_SIZE_PCT = 0.03      # each round adds 3% of the non-test images
TEST_SET_SIZE = 2000      # fixed test set, the same for all strategies
SPLIT_SEED = 42           # seed of the test/start/pool split (shared by all strategies)

# --- Training ---
BASE_WEIGHTS = "yolo11n.pt"   # COCO-pretrained YOLO11n
EPOCHS_INITIAL = 50           # loop 0: training from the COCO weights
EPOCHS_FINETUNE = 20          # loops 1+: fine-tuning from best.pt of the previous loop
BATCH = 8
IMGSZ = 640
DEVICE = 0                    # CUDA device used for training, validation and the strategies

# Ultralytics version of the main experiment. Other versions change the training chain (and older ones behave
# differently with forward hooks), so run_experiment.py refuses to start with a different version.
REQUIRED_ULTRALYTICS = "8.4.228"

# --- Debug / smoke-test mode ---
DEBUG_MODE = False   # True: only DEBUG_LIMIT images, 20% of them as test set, 2 epochs per loop
DEBUG_LIMIT = 50

# --- Datasets (YOLO format, see scripts/prepare_kitti.py and scripts/prepare_bdd100k.py) ---
CLASSES = {0: "Car", 1: "Truck", 2: "Pedestrian", 3: "Cyclist", 4: "Tram"}
DATASET_FOLDERS = {"KITTI": "kitti_yolo", "BDD100K": "bdd_yolo"}


def dataset_config(name, datasets_dir="datasets"):
    """Paths and classes of one dataset (KITTI or BDD100K) under `datasets_dir`."""
    base = Path(datasets_dir)
    folder = base / DATASET_FOLDERS[name]
    return {
        "name": name,
        "base_dir": base,
        "img_dir": folder / "images",
        "lbl_dir": folder / "labels",
        "classes": dict(CLASSES),
    }
