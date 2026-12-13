"""
Per-image features of the main-experiment checkpoints, used by the analysis of chapter 8.

For every checkpoint <name>.pt and every image of the dataset (sorted by file name) it writes
  <name>_emb_norm.npy    (N, 256) L2-normalised SPPF features (global average pooling)
  <name>_badge_mag.npy   (N,)     length of the BADGE gradient embedding ||g|| (same code as the strategy)
  <name>_cls_probs.npy   (N, 5)   per-class maximum sigmoid score q_c used by BADGE
and once per dataset <dataset>_image_paths.txt (image order of the arrays).

  python scripts/extract_embeddings.py --dataset KITTI   [--checkpoints DIR] [--out DIR] [--only KITTI_BADGE_L00]
  python scripts/extract_embeddings.py --dataset BDD100K
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from al_detection import config, strategies  # noqa: E402

DEVICE = 0 if torch.cuda.is_available() else "cpu"
CHUNK = 128   # images per predict() call

# Checkpoints of the main experiment: loop 24 of every strategy and the BADGE chain.
CHECKPOINT_SETS = {
    "KITTI": ["KITTI_Random_L24", "KITTI_LeastConf_L24", "KITTI_Entropy_L24", "KITTI_CoreSet_L24",
              "KITTI_BADGE_L24", "KITTI_Consistency_L24", "KITTI_BADGE_L00", "KITTI_BADGE_L05", "KITTI_BADGE_L10",
              "KITTI_BADGE_L15", "KITTI_BADGE_L06", "KITTI_BADGE_L12", "KITTI_BADGE_L18"],
    "BDD100K": ["BDD_Random_L24", "BDD_LeastConf_L24", "BDD_Entropy_L24", "BDD_CoreSet_L24", "BDD_BADGE_L24",
                "BDD_Consistency_L24", "BDD_BADGE_L00", "BDD_BADGE_L12", "BDD_BADGE_L06", "BDD_BADGE_L18"],
}


def extract_sppf_embeddings(model, image_paths, chunk=CHUNK):
    """L2-normalised SPPF features (N, 256) of a freshly loaded model (its first predict call)."""
    captured = []

    def _hook(module, inp, out):
        captured.append(out.mean(dim=(2, 3)).detach().cpu().float())

    sppf = next((l for l in model.model.model if type(l).__name__ == "SPPF"), model.model.model[-4])
    handle = sppf.register_forward_hook(_hook)
    try:
        for start in range(0, len(image_paths), chunk):
            imgs = []
            for p in image_paths[start:start + chunk]:
                img = cv2.imread(str(p))
                imgs.append(img if img is not None else np.zeros((640, 640, 3), np.uint8))
            list(model.predict(source=imgs, imgsz=640, conf=0.99, verbose=False, device=DEVICE, workers=0))
    finally:
        handle.remove()

    emb = torch.cat(captured, dim=0).numpy()
    if len(emb) > len(image_paths):     # drop rows of the warm-up pass
        emb = emb[len(emb) - len(image_paths):]
    elif len(emb) < len(image_paths):
        emb = np.vstack([emb, np.zeros((len(image_paths) - len(emb), emb.shape[1]), dtype=np.float32)])
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.where(norms > 1e-8, norms, 1.0)


def main(dataset, ckpt_dir, out_dir, datasets_dir, only):
    from ultralytics import YOLO
    img_dir = Path(datasets_dir) / config.DATASET_FOLDERS[dataset] / "images"
    if not img_dir.exists():
        sys.exit(f"ERROR: image directory not found: {img_dir}")
    image_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    print(f"Dataset: {dataset} - {len(image_paths)} images in {img_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{dataset}_image_paths.txt").write_text("\n".join(p.name for p in image_paths))

    tags = only or CHECKPOINT_SETS[dataset]
    checkpoints = [ckpt_dir / f"{t}.pt" for t in tags]
    missing = [c.name for c in checkpoints if not c.exists()]
    if missing:
        print(f"WARNING: {len(missing)} checkpoints missing: {missing}")
    checkpoints = [c for c in checkpoints if c.exists()]

    names = [p.name for p in image_paths]
    for ckpt in checkpoints:
        tag = ckpt.stem
        out_norm, out_mag = out_dir / f"{tag}_emb_norm.npy", out_dir / f"{tag}_badge_mag.npy"
        if not out_norm.exists():
            print(f"  [{tag}] SPPF features...")
            emb_norm = extract_sppf_embeddings(YOLO(str(ckpt)), image_paths)
            np.save(out_norm, emb_norm)
            torch.cuda.empty_cache()
        if not out_mag.exists():
            # A new model object: the strategy code registers its hooks before the first predict call.
            print(f"  [{tag}] BADGE embedding length...")
            model = YOLO(str(ckpt))
            feats, cls_probs = strategies.extract_features_and_class_probs(model, names, img_dir)
            nc = getattr(model.model, "nc", 5)
            mag = np.linalg.norm(strategies.build_badge_embeddings(feats, cls_probs, nc), axis=1)
            np.save(out_dir / f"{tag}_cls_probs.npy", cls_probs)
            np.save(out_mag, mag.astype(np.float32))
            print(f"  [{tag}] ||g||: min={mag.min():.3f} mean={mag.mean():.3f} max={mag.max():.3f}")
            torch.cuda.empty_cache()
    print(f"Saved in {out_dir.absolute()}; next: python analysis/derived_features.py")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=list(config.DATASET_FOLDERS), required=True)
    p.add_argument("--checkpoints", type=Path, default=REPO / "checkpoints")
    p.add_argument("--out", type=Path, default=REPO / "embeddings")
    p.add_argument("--datasets-dir", type=Path, default=REPO / "datasets")
    p.add_argument("--only", nargs="+", default=None, help="checkpoint names without .pt (default: all of the set)")
    a = p.parse_args()
    main(a.dataset, a.checkpoints, a.out, a.datasets_dir, a.only)
