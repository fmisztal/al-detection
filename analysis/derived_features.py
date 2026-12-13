"""
Derived per-image arrays used by selection_analysis.py and thesis_figures.py (BDD100K only):

  <embeddings>/BDD_BADGE_L24_umap2d.npy   2-D UMAP projection of the SPPF features of the BADGE loop-24 model
                                          (n_neighbors=15, min_dist=0.1, random_state=42)
  <embeddings>/BDD100K_brightness.npy     mean grey level of each image (order of BDD100K_image_paths.txt)

Existing files are not overwritten unless --force is given.

  python analysis/derived_features.py --datasets <dir> --embeddings <dir> [--force]
"""
import argparse

import numpy as np

import common as C


def umap_2d(embeddings, n_neighbors=15, min_dist=0.1, seed=42):
    import umap
    return umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=seed,
                     verbose=False).fit_transform(embeddings)


def brightness(image_names):
    import cv2
    img_dir = C.DATASETS_DIR / "bdd_yolo" / "images"
    out = []
    for i, name in enumerate(image_names):
        if i % 4000 == 0:
            print(f"    {i}/{len(image_names)}")
        img = cv2.imread(str(img_dir / name))
        # 128 = neutral value for an unreadable image (did not occur in the thesis data)
        out.append(float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()) if img is not None else 128.0)
    return np.array(out, dtype=np.float32)


def main(force):
    p = C.EMB_DIR / "BDD_BADGE_L24_umap2d.npy"
    if force or not p.exists():
        print("UMAP of BDD_BADGE_L24 (~2 min)...")
        np.save(p, umap_2d(np.load(C.EMB_DIR / "BDD_BADGE_L24_emb_norm.npy")))
        print(f"  -> {p}")
    p = C.EMB_DIR / "BDD100K_brightness.npy"
    if force or not p.exists():
        print("Brightness of the BDD100K images...")
        names = (C.EMB_DIR / "BDD100K_image_paths.txt").read_text().strip().split("\n")
        np.save(p, brightness(names))
        print(f"  -> {p}")


if __name__ == "__main__":
    ap = C.add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--force", action="store_true", help="recompute even if the files exist")
    args = ap.parse_args()
    C.apply_common_args(args)
    main(args.force)
