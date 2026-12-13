"""
Check of the CoreSet feature extraction on the installed Ultralytics version (~1-2 min on a GPU, no training).

Older code registered the SPPF hook on a model whose predictor already existed; with Ultralytics 8.4.2xx the
predictor holds a copy of the model and the hook silently returned zero vectors (thesis, section 6.5). This test
checks that the current implementation
  1. returns unit-length features even when the model already has a predictor,
  2. returns the same features as a freshly loaded model,
  3. lets the labeled set influence the selection.

  python tests/test_coreset_embeddings.py --images datasets/kitti_yolo/images [--weights yolo11n.pt]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from al_detection import config, strategies as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--n-train", type=int, default=150)
    ap.add_argument("--n-pool", type=int, default=400)
    ap.add_argument("--n-select", type=int, default=40)
    args = ap.parse_args()

    import ultralytics
    from ultralytics import YOLO
    files = sorted(p.name for p in args.images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    files = list(np.random.default_rng(0).choice(files, args.n_train + args.n_pool, replace=False))
    train, pool = files[:args.n_train], files[args.n_train:]
    print(f"Ultralytics {ultralytics.__version__} | labeled {len(train)}, pool {len(pool)}")

    # 1. A model that already has a predictor (the case that used to fail)
    m = YOLO(args.weights)
    list(m.predict(source=[str(args.images / pool[0])], verbose=False, device=config.DEVICE))
    assert m.predictor is not None
    emb = S._extract_embeddings(m, train + pool, args.images)
    norms = np.linalg.norm(emb, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4), f"norms {norms.min()}..{norms.max()}"
    print(f"[1] unit-length features with an existing predictor: OK {emb.shape}")

    # 2. Same features as a freshly loaded model
    fresh = S._extract_embeddings(YOLO(args.weights), train + pool, args.images)
    diff = float(np.abs(fresh - emb).max())
    assert diff < 1e-3, f"max difference {diff}"
    print(f"[2] identical to a fresh model: OK (max difference {diff:.2e})")

    # 3. The labeled set changes the selection
    with_lab, _ = S.core_set_sampling(YOLO(args.weights), list(pool), args.n_select, args.images, train_set=train)
    without, _ = S.core_set_sampling(YOLO(args.weights), list(pool), args.n_select, args.images, train_set=None)
    overlap = len(set(with_lab) & set(without))
    assert overlap < args.n_select, "the labeled set does not affect the selection"
    print(f"[3] the labeled set affects the selection: OK (overlap {overlap}/{args.n_select})")
    print("ALL OK")


if __name__ == "__main__":
    main()
