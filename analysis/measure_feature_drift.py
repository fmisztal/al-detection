"""
Drift of the SPPF features between checkpoints of the fine-tuning chain.

Why: a CoreSet implementation that caches the features of the labeled set describes each labeled image with the
model of the round in which it was added, but the pool with the current model. This script measures whether the
features of the same image from two different loops are comparable. (The CoreSet used in the main experiment recomputes all features in
every round, so the measurement only justifies not caching them.)

Input: <embeddings>/{KITTI,BDD}_BADGE_Lxx_emb_norm.npy (L2-normalised SPPF features of all images of the dataset,
scripts/extract_embeddings.py, BADGE checkpoints of the main experiment; loop 0 is shared by all strategies).
Output: results/feature_drift/feature_drift.csv (or --out)

Columns (cosine distance d = 1 - cos, as in CoreSet):
  self_dist_median     median d(h_A(x), h_B(x)): the same image, two models (A = older loop, B = newer loop)
  between_dist_median  median d(h_B(x), h_B(y)) over random pairs of different images: distance scale of model B
  drift_ratio          self / between (~1: the same image in two models is as far apart as two different images)
  nn_dist_fresh_median median distance to the nearest neighbour when the reference set is described by model B
  nn_dist_mixed_median the same when the reference set is described by model A (a cache of old features)
  nn_agreement         share of queries whose nearest neighbour is the same in both variants

  python analysis/measure_feature_drift.py --embeddings <dir>
"""
import argparse
import csv
from pathlib import Path

import numpy as np

import common as C

SEED = 0
N_PAIRS = 20000      # random pairs of different images
N_QUERY = 1000       # nearest-neighbour queries
N_REF = 4000         # reference set (disjoint from the queries)
DATASETS = {"KITTI": "KITTI", "BDD100K": "BDD"}


def load(prefix, loop):
    e = np.load(C.EMB_DIR / f"{prefix}_BADGE_L{loop:02d}_emb_norm.npy").astype(np.float64)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def loops_for(prefix):
    return sorted(int(p.name.split("_L")[1][:2]) for p in C.EMB_DIR.glob(f"{prefix}_BADGE_L??_emb_norm.npy"))


def measure(A, B, rng):
    n = len(A)
    self_d = 1.0 - (A * B).sum(1)
    i, j = rng.integers(n, size=N_PAIRS), rng.integers(n, size=N_PAIRS)
    keep = i != j
    between = 1.0 - (B[i[keep]] * B[j[keep]]).sum(1)
    perm = rng.permutation(n)
    q, r = perm[:N_QUERY], perm[N_QUERY:N_QUERY + N_REF]
    d_fresh = 1.0 - B[q] @ B[r].T
    d_mixed = 1.0 - B[q] @ A[r].T
    return {
        "self_dist_median": np.median(self_d),
        "between_dist_median": np.median(between),
        "drift_ratio": np.median(self_d) / np.median(between),
        "nn_dist_fresh_median": np.median(d_fresh.min(1)),
        "nn_dist_mixed_median": np.median(d_mixed.min(1)),
        "nn_agreement": np.mean(d_fresh.argmin(1) == d_mixed.argmin(1)),
    }


def main(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, prefix in DATASETS.items():
        loops = loops_for(prefix)
        if len(loops) < 2:
            raise SystemExit(f"Need at least two {prefix}_BADGE_Lxx_emb_norm.npy files in {C.EMB_DIR}")
        last = loops[-1]
        B = load(prefix, last)
        for a in loops[:-1]:
            A = load(prefix, a)
            assert A.shape == B.shape, (name, a, A.shape, B.shape)
            m = measure(A, B, np.random.default_rng(SEED))
            rows.append({"dataset": name, "loop_old": a, "loop_new": last, "n_images": len(A),
                         **{k: round(float(v), 4) for k, v in m.items()}})
            print(rows[-1])
    out = out_dir / "feature_drift.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"  -> {out}")


if __name__ == "__main__":
    p = C.add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--out", type=Path, default=C.RESULTS / "feature_drift")
    args = p.parse_args()
    C.apply_common_args(args)
    main(args.out)
