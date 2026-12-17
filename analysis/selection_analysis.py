"""
Numbers and tables of chapter 8 (selection analysis): what the strategies actually selected.

Inputs (main experiment):
  splits/main/<dataset>_<strategy>/                      labeled set after each loop + test.txt
  results/main/results_<dataset>_<strategy>.csv           mAP50 curves (cost in boxes)
  results/external/eval_argoverse.csv                     evaluation on Argoverse-HD
  <datasets>/{kitti,bdd}_yolo/labels/                     YOLO labels (number of objects, classes)
  <datasets>/bdd_raw/bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_train.json
                                                          BDD100K image tags (time of day, scene)
  <datasets>/eval/argoverse/images/                       Argoverse-HD evaluation images (brightness)
  <embeddings>/<prefix>_<strategy>_L<loop>_*.npy          SPPF features (emb_norm), BADGE ‖g‖ (badge_mag),
                                                          per-class max confidence q_c (cls_probs) from the
                                                          main-experiment checkpoints (scripts/extract_embeddings.py)
  <embeddings>/<dataset>_image_paths.txt                  image order of the embedding arrays
  <embeddings>/BDD_BADGE_L24_umap2d.npy, BDD100K_brightness.npy
                                                          UMAP projection and image brightness
                                                          (analysis/derived_features.py)

Rounds: the selection of round r = train_loop_r − train_loop_(r−1); it was made by the model of loop r−1.
Reference space for coverage: SPPF features of the Random model from loop 24 (a chain independent of the
model-based strategies); control: the loop-0 model (shared by all strategies).

Output: table-8-*.csv in results/tables (or --tables) and the numbers quoted in the text on stdout.

  python analysis/selection_analysis.py --datasets <dir> --embeddings <dir> [--lang pl]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import common as C
from common import NAMES, STRATS

# Tag of each strategy in the embedding file names (LeastConfidence was abbreviated).
EMB_TAG = {"Random": "Random", "LeastConfidence": "LeastConf", "Entropy": "Entropy", "CoreSet": "CoreSet",
           "BADGE": "BADGE", "Consistency": "Consistency"}
PRE = {"KITTI": "KITTI", "BDD100K": "BDD"}
BADGE_LOOPS = {"KITTI": [0, 5, 6, 10, 12, 15, 18, 24], "BDD100K": [0, 6, 12, 18, 24]}
PHASES = [("1", [1]), ("1-7", range(1, 8)), ("8-24", range(8, 25))]
DARK = 62.0   # brightness threshold: valley of the bimodal brightness distribution of BDD100K


def label_dir(ds):
    return C.DATASETS_DIR / {"KITTI": "kitti_yolo", "BDD100K": "bdd_yolo"}[ds] / "labels"


def bdd_json():
    return C.DATASETS_DIR / "bdd_raw/bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_train.json"


def gini(x):
    x = np.sort(np.asarray(x, float))
    c = np.cumsum(x)
    return float((len(x) + 1 - 2 * (c / c[-1]).sum()) / len(x))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


class Data:
    """Labels, tags, selections and embeddings of one dataset, indexed in the order of the embedding arrays."""

    def __init__(self, ds):
        self.ds = ds
        names = (C.EMB_DIR / f"{ds}_image_paths.txt").read_text().split()
        self.stem = [Path(n).stem for n in names]
        self.idx = {s: i for i, s in enumerate(self.stem)}
        n = len(self.stem)
        self.nobj = np.zeros(n)
        self.cls = np.zeros((n, 5))
        for i, s in enumerate(self.stem):
            p = label_dir(ds) / (s + ".txt")
            if p.exists():
                for line in p.read_text().splitlines():
                    if line.strip():
                        self.nobj[i] += 1
                        self.cls[i, int(line.split()[0])] += 1
        self.test = self._read("Random", "test.txt")
        self.nontest = np.setdiff1d(np.arange(n), self.test)
        self.night = None
        if ds == "BDD100K":
            att = {Path(it["name"]).stem: it.get("attributes", {})
                   for it in json.loads(bdd_json().read_text(encoding="utf-8"))}
            self.tod = np.array([att.get(s, {}).get("timeofday", "?") for s in self.stem])
            self.night = (self.tod == "night").astype(float)
            self.scene = np.array([att.get(s, {}).get("scene", "?") for s in self.stem])
        self._cache = {}

    def _read(self, s, fname):
        d = C.splits_dir(self.ds, s)
        return np.array([self.idx[Path(x).stem] for x in (d / fname).read_text().split()])

    def labeled(self, s, loop):
        """Indices of the labeled set of strategy s after loop `loop`."""
        key = (s, loop)
        if key not in self._cache:
            self._cache[key] = self._read(s, f"train_loop_{loop:02d}.txt")
        return self._cache[key]

    def selected(self, s, loops):
        """Indices selected by strategy s in the given rounds."""
        out = []
        for L in loops:
            out.append(np.setdiff1d(self.labeled(s, L), self.labeled(s, L - 1)))
        return np.concatenate(out)

    def emb(self, tag, kind):
        return np.load(C.EMB_DIR / f"{PRE[self.ds]}_{tag}_{kind}.npy")


def composition(D, sel):
    c = D.cls[sel].sum(0)
    row = [f"{D.nobj[sel].mean():.2f}", f"{c[0] / c.sum():.3f}", f"{(D.cls[sel, 2] > 0).mean():.3f}",
           f"{(D.cls[sel, 3] > 0).mean():.3f}", f"{(D.cls[sel, 1] > 0).mean():.3f}"]
    row.append(f"{(D.nobj[sel] == 0).mean():.3f}")
    if D.night is not None:
        row += [f"{D.night[sel].mean():.3f}", f"{(D.scene[sel] == 'highway').mean():.3f}"]
    else:
        row += ["", ""]
    return row


def coverage(E, ref_idx, lab):
    """Mean and 95th percentile of the cosine distance from reference images to the nearest labeled image."""
    d = (1.0 - E[ref_idx] @ E[lab].T).min(1)
    return float(d.mean()), float(np.percentile(d, 95))


def main():
    comp_rows, box_rows, cov_rows, g_rows, tram_rows = [], [], [], [], []
    for ds in ["BDD100K", "KITTI"]:
        D = Data(ds)
        print(f"\n===== {ds}: images {len(D.stem)}, outside the test set {len(D.nontest)}")

        # 1. Composition of the selections: rounds 1-7 and 8-24 (+ the whole non-test pool)
        comp_rows.append([ds, C.text("pool"), "-"] + composition(D, D.nontest))
        for s in STRATS:
            for ph, loops in PHASES:
                comp_rows.append([ds, NAMES[s], ph] + composition(D, D.selected(s, loops)))
            r1 = D.selected(s, [1])
            print(f"  {NAMES[s]:12s} round 1: objects/image {D.nobj[r1].mean():.2f}"
                  + (f", night {D.night[r1].mean():.3f}" if D.night is not None else ""))

        # 2. Cost in boxes: number of boxes in the labeled set, AULC against the number of boxes
        curves = {}
        for s in STRATS:
            rows = list(csv.DictReader(open(C.RESULTS / C.MAIN / f"results_{ds}_{s}.csv")))
            m = np.array([float(r["mAP50_All"]) for r in rows])
            b = np.array([D.nobj[D.labeled(s, L)].sum() for L in range(25)])
            curves[s] = (b, m)
        lo = max(c[0][0] for c in curves.values())
        hi = min(c[0][-1] for c in curves.values())
        grid = np.linspace(lo, hi, 4000)
        base = np.trapezoid(np.interp(grid, *curves["Random"]), grid)
        thr = 0.38 if ds == "BDD100K" else 0.90
        for s in STRATS:
            b, m = curves[s]
            a = np.trapezoid(np.interp(grid, b, m), grid)
            k = next((i for i in range(25) if m[i] >= thr), None)
            box_rows.append([ds, NAMES[s], int(b[1]), int(b[7]), int(b[24]),
                             f"{(b[7] - b[0]) / (len(D.labeled(s, 7)) - len(D.labeled(s, 0))):.2f}",
                             f"{100 * (a / base - 1):+.1f}", "-" if k is None else int(b[k])])
        print(f"  AULC in boxes over {lo:.0f}-{hi:.0f} boxes; box threshold {thr}")

        # 3. Coverage of the feature space (Random L24; control: L00)
        E = D.emb("Random_L24", "emb_norm")
        E0 = D.emb("BADGE_L00", "emb_norm")
        for s in STRATS:
            row = [ds, NAMES[s]]
            for L in [4, 12, 24]:
                lab = D.labeled(s, L)
                mean, p95 = coverage(E, D.nontest, lab)
                row += [f"{mean:.4f}", f"{p95:.4f}"]
            row.append(f"{coverage(E0, D.nontest, D.labeled(s, 24))[0]:.4f}")
            if ds == "BDD100K":
                lab = D.labeled(s, 24)
                for t in ["daytime", "night"]:
                    ref = np.intersect1d(np.where(D.tod == t)[0], D.nontest)
                    row.append(f"{coverage(E, ref, lab)[0]:.4f}")
                row.append(f"{D.night[np.setdiff1d(D.labeled(s, 4), D.labeled(s, 0))].mean():.3f}")
                row.append(f"{D.night[np.setdiff1d(lab, D.labeled(s, 0))].mean():.3f}")
            else:
                row += ["", "", "", ""]
            cov_rows.append(row)

        if ds == "BDD100K":
            U = np.load(C.EMB_DIR / "BDD_BADGE_L24_umap2d.npy")
            left = U[:, 0] < 5
            for name, m in [("left cluster", left), ("right cluster", ~left)]:
                print(f"  UMAP {name}: {m.sum()} images, night {np.mean(D.tod[m] == 'night'):.3f}, "
                      f"day {np.mean(D.tod[m] == 'daytime'):.3f}, dawn/dusk {np.mean(D.tod[m] == 'dawn/dusk'):.3f}")
            rng = np.random.default_rng(0)
            for t in ["daytime", "night"]:
                ii = rng.choice(np.where(D.tod == t)[0], 3000, replace=False)
                d = 1.0 - E[ii] @ E[ii].T
                np.fill_diagonal(d, np.inf)
                print(f"  density {t} (3000 random, Random L24): median distance to nearest "
                      f"{np.median(d.min(1)):.4f}, median over pairs {np.median(d[np.isfinite(d)]):.4f}")
            print(f"  night share in the non-test pool: {D.night[D.nontest].mean():.3f}")
            tram = D.cls[:, 4] > 0
            print(f"  Tram: images {tram.sum()}, in test {tram[D.test].sum()}, in pool {tram[D.nontest].sum()}")
            for s in STRATS:
                tram_rows.append([NAMES[s]] + [int(tram[D.labeled(s, L)].sum()) for L in range(25)])

        # 4. ‖g‖: BADGE chain (whole dataset; selection of round L+1 against the pool), strategies in L24
        for L in BADGE_LOOPS[ds]:
            g = D.emb(f"BADGE_L{L:02d}", "badge_mag")
            k = (D.emb(f"BADGE_L{L:02d}", "cls_probs") > 0.1).sum(1)
            row = [ds, "BADGE", L, f"{np.median(g):.3f}", f"{gini(g):.3f}"]
            if L < 24:
                lab = D.labeled("BADGE", L)
                pool = np.setdiff1d(D.nontest, lab)
                sel = np.setdiff1d(D.labeled("BADGE", L + 1), lab)
                t90 = np.percentile(g[pool], 90)
                row += [f"{np.median(g[pool]):.3f}", f"{np.median(g[sel]):.3f}", f"{np.mean(g[sel] >= t90):.3f}",
                        f"{np.mean(k[pool] >= 2):.3f}", f"{np.mean(k[sel] >= 2):.3f}"]
            else:
                row += [""] * 5
            g_rows.append(row)
        for s in STRATS:
            g = D.emb(f"{EMB_TAG[s]}_L24", "badge_mag")
            g_rows.append([ds, NAMES[s], 24, f"{np.median(g):.3f}", f"{gini(g):.3f}"] + [""] * 5)
        g = D.emb("BADGE_L24", "badge_mag")
        ngt = (D.cls > 0).sum(1)
        print(f"  ‖g‖ L24 BADGE: Spearman with the number of GT classes {spearman(g, ngt):.2f}, "
              f"with the number of objects {spearman(g, D.nobj):.2f}")

    C.write_table("8-1", comp_rows)
    C.write_table("8-2", box_rows)
    C.write_table("8-3", cov_rows)
    C.write_table("8-4", g_rows)
    C.write_table("8-5", tram_rows)

    # 5. Argoverse-HD: brightness of the evaluation images; mAP50_CTP over the loops
    import cv2
    imgs = sorted((C.DATASETS_DIR / "eval/argoverse/images").glob("*.jpg"))
    b = np.array([cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2GRAY).mean() for p in imgs])
    bb = np.load(C.EMB_DIR / "BDD100K_brightness.npy")
    print(f"\nArgoverse: {len(b)} images, dark (<{DARK:.0f}) {np.mean(b < DARK):.3f}, median brightness "
          f"{np.median(b):.1f}; BDD100K: dark {np.mean(bb < DARK):.3f}, median {np.median(bb):.1f}")
    rows = [r for r in csv.DictReader(open(C.RESULTS / "external" / "eval_argoverse.csv", encoding="utf-8"))
            if r["source"] == "BDD100K"]
    arg_rows = []
    for s in STRATS:
        rr = sorted((r for r in rows if r["strategy"] == s and r["run"] == C.MAIN), key=lambda r: int(r["loop"]))
        arg_rows.append([NAMES[s]] + [f"{float(r['mAP50_CTP']):.3f}" for r in rr])
    C.write_table("8-6", arg_rows)


if __name__ == "__main__":
    C.apply_common_args(C.add_common_args(argparse.ArgumentParser(description=__doc__)).parse_args())
    main()
