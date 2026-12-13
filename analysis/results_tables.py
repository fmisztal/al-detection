"""
Numbers and tables of chapter 7 (results), computed only from the result CSV files.

Inputs:
  results/main/results_<dataset>_<strategy>.csv     main experiment (6 strategies x 2 datasets)
  results/external/eval_<target>.csv                 evaluation on other datasets (rows with run = main / replica)
  results/oracle/oracle_<dataset>.csv                training on the whole pool
  results/step_10pct/                                control run with a 10% step (Random and BADGE used)
  results/original_protocol/                         original run (protocol comparison only)
  results/coreset_ignoring_labeled_set/              CoreSet with the embedding bug (protocol comparison only)
  results/replica/results_KITTI_BADGE.csv            repetition of BADGE on KITTI (run-to-run noise)
  splits/main/<dataset>_<strategy>/                  labeled set after each loop (selection overlap)

Output: table-7-*.csv in results/tables (or --tables) and the numbers quoted in the text on stdout.

  python analysis/results_tables.py [--lang pl]
"""
import argparse

import numpy as np

import common as C
from common import CLASSES, DATASETS, NAMES, STRATS, aulc, curve, load_results, pct, read_csv

THRESHOLDS = {"BDD100K": [0.33, 0.35, 0.37, 0.38], "KITTI": [0.80, 0.85, 0.90]}


def main():
    data = {(ds, s): load_results(ds, s) for ds in DATASETS for s in STRATS}

    # --- 7-1: AULC, difference vs Random, mAP50 in loops 0 and 24, AULC without Tram ---------------
    print("\n== AULC (5 classes and without Tram), L0, L24 ==")
    t1 = []
    for ds in DATASETS:
        xr, yr = curve(data[(ds, "Random")])
        ar = aulc(xr, yr)
        ar_nt = aulc(*curve(data[(ds, "Random")], "no_tram"))
        for s in STRATS:
            xs, ys = curve(data[(ds, s)])
            a = aulc(xs, ys)
            a_nt = aulc(*curve(data[(ds, s)], "no_tram"))
            diff = ys - yr
            t1.append([ds, NAMES[s], f"{a:.1f}", f"{pct(a, ar):+.1f}", f"{a_nt:.1f}", f"{pct(a_nt, ar_nt):+.1f}",
                       f"{ys[0]:.4f}", f"{ys[-1]:.4f}"])
            print(f"{ds:8s} {NAMES[s]:12s} AULC {a:8.1f} ({pct(a, ar):+5.1f}%)  noTram {a_nt:8.1f} "
                  f"({pct(a_nt, ar_nt):+5.1f}%)  L0 {ys[0]:.4f}  L24 {ys[-1]:.4f}  "
                  f"loops>Random {int((diff[1:] > 0).sum())}/24  meanΔ1-7 {diff[1:8].mean():+.4f}  "
                  f"meanΔ8-24 {diff[8:].mean():+.4f}  maxΔ {diff.max():+.4f}@L{int(diff.argmax())}")
        print(f"{ds} n_t: {[int(x) for x in xr[:3]]} ... {int(xr[-1])}")
    C.write_table("7-1", t1)

    # --- Run-to-run noise: replica of BADGE on KITTI -------------------------------------------------
    print("\n== Replica of BADGE on KITTI ==")
    rep = read_csv(C.RESULTS / "replica" / "results_KITTI_BADGE.csv")
    xp, yp = curve(rep)
    xb, yb = curve(data[("KITTI", "BADGE")])
    xr, yr = curve(data[("KITTI", "Random")])
    assert (xp == xb).all()
    print(f"AULC run {aulc(xb, yb):.1f}  replica {aulc(xp, yp):.1f}  difference {pct(aulc(xp, yp), aulc(xb, yb)):+.2f}%"
          f"  replica vs Random {pct(aulc(xp, yp), aulc(xr, yr)):+.2f}%")
    print(f"L0 run {yb[0]:.4f} replica {yp[0]:.4f}; mean |Δ| loops 1-24 {np.abs(yp[1:] - yb[1:]).mean():.4f}; "
          f"max |Δ| {np.abs(yp[1:] - yb[1:]).max():.4f}; L24 replica {yp[-1]:.4f}")
    print(f"replica > Random in {(yp[1:] > yr[1:]).sum()}/24 loops")
    # Share of the first curve segment (loop 0 -> 1, one trapezoid) in the AULC difference run - replica:
    # loop 0 differs only by the environment (no selection yet), so this segment does not measure selection noise.
    d_total = aulc(xb, yb) - aulc(xp, yp)
    d_first = aulc(xb[:2], yb[:2]) - aulc(xp[:2], yp[:2])
    print(f"AULC difference run - replica {d_total:.1f}; from segment loop 0->1 {d_first:.1f} "
          f"({100 * d_first / d_total:.0f}% of the difference)")

    # --- 7-2: labeling budget needed to reach mAP50 thresholds ----------------------------------------
    print("\n== Budget to threshold ==")
    t2 = []
    for ds in DATASETS:
        for s in STRATS:
            xs, ys = curve(data[(ds, s)])
            cells = []
            for t in THRESHOLDS[ds]:
                idx = np.where(ys >= t)[0]
                cells.append(str(int(xs[idx[0]])) if len(idx) else "")
            t2.append([ds, NAMES[s]] + cells)
            print(f"{ds:8s} {NAMES[s]:12s} " + "  ".join(f"{t}:{c or '—':>6s}" for t, c in zip(THRESHOLDS[ds], cells)))
    C.write_table("7-2", t2)
    for ds in DATASETS:
        print(ds, "thresholds:", THRESHOLDS[ds])

    # --- Differences vs Random in loops 1-8 ------------------------------------------------------------
    print("\n== Differences vs Random in loops 1-8 ==")
    for ds in DATASETS:
        _, yr = curve(data[(ds, "Random")])
        for s in ["LeastConfidence", "Entropy", "Consistency", "BADGE", "CoreSet"]:
            _, ys = curve(data[(ds, s)])
            print(f"{ds:8s} {NAMES[s]:12s} " + " ".join(f"{d:+.3f}" for d in (ys - yr)[1:9]))

    # --- 7-3: overlap of the selections of two strategies ----------------------------------------------
    print("\n== Selection overlap (share of selected images chosen by both strategies) ==")
    t3 = []
    for ds in DATASETS:
        sets = {}
        for s in STRATS:
            d = C.splits_dir(ds, s)
            sets[s] = [set(open(d / f"train_loop_{i:02d}.txt").read().split()) for i in range(25)]
        assert all(sets[s][0] == sets["Random"][0] for s in sets)
        pairs = [("LeastConfidence", "Entropy"), ("LeastConfidence", "Random"), ("Entropy", "Random"),
                 ("BADGE", "Random"), ("CoreSet", "Random"), ("BADGE", "CoreSet"), ("LeastConfidence", "BADGE")]
        for a, b in pairs:
            first = [len((sets[a][1] - sets[a][0]) & (sets[b][1] - sets[b][0])) / len(sets[a][1] - sets[a][0])]
            cum = [len((sets[a][i] - sets[a][0]) & (sets[b][i] - sets[b][0])) / len(sets[a][i] - sets[a][0])
                   for i in (1, 4, 8, 12, 24)]
            t3.append([ds, NAMES[a], NAMES[b]] + [f"{c:.3f}" for c in cum])
            print(f"{ds:8s} {NAMES[a]:8s} vs {NAMES[b]:8s}  round1 {first[0]:.3f}  "
                  f"common selected L1/L4/L8/L12/L24: " + " ".join(f"{c:.3f}" for c in cum))
    C.write_table("7-3", t3)

    # --- 7-4: per-class results (AP50 in loop 24 and per-class AULC vs Random) --------------------------
    print("\n== Per class: AP50 L24 and class ΔAULC vs Random ==")
    t4 = []
    for ds in DATASETS:
        for s in STRATS:
            cells = []
            for c in CLASSES:
                xs, ys = curve(data[(ds, s)], f"mAP50_{c}")
                xr, yr = curve(data[(ds, "Random")], f"mAP50_{c}")
                ar, a = aulc(xr, yr), aulc(xs, ys)
                cells += [f"{ys[-1]:.3f}", f"{pct(a, ar):+.1f}" if ar > 0 else ""]
            t4.append([ds, NAMES[s]] + cells)
            print(f"{ds:8s} {NAMES[s]:12s} " + "  ".join(f"{c}:{cells[2*i]}({cells[2*i+1]})" for i, c in enumerate(CLASSES)))
    C.write_table("7-4", t4)

    # --- 7-5: evaluation on other datasets -------------------------------------------------------------
    print("\n== External evaluation: mean mAP50_CTP over loops 0,4,...,24 ==")
    t5 = []
    ext = C.RESULTS / "external"
    for tgt in ["bdd_val", "argoverse", "kitti_test"]:
        rows = read_csv(ext / f"eval_{tgt}.csv")
        for src in DATASETS:
            means = {}
            for s in STRATS + ["BADGE_replika"]:
                # BADGE_replika = repetition of BADGE on KITTI (run "replica"); other strategies: main experiment.
                # CoreSet with the bug (run "coreset_ignoring_labeled_set") is skipped.
                if s == "BADGE_replika":
                    sel = [r for r in rows if r["source"] == src and r["strategy"] == "BADGE" and r["run"] == "replica"]
                else:
                    sel = [r for r in rows if r["source"] == src and r["strategy"] == s and r["run"] == C.MAIN]
                if not sel:
                    continue
                loops = sorted(int(r["loop"]) for r in sel)
                means[s] = (np.mean([float(r["mAP50_CTP"]) for r in sel]), loops)
            base = means["Random"][0]
            for s, (m, loops) in means.items():
                label = C.text("badge_replica") if s == "BADGE_replika" else NAMES[s]
                t5.append([src, tgt, label, f"{m:.4f}", f"{pct(m, base):+.1f}", len(loops)])
                print(f"{src:8s}->{tgt:10s} {label:14s} {m:.4f} ({pct(m, base):+5.1f}%) n={len(loops)} {loops}")
    C.write_table("7-5", t5)
    print("runs in eval:", sorted({(r['strategy'], r['run']) for r in read_csv(ext / 'eval_bdd_val.csv')}))

    # --- Oracle ------------------------------------------------------------------------------------------
    print("\n== Oracle ==")
    for ds in DATASETS:
        o = read_csv(C.RESULTS / "oracle" / f"oracle_{ds}.csv")
        print(ds, [(r["stage"], r["epochs_total"], f"{float(r['mAP50_All']):.4f}") for r in o])
        for s in STRATS:
            _, ys = curve(data[(ds, s)])
            print(f"   {NAMES[s]:12s} L24 {ys[-1]:.4f}  max {ys.max():.4f}@L{int(ys.argmax())}")

    # --- Control run with a 10% step (Random vs BADGE) ---------------------------------------------------
    print("\n== Control run, step 10% ==")
    for ds in DATASETS:
        r10 = {s: load_results(ds, s, "step_10pct") for s in ["Random", "BADGE"]}
        x_end = min(int(r10["Random"][-1]["Train_Size"]), int(data[(ds, "Random")][-1]["Train_Size"]))
        for nt in [False, True]:
            col = "no_tram" if nt else "mAP50_All"
            m = {}
            for step, src in [("3%", data), ("10%", r10)]:
                for s in ["Random", "BADGE"]:
                    rows = src[(ds, s)] if step == "3%" else src[s]
                    xs, ys = curve(rows, col)
                    grid = np.concatenate([xs[xs < x_end], [x_end]])
                    m[(step, s)] = aulc(grid, np.interp(grid, xs, ys)) / (x_end - grid[0])
            print(f"{ds:8s} {'noTram ' if nt else 'withTram'} up to {x_end}: "
                  + "  ".join(f"step {k}: BADGE−Random {100 * (m[(k, 'BADGE')] - m[(k, 'Random')]):+.2f} pp "
                              f"(R {m[(k, 'Random')]:.4f})" for k in ["3%", "10%"]))
        for s in ["Random", "BADGE"]:
            xs, ys = curve(r10[s])
            print(f"   {s:7s} 10%: n={[int(x) for x in xs]} mAP={[round(float(y), 3) for y in ys]}")

    # --- 7-6: original run vs repetition under the uniform protocol ------------------------------------
    print("\n== Original run (results/original_protocol) vs main experiment ==")
    t6 = []
    for ds in DATASETS:
        orig = {s: load_results(ds, s, "original_protocol") for s in STRATS}
        xr0, yr0 = curve(orig["Random"])
        ar0 = aulc(xr0, yr0)
        ar1 = aulc(*curve(data[(ds, "Random")]))
        ar0_nt = aulc(*curve(orig["Random"], "no_tram"))
        ar1_nt = aulc(*curve(data[(ds, "Random")], "no_tram"))
        for s in STRATS:
            x0, y0 = curve(orig[s])
            assert (x0 == xr0).all(), (ds, s)
            if s == "CoreSet":
                # The original CoreSet had the same embedding bug, so it is compared with the repetition
                # that still had it (run coreset_ignoring_labeled_set), not with the fixed CoreSet.
                fin = load_results(ds, "CoreSet", "coreset_ignoring_labeled_set")
                label = C.text("coreset_bug")
            else:
                fin = data[(ds, s)]
                label = NAMES[s]
            x1, y1 = curve(fin)
            a0, a1 = aulc(x0, y0), aulc(x1, y1)
            a0nt, a1nt = aulc(*curve(orig[s], "no_tram")), aulc(*curve(fin, "no_tram"))
            t6.append([ds, label, f"{a0:.1f}", f"{pct(a0, ar0):+.1f}", f"{a1:.1f}", f"{pct(a1, ar1):+.1f}",
                       f"{pct(a0nt, ar0_nt):+.1f}", f"{pct(a1nt, ar1_nt):+.1f}", f"{y0[0]:.4f}"])
            print(f"{ds:8s} {label:26s} original {a0:8.1f} ({pct(a0, ar0):+5.1f}%)  repeated {a1:8.1f} "
                  f"({pct(a1, ar1):+5.1f}%)  noTram {pct(a0nt, ar0_nt):+5.1f}% → {pct(a1nt, ar1_nt):+5.1f}%  "
                  f"L0 orig. {y0[0]:.4f}  L24 orig. {y0[-1]:.4f}")
        xv, yv = curve(load_results(ds, "CoreSet", "coreset_ignoring_labeled_set"))
        x3, y3 = curve(data[(ds, "CoreSet")])
        print(f"   CoreSet with the bug vs fixed: {aulc(xv, yv):.1f} vs {aulc(x3, y3):.1f}")
    C.write_table("7-6", t6)


if __name__ == "__main__":
    C.apply_common_args(C.add_common_args(argparse.ArgumentParser(description=__doc__)).parse_args())
    main()
