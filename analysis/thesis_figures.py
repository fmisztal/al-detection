"""
Figures of the thesis (no titles: the description is in the LaTeX caption; panels labelled (a), (b), ...).

  1   learning curves: (a) Random + uncertainty-only strategies, (b) Random + diversity-based strategies
  19  sensitivity to the acquisition step (3% vs 10%): Random and BADGE, with and without the Tram class
  21  UMAP of BDD100K (SPPF features of the BADGE loop-24 model) by time of day, images selected in rounds 1-7
  22  distribution of the BADGE embedding length ‖g‖ in the pool and in the first BADGE selection
  23  number of images with a tram in the labeled set of BDD100K over the loops
  24  composition of the selections of rounds 1-7 as a relative deviation from the pool

Figures 21-24 need the data of selection_analysis.py (datasets and embeddings); figure 24 reads
table-8-1, so run selection_analysis.py first with the same --lang and --tables.

  python analysis/thesis_figures.py [1 19 ...] [--lang pl] [--datasets <dir> --embeddings <dir>]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

import common as C

WIDTH_IN = 6.3            # ~16 cm, text width of the thesis
DPI = 300

SHORT = C.NAMES
UNCERTAINTY = ["Random", "LeastConfidence", "Entropy", "Consistency"]
DIVERSITY = ["Random", "CoreSet", "BADGE"]
STEP_COLORS = {"3%": "#4878CF", "10%": "#E8873A"}

LABELS = {
    "x_images": {"pl": "Liczba obrazów w zbiorze oznaczonym", "en": "Number of images in the labeled set"},
    "step": {"pl": "krok", "en": "step"},
    "badge_gain": {"pl": "Przewaga BADGE [p.p.]", "en": "BADGE advantage [pp]"},
    "night": {"pl": "noc", "en": "night"},
    "pool": {"pl": "pula", "en": "pool"},
    "badge_round1": {"pl": "dobór BADGE, runda 1", "en": "BADGE selection, round 1"},
    "g_loop0": {"pl": "$\\|g\\|$ (model pętli 0)", "en": "$\\|g\\|$ (loop-0 model)"},
    "density": {"pl": "Gęstość", "en": "Density"},
    "loop": {"pl": "Pętla", "en": "Loop"},
    "tram_images": {"pl": "Obrazy z tramwajem", "en": "Images with a tram"},
    "no_tags": {"pl": "brak znaczników", "en": "no tags"},
    "deviation": {"pl": "Odchylenie od puli [%]", "en": "Deviation from the pool [%]"},
    "night_images": {"pl": "Obrazy nocne", "en": "Night images"},
    "objects_per_image": {"pl": "Obiekty na obraz", "en": "Objects per image"},
    "images_with_pedestrian": {"pl": "Obrazy z pieszym", "en": "Images with a pedestrian"},
    "images_with_cyclist": {"pl": "Obrazy z rowerzystą", "en": "Images with a cyclist"},
    "images_with_truck": {"pl": "Obrazy z ciężarówką", "en": "Images with a truck"},
}

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
})


def L(key):
    return LABELS[key][C.LANG]


def dec(s):
    """Decimal separator: comma in the Polish version."""
    return s.replace(".", ",") if C.LANG == "pl" else s


def _panel_label(ax, letter):
    ax.text(0.01, 0.98, f"({letter})", transform=ax.transAxes, ha="left", va="top",
            fontsize=10, fontweight="bold")


def _decimal_y_axes(fig):
    from matplotlib.ticker import FuncFormatter
    for ax in fig.axes:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: dec(f"{v:g}")))


def _save(fig, name, decimal_axes=True):
    if decimal_axes:
        _decimal_y_axes(fig)
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES_DIR / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {C.FIGURES_DIR / name}")


# ── Figure 1: learning curves ──────────────────────────────────────────────────────
def fig_learning_curves():
    for dataset in ["BDD100K", "KITTI"]:
        fig, axes = plt.subplots(2, 1, figsize=(WIDTH_IN, 6.6), sharex=True, sharey=True)
        for ax, letter, strats in zip(axes, "ab", [UNCERTAINTY, DIVERSITY]):
            for s in strats:
                rows = C.load_results(dataset, s)
                xs = [int(r["Train_Size"]) for r in rows]
                ys = [float(r["mAP50_All"]) for r in rows]
                c, m, ls = C.style(s)
                ax.plot(xs, ys, marker=m, color=c, linestyle=ls, markersize=3.5,
                        linewidth=1.6 if s == "Random" else 1.3, label=SHORT[s],
                        zorder=3 if s == "Random" else 2)
            ax.set_ylabel("mAP50")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="lower right")
            _panel_label(ax, letter)
        axes[-1].set_xlabel(L("x_images"))
        fig.tight_layout()
        _save(fig, f"01_learning_curves_{dataset}.png")


# ── Figure 19: step 3% vs 10% ──────────────────────────────────────────────────────
def fig_step_size():
    # CoreSet is not shown: in the 10% control run it still had the embedding bug, in the 3% run it is fixed.
    strats = ["Random", "BADGE"]
    datasets = ["KITTI", "BDD100K"]
    fig = plt.figure(figsize=(WIDTH_IN, 8.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.85])
    letters = iter("abcdef")
    bar_axes = [fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])]

    for row, ds in enumerate(datasets):
        data = {st: (C.load_results(ds, st), C.load_results(ds, st, "step_10pct"))
                for st in strats}
        x_end = min(min(int(a[-1]["Train_Size"]), int(b[-1]["Train_Size"])) for a, b in data.values())

        gains = {}
        for col, no_tram in enumerate([False, True]):
            ax = fig.add_subplot(gs[row, col])
            means = {}
            for st in strats:
                c, _, _ = C.style(st)
                for step, rows, ls, mk in [("3%", data[st][0], "-", None), ("10%", data[st][1], "--", "o")]:
                    xs, ys = C.curve(rows, "no_tram" if no_tram else "mAP50_All")
                    means[(step, st)] = C.mean_map(xs, ys, x_end)
                    print(f"  {ds} {st}, {L('step')} {step}, mean {'mAP50*' if no_tram else 'mAP50'} "
                          f"({xs[0]}-{x_end} images): {means[(step, st)]:.6f}")
                    ax.plot(xs, ys, color=c, linestyle=ls, marker=mk, markersize=3.5,
                            linewidth=1.5, alpha=0.95 if step == "10%" else 0.75,
                            label=f"{SHORT[st]}, {L('step')} {step}")
            for step in ["3%", "10%"]:
                gains[(step, no_tram)] = means[(step, "BADGE")] - means[(step, "Random")]
            ax.axvline(x_end, color="gray", linestyle=":", linewidth=1)
            ax.set_ylabel("mAP50*" if no_tram else "mAP50")
            ax.set_xlabel(L("x_images"), fontsize=8)
            ax.grid(alpha=0.3)
            ax.legend(loc="lower right", fontsize=7)
            _panel_label(ax, next(letters))

        ax = bar_axes[row]
        # two groups (mAP50, mAP50*), each with step 3% and 10%; colour = step (legend below the figure)
        specs = [("3%", False), ("10%", False), ("3%", True), ("10%", True)]
        vals = [gains[s] * 100 for s in specs]
        xs = np.array([0, 0.8, 2.0, 2.8])
        colors = [STEP_COLORS[k] for k, _ in specs]
        bars = ax.bar(xs, vals, 0.75, color=colors, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.05, dec(f"{v:+.1f}"),
                    ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks([0.4, 2.4], ["mAP50", "mAP50*"])
        ax.set_ylim(0, max(vals) * 1.3)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel(L("badge_gain"))
        ax.grid(alpha=0.3, axis="y")
        print(f"  {ds}: " + ", ".join(f"step {k} {'mAP50*' if nt else 'mAP50'} {v:+.2f}"
                                      for (k, nt), v in zip(specs, vals)) + f" (up to {x_end} images)")

    for ax in bar_axes:
        _panel_label(ax, next(letters))
    from matplotlib.patches import Patch
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.legend(handles=[Patch(color=STEP_COLORS[k], label=f"{L('step')} {k}") for k in ["3%", "10%"]],
               loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    _save(fig, "19_step_size_sensitivity.png")


# ── Chapter 8: selection in the feature space, BADGE ‖g‖, the Tram class ──────────
def _sel_data(ds, cache={}):
    import selection_analysis as S
    if ds not in cache:
        cache[ds] = S.Data(ds)
    return cache[ds]


def fig_umap_selection():
    """UMAP of BDD100K (SPPF features of the BADGE L24 model) by time of day; images selected in rounds 1-7."""
    D = _sel_data("BDD100K")
    U = np.load(C.EMB_DIR / "BDD_BADGE_L24_umap2d.npy")
    night = D.tod == "night"
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH_IN, 4.6), sharex=True, sharey=True)
    for ax, letter, s in zip(axes.flat, "abcdef", C.STRATS):
        ax.scatter(U[~night, 0], U[~night, 1], s=0.3, c="#F2D9A6", rasterized=True, linewidths=0)
        ax.scatter(U[night, 0], U[night, 1], s=0.3, c="#B7C3DA", rasterized=True, linewidths=0)
        sel = D.selected(s, range(1, 8))
        ax.scatter(U[sel, 0], U[sel, 1], s=0.8, c="#C0392B", rasterized=True, linewidths=0)
        share = night[sel].mean()
        ax.set_title(dec(f"{SHORT[s]}: {L('night')} {100 * share:.0f}%"), fontsize=8.5)
        ax.set_xticks([]); ax.set_yticks([])
        _panel_label(ax, letter)
    fig.tight_layout()
    _save(fig, "21_umap_bdd_selection.png")


def fig_badge_norm_selection():
    """Distribution of ‖g‖ in the pool and in the first-round BADGE selection (loop-0 model)."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.5))
    for ax, letter, ds in zip(axes, "ab", ["KITTI", "BDD100K"]):
        D = _sel_data(ds)
        g = D.emb("BADGE_L00", "badge_mag")
        lab = D.labeled("BADGE", 0)
        pool = np.setdiff1d(D.nontest, lab)
        sel = np.setdiff1d(D.labeled("BADGE", 1), lab)
        bins = np.linspace(0, max(g[pool].max(), g[sel].max()), 50)
        ax.hist(g[pool], bins=bins, density=True, color="#9AA5B1", alpha=0.8, label=L("pool"))
        ax.hist(g[sel], bins=bins, density=True, histtype="step", color="#C0392B", linewidth=1.4,
                label=L("badge_round1"))
        ax.set_xlabel(L("g_loop0"))
        ax.set_ylabel(L("density"))
        ax.set_title(ds, fontsize=9)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.4)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: dec(f"{v:g}")))
        _panel_label(ax, letter)
    fig.tight_layout()
    _save(fig, "22_badge_norm_selection.png")


def fig_tram_selection():
    """Number of images with a tram in the labeled set of BDD100K over the loops."""
    D = _sel_data("BDD100K")
    tram = D.cls[:, 4] > 0
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.8))
    for s in C.STRATS:
        c, m, ls = C.style(s)
        ys = [int(tram[D.labeled(s, L_)].sum()) for L_ in range(25)]
        ax.plot(range(25), ys, color=c, marker=m, linestyle=ls, markersize=3, linewidth=1.3, label=SHORT[s])
    ax.axhline(int(tram[D.nontest].sum()), color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel(L("loop"))
    ax.set_ylabel(L("tram_images"))
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, fontsize=7, loc="lower right")
    fig.tight_layout()
    _save(fig, "23_tram_selection.png")


def fig_selection_composition():
    """Relative deviation of the composition of the round 1-7 selections from the pool (table 8-1)."""
    rows = C.read_table("8-1")
    feats = ["night_images", "objects_per_image", "images_with_pedestrian", "images_with_cyclist",
             "images_with_truck"]
    bar_h = 0.13
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 3.9), sharey=True, sharex=True)
    for ax, letter, ds in zip(axes, "ab", ["BDD100K", "KITTI"]):
        pool = next(r for r in rows if r["dataset"] == ds and r["strategy"] == C.text("pool"))
        for j, s in enumerate(C.STRATS):
            r = next(r for r in rows if r["dataset"] == ds and r["strategy"] == SHORT[s] and r["rounds"] == "1-7")
            c, _, _ = C.style(s)
            for i, col in enumerate(feats):
                if not r[col]:
                    continue
                dev = 100 * (float(r[col]) / float(pool[col]) - 1)
                y = i + (j - 2.5) * bar_h
                ax.barh(y, dev, height=bar_h * 0.85, color=c, label=SHORT[s] if i == 0 else None)
        if ds == "KITTI":
            ax.text(0, 0, L("no_tags"), ha="center", va="center", fontsize=7.5, color="gray")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(range(len(feats)))
        ax.set_yticklabels([L(f) for f in feats])
        ax.grid(axis="x", alpha=0.3)
        ax.set_xlabel(L("deviation"))
        ax.set_title(f"({letter}) {ds}", loc="left", fontsize=9, fontweight="bold")
    axes[0].invert_yaxis()  # shared y axis: invert once
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.55, 1.03))
    fig.tight_layout()
    for ax in axes:
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:+.0f}".replace("+0", "0").replace("-", "−")))
    # no decimal y formatter here: it would overwrite the feature labels on the y axis
    _save(fig, "24_selection_composition.png", decimal_axes=False)


FIGS = {"1": fig_learning_curves, "19": fig_step_size, "21": fig_umap_selection,
        "22": fig_badge_norm_selection, "23": fig_tram_selection, "24": fig_selection_composition}

if __name__ == "__main__":
    p = C.add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("figures_to_make", nargs="*", metavar="FIG",
                   help=f"figure numbers ({', '.join(FIGS)}); default: all")
    args = p.parse_args()
    unknown = [k for k in args.figures_to_make if k not in FIGS]
    if unknown:
        p.error(f"unknown figure(s): {', '.join(unknown)}; available: {', '.join(FIGS)}")
    C.apply_common_args(args)
    for k in args.figures_to_make or list(FIGS):
        print(f"Figure {k}")
        FIGS[k]()
