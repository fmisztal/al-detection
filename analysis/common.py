"""
Shared constants, paths and helpers for the analysis scripts.

All analysis scripts read the result CSVs in ``results/`` and the selection lists in ``splits/``.
The selection analysis (chapter 8) additionally needs local copies of the datasets and the
per-image embeddings produced by ``scripts/extract_embeddings.py`` (not stored in the repository).

Language: tables and figures are produced in English by default. ``--lang pl`` reproduces the exact
Polish file names, column headers and figure labels used in the thesis.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

# Some messages and --help texts contain non-ASCII symbols; do not fail on consoles with a legacy code page.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
SPLITS_DIR = REPO / "splits"

# Overridable from the command line (see add_common_args / apply_common_args).
DATASETS_DIR = REPO / "datasets"
EMB_DIR = REPO / "embeddings"
TABLES_DIR = RESULTS / "tables"
FIGURES_DIR = RESULTS / "figures"
LANG = "en"

# Strategy identifiers as used in the code and CSV files, and their names in the thesis.
# "LeastConfidence" is the historical code name of margin sampling.
STRATS = ["Random", "LeastConfidence", "Entropy", "CoreSet", "BADGE", "Consistency"]
NAMES = {"Random": "Random", "LeastConfidence": "Margin", "Entropy": "Entropy", "CoreSet": "CoreSet",
         "BADGE": "BADGE", "Consistency": "Consistency"}
DATASETS = ["BDD100K", "KITTI"]
CLASSES = ["Car", "Truck", "Pedestrian", "Cyclist", "Tram"]

# Runs (directory names in results/ and splits/, column "run" in results/external/eval_*.csv):
#   main                          main experiment of the thesis (all six strategies, one protocol)
#   step_10pct                    control run with a 10% acquisition step (Random, BADGE; its CoreSet had the
#                                 embedding bug and is not used)
#   coreset_ignoring_labeled_set  CoreSet whose labeled-set embeddings were zero (bug, thesis section 6.5)
#   replica                       repetition of BADGE on KITTI (run-to-run noise)
#   original_protocol             original run with a non-uniform protocol (results only)
#   oracle                        training on the whole pool
MAIN = "main"

# Plot style: colour, marker, line style.
STYLE = {
    "Random":          ("#888888", "o", "-"),
    "LeastConfidence": ("#4878CF", "s", "--"),
    "Entropy":         ("#6ACC65", "^", "--"),
    "CoreSet":         ("#B47CC7", "P", "-"),
    "BADGE":           ("#C4AD66", "*", "-"),
    "Consistency":     ("#77BEDB", "X", "-"),
}


def style(s):
    return STYLE[s]


def splits_dir(ds, s, run=MAIN):
    """Directory with test.txt and train_loop_XX.txt of strategy s in a run (default: main experiment)."""
    return SPLITS_DIR / run / f"{ds}_{s}"


# ── CSV and learning curves ──────────────────────────────────────────────────────

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_results(ds, s, run=MAIN):
    """Rows of results/<run>/results_<ds>_<s>.csv, None if missing."""
    p = RESULTS / run / f"results_{ds}_{s}.csv"
    return read_csv(p) if p.exists() else None


def curve(rows, col="mAP50_All"):
    """(Train_Size, metric) arrays; col="no_tram" = mean AP50 of the four classes without Tram."""
    xs = np.array([int(r["Train_Size"]) for r in rows], float)
    if col == "no_tram":
        ys = np.array([np.mean([float(r[f"mAP50_{c}"]) for c in CLASSES[:4]]) for r in rows])
    else:
        ys = np.array([float(r[col]) for r in rows])
    return xs, ys


def aulc(xs, ys):
    """Area under the learning curve (trapezoidal rule over Train_Size)."""
    return float(np.sum((xs[1:] - xs[:-1]) * (ys[1:] + ys[:-1]) / 2))


def _trapz_list(ys, xs):
    return sum((xs[i + 1] - xs[i]) * (ys[i] + ys[i + 1]) / 2 for i in range(len(xs) - 1))


def mean_map(xs, ys, x_end):
    """Mean mAP50 over [xs[0], x_end] (trapezoids, linear interpolation at the end of the interval)."""
    grid = np.concatenate([xs[xs < x_end], [x_end]])
    vals = np.interp(grid, xs, ys)
    return _trapz_list(list(vals), list(grid)) / (x_end - grid[0])


def pct(a, b):
    return 100.0 * (a - b) / b


# ── Tables (file name and header per language) ───────────────────────────────────

_CLASS_COLS_PL = [f"{c}_{k}" for c in CLASSES for k in ("L24", "dAULC_proc")]
_CLASS_COLS_EN = [f"{c}_{k}" for c in CLASSES for k in ("L24", "dAULC_pct")]

_COUNT_COLS = {
    "pl": ["zbior", "czesc", "obrazy", "obiekty", "obiekty_na_obraz", "obrazy_bez_obiektow"]
          + [f"{c}_{k}" for c in CLASSES for k in ("obiekty", "obrazy")],
    "en": ["dataset", "part", "images", "objects", "objects_per_image", "images_without_objects"]
          + [f"{c}_{k}" for c in CLASSES for k in ("objects", "images")],
}

TABLES = {
    "5-1": {"pl": ("table-5-1-trafnosc-detekcji.csv",
                   ["zbior", "przedzial_pewnosci", "obrazy", "detekcje", "trafne", "odsetek_trafnych"]),
            "en": ("table-5-1-detection-hits.csv",
                   ["dataset", "confidence_bin", "images", "detections", "hits", "hit_rate"])},
    "6-1": {"pl": ("table-6-1-licznosci.csv", _COUNT_COLS["pl"]),
            "en": ("table-6-1-counts.csv", _COUNT_COLS["en"])},
    "6-2": {"pl": ("table-6-2-bdd-atrybuty.csv", ["atrybut", "czesc", "wartosc", "obrazy", "procent"]),
            "en": ("table-6-2-bdd-attributes.csv", ["attribute", "part", "value", "images", "percent"])},
    "7-1": {"pl": ("table-7-1-aulc.csv",
                   ["zbior", "strategia", "AULC", "dAULC_proc", "AULC_bez_Trama", "dAULC_bez_Trama_proc",
                    "mAP50_L0", "mAP50_L24"]),
            "en": ("table-7-1-aulc.csv",
                   ["dataset", "strategy", "AULC", "dAULC_pct", "AULC_no_tram", "dAULC_no_tram_pct",
                    "mAP50_L0", "mAP50_L24"])},
    "7-2": {"pl": ("table-7-2-budzet.csv", ["zbior", "strategia", "prog1", "prog2", "prog3", "prog4"]),
            "en": ("table-7-2-budget.csv",
                   ["dataset", "strategy", "threshold1", "threshold2", "threshold3", "threshold4"])},
    "7-3": {"pl": ("table-7-3-pokrycie.csv", ["zbior", "strategia_a", "strategia_b", "L01", "L04", "L08", "L12", "L24"]),
            "en": ("table-7-3-overlap.csv", ["dataset", "strategy_a", "strategy_b", "L01", "L04", "L08", "L12", "L24"])},
    "7-4": {"pl": ("table-7-4-klasy.csv", ["zbior", "strategia"] + _CLASS_COLS_PL),
            "en": ("table-7-4-classes.csv", ["dataset", "strategy"] + _CLASS_COLS_EN)},
    "7-5": {"pl": ("table-7-5-zewnetrzne.csv",
                   ["trening", "ocena", "strategia", "sr_mAP50_CTP", "vs_Random_proc", "n_petli"]),
            "en": ("table-7-5-external.csv",
                   ["train", "eval", "strategy", "mean_mAP50_CTP", "vs_Random_pct", "n_loops"])},
    "7-6": {"pl": ("table-7-6-protokoly.csv",
                   ["zbior", "strategia", "AULC_pierwotny", "dAULC_pierwotny_proc", "AULC_powtorzony",
                    "dAULC_powtorzony_proc", "dAULC_bez_Trama_pierwotny", "dAULC_bez_Trama_powtorzony",
                    "mAP50_L0_pierwotny"]),
            "en": ("table-7-6-protocols.csv",
                   ["dataset", "strategy", "AULC_original", "dAULC_original_pct", "AULC_repeated",
                    "dAULC_repeated_pct", "dAULC_no_tram_original", "dAULC_no_tram_repeated",
                    "mAP50_L0_original"])},
    "8-1": {"pl": ("table-8-1-sklad-doboru.csv",
                   ["zbior", "strategia", "rundy", "obiekty_na_obraz", "udzial_car_wsrod_obiektow",
                    "obrazy_z_pedestrian", "obrazy_z_cyclist", "obrazy_z_truck", "obrazy_puste", "obrazy_nocne",
                    "obrazy_autostrada"]),
            "en": ("table-8-1-selection-composition.csv",
                   ["dataset", "strategy", "rounds", "objects_per_image", "car_share_of_objects",
                    "images_with_pedestrian", "images_with_cyclist", "images_with_truck", "empty_images",
                    "night_images", "highway_images"])},
    "8-2": {"pl": ("table-8-2-ramki.csv",
                   ["zbior", "strategia", "ramki_petla1", "ramki_petla7", "ramki_petla24", "ramki_na_obraz_rundy1-7",
                    "delta_aulc_wzgl_ramek_pct", "ramki_do_progu(BDD0.38/KITTI0.90)"]),
            "en": ("table-8-2-boxes.csv",
                   ["dataset", "strategy", "boxes_loop1", "boxes_loop7", "boxes_loop24", "boxes_per_image_rounds1-7",
                    "delta_aulc_vs_boxes_pct", "boxes_to_threshold(BDD0.38/KITTI0.90)"])},
    "8-3": {"pl": ("table-8-3-pokrycie.csv",
                   ["zbior", "strategia", "sr_L4", "p95_L4", "sr_L12", "p95_L12", "sr_L24", "p95_L24",
                    "sr_L24_model_L00", "sr_L24_dzien", "sr_L24_noc", "noc_dobrane_do_L4", "noc_dobrane_do_L24"]),
            "en": ("table-8-3-coverage.csv",
                   ["dataset", "strategy", "mean_L4", "p95_L4", "mean_L12", "p95_L12", "mean_L24", "p95_L24",
                    "mean_L24_model_L00", "mean_L24_day", "mean_L24_night", "night_selected_up_to_L4",
                    "night_selected_up_to_L24"])},
    "8-4": {"pl": ("table-8-4-dlugosc-g.csv",
                   ["zbior", "model_strategia", "petla", "mediana_g_caly_zbior", "gini_g", "mediana_g_pula",
                    "mediana_g_dobrane_w_nastepnej_rundzie", "dobrane_w_gornych_10proc_puli", "pula_2+_klasy_q>0.1",
                    "dobrane_2+_klasy_q>0.1"]),
            "en": ("table-8-4-g-norm.csv",
                   ["dataset", "model_strategy", "loop", "median_g_all", "gini_g", "median_g_pool",
                    "median_g_selected_next_round", "selected_in_top10pct_of_pool", "pool_2+_classes_q>0.1",
                    "selected_2+_classes_q>0.1"])},
    "8-5": {"pl": ("table-8-5-tram.csv", ["strategia"] + [f"petla_{L}" for L in range(25)]),
            "en": ("table-8-5-tram.csv", ["strategy"] + [f"loop_{L}" for L in range(25)])},
    "8-6": {"pl": ("table-8-6-argoverse.csv", ["strategia"] + [f"petla_{L}" for L in range(0, 25, 4)]),
            "en": ("table-8-6-argoverse.csv", ["strategy"] + [f"loop_{L}" for L in range(0, 25, 4)])},
}

# Cell values that are words, not numbers.
CELL_TEXT = {
    "pool": {"pl": "pula", "en": "pool"},
    "coreset_bug": {"pl": "CoreSet (wersja z błędem)", "en": "CoreSet (buggy version)"},
    "whole": {"pl": "calosc", "en": "whole"},
    "test": {"pl": "test", "en": "test"},
    "start": {"pl": "start", "en": "start"},
    "pool_part": {"pl": "pula", "en": "pool"},
    "external_eval": {"pl": "ocena zewnetrzna", "en": "external evaluation"},
    "bdd_val": {"pl": "BDD100K val", "en": "BDD100K val"},
    "argoverse_val": {"pl": "Argoverse-HD val (co 10. klatka)", "en": "Argoverse-HD val (every 10th frame)"},
    "subset": {"pl": "podzbior", "en": "subset"},
    "full_train": {"pl": "caly_train", "en": "full_train"},
    "bin_low": {"pl": "0,1-0,3", "en": "0.1-0.3"},
    "bin_high": {"pl": ">=0,3", "en": ">=0.3"},
    "badge_replica": {"pl": "BADGE_replika", "en": "BADGE (replica)"},
}


def text(key):
    return CELL_TEXT[key][LANG]


def write_table(tid, rows):
    name, header = TABLES[tid][LANG]
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLES_DIR / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  -> {TABLES_DIR / name}")


def read_table(tid):
    """Rows of a generated table as dicts keyed by the ENGLISH column names, whatever the language."""
    name, _ = TABLES[tid][LANG]
    en_header = TABLES[tid]["en"][1]
    with open(TABLES_DIR / name, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        return [dict(zip(en_header, row)) for row in r]


# ── Command line ────────────────────────────────────────────────────────────────

def add_common_args(p: argparse.ArgumentParser):
    p.add_argument("--lang", choices=["en", "pl"], default="en",
                   help="language of file names, headers and labels (pl = exactly as in the thesis)")
    p.add_argument("--tables", type=Path, default=None, help="output directory of tables (default results/tables)")
    p.add_argument("--figures", type=Path, default=None, help="output directory of figures (default results/figures)")
    p.add_argument("--datasets", type=Path, default=None, help="local datasets directory (default ./datasets)")
    p.add_argument("--embeddings", type=Path, default=None,
                   help="directory with extracted embeddings (default ./embeddings)")
    return p


def apply_common_args(args):
    global LANG, TABLES_DIR, FIGURES_DIR, DATASETS_DIR, EMB_DIR
    # The printed summaries contain non-ASCII symbols (Δ, ‖g‖); avoid UnicodeEncodeError on Windows consoles.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    LANG = args.lang
    TABLES_DIR = args.tables or TABLES_DIR
    FIGURES_DIR = args.figures or FIGURES_DIR
    DATASETS_DIR = args.datasets or DATASETS_DIR
    EMB_DIR = args.embeddings or EMB_DIR
