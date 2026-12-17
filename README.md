# Active learning for object detection (YOLO11n, KITTI and BDD100K)

Code, results and selection lists of the master's thesis

> Filip Misztal, *Zastosowanie aktywnego uczenia w zagadnieniach detekcji obiektów*
> (*Application of active learning in object detection issues*), Warsaw University of Technology, 2026.

Six pool-based active learning strategies are compared under one protocol on two driving datasets:

- **Random**: the baseline.
- **Margin**: uncertainty.
- **Entropy**: uncertainty.
- **CoreSet**: diversity.
- **BADGE**: uncertainty and diversity combined.
- **Consistency**: prediction stability under test-time augmentation.

The detector is YOLO11n with COCO-pretrained weights, starting from 2% of the pool and adding 3% per loop for 24 acquisition rounds.

The repository contains:

- everything needed to rerun the experiment;
- the raw result CSVs of every run used in the thesis;
- the lists of images selected in every loop;
- the scripts that produce all tables and the analysis figures of the thesis from those files.

## Main result

Area under the learning curve (AULC, mAP50 integrated over the labeled-set size), relative to Random.
Source: `results/tables/table-7-1-aulc.csv`, computed from `results/main/`.

| Strategy | BDD100K AULC | vs Random | KITTI AULC | vs Random |
|---|---|---|---|---|
| Random | 4598.3 | — | 3167.6 | — |
| Margin | 4538.7 | −1.3% | 3184.0 | +0.5% |
| Entropy | 4506.6 | −2.0% | 3195.5 | +0.9% |
| CoreSet | 4663.4 | +1.4% | 3190.9 | +0.7% |
| **BADGE** | **4806.8** | **+4.5%** | **3310.1** | **+4.5%** |
| Consistency | 4401.6 | −4.3% | 3153.9 | −0.4% |

BADGE is the only strategy that is clearly ahead of random sampling on both datasets. The others stay within a few
percent of Random. A second run of BADGE on KITTI (`results/replica`) differs from the first by about 1% AULC. That
run used another machine and Ultralytics 8.4.14, so the 1% covers both training noise and the change of environment.
Each strategy was run with one seed. The thesis discusses this limitation and the other ones.

## Repository layout

```
al_detection/          the experiment: protocol (config.py), data split (data.py), strategies, AL loop (engine.py)
scripts/
  prepare_kitti.py       KITTI  -> YOLO format, five common classes
  prepare_bdd100k.py     BDD100K -> the 20 000-image subset in YOLO format
  run_experiment.py      the active learning experiment
  oracle_baseline.py     training on the whole pool under the same protocol
  evaluate_external.py   evaluation of checkpoints on BDD100K val, the KITTI test set and Argoverse-HD
  extract_embeddings.py  per-image features of checkpoints (input of the chapter 8 analysis)
analysis/              tables and figures of the thesis (common.py holds paths, names and table headers)
tests/                 check of the CoreSet feature extraction on the installed Ultralytics version
data/                  bdd100k_subset.txt: the 20 000 BDD100K images used
results/               result CSVs of every run, generated tables and figures (see "Runs" below)
splits/                test set and labeled set after every loop, per run, dataset and strategy
```

## Setup

Python 3.10, a CUDA GPU for training. Install PyTorch for your CUDA version first
(<https://pytorch.org/get-started/locally/>), then:

```
pip install -r requirements.txt
```

The main experiment used **Ultralytics 8.4.228** (pinned in `requirements.txt`). `run_experiment.py` refuses to
start with another version unless `--any-ultralytics` is given. The training chain is sensitive to the
library version, and results obtained with a different version are not comparable with the thesis.

## Data

The datasets are not redistributed. Download them from the official sites and accept their terms of use.

| Dataset | Source | Used as |
|---|---|---|
| KITTI 2D object detection (training part, 7481 images) | <https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d> | pool + test set |
| BDD100K (100K images and labels) | <https://bdd-data.berkeley.edu/> | 20 000-image subset of `train` as pool + test set; `val` for external evaluation |
| Argoverse-HD (Argoverse-HD-Full) | <https://mtli.github.io/streaming/> | external evaluation only |

Expected layout (the default `--datasets-dir` is `./datasets`):

```
datasets/
  kitti_raw/images/*.png                      KITTI data_object_image_2/training/image_2
  kitti_raw/labels/*.txt                      KITTI data_object_label_2/training/label_2
  bdd_raw/bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_{train,val}.json
  bdd_raw/bdd100k/bdd100k/images/100k/{train,val}/*.jpg
  argoverse_raw/...                           Argoverse-HD-Full extracted (Argoverse-HD/annotations/val.json,
                                              Argoverse-1.1/tracking/...)
```

```
python scripts/prepare_kitti.py      # -> datasets/kitti_yolo  (images/, labels/)
python scripts/prepare_bdd100k.py    # -> datasets/bdd_yolo    (the subset listed in data/bdd100k_subset.txt)
python scripts/evaluate_external.py --prepare bdd_val kitti_test argoverse   # -> datasets/eval/
```

Five common classes are used: 0 Car (KITTI: + Van; BDD100K: + bus), 1 Truck, 2 Pedestrian (KITTI: + Person_sitting),
3 Cyclist (BDD100K: rider, bike, motor), 4 Tram (BDD100K: train). Tram is extremely rare in BDD100K (31 images in the
subset).

The split is deterministic. The image names are sorted and shuffled with `SPLIT_SEED = 42`. The first 2000 images
form the test set and 2% of the rest form the start set. The test set and the start set are therefore the same for
all strategies. The resulting lists are stored in `splits/` and can be used directly.

## Reproducing

### Tables and figures from the stored results (no GPU)

```
python analysis/results_tables.py          # chapter 7 tables (needs only results/)
python analysis/thesis_figures.py 1 19     # learning curves and step-size control run (needs only results/)
```

The remaining scripts also need the prepared datasets and the per-image features of the checkpoints
(`--embeddings`, default `./embeddings`). You can download them from the release (see below) or compute them with
`scripts/extract_embeddings.py`.

```
python analysis/derived_features.py        # UMAP of BADGE features and BDD100K image brightness (into embeddings/)
python analysis/selection_analysis.py      # chapter 8 tables
python analysis/thesis_figures.py          # all figures
python analysis/dataset_stats.py           # tables 6.1, 6.2 (also needs datasets/eval from --prepare)
python analysis/detection_precision.py     # table 5.1 (needs checkpoints/*_BADGE_L00.pt)
python analysis/measure_feature_drift.py   # results/feature_drift
```

The output goes to `results/tables` and `results/figures` in English. With `--lang pl`, the scripts write the
Polish file names, headers and labels of the thesis, and those files are byte-identical to the ones in the thesis.

The number in a table file name is the chapter and the order in which the script writes it, not the number of the
table in the thesis:

| File | In the thesis |
|---|---|
| `table-5-1-detection-hits.csv` | table 5.1 |
| `table-6-1-counts.csv` | table 6.2 |
| `table-6-2-bdd-attributes.csv` | numbers in section 6.1 (BDD100K time of day and scene type) |
| `table-7-1-aulc.csv` | table 7.1 |
| `table-7-2-budget.csv` | table 7.3 |
| `table-7-3-overlap.csv` | table 7.2 |
| `table-7-4-classes.csv` | table 7.5 |
| `table-7-5-external.csv` | table 7.4 |
| `table-7-6-protocols.csv` | table 7.6 |
| `table-8-1-selection-composition.csv` | appendix table 2.1 and figure 8.3 |
| `table-8-2-boxes.csv` | table 8.3 |
| `table-8-3-coverage.csv` | table 8.1 |
| `table-8-4-g-norm.csv` | table 8.2 |
| `table-8-5-tram.csv` | figure 8.4 |
| `table-8-6-argoverse.csv` | table 8.4 |

### The experiment

```
python scripts/run_experiment.py                                   # 6 strategies x 2 datasets x 25 loops
python scripts/run_experiment.py --datasets KITTI --strategies BADGE Random
python scripts/run_experiment.py --datasets KITTI --strategies Random --debug 200 --loops 2 \
       --init-pct 0.2 --step-pct 0.2 --any-ultralytics               # smoke test, a few minutes
```

The output of a run goes to `runs/<run>/` (`--run`, default `main`), with the same layout as `results/<run>/` and
`splits/<run>/`:

- `results_<dataset>_<strategy>.csv`: one row per loop;
- `splits/<dataset>_<strategy>/`: the test list and the selection lists;
- `train/<dataset>/<strategy>_loop_<n>/`: Ultralytics training directories with the weights of every loop.

The full experiment is 300 training cycles. In the thesis it ran on an NVIDIA RTX 4090.

```
python scripts/oracle_baseline.py                                  # -> runs/oracle
python scripts/evaluate_external.py --targets bdd_val kitti_test argoverse --loops 0 4 8 12 16 20 24
python scripts/extract_embeddings.py --dataset KITTI               # and --dataset BDD100K
python tests/test_coreset_embeddings.py --images datasets/kitti_yolo/images
```

Training on a GPU is not bit-exact, so a rerun gives slightly different curves (see `results/replica` for the size of
the difference). Given a trained model, the selection is reproducible: the split is seeded, and BADGE uses a fixed
k-means++ seed.

## Protocol

| Parameter | Value |
|---|---|
| Model | YOLO11n (`yolo11n.pt`, COCO weights) |
| Test set | 2000 images, fixed (`SPLIT_SEED = 42`) |
| Start set | 2% of the pool (KITTI 109, BDD100K 360 images) |
| Step | 3% of the pool per loop (KITTI 164, BDD100K 540 images) |
| Loops | 25 (loop 0 + 24 acquisitions) |
| Training | loop 0: 50 epochs from COCO weights; loops 1–24: 20 epochs fine-tuning from the previous `best.pt` |
| Batch, image size | 8, 640 |
| Metric | mAP50 on the test set after every loop; AULC = trapezoidal area under mAP50 vs labeled-set size |

`best.pt` is chosen by Ultralytics on the validation set given to `train()`. In this protocol that set is the test
set. This is a known limitation discussed in the thesis. The external evaluation (`results/external`) uses data
outside the loop.

## Strategies (`al_detection/strategies.py`)

| Name in code/CSV | Name in thesis | Score / selection |
|---|---|---|
| `Random` | Random | random sample of the pool |
| `LeastConfidence` | Margin | mean over detections (conf ≥ 0.3) of 1 − 2·\|conf − 0.5\|; top-k |
| `Entropy` | Entropy | mean binary entropy of the detection confidences (conf ≥ 0.3); top-k |
| `CoreSet` | CoreSet | greedy k-center on L2-normalised SPPF features (cosine distance), labeled set included |
| `BADGE` | BADGE | k-means++ on g = outer(e, h): h = SPPF features, e = per-class error from the pre-NMS class scores |
| `Consistency` | Consistency | std of the mean detection confidence over original / flipped / brightened image; top-k |

`LeastConfidence` is the historical code name of margin sampling. It is kept so that the CSV files of all runs keep
the same column and file names.

## Runs

| Run | Content | Working tag in the experiment logs |
|---|---|---|
| `main` | main experiment: 6 strategies x 2 datasets, one protocol | v2 (Random, Margin, Entropy), v22 (BADGE, Consistency), v3 (CoreSet) |
| `step_10pct` | control run with a 10% step, 8 loops (Random, BADGE; CoreSet there has the bug below) | krok10 |
| `coreset_ignoring_labeled_set` | CoreSet in which the features of the labeled set were zero vectors | v22 (CoreSet) |
| `replica` | second run of BADGE on KITTI, on another machine with Ultralytics 8.4.14 (run-to-run noise) | v2 (BADGE, KITTI) |
| `original_protocol` | original run, before the protocol was unified (batch size and test set differed between strategies; results only) | — |
| `oracle` | training on the whole pool, 50 + 20 epochs | seed42 |
| `external` | evaluation of checkpoints on BDD100K val, the KITTI test set and Argoverse-HD; column `run` | — |

The working tags link these files to the experiment logs. The thesis itself uses descriptive names only.

**CoreSet bug (thesis, section 6.5).** In the first CoreSet runs the forward hook collecting the features of the
labeled set was registered on a model whose Ultralytics predictor already existed. The predictor holds its own copy
of the model, so the hook captured nothing and the labeled set was described by zero vectors. CoreSet then selected
diverse images within each batch but ignored what was already labeled. The code in this repository creates a fresh
predictor after registering the hook. It also raises an error on missing or zero features, and
`tests/test_coreset_embeddings.py` checks this behaviour.

## Checkpoints and features

The checkpoints of the main experiment and the per-image features are attached to the GitHub release `v1.0` of this
repository and are valid for later versions as well. They are not stored in git.

- `checkpoints.zip`:
  - loop 24 of every strategy and dataset;
  - the BADGE chain: KITTI loops 0, 5, 6, 10, 12, 15, 18; BDD100K loops 0, 6, 12, 18.
  - Names: `<KITTI|BDD>_<strategy>_L<nn>.pt`, where `LeastConf` stands for Margin. Unpack into `checkpoints/`.
- `embeddings.zip`: the output of `scripts/extract_embeddings.py` and `analysis/derived_features.py` for these
  checkpoints, computed for every image of KITTI (7481) and of the BDD100K subset (20 000). Unpack into `embeddings/`.
  - `<prefix>_<strategy>_L<nn>_emb_norm.npy`: L2-normalised SPPF features (256 values per image), the feature space
    of CoreSet and BADGE;
  - `..._badge_mag.npy`: the length of the BADGE gradient embedding, `||g||`;
  - `..._cls_probs.npy`: the per-class scores used to build that embedding (5 values per image);
  - `<dataset>_image_paths.txt`: the image order of all arrays;
  - `BDD_BADGE_L24_umap2d.npy`, `BDD100K_brightness.npy`: UMAP projection and image brightness (BDD100K).
- `SHA256SUMS.txt`: checksums of both archives.

## License

Code: MIT (see `LICENSE`). The result files and lists in `results/`, `splits/` and `data/` describe images of
KITTI, BDD100K and Argoverse-HD. Those datasets themselves remain under their own terms.
