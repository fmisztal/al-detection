"""
Run the active learning experiment (protocol of the main experiment of the thesis: 25 loops, 2% start, 3% step, test set 2000,
SPLIT_SEED=42, YOLO11n, 50 + 20 epochs, batch 8).

Examples:
  python scripts/run_experiment.py                                   # all strategies on both datasets
  python scripts/run_experiment.py --datasets KITTI --strategies BADGE Random
  python scripts/run_experiment.py --datasets KITTI --debug 200 --loops 2 --init-pct 0.2 --step-pct 0.2
                                                                     # smoke test (2 epochs per loop)

The full run is 300 training cycles (6 strategies x 2 datasets x 25 loops); the thesis ran it on an RTX 4090.
"""
import argparse
import hashlib
import os
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from al_detection import config, strategies  # noqa: E402
from al_detection.engine import run_experiment  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["BDD100K", "KITTI"], choices=list(config.DATASET_FOLDERS))
    p.add_argument("--strategies", nargs="+", default=list(strategies.STRATEGIES), choices=list(strategies.STRATEGIES))
    p.add_argument("--datasets-dir", type=Path, default=Path(os.environ.get("DATASETS_DIR", REPO / "datasets")),
                   help="directory with kitti_yolo/ and bdd_yolo/ (default ./datasets or $DATASETS_DIR)")
    p.add_argument("--run", default="main", help="run name; output goes to <out>/<run>/ (default main)")
    p.add_argument("--out", type=Path, default=REPO / "runs", help="output root (default ./runs)")
    p.add_argument("--device", default=None, help="CUDA device (default config.DEVICE = 0)")
    p.add_argument("--loops", type=int, default=None, help=f"number of loops (default {config.TOTAL_LOOPS})")
    p.add_argument("--init-pct", type=float, default=None, help=f"start set fraction (default {config.INITIAL_SIZE_PCT})")
    p.add_argument("--step-pct", type=float, default=None, help=f"acquisition step fraction (default {config.STEP_SIZE_PCT})")
    p.add_argument("--debug", type=int, default=None, metavar="N",
                   help="smoke test: use only N images (20%% of them as test set) and 2 epochs per loop")
    p.add_argument("--any-ultralytics", action="store_true",
                   help=f"do not require Ultralytics {config.REQUIRED_ULTRALYTICS} (results will not match the thesis)")
    args = p.parse_args()

    if args.loops is not None:
        config.TOTAL_LOOPS = args.loops
    if args.init_pct is not None:
        config.INITIAL_SIZE_PCT = args.init_pct
    if args.step_pct is not None:
        config.STEP_SIZE_PCT = args.step_pct
    if args.debug is not None:
        config.DEBUG_MODE, config.DEBUG_LIMIT = True, args.debug
    if args.device is not None:
        config.DEVICE = int(args.device) if args.device.isdigit() else args.device

    import ultralytics
    if ultralytics.__version__ != config.REQUIRED_ULTRALYTICS and not args.any_ultralytics:
        raise SystemExit(f"Ultralytics {ultralytics.__version__} installed, the main experiment used "
                         f"{config.REQUIRED_ULTRALYTICS}: pip install ultralytics=={config.REQUIRED_ULTRALYTICS} "
                         f"(or pass --any-ultralytics)")

    start = datetime.now()
    print(f"START: {start:%Y-%m-%d %H:%M:%S}")
    # Record of the exact code and settings of the run (goes to the log)
    print(f"Ultralytics {ultralytics.__version__} | run={args.run} | SPLIT_SEED={config.SPLIT_SEED} | "
          f"loops={config.TOTAL_LOOPS} | start={config.INITIAL_SIZE_PCT} | step={config.STEP_SIZE_PCT} | "
          f"test={config.TEST_SET_SIZE} | debug={config.DEBUG_MODE}")
    for f in ["config.py", "data.py", "engine.py", "strategies.py"]:
        print(f"  md5 al_detection/{f}: {hashlib.md5((REPO / 'al_detection' / f).read_bytes()).hexdigest()}")
    print(f"Datasets: {args.datasets} | strategies: {args.strategies}")

    for ds in args.datasets:
        cfg = config.dataset_config(ds, args.datasets_dir)
        for name in args.strategies:
            run_experiment(name, strategies.STRATEGIES[name], cfg, out_dir=args.out / args.run)

    end = datetime.now()
    print(f"END: {end:%Y-%m-%d %H:%M:%S} | duration: {end - start}")


if __name__ == "__main__":
    main()
