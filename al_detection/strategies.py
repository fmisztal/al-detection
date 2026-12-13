"""
Sample selection strategies for pool-based active learning with a YOLO11 detector.

Every strategy has the signature
    strategy(model, pool_files, n_select, img_dir, train_set=None) -> (selected, remaining)
where pool_files / train_set are image file names inside img_dir and `model` is an ultralytics.YOLO object
trained in the current loop.

Strategies of the thesis (name in the code -> name in the thesis):
    Random          -> Random       random sample (baseline)
    LeastConfidence -> Margin       margin to the 0.5 decision boundary, mean over detections
    Entropy         -> Entropy      binary Shannon entropy of the confidence, mean over detections
    CoreSet         -> CoreSet      greedy k-center on SPPF features (Sener & Savarese, 2018)
    BADGE           -> BADGE        k-means++ on gradient embeddings (Ash et al., 2020)
    Consistency     -> Consistency  std of the mean confidence under test-time augmentations
"""
import random
from pathlib import Path

import cv2
import numpy as np
import torch

from . import config

# Directory for temporary image lists passed to model.predict (set by the engine).
WORK_DIR = Path(".")


def _write_list(name, files, img_dir):
    path = (Path(WORK_DIR) / name).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for img in files:
            f.write(str((img_dir / img).absolute()) + "\n")
    return path


def _rank(scores, pool_files, n_select):
    """Sort (score, file) pairs by decreasing score; the first n_select are selected."""
    scores.sort(key=lambda x: x[0], reverse=True)
    selected = [x[1] for x in scores[:n_select]]
    remaining = [x[1] for x in scores[n_select:]]
    return selected, remaining


# ── Random ─────────────────────────────────────────────────────────────────────

def random_sampling(model, pool_files, n_select, img_dir=None, **kwargs):
    """Random sample of the pool (baseline). Uses the global `random` generator, seeded by Ultralytics."""
    print(f"--- [AL] Random: selecting {n_select} of {len(pool_files)} images ---")
    random.shuffle(pool_files)
    return pool_files[:n_select], pool_files[n_select:]


# ── Uncertainty: margin and entropy ─────────────────────────────────────────────
# Both score every detection with confidence >= 0.3 (lower-confidence detections are mostly false
# positives) and aggregate the scores of an image by their MEAN; an image without detections scores 0.

def margin_sampling(model, pool_files, n_select, img_dir, **kwargs):
    """
    Margin sampling (Scheffer et al., 2001) adapted to the per-class sigmoid confidence of YOLO:
    score = 1 - 2 * |conf - 0.5|, maximal for conf = 0.5 (undecided), minimal for conf -> 0 or 1.
    """
    print(f"--- [AL] Margin: scoring {len(pool_files)} images ---")
    pool_txt = _write_list("pool_list.txt", pool_files, img_dir)
    results = model.predict(source=str(pool_txt), imgsz=config.IMGSZ, verbose=False, stream=True, conf=0.3,
                            device=config.DEVICE)
    scores = []
    for i, result in enumerate(results):
        boxes = result.boxes
        if len(boxes) == 0:
            scores.append((0.0, pool_files[i]))
            continue
        confs = boxes.conf.cpu().numpy()
        margin = 1.0 - 2.0 * np.abs(confs - 0.5)
        scores.append((float(np.mean(margin)), pool_files[i]))
    return _rank(scores, pool_files, n_select)


def entropy_sampling(model, pool_files, n_select, img_dir, **kwargs):
    """Binary Shannon entropy of the confidence (YOLO11 trains its classifier with a per-class BCE loss)."""
    print(f"--- [AL] Entropy: scoring {len(pool_files)} images ---")
    pool_txt = _write_list("pool_list.txt", pool_files, img_dir)
    results = model.predict(source=str(pool_txt), imgsz=config.IMGSZ, verbose=False, stream=True, conf=0.3,
                            device=config.DEVICE)
    scores = []
    eps = 1e-9  # avoids log(0)
    for i, result in enumerate(results):
        boxes = result.boxes
        if len(boxes) == 0:
            scores.append((0.0, pool_files[i]))
            continue
        p = np.clip(boxes.conf.cpu().numpy(), eps, 1.0 - eps)
        box_entropies = - (p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
        scores.append((float(np.mean(box_entropies)), pool_files[i]))
    return _rank(scores, pool_files, n_select)


# ── Diversity: CoreSet ─────────────────────────────────────────────────────────

def _extract_embeddings(model, files, img_dir):
    """
    L2-normalised SPPF features (global average pooling of the last backbone layer), shape (N, 256).

    A forward hook on SPPF collects the features while model.predict runs with conf=0.99, so that NMS has
    almost nothing to process. Ultralytics' predictor may hold its own copy of the model; the hook is therefore
    registered BEFORE a fresh predictor is created (model.predictor = None), so the copy carries the hook.
    (Registering it on a model whose predictor already existed silently produced zero vectors with
    Ultralytics 8.4.2xx: this was the CoreSet bug described in the thesis, section 6.5.)
    Missing or zero activations raise an error instead of returning zeros.
    """
    captured = []

    def _hook(module, inp, out):
        captured.append(out.mean(dim=(2, 3)).detach().cpu().float())

    sppf = next((l for l in model.model.model if type(l).__name__ == "SPPF"), None)
    if sppf is None:
        raise RuntimeError("CoreSet: the model has no SPPF layer")
    handle = sppf.register_forward_hook(_hook)
    model.predictor = None  # fresh predictor created after the hook was registered

    chunk_size = 128
    try:
        for start in range(0, len(files), chunk_size):
            chunk = files[start:start + chunk_size]
            imgs = []
            for f in chunk:
                raw = cv2.imread(str((img_dir / f).absolute()))
                if raw is None:
                    raise RuntimeError(f"CoreSet: cannot read image {f}")
                imgs.append(raw)
            list(model.predict(source=imgs, imgsz=config.IMGSZ, verbose=False,
                               conf=0.99, device=config.DEVICE, workers=0))
    finally:
        handle.remove()
        model.predictor = None  # do not leave a predictor whose model copy still points to the removed hook

    if not captured:
        raise RuntimeError(f"CoreSet: the hook captured no activations for {len(files)} images")
    emb = torch.cat(captured, dim=0).numpy().astype(np.float32)
    print(f"    [hook] captured={len(captured)} tensors, {len(emb)} rows for {len(files)} files")
    if len(emb) < len(files):
        raise RuntimeError(f"CoreSet: {len(emb)} embeddings for {len(files)} images")
    emb = emb[len(emb) - len(files):]   # drop rows of the Ultralytics warm-up pass (at the beginning)

    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    n_zero = int((norms[:, 0] < 1e-8).sum())
    if n_zero:
        raise RuntimeError(f"CoreSet: {n_zero} zero embeddings out of {len(files)}")
    return emb / norms


def _greedy_k_center(pool_emb, train_emb, n_select, chunk=2000):
    """
    Greedy k-center on cosine distances (embeddings are L2-normalised, so distance = 1 - dot product).
    Starts from the distance of every pool image to its nearest labeled image (train_emb; None = no labeled set).
    """
    N = len(pool_emb)
    if train_emb is not None and len(train_emb) > 0 and train_emb.shape[1] == pool_emb.shape[1]:
        min_dists = np.full(N, np.inf, dtype=np.float32)
        for i in range(0, N, chunk):
            c = pool_emb[i:i + chunk]
            min_dists[i:i + chunk] = (1.0 - c @ train_emb.T).min(axis=1)
    else:
        min_dists = np.full(N, np.inf, dtype=np.float32)

    selected = []
    for _ in range(n_select):
        idx = int(np.argmax(min_dists))
        selected.append(idx)
        new_dists = 1.0 - (pool_emb @ pool_emb[idx])
        min_dists = np.minimum(min_dists, new_dists)
    return selected


def core_set_sampling(model, pool_files, n_select, img_dir, train_set=None, **kwargs):
    """
    CoreSet (greedy k-center, Sener & Savarese, 2018) on SPPF features.

    The features of the pool AND of the whole labeled set are computed with the current model in every round,
    in one pass (no cache: features of the same image drift between loops, see results/feature_drift).
    """
    train_files = list(train_set) if train_set else []
    all_files = train_files + list(pool_files)
    print(f"--- [AL] CoreSet: embeddings of {len(train_files)} labeled + {len(pool_files)} pool images ---")
    emb = _extract_embeddings(model, all_files, img_dir)
    train_emb = emb[:len(train_files)] if train_files else None
    pool_emb = emb[len(train_files):]

    # Sanity check: a constant pool-to-labeled distance is exactly what the old bug looked like.
    if train_emb is not None:
        probe = pool_emb[:min(2000, len(pool_emb))]
        d = (1.0 - probe @ train_emb.T).min(axis=1)
        print(f"    pool->labeled distance: min={d.min():.4f} median={np.median(d):.4f} max={d.max():.4f}")
        if np.allclose(d, d[0]):
            raise RuntimeError("CoreSet: distances to the labeled set are constant - suspicious embeddings")

    print(f"--- [AL] CoreSet: greedy k-center ({n_select} of {len(pool_files)}) ---")
    selected_idx = _greedy_k_center(pool_emb, train_emb, n_select)
    selected_set = set(selected_idx)
    selected = [pool_files[i] for i in selected_idx]
    remaining = [f for i, f in enumerate(pool_files) if i not in selected_set]
    return selected, remaining


# ── Prediction stability: Consistency ──────────────────────────────────────────

def consistency_sampling(model, pool_files, n_select, img_dir, **kwargs):
    """
    Test-time augmentation consistency: the score of an image is the standard deviation, over K = 3 versions
    (original, horizontal flip, brightness x1.4), of the mean confidence of its detections (conf >= 0.3;
    0 when there is no detection). Does not assume calibrated probabilities.
    """
    K = 3
    chunk_size = 100
    N = len(pool_files)
    print(f"--- [AL] Consistency: {N} images x {K} augmentations ---")

    def _augment(img, k):
        if k == 0:
            return img
        if k == 1:
            return cv2.flip(img, 1)
        return cv2.convertScaleAbs(img, alpha=1.4, beta=0)

    conf_matrix = np.zeros((N, K), dtype=np.float32)   # [i, k] = mean confidence of image i under augmentation k
    for k in range(K):
        print(f"    augmentation {k + 1}/{K}...")
        for start in range(0, N, chunk_size):
            chunk = pool_files[start:start + chunk_size]
            imgs = []
            for f in chunk:
                raw = cv2.imread(str((img_dir / f).absolute()))
                imgs.append(_augment(raw, k) if raw is not None else np.zeros((640, 640, 3), dtype=np.uint8))
            for j, r in enumerate(model.predict(source=imgs, imgsz=config.IMGSZ, verbose=False,
                                                conf=0.3, device=config.DEVICE, workers=0)):
                if r is not None and len(r.boxes) > 0:
                    conf_matrix[start + j, k] = float(r.boxes.conf.cpu().numpy().mean())

    scores = conf_matrix.std(axis=1)
    scored = sorted(zip(scores.tolist(), pool_files), key=lambda x: x[0], reverse=True)
    return [f for _, f in scored[:n_select]], [f for _, f in scored[n_select:]]


# ── Uncertainty + diversity: BADGE ─────────────────────────────────────────────

def extract_features_and_class_probs(model, files, img_dir):
    """
    One forward pass per image collecting
      features  (N, D): L2-normalised SPPF features,
      cls_probs (N, nc): for every class, the maximum sigmoid class score over the prediction grid
                         (pre-NMS, from forward hooks on the cv3 branches of the Detect head),
                         averaged over the three scales.
    conf=0.99 keeps NMS nearly empty; the hooks see the full pre-NMS output.
    """
    captured_sppf = []
    captured_cls = []   # (B, nc) per batch and scale

    def _sppf_hook(module, inp, out):
        captured_sppf.append(out.mean(dim=(2, 3)).detach().cpu().float())

    def _make_cls_hook():
        def _hook(module, inp, out):
            # out: (B, nc, H, W) class logits -> sigmoid -> maximum over the grid
            captured_cls.append(torch.sigmoid(out).amax(dim=(2, 3)).detach().cpu().float())
        return _hook

    sppf = next((l for l in model.model.model if type(l).__name__ == "SPPF"), model.model.model[-4])
    detect = next((l for l in model.model.model if type(l).__name__ == "Detect"), model.model.model[-1])

    h_sppf = sppf.register_forward_hook(_sppf_hook)
    try:
        h_cls = [cv3.register_forward_hook(_make_cls_hook()) for cv3 in detect.cv3]
    except AttributeError:
        h_cls = []
        print("    [BADGE] WARNING: detect.cv3 not available - cls_probs = 0.5")

    chunk_size = 128
    try:
        for start in range(0, len(files), chunk_size):
            chunk = files[start:start + chunk_size]
            imgs = []
            for f in chunk:
                raw = cv2.imread(str((img_dir / f).absolute()))
                imgs.append(raw if raw is not None else np.zeros((640, 640, 3), dtype=np.uint8))
            list(model.predict(source=imgs, imgsz=config.IMGSZ, verbose=False,
                               conf=0.99, device=config.DEVICE, workers=0))
    finally:
        h_sppf.remove()
        for h in h_cls:
            h.remove()

    print(f"    [BADGE] captured sppf={len(captured_sppf)}, cls={len(captured_cls)} for {len(files)} files")

    nc = getattr(model.model, "nc", 5)
    n_scales = len(detect.cv3)

    if not captured_sppf:
        emb_dim = 256
        try:
            emb_dim = sppf.cv2.conv.out_channels
        except AttributeError:
            pass
        return (np.zeros((len(files), emb_dim), dtype=np.float32),
                np.full((len(files), nc), 0.5, dtype=np.float32))

    emb = torch.cat(captured_sppf, dim=0).numpy().astype(np.float32)
    if len(emb) > len(files):          # drop rows of the warm-up pass (at the beginning)
        emb = emb[len(emb) - len(files):]
    elif len(emb) < len(files):
        emb = np.vstack([emb, np.zeros((len(files) - len(emb), emb.shape[1]), dtype=np.float32)])
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.where(norms > 1e-8, norms, 1.0)

    if captured_cls and n_scales > 0:
        # captured_cls: [batch0_scale0, batch0_scale1, batch0_scale2, batch1_scale0, ...]
        scale_avgs = []
        for i in range(0, len(captured_cls), n_scales):
            scale_avgs.append(torch.stack(captured_cls[i:i + n_scales]).mean(0))   # (B, nc)
        cls_all = torch.cat(scale_avgs, dim=0).numpy().astype(np.float32)
        if len(cls_all) > len(files):
            cls_all = cls_all[len(cls_all) - len(files):]
        elif len(cls_all) < len(files):
            cls_all = np.vstack([cls_all, np.full((len(files) - len(cls_all), nc), 0.5, dtype=np.float32)])
    else:
        cls_all = np.full((len(files), nc), 0.5, dtype=np.float32)

    return emb, cls_all


def build_badge_embeddings(features, cls_probs, num_classes):
    """
    Approximate gradient embedding of BADGE (Ash et al., 2020) for a detector:
        g_i = outer(e_i, h_i)
    h_i: L2-normalised SPPF features; e_i[c] = q_c - 1 for classes with q_c > 0.1 (treated as present),
    0 otherwise; if no class exceeds 0.1, every entry is -0.5 / nc. Because h_i has unit length,
    ||g_i|| = ||e_i||: the length carries the class uncertainty, the direction the scene content.
    """
    N, D = features.shape
    C = num_classes
    badge_embs = np.zeros((N, C * D), dtype=np.float32)
    for i, h in enumerate(features):
        probs = cls_probs[i][:C]
        error = np.zeros(C, dtype=np.float32)
        for c in range(C):
            if probs[c] > 0.1:
                error[c] = probs[c] - 1.0
        if not np.any(error):
            error = np.full(C, -0.5 / C, dtype=np.float32)
        badge_embs[i] = np.outer(error, h).flatten()
    return badge_embs


def _kmeans_plus_plus(embeddings, n_select, seed=42):
    """
    k-means++ seeding (Arthur & Vassilvitskii, 2007): the next centre is drawn with probability proportional
    to the squared distance to the nearest centre chosen so far. The BADGE embeddings are NOT normalised,
    because their length carries the uncertainty.
    """
    rng = np.random.default_rng(seed)
    N = len(embeddings)
    emb = embeddings

    selected = [int(rng.integers(N))]
    min_dists = np.full(N, np.inf, dtype=np.float64)
    for _ in range(n_select - 1):
        c = emb[selected[-1]]
        d2 = np.sum((emb - c) ** 2, axis=1).astype(np.float64)
        min_dists = np.minimum(min_dists, d2)
        total = min_dists.sum()
        if total < 1e-12:
            remaining = [j for j in range(N) if j not in set(selected)]
            selected.append(int(rng.choice(remaining)) if remaining else 0)
        else:
            selected.append(int(rng.choice(N, p=min_dists / total)))
    return selected


def badge_sampling(model, pool_files, n_select, img_dir, **kwargs):
    """BADGE (Ash et al., 2020): k-means++ on the gradient embeddings of the pool images."""
    num_classes = getattr(model.model, "nc", 5)
    print(f"--- [AL] BADGE: embeddings of {len(pool_files)} images (nc={num_classes}) ---")
    features, cls_probs = extract_features_and_class_probs(model, pool_files, img_dir)
    badge_embs = build_badge_embeddings(features, cls_probs, num_classes)

    print(f"--- [AL] BADGE: k-means++ ({n_select} of {len(pool_files)}, dim={badge_embs.shape[1]}) ---")
    selected_idx = _kmeans_plus_plus(badge_embs, n_select)
    selected_set = set(selected_idx)
    selected = [pool_files[i] for i in selected_idx]
    remaining = [f for i, f in enumerate(pool_files) if i not in selected_set]
    return selected, remaining


STRATEGIES = {
    "Random": random_sampling,
    "LeastConfidence": margin_sampling,
    "Entropy": entropy_sampling,
    "CoreSet": core_set_sampling,
    "BADGE": badge_sampling,
    "Consistency": consistency_sampling,
}
