"""
scripts/calibrate_vision.py

Fits per-finding detection thresholds for the TorchXRayVision model on the
NORMAL images of a calibration set and writes config/vision_calibration.json,
which the vision agent loads automatically.

    python scripts/calibrate_vision.py --labels /data/shenzhen/labels.csv \
        --dataset-name "NLM Shenzhen" --target-specificity 0.90

Method: one common quantile q is applied to every finding's score distribution
on normal images (threshold = q-quantile, never below the model's own 0.5 and
never above 0.99). q is the smallest value for which at least
--target-specificity of normal images have no detected finding at all.

Why: the model's built-in thresholds flag Infiltration / Fibrosis / Emphysema
on most normal X-rays from other hospitals (Montgomery: 1% specificity).

Calibrate on one dataset, evaluate on another. Numbers on the calibration set
itself are optimistic. Labels: CSV with columns image, abnormal (0/1).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.vision_agent.agent import CALIBRATION_PATH, PATHOLOGY_CLASSES  # noqa: E402

FLOOR, CEILING = 0.5, 0.99


def fit_thresholds(normal_scores: np.ndarray, target_specificity: float,
                   floor: float = FLOOR, ceiling: float = CEILING) -> tuple[np.ndarray, float, float]:
    """Returns (thresholds per finding, quantile q used, specificity achieved on these normals)."""
    for q in np.round(np.arange(0.50, 1.0, 0.0005), 4):
        t = np.clip(np.quantile(normal_scores, q, axis=0), floor, ceiling)
        spec = float(np.mean(np.all(normal_scores < t, axis=1)))
        if spec >= target_specificity:
            return t, float(q), spec
    t = np.full(normal_scores.shape[1], ceiling)
    return t, 1.0, float(np.mean(np.all(normal_scores < t, axis=1)))


def summarise(scores: np.ndarray, y: np.ndarray, t: np.ndarray) -> dict:
    detected = scores >= t
    normal, abnormal = detected[y == 0], detected[y == 1]
    return {
        "specificity_any_finding": float(np.mean(~normal.any(axis=1))),
        "sensitivity_any_finding": float(np.mean(abnormal.any(axis=1))) if len(abnormal) else None,
        "normals_flagged_per_finding": {c: int(normal[:, i].sum()) for i, c in enumerate(PATHOLOGY_CLASSES)},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, type=Path, help="CSV with columns image, abnormal")
    ap.add_argument("--images-root", type=Path, help="Defaults to the labels file's folder")
    ap.add_argument("--dataset-name", help="Recorded in the calibration file (default: labels path)")
    ap.add_argument("--target-specificity", type=float, default=0.90,
                    help="Share of normal images that must have no detected finding")
    ap.add_argument("--out", type=Path, default=CALIBRATION_PATH)
    ap.add_argument("--scores-cache", type=Path,
                    help="Reuse/save raw (uncalibrated) scores here to skip re-scoring")
    args = ap.parse_args(argv)

    with open(args.labels, newline="") as f:
        rows = list(csv.DictReader(f))
    root = args.images_root or args.labels.parent
    paths = [root / r["image"] for r in rows]
    y = np.array([int(r["abnormal"]) for r in rows])
    if (y == 0).sum() < 50:
        print(f"Only {(y == 0).sum()} normal images — too few to fit thresholds reliably.", file=sys.stderr)
        return 1

    from agents.vision_agent.agent import XRV_VERSION, XRVChestModel, score_images

    if args.scores_cache and args.scores_cache.exists():
        scores = np.loadtxt(args.scores_cache, delimiter=",")
        model_version = XRV_VERSION
        print(f"Loaded raw scores for {len(scores)} images from {args.scores_cache}")
    else:
        model = XRVChestModel(calibrated=False).eval()
        model_version = model.version
        print(f"Scoring {len(paths)} images with {model_version} (uncalibrated)")
        scores = score_images(paths, model)
        if args.scores_cache:
            np.savetxt(args.scores_cache, scores, delimiter=",", fmt="%.6f")
    if len(scores) != len(paths):
        print("Score cache doesn't match the labels file — delete it and re-run.", file=sys.stderr)
        return 1

    t, q, _ = fit_thresholds(scores[y == 0], args.target_specificity)
    before = summarise(scores, y, np.full(len(PATHOLOGY_CLASSES), 0.5))
    after = summarise(scores, y, t)

    record = {
        "model": model_version,
        "dataset": f"{args.dataset_name or args.labels} (normal images, n={int((y == 0).sum())})",
        "method": (f"Per-finding threshold = {q:.4f}-quantile of scores on normal images, "
                   f"clipped to [{FLOOR}, {CEILING}]; q chosen as the smallest giving >= "
                   f"{args.target_specificity:.0%} of normal images with no detected finding."),
        "target_specificity_any_finding": args.target_specificity,
        "quantile": q,
        "calibration_set_results": {"before (built-in 0.5)": before, "after": after,
                                    "note": "in-sample: optimistic; evaluate on a different dataset"},
        "created": time.strftime("%Y-%m-%d"),
        "thresholds": {c: round(float(v), 4) for c, v in zip(PATHOLOGY_CLASSES, t)},
    }
    args.out.write_text(json.dumps(record, indent=2) + "\n")

    print(f"\nq = {q:.4f}   (calibration set, in-sample)")
    print(f"  specificity, any finding: {before['specificity_any_finding']:.0%} -> {after['specificity_any_finding']:.0%}")
    if after["sensitivity_any_finding"] is not None:
        print(f"  sensitivity, any finding: {before['sensitivity_any_finding']:.0%} -> {after['sensitivity_any_finding']:.0%}")
    print(f"\n{'finding':20} {'threshold':>9} {'normals flagged before -> after':>32}")
    n_norm = int((y == 0).sum())
    for i, c in enumerate(PATHOLOGY_CLASSES):
        b, a = before["normals_flagged_per_finding"][c], after["normals_flagged_per_finding"][c]
        print(f"{c:20} {t[i]:>9.3f} {b:>18}/{n_norm} -> {a}/{n_norm}")
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
