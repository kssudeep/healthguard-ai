"""
scripts/evaluate_vision.py

Measures the vision model against a labelled chest X-ray set and reports, per
finding: AUC-ROC (with a bootstrap 95% CI), and sensitivity / specificity at the
model's detection threshold.

    python scripts/evaluate_vision.py --labels /data/montgomery/labels.csv

Label CSV formats (auto-detected, or pass --format):
  abnormal  columns: image, abnormal (0/1). Scored with the highest of the 14
            finding scores — a rough "anything abnormal?" check.
  nih       columns: "Image Index", "Finding Labels" ("Effusion|Mass", "No Finding").
  wide      columns: image plus one column per finding (1 = present, 0 = absent,
            -1 or blank = uncertain/unlabelled and excluded), e.g. CheXpert.
Image paths are relative to --images-root (default: the CSV's folder).

Read the numbers honestly: a test set the model was trained on (NIH, CheXpert,
MIMIC, PadChest, OpenI, RSNA for the TorchXRayVision model) inflates them.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.vision_agent.agent import PATHOLOGY_CLASSES  # noqa: E402

ANY_FINDING = "Any finding (max score)"
ALIASES = {  # dataset column/label names → PATHOLOGY_CLASSES
    "pleural effusion": "Effusion", "pleural_effusion": "Effusion", "effusion": "Effusion",
    "pleural thickening": "Pleural_Thickening", "pleural_thickening": "Pleural_Thickening",
}
TRAINED_ON = "NIH ChestX-ray14, PadChest, CheXpert, MIMIC-CXR, Google NIH relabels, OpenI, RSNA Pneumonia"


def _canonical(name: str) -> str | None:
    key = name.strip().lower()
    if key in ALIASES:
        return ALIASES[key]
    for cls in PATHOLOGY_CLASSES:
        if cls.lower() == key.replace(" ", "_"):
            return cls
    return None


# ── Labels ────────────────────────────────────────────────────────────────────

def detect_format(columns: list[str]) -> str:
    cols = {c.strip() for c in columns}
    if {"Image Index", "Finding Labels"} <= cols:
        return "nih"
    if "abnormal" in cols:
        return "abnormal"
    if any(_canonical(c) for c in cols):
        return "wide"
    raise ValueError(f"Can't tell the label format from columns {sorted(cols)}; pass --format")


def parse_labels(rows: list[dict], fmt: str) -> tuple[list[str], dict[str, np.ndarray]]:
    """Returns (image paths, {target name: array of 1/0/nan}). nan = unlabelled."""
    if fmt == "abnormal":
        paths = [r["image"] for r in rows]
        return paths, {ANY_FINDING: np.array([float(r["abnormal"]) for r in rows])}

    if fmt == "nih":
        paths = [r["Image Index"] for r in rows]
        found = [{_canonical(f) for f in r["Finding Labels"].split("|")} for r in rows]
        targets = {cls: np.array([1.0 if cls in f else 0.0 for f in found]) for cls in PATHOLOGY_CLASSES}
        targets[ANY_FINDING] = np.array([0.0 if r["Finding Labels"].strip() == "No Finding" else 1.0 for r in rows])
        return paths, targets

    if fmt == "wide":
        image_col = next((c for c in ("image", "Path", "path", "Image Index") if c in rows[0]), None)
        if image_col is None:
            raise ValueError("wide format needs an image/Path column")
        paths = [r[image_col] for r in rows]
        targets = {}
        for col in rows[0]:
            cls = _canonical(col)
            if cls is None:
                continue
            vals = []
            for r in rows:
                v = (r[col] or "").strip()
                vals.append(float(v) if v in ("0", "1", "0.0", "1.0") else math.nan)
            targets[cls] = np.array(vals)
        return paths, targets

    raise ValueError(f"unknown format {fmt}")


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(y: np.ndarray, scores: np.ndarray, threshold: float = 0.5,
                    bootstrap: int = 1000, seed: int = 0) -> dict:
    from sklearn.metrics import roc_auc_score

    mask = ~np.isnan(y)
    y, scores = y[mask].astype(int), scores[mask]
    n_pos, n = int(y.sum()), int(len(y))
    out = {"n": n, "positives": n_pos, "auc": None, "auc_ci95": None, "sensitivity": None, "specificity": None}
    if n_pos == 0 or n_pos == n:
        return out  # AUC undefined with one class

    out["auc"] = float(roc_auc_score(y, scores))
    pred = scores >= threshold
    out["sensitivity"] = float((pred & (y == 1)).sum() / n_pos)
    out["specificity"] = float((~pred & (y == 0)).sum() / (n - n_pos))

    if bootstrap:
        rng = np.random.default_rng(seed)
        aucs = []
        for _ in range(bootstrap):
            idx = rng.integers(0, n, n)
            if 0 < y[idx].sum() < n:
                aucs.append(roc_auc_score(y[idx], scores[idx]))
        if aucs:
            out["auc_ci95"] = [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]
    return out


# ── Inference ─────────────────────────────────────────────────────────────────

def load_eval_model(calibrated: bool = True):
    from agents.vision_agent.agent import load_model
    from config.settings import settings

    return load_model(settings.VISION_MODEL_WEIGHTS_PATH, calibrated=calibrated)


def predict(paths: list[Path], model) -> np.ndarray:
    """(N, 14) finding scores in PATHOLOGY_CLASSES order, computed as the app does."""
    from agents.vision_agent.agent import score_images

    return score_images(paths, model)


def evaluate(scores: np.ndarray, targets: dict[str, np.ndarray], threshold: float,
             bootstrap: int) -> dict[str, dict]:
    results = {}
    for name, y in targets.items():
        s = scores.max(axis=1) if name == ANY_FINDING else scores[:, PATHOLOGY_CLASSES.index(name)]
        results[name] = compute_metrics(y, s, threshold, bootstrap)
    return results


def to_markdown(results: dict[str, dict], meta: dict) -> str:
    def pct(v):
        return "—" if v is None else f"{v:.0%}"

    lines = [
        f"# Vision model evaluation — {meta['dataset']}",
        "",
        f"- Model: `{meta['model']}`",
        f"- Images: {meta['n_images']} · threshold: {meta['threshold']} · bootstrap: {meta['bootstrap']}",
        f"- Date: {meta['date']}",
        f"- Model trained on: {TRAINED_ON} — results on those datasets are optimistic.",
        "",
        "| Finding | n | Positives | AUC (95% CI) | Sensitivity | Specificity |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for name, m in results.items():
        if m["auc"] is None:
            auc = "n/a (one class)"
        else:
            auc = f"{m['auc']:.3f}" + (f" ({m['auc_ci95'][0]:.3f}–{m['auc_ci95'][1]:.3f})" if m["auc_ci95"] else "")
        lines.append(f"| {name} | {m['n']} | {m['positives']} | {auc} | {pct(m['sensitivity'])} | {pct(m['specificity'])} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--images-root", type=Path, help="Defaults to the labels file's folder")
    ap.add_argument("--format", choices=["auto", "abnormal", "nih", "wide"], default="auto")
    ap.add_argument("--max-images", type=int, help="Evaluate only the first N rows (quick runs)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap resamples for the AUC CI (0 = off)")
    ap.add_argument("--out", type=Path, help="Results folder (default: <labels folder>/eval)")
    ap.add_argument("--uncalibrated", action="store_true",
                    help="Ignore config/vision_calibration.json (model's built-in thresholds)")
    args = ap.parse_args(argv)

    with open(args.labels, newline="") as f:
        rows = list(csv.DictReader(f))
    if args.max_images:
        rows = rows[: args.max_images]
    fmt = detect_format(list(rows[0])) if args.format == "auto" else args.format
    rel_paths, targets = parse_labels(rows, fmt)
    root = args.images_root or args.labels.parent
    paths = [root / p for p in rel_paths]
    missing = [p for p in paths if not p.exists()]
    if missing:
        print(f"{len(missing)} images not found, e.g. {missing[0]}", file=sys.stderr)
        return 1

    from agents.vision_agent.agent import describe_model

    model = load_eval_model(calibrated=not args.uncalibrated)
    print(f"Scoring {len(paths)} images ({fmt} labels) with {describe_model(model)}")
    t0 = time.time()
    scores = predict(paths, model)
    results = evaluate(scores, targets, args.threshold, args.bootstrap)
    meta = {
        "dataset": str(args.labels), "format": fmt, "model": describe_model(model),
        "n_images": len(paths), "threshold": args.threshold, "bootstrap": args.bootstrap,
        "date": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - t0, 1),
    }

    out = args.out or args.labels.parent / "eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    report = to_markdown(results, meta)
    (out / "metrics.md").write_text(report)
    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", *PATHOLOGY_CLASSES])
        for p, row in zip(rel_paths, scores):
            w.writerow([p, *(f"{v:.4f}" for v in row)])
    print("\n" + report + f"\nWrote {out}/metrics.md, metrics.json, predictions.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
