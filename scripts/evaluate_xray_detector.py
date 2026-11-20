"""
scripts/evaluate_xray_detector.py

Measures the validation agent's CLIP "is this a chest X-ray?" check: how many
real X-rays it would wrongly reject, and how many non-X-rays it lets through.

    python scripts/evaluate_xray_detector.py \
        --xrays "/data/montgomery/images/*.png" "/data/shenzhen/images/*.png" \
        --others "/data/my_screenshots/*.png"

Without --others, synthetic screenshots and scikit-image's sample photos are
used as the non-X-ray set (a weaker test than real screenshots and photos).
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.validation_agent.agent import chest_xray_probability  # noqa: E402
from agents.vision_agent.agent import load_image  # noqa: E402
from config.settings import settings  # noqa: E402


def synthetic_negatives(n: int = 40, seed: int = 0) -> dict:
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(seed)
    out = {"grey square": Image.new("RGB", (512, 512), (90, 90, 90)),
           "noise": Image.fromarray(rng.integers(0, 255, (512, 512), dtype=np.uint8)).convert("RGB")}
    for k in range(n):
        bg = int(rng.integers(0, 256))
        fg = 255 - bg if abs(255 - 2 * bg) > 60 else (bg + 128) % 256
        w, h = [(1440, 900), (2186, 1468), (1170, 2532), (1920, 1080)][k % 4]
        im = Image.new("RGB", (w, h), (bg, bg, bg))
        d = ImageDraw.Draw(im)
        for _ in range(int(rng.integers(2, 8))):
            x0, y0 = int(rng.integers(0, w - 50)), int(rng.integers(0, h - 50))
            c = tuple(int(v) for v in rng.integers(0, 256, 3)) if k % 3 == 0 else (int(rng.integers(0, 256)),) * 3
            d.rectangle([x0, y0, x0 + int(rng.integers(40, w // 2)), y0 + int(rng.integers(20, h // 3))], fill=c)
        for y in range(60, h - 30, int(rng.integers(18, 40))):
            d.text((int(rng.integers(10, 200)), y), "Lorem ipsum dolor sit amet " * int(rng.integers(1, 5)), fill=(fg,) * 3)
        out[f"synthetic screenshot {k:02d}"] = im
    try:
        import skimage.data as sd

        for name in ("astronaut", "camera", "coffee", "chelsea", "coins", "moon", "page", "text", "horse",
                     "rocket", "brick", "grass", "gravel", "cell", "retina", "human_mitosis"):
            try:
                a = getattr(sd, name)()
                a = (a * 255).astype(np.uint8) if a.dtype != np.uint8 else a
                out[f"photo: {name}"] = Image.fromarray(a).convert("RGB")
            except Exception:
                pass
    except ImportError:
        pass
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xrays", nargs="+", required=True, help="Glob(s) of real chest X-ray images")
    ap.add_argument("--others", nargs="*", default=[], help="Glob(s) of non-chest-X-ray images")
    ap.add_argument("--threshold", type=float, default=settings.XRAY_DETECTOR_THRESHOLD)
    args = ap.parse_args(argv)

    xray_paths = sorted(p for g in args.xrays for p in glob.glob(g))
    other_paths = sorted(p for g in args.others for p in glob.glob(g))
    if not xray_paths:
        print("No X-ray images matched.", file=sys.stderr)
        return 1

    def score(items):
        """items: (name, image or path). Paths are loaded one at a time — full-size
        X-rays are ~50 MB each in RGB, so loading them all up front exhausts memory."""
        out = []
        for i, (name, img) in enumerate(items, 1):
            if not hasattr(img, "convert"):
                img = load_image(img)[0]
            out.append((name, chest_xray_probability(img)))
            if i % 100 == 0:
                print(f"  {i}/{len(items)}", flush=True)
        return out

    xr = score([(p, p) for p in xray_paths])
    ot = score([(p, p) for p in other_paths] or list(synthetic_negatives().items()))

    px = np.array([p for _, (p, _) in xr])
    po = np.array([p for _, (p, _) in ot])
    t = args.threshold
    print(f"\nThreshold {t}")
    print(f"  real X-rays   n={len(px):4}  P(chest X-ray) min={px.min():.3f}  "
          f"wrongly rejected: {int((px < t).sum())} ({np.mean(px < t):.2%})")
    print(f"  non-X-rays    n={len(po):4}  P(chest X-ray) max={po.max():.3f}  "
          f"wrongly accepted: {int((po >= t).sum())} ({np.mean(po >= t):.2%})"
          + ("" if other_paths else "  [synthetic/sample negatives]"))
    for name, (p, _) in sorted(xr, key=lambda r: r[1][0])[:3]:
        print(f"  lowest-scoring X-ray: {Path(name).name} {p:.3f}")
    for name, (p, looks) in sorted(ot, key=lambda r: -r[1][0])[:3]:
        print(f"  most X-ray-like other: {Path(str(name)).name} {p:.3f} (else: {looks})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
