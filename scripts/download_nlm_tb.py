"""
scripts/download_nlm_tb.py

Downloads an NLM tuberculosis chest X-ray set and writes labels.csv
(image, abnormal) for scripts/evaluate_vision.py / calibrate_vision.py:

  montgomery  138 adult CXRs (80 normal, 58 TB), ~0.6 GB, Montgomery County, USA
  shenzhen    662 adult CXRs (326 normal, 336 TB), ~3.8 GB, Shenzhen No.3 Hospital

    python scripts/download_nlm_tb.py --dataset montgomery --out ~/Documents/healthguard_data/montgomery

Terms (from the dataset readme): cite the source, and do not share the data
outside your research group/organization. Keep it OUT of this repository —
the default .gitignore does not cover arbitrary paths.

Source: https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/
Not part of TorchXRayVision's training data, so it is an external test set.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path

ROOT = "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/"
DATASETS = {
    "montgomery": ROOT + "Montgomery-County-CXR-Set/MontgomerySet/",
    "shenzhen": ROOT + "Shenzhen-Hospital-CXR-Set/",
}
# MCUCXR_0001_0.png (Montgomery) / CHNCXR_0001_0.png (Shenzhen); suffix 1 = TB
FILENAME_RE = re.compile(r"^(?:MCUCXR|CHNCXR)_\d{4}_([01])\.(png|txt)$")
BASE = ""  # set from --dataset


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href") or ""
            name = href.rsplit("/", 1)[-1]
            if FILENAME_RE.match(name):
                self.links.append(name)


def _get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "healthguard-eval-downloader"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _list(folder: str) -> list[str]:
    parser = _Links()
    # The bare folder URL returns 403; the generated index.html listing is public.
    parser.feed(_get(BASE + folder + "/index.html").decode("utf-8", "replace"))
    return sorted(set(parser.links))


def _fetch(folder: str, name: str, dest: Path) -> str:
    target = dest / name
    if target.exists() and target.stat().st_size > 0:
        return "cached"
    tmp = target.with_suffix(target.suffix + ".part")
    tmp.write_bytes(_get(BASE + folder + "/" + name))
    tmp.rename(target)
    return "downloaded"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--out", required=True, type=Path, help="Output directory (outside the repo)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    global BASE
    BASE = DATASETS[args.dataset]

    out = args.out.expanduser().resolve()
    if (Path(__file__).resolve().parents[1]) in out.parents:
        print("Refusing to download into the repository — choose a directory outside it.", file=sys.stderr)
        return 2
    images, readings = out / "images", out / "readings"
    images.mkdir(parents=True, exist_ok=True)
    readings.mkdir(parents=True, exist_ok=True)

    pngs = [n for n in _list("CXR_png") if n.endswith(".png")]
    txts = [n for n in _list("ClinicalReadings") if n.endswith(".txt")]
    print(f"Found {len(pngs)} images and {len(txts)} readings")
    if not pngs:
        print("No images found — the listing format may have changed.", file=sys.stderr)
        return 1

    jobs = [("CXR_png", n, images) for n in pngs] + [("ClinicalReadings", n, readings) for n in txts]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, status in enumerate(pool.map(lambda j: _fetch(*j), jobs), 1):
            if i % 25 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} files ({status})", flush=True)

    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "abnormal"])
        for name in pngs:
            w.writerow([f"images/{name}", FILENAME_RE.match(name).group(1)])

    n_abn = sum(1 for n in pngs if FILENAME_RE.match(n).group(1) == "1")
    print(f"Wrote {out / 'labels.csv'}: {len(pngs)} images, {n_abn} abnormal (TB), {len(pngs) - n_abn} normal")
    return 0


if __name__ == "__main__":
    sys.exit(main())
