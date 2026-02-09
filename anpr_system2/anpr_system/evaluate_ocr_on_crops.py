#!/usr/bin/env python3
"""Evaluate CRNN OCR on saved plate crops.

This helps isolate whether poor end-to-end inference is due to:
- CRNN OCR itself (can it read the training-like crops?)
- YOLO cropping / preprocessing mismatch in the full pipeline

Usage (PowerShell):
  Set-Location "...\anpr_system";
    & ".\.venv\Scripts\python.exe" .\evaluate_ocr_on_crops.py --limit 300

Try a stronger decode (recommended for plates):
    & ".\.venv\Scripts\python.exe" .\evaluate_ocr_on_crops.py --limit 300 --enhance_contrast --tight_crop --beam_width 10 --constrain_italian_plate

Export debug visuals for the worst mismatches:
    & ".\.venv\Scripts\python.exe" .\evaluate_ocr_on_crops.py --limit 200 --enhance_contrast --tight_crop --beam_width 10 --constrain_italian_plate --save_debug_images 30

Outputs:
- prints summary metrics
- writes CSV of mismatches to outputs/results/ocr_mismatches.csv
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from modules.inference import CRNNInference
from modules.utils import ANPRConfig, extract_label_from_filename, ensure_dir


@dataclass
class SampleResult:
    filename: str
    gt: str
    pred: str
    edit_dist: int


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def imread_color_unicode(path: Path) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--crops_dir", default=str(ANPRConfig.CROPS_DIR))
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--enhance_contrast", action="store_true", help="Enable contrast+gamma enhancement during OCR")
    parser.add_argument("--tight_crop", action="store_true", help="Auto tight-crop to character content before resize")
    parser.add_argument("--beam_width", type=int, default=1, help="CTC beam width (1=greedy, 10 recommended)")
    parser.add_argument("--constrain_italian_plate", action="store_true", help="Prefer AA999AA pattern during decode")
    parser.add_argument(
        "--save_debug_images",
        type=int,
        default=0,
        help="If >0, save side-by-side debug images for the worst mismatches",
    )
    parser.add_argument("--out_csv", default=str(ANPRConfig.RESULTS_DIR / "ocr_mismatches.csv"))
    args = parser.parse_args()

    random.seed(args.seed)

    crops_dir = Path(args.crops_dir)
    if not crops_dir.exists():
        print(f"❌ crops_dir non esiste: {crops_dir}")
        return 2

    paths = (
        list(crops_dir.glob("*__p*.jpg"))
        + list(crops_dir.glob("*_p*.jpg"))
        + list(crops_dir.glob("PLATE__*.jpg"))
        + list(crops_dir.glob("PLATE_*.jpg"))
    )
    if not paths:
        print(f"❌ Nessuna crop trovata in: {crops_dir}")
        return 2

    random.shuffle(paths)
    paths = paths[: max(1, min(args.limit, len(paths)))]

    ocr = CRNNInference(
        weights_path=None,
        device=None,
        enhance_contrast=bool(args.enhance_contrast),
        auto_tight_crop=bool(args.tight_crop),
        ctc_beam_width=int(args.beam_width),
        constrain_italian_plate=bool(args.constrain_italian_plate),
    )

    total = 0
    exact = 0
    total_edits = 0
    total_chars = 0

    mismatches: list[SampleResult] = []

    for p in paths:
        gt = extract_label_from_filename(p.name)
        if not gt:
            continue

        img = imread_color_unicode(p)
        if img is None:
            continue

        pred = ocr.predict(img)

        total += 1
        if pred == gt:
            exact += 1
        d = edit_distance(pred, gt)
        total_edits += d
        total_chars += max(1, len(gt))

        if pred != gt:
            mismatches.append(SampleResult(filename=p.name, gt=gt, pred=pred, edit_dist=d))

    if total == 0:
        print("❌ Nessun sample valutato (labels o file illeggibili)")
        return 2

    cer = total_edits / total_chars
    acc = exact / total

    print("\n📊 OCR evaluation on crops")
    print(f"  Samples: {total}")
    print(f"  Exact match acc: {acc:.4f}")
    print(f"  CER: {cer:.4f}")
    print(f"  Enhance contrast: {bool(args.enhance_contrast)}")
    print(f"  Tight crop: {bool(args.tight_crop)}")
    print(f"  Beam width: {int(args.beam_width)}")
    print(f"  Constrain IT plate: {bool(args.constrain_italian_plate)}")

    # Write mismatches
    out_csv = Path(args.out_csv)
    ensure_dir(str(out_csv.parent))

    mismatches.sort(key=lambda r: (-r.edit_dist, r.filename))

    import csv

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "gt", "pred", "edit_dist"])
        for r in mismatches:
            w.writerow([r.filename, r.gt, r.pred, r.edit_dist])

    print(f"\n💾 Mismatches CSV: {out_csv.as_posix()} (rows={len(mismatches)})")

    # Optional: export debug images (raw crop vs exact OCR input)
    if int(args.save_debug_images) > 0 and mismatches:
        debug_dir = ANPRConfig.RESULTS_DIR / "ocr_debug_mismatches"
        ensure_dir(str(debug_dir))

        font = cv2.FONT_HERSHEY_SIMPLEX
        max_n = min(int(args.save_debug_images), len(mismatches))
        exported = 0

        for r in mismatches[:max_n]:
            p = crops_dir / r.filename
            img = imread_color_unicode(p)
            if img is None:
                continue

            # raw grayscale
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            raw_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

            # exact OCR input (uint8)
            ocr_u8 = ocr.preprocess_debug_image(img)
            ocr_bgr = cv2.cvtColor(ocr_u8, cv2.COLOR_GRAY2BGR)

            # Resize raw view to the same height for a nicer side-by-side
            raw_view = cv2.resize(raw_bgr, (ocr_bgr.shape[1], ocr_bgr.shape[0]), interpolation=cv2.INTER_AREA)

            # Labels
            cv2.putText(raw_view, "RAW", (5, 18), font, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(ocr_bgr, "OCR_INPUT", (5, 18), font, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

            # Bottom texts
            cv2.putText(raw_view, f"GT: {r.gt}", (5, raw_view.shape[0] - 10), font, 0.6, (255, 200, 0), 2, cv2.LINE_AA)
            cv2.putText(ocr_bgr, f"PRED: {r.pred}", (5, ocr_bgr.shape[0] - 10), font, 0.6, (255, 200, 0), 2, cv2.LINE_AA)

            vis = np.concatenate([raw_view, ocr_bgr], axis=1)
            out_path = debug_dir / f"{Path(r.filename).stem}__GT_{r.gt}__PRED_{r.pred}.jpg"

            # Unicode-safe write
            try:
                ok, buf = cv2.imencode(".jpg", vis)
                if ok:
                    buf.tofile(str(out_path))
                    exported += 1
            except Exception:
                pass

        print(f"🖼️  Debug visuals: {debug_dir.as_posix()} (exported={exported})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
