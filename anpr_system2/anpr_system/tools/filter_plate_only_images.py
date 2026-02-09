"""Filter images that are *mostly* just the license plate (tight crop).

Usage (PowerShell):
    ./.venv/Scripts/python.exe ./tools/filter_plate_only_images.py \
            --input-dir "C:\\Users\\...\\nome_7_caratteri" \
            --output-dir "C:\\Users\\...\\plate_only_output" \
            --copy

It will write:
  - summary.csv (all images + metrics)
  - plate_only.csv (subset)
  - plate_plus_car.csv (subset)
Optionally copies images into:
  - output-dir/plate_only/
  - output-dir/plate_plus_car/

Heuristics are conservative and tuned for common Italian plates.
"""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple

import cv2
import numpy as np


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _imread_unicode(path: Path) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


@dataclass
class Metrics:
    path: str
    ok_read: bool
    w: int
    h: int
    plate_bg_ratio: float
    plate_bbox_ratio: float
    plate_bbox_aspect: float
    border_nonplate_ratio: float
    margin_norm: float
    is_plate_only: bool


def _largest_component_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int, int]]:
    """Returns (x, y, w, h, area_px) for the largest connected component."""
    if mask is None or mask.size == 0:
        return None

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return None

    # stats: [label, x, y, w, h, area]
    best = None
    best_area = 0
    for i in range(1, num_labels):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area > best_area:
            best_area = area
            best = (x, y, w, h, area)

    return best


def _compute_metrics(img_bgr: np.ndarray, path: str) -> Metrics:
    if img_bgr is None or not isinstance(img_bgr, np.ndarray) or img_bgr.size == 0:
        return Metrics(
            path=path,
            ok_read=False,
            w=0,
            h=0,
            plate_bg_ratio=0.0,
            plate_bbox_ratio=0.0,
            plate_bbox_aspect=0.0,
            border_nonplate_ratio=1.0,
            margin_norm=1.0,
            is_plate_only=False,
        )

    h, w = img_bgr.shape[:2]
    if h < 20 or w < 40:
        return Metrics(
            path=path,
            ok_read=True,
            w=w,
            h=h,
            plate_bg_ratio=0.0,
            plate_bbox_ratio=0.0,
            plate_bbox_aspect=0.0,
            border_nonplate_ratio=1.0,
            margin_norm=1.0,
            is_plate_only=False,
        )

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)

    # Plate background is typically bright and not too saturated (white/gray).
    # Thresholds are intentionally broad.
    bg = (V >= 150) & (S <= 95)
    bg_u8 = (bg.astype(np.uint8) * 255)

    # Clean mask
    kernel = np.ones((5, 5), np.uint8)
    bg_u8 = cv2.morphologyEx(bg_u8, cv2.MORPH_CLOSE, kernel, iterations=1)
    bg_u8 = cv2.morphologyEx(bg_u8, cv2.MORPH_OPEN, kernel, iterations=1)

    plate_bg_ratio = float(bg_u8.mean() / 255.0)

    comp = _largest_component_bbox(bg_u8)
    if comp is None:
        return Metrics(
            path=path,
            ok_read=True,
            w=w,
            h=h,
            plate_bg_ratio=plate_bg_ratio,
            plate_bbox_ratio=0.0,
            plate_bbox_aspect=0.0,
            border_nonplate_ratio=1.0,
            margin_norm=1.0,
            is_plate_only=False,
        )

    x, y, bw, bh, _area = comp
    bbox_area = float(bw * bh)
    img_area = float(w * h)
    plate_bbox_ratio = float(bbox_area / img_area) if img_area > 0 else 0.0
    plate_bbox_aspect = float(bw / max(1.0, float(bh)))

    # Margin (how much free space exists around the detected plate region)
    left = float(x)
    top = float(y)
    right = float(w - (x + bw))
    bottom = float(h - (y + bh))
    margin = min(left, top, right, bottom)
    margin_norm = float(margin / max(1.0, float(min(w, h))))

    # Border strips: if borders are mostly non-plate-like, it suggests car body around.
    border = max(2, int(round(0.07 * min(w, h))))
    border_mask = np.zeros((h, w), dtype=np.uint8)
    border_mask[:border, :] = 1
    border_mask[-border:, :] = 1
    border_mask[:, :border] = 1
    border_mask[:, -border:] = 1

    # Non-plate in the border area
    bg01 = (bg_u8 > 0).astype(np.uint8)
    border_pixels = int(border_mask.sum())
    if border_pixels > 0:
        border_nonplate_ratio = float(((border_mask == 1) & (bg01 == 0)).sum() / float(border_pixels))
    else:
        border_nonplate_ratio = 1.0

    # Decision rule (plate-only):
    # - the plate-like region bbox covers most of the image
    # - aspect ratio plausible for plates
    # - margins small
    # - borders mostly plate-like
    # - and overall plate background ratio reasonably high
    aspect_ok = 2.6 <= plate_bbox_aspect <= 8.5
    tight_ok = plate_bbox_ratio >= 0.62
    margin_ok = margin_norm <= 0.09
    border_ok = border_nonplate_ratio <= 0.35
    bg_ok = plate_bg_ratio >= 0.40

    is_plate_only = bool(aspect_ok and tight_ok and margin_ok and border_ok and bg_ok)

    return Metrics(
        path=path,
        ok_read=True,
        w=w,
        h=h,
        plate_bg_ratio=plate_bg_ratio,
        plate_bbox_ratio=plate_bbox_ratio,
        plate_bbox_aspect=plate_bbox_aspect,
        border_nonplate_ratio=border_nonplate_ratio,
        margin_norm=margin_norm,
        is_plate_only=is_plate_only,
    )


def _iter_images(input_dir: Path, recursive: bool) -> Iterable[Path]:
    if recursive:
        for p in input_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                yield p
    else:
        for p in input_dir.iterdir():
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                yield p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, help="Folder con immagini")
    ap.add_argument("--output-dir", required=True, help="Folder output per csv (+ copie opzionali)")
    ap.add_argument("--recursive", action="store_true", help="Scansiona ricorsivamente")
    ap.add_argument("--copy", action="store_true", help="Copia immagini nelle sottocartelle plate_only/ e plate_plus_car/")
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    if not input_dir.exists() or not input_dir.is_dir():
        raise SystemExit(f"Input dir non valida: {input_dir}")

    _ensure_dir(output_dir)

    if args.copy:
        _ensure_dir(output_dir / "plate_only")
        _ensure_dir(output_dir / "plate_plus_car")

    rows = []
    plate_only = []
    plate_plus_car = []

    images = list(_iter_images(input_dir, bool(args.recursive)))
    print(f"Trovate {len(images)} immagini in {input_dir}")

    for idx, p in enumerate(images, start=1):
        if idx % 250 == 0:
            print(f"... {idx}/{len(images)}")

        img = _imread_unicode(p)
        m = _compute_metrics(img, str(p))

        row = [
            m.path,
            int(m.ok_read),
            m.w,
            m.h,
            f"{m.plate_bg_ratio:.4f}",
            f"{m.plate_bbox_ratio:.4f}",
            f"{m.plate_bbox_aspect:.3f}",
            f"{m.border_nonplate_ratio:.4f}",
            f"{m.margin_norm:.4f}",
            int(m.is_plate_only),
        ]
        rows.append(row)

        if m.is_plate_only:
            plate_only.append(row)
            if args.copy:
                dst = output_dir / "plate_only" / p.name
                if not dst.exists():
                    try:
                        os.makedirs(dst.parent, exist_ok=True)
                        with open(p, "rb") as fsrc, open(dst, "wb") as fdst:
                            fdst.write(fsrc.read())
                    except Exception:
                        pass
        else:
            plate_plus_car.append(row)
            if args.copy:
                dst = output_dir / "plate_plus_car" / p.name
                if not dst.exists():
                    try:
                        os.makedirs(dst.parent, exist_ok=True)
                        with open(p, "rb") as fsrc, open(dst, "wb") as fdst:
                            fdst.write(fsrc.read())
                    except Exception:
                        pass

    header = [
        "path",
        "ok_read",
        "w",
        "h",
        "plate_bg_ratio",
        "plate_bbox_ratio",
        "plate_bbox_aspect",
        "border_nonplate_ratio",
        "margin_norm",
        "is_plate_only",
    ]

    def write_csv(name: str, data: list) -> None:
        out_path = output_dir / name
        with out_path.open("w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(header)
            wr.writerows(data)

    write_csv("summary.csv", rows)
    write_csv("plate_only.csv", plate_only)
    write_csv("plate_plus_car.csv", plate_plus_car)

    print("\nDone")
    print(f"- plate_only: {len(plate_only)}")
    print(f"- plate_plus_car: {len(plate_plus_car)}")
    print(f"Output: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
