"""Minimal sanity-run to verify YOLO-only selection.

Runs `modules.inference.run_inference` on a small set of images and writes
`debug_crops/selection_summary.csv` so you can inspect which detection was
selected.

Note: if the input images contain only one detectable plate, selection will be
trivial, but this still validates that the pipeline runs end-to-end and that the
selection rule is based on YOLO confidence.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from modules.inference import run_inference


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--yolo-model",
        default=r"C:\Users\scugl\Desktop\license_plate_detector.pt",
        help="Path to YOLO .pt/.onnx model",
    )
    parser.add_argument(
        "--images-dir",
        default=None,
        help="Directory of input images (defaults to ../outputs/crops_extracted)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="How many images to process",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (defaults to ../outputs/_verify_yolo_selection)",
    )
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    repo_root = project_dir.parent

    images_dir = Path(args.images_dir) if args.images_dir else (repo_root / "outputs" / "crops_extracted")
    out_dir = Path(args.out_dir) if args.out_dir else (repo_root / "outputs" / "_verify_yolo_selection")

    if not Path(args.yolo_model).exists():
        raise SystemExit(f"YOLO model not found: {args.yolo_model}")
    if not images_dir.exists():
        raise SystemExit(f"Images dir not found: {images_dir}")

    image_paths = sorted(
        [p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}]
    )
    image_paths = image_paths[: max(0, int(args.limit))]
    if not image_paths:
        raise SystemExit(f"No images found in: {images_dir}")

    print(f"Using YOLO model: {args.yolo_model}")
    print(f"Images dir: {images_dir}")
    print(f"Output dir: {out_dir}")
    print(f"Processing {len(image_paths)} image(s)")

    result = run_inference(
        yolo_model_path=str(args.yolo_model),
        image_paths=[str(p) for p in image_paths],
        output_dir=str(out_dir),
        yolo_conf_threshold=0.10,
        yolo_bbox_padding=0.15,
        crnn_constrain_italian_plate=True,
        save_debug_crops=True,
        export_annotated_images=False,
    )

    print("Done")
    print(f"selection_summary.csv: {Path(result['output_dir']) / 'debug_crops' / 'selection_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
