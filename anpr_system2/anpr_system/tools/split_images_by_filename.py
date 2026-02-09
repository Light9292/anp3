"""Split images into two folders based on filename pattern.

- "plate" names like: AC729WE.png  (Italian plate pattern: AA999AA)
- "long" names like: AW589PK_3_A_D20220703_H223343_M781.etf.jpg

Default behavior is COPY (safe). Use --move to move instead.

Examples (PowerShell):
    python anpr_system/tools/split_images_by_filename.py "C:\\Users\\scugl\\Desktop\\Lavoro\\Nuova cartella"
    python anpr_system/tools/split_images_by_filename.py "C:\\...\\Nuova cartella" --move
    python anpr_system/tools/split_images_by_filename.py "C:\\...\\Nuova cartella" --dry-run
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Italian plate pattern: 2 letters + 3 digits + 2 letters, no separators.
PLATE_RE = re.compile(r"^[A-Z]{2}\d{3}[A-Z]{2}$", re.IGNORECASE)


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def classify_filename(path: Path) -> str:
    """Return category: 'plate' or 'long'."""
    stem = path.stem

    # Special case: names ending in '.etf.jpg' => treat as long.
    lower_name = path.name.lower()
    if lower_name.endswith(".etf.jpg") or lower_name.endswith(".etf.jpeg"):
        return "long"

    # If basename (without extension) matches plate pattern => plate.
    if PLATE_RE.match(stem):
        return "plate"

    return "long"


def unique_dest(dest: Path) -> Path:
    if not dest.exists():
        return dest

    base = dest.stem
    suffix = dest.suffix
    parent = dest.parent

    i = 1
    while True:
        candidate = parent / f"{base}__dup{i}{suffix}"
        if not candidate.exists():
            return candidate
        i += 1


def split_images(input_dir: Path, *, move: bool, dry_run: bool) -> dict[str, int]:
    plate_dir = input_dir / "plate_names"
    long_dir = input_dir / "long_names"

    if not dry_run:
        plate_dir.mkdir(parents=True, exist_ok=True)
        long_dir.mkdir(parents=True, exist_ok=True)

    counts = {"plate": 0, "long": 0, "skipped": 0}

    for item in input_dir.iterdir():
        if not is_image_file(item):
            counts["skipped"] += 1
            continue

        category = classify_filename(item)
        target_dir = plate_dir if category == "plate" else long_dir
        dest = unique_dest(target_dir / item.name)

        if dry_run:
            print(f"[{category}] {item.name} -> {dest.name}")
            counts[category] += 1
            continue

        if move:
            shutil.move(str(item), str(dest))
        else:
            shutil.copy2(str(item), str(dest))

        counts[category] += 1

    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Split images into plate vs long-name folders.")
    parser.add_argument(
        "input_dir",
        nargs="?",
        default=r"C:\Users\scugl\Desktop\Lavoro\Nuova cartella",
        help="Folder containing images to split.",
    )
    parser.add_argument("--move", action="store_true", help="Move files instead of copying.")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without copying/moving.")

    args = parser.parse_args()
    input_dir = Path(args.input_dir)

    if not input_dir.exists() or not input_dir.is_dir():
        raise SystemExit(f"Input folder not found or not a directory: {input_dir}")

    counts = split_images(input_dir, move=args.move, dry_run=args.dry_run)
    print("\nDone.")
    print(f"plate:   {counts['plate']}")
    print(f"long:    {counts['long']}")
    print(f"skipped: {counts['skipped']} (non-image files or subfolders)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
