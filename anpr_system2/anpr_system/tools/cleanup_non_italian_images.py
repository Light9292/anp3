#!/usr/bin/env python3
"""Cleanup images whose filename does not contain an Italian plate pattern.

Keeps images whose *stem* (filename without extension) contains a substring
matching the Italian format: AA123BB.

Examples kept:
- AB215HZ.png (stem AB215HZ)
- AA381CE_3_A_D20220728_H220530_M656.etf.jpg (contains AA381CE)

Everything else is deleted (or moved to a quarantine folder).

Safety:
- Default is dry-run.
- To actually delete, pass --apply --delete --yes.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ITALIAN_PLATE_SEARCH = re.compile(r"[A-Z]{2}[0-9]{3}[A-Z]{2}")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def _clean_stem(stem: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(stem).upper())


def _contains_italian_plate(stem: str) -> bool:
    cleaned = _clean_stem(stem)
    return bool(ITALIAN_PLATE_SEARCH.search(cleaned))


def iter_images(folder: Path):
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def main() -> int:
    ap = argparse.ArgumentParser(description="Delete/move images whose filename doesn't contain an Italian plate pattern (AA123BB).")
    ap.add_argument("folder", help="Folder to scan (recursively)")
    ap.add_argument("--apply", action="store_true", help="Actually perform actions. Without this, it's a dry-run.")
    ap.add_argument("--delete", action="store_true", help="Delete files instead of moving them to quarantine.")
    ap.add_argument(
        "--quarantine",
        default="_scartate_non_italiane",
        help="Quarantine subfolder name (used when not deleting). Default: _scartate_non_italiane",
    )
    ap.add_argument(
        "--yes",
        action="store_true",
        help="Required with --apply --delete to confirm irreversible deletion.",
    )
    args = ap.parse_args()

    folder = Path(args.folder).expanduser().resolve()
    if not folder.exists() or not folder.is_dir():
        raise SystemExit(f"Folder not found: {folder}")

    images = list(iter_images(folder))
    keep: list[Path] = []
    remove: list[Path] = []

    for p in images:
        if _contains_italian_plate(p.stem):
            keep.append(p)
        else:
            remove.append(p)

    print(f"Folder: {folder}")
    print(f"Images found: {len(images)}")
    print(f"Keep (contains AA123BB): {len(keep)}")
    print(f"Not matching: {len(remove)}")

    if remove:
        print("\nFirst 20 NOT matching:")
        for p in remove[:20]:
            print(f" - {p.relative_to(folder)}")

    if not args.apply:
        print("\nDRY-RUN only. To apply:")
        if args.delete:
            print("  python tools/cleanup_non_italian_images.py <folder> --apply --delete --yes")
        else:
            print("  python tools/cleanup_non_italian_images.py <folder> --apply")
        return 0

    if args.delete and not args.yes:
        raise SystemExit("Refusing to delete without --yes (irreversible).")

    if args.delete:
        for p in remove:
            try:
                p.unlink()
            except Exception as e:
                print(f"FAILED delete: {p} -> {e}")
        print(f"\nDeleted: {len(remove)}")
        return 0

    quarantine_dir = folder / str(args.quarantine)
    quarantine_dir.mkdir(parents=True, exist_ok=True)

    moved = 0
    for p in remove:
        try:
            target = quarantine_dir / p.name
            if target.exists():
                # avoid overwrite
                k = 1
                while True:
                    candidate = quarantine_dir / f"{p.stem}__{k:03d}{p.suffix}"
                    if not candidate.exists():
                        target = candidate
                        break
                    k += 1
            p.rename(target)
            moved += 1
        except Exception as e:
            print(f"FAILED move: {p} -> {e}")

    print(f"\nMoved to quarantine: {moved}")
    print(f"Quarantine folder: {quarantine_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
