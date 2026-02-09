from __future__ import annotations

import sys
from pathlib import Path

# Assicura che la root del repo sia in sys.path anche quando lo script
# viene lanciato da una sottocartella (es. tools/).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anpr_system.modules.utils import ANPRConfig
from anpr_system.modules.dataset import PlateOCRDataset


def main() -> None:
    crops_dir = Path(ANPRConfig.CROPS_DIR)
    print("CROPS_DIR =", crops_dir)
    print("exists   =", crops_dir.exists())

    patterns = [
        "*__p*.jpg",
        "*_p*.jpg",
        "PLATE__*.jpg",
        "PLATE_*.jpg",
        "*.jpg",
    ]

    paths_by_pat = {pat: list(crops_dir.glob(pat)) for pat in patterns}

    print("\nBreakdown per pattern:")
    for pat in patterns:
        print(f"  {pat:12} -> {len(paths_by_pat[pat])}")

    all_paths = [p for lst in paths_by_pat.values() for p in lst]
    naive_total = len(all_paths)
    unique_total = len({str(p.resolve()) for p in all_paths})

    print("\nNaive total (sum patterns) =", naive_total)
    print("Unique paths              =", unique_total)
    print("\nAll jpg via glob(\"*.jpg\") =", len(list(crops_dir.glob("*.jpg"))))

    ds = PlateOCRDataset(str(crops_dir), augment=False)
    print("PlateOCRDataset len       =", len(ds))


if __name__ == "__main__":
    main()
