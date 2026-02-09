from __future__ import annotations

from pathlib import Path
import sys

import torch

# Make the project package imports work when running as a script
PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from modules.inference import CRNNInference, _ctc_prefix_beam_search, _imread_color_unicode  # noqa: E402
from modules.utils import validate_italian_plate  # noqa: E402


def _norm_text(s: str) -> str:
    return "".join([c for c in s if c.isalnum()]).upper()


def scan_candidates(crop_path: Path, target: str) -> None:
    img = _imread_color_unicode(crop_path)
    if img is None:
        raise FileNotFoundError(str(crop_path))

    ocr = CRNNInference(ctc_beam_width=120, multi_pass=False, rotation_sweep=False)

    def topk(settings: dict, *, k: int = 50):
        x = ocr._preprocess(img, **settings).to(ocr.device)
        logits = ocr.model(x)
        lp = torch.log_softmax(logits, dim=-1)[:, 0, :].detach().cpu().numpy()
        cands = _ctc_prefix_beam_search(
            lp,
            beam_width=250,
            charset=ocr.config.CHARSET,
            blank_idx=ocr.config.BLANK_TOKEN,
            top_k_per_t=250,
        )
        texts = [(_norm_text(c.text), float(c.logp)) for c in cands[:k]]
        return texts

    settings_list = [
        ({"refine_plate": True, "deskew": True, "auto_tight_crop": True, "strip_borders": True}, "refined+deskew+tight"),
        ({"refine_plate": False, "deskew": True, "auto_tight_crop": True, "strip_borders": True}, "raw+deskew+tight"),
        ({"refine_plate": True, "deskew": True, "auto_tight_crop": True, "strip_borders": True, "binarize": True}, "refined+binarize"),
        ({"refine_plate": True, "rectify_perspective": True, "deskew": True, "auto_tight_crop": True, "strip_borders": True}, "refined+rectify"),
        ({"refine_plate": True, "deskew": False, "auto_tight_crop": True, "strip_borders": True}, "refined+tight"),
        (
            {
                "refine_plate": True,
                "deskew": False,
                "auto_tight_crop": True,
                "strip_borders": True,
                "edge_boost": True,
                "upscale_target_w": 900,
            },
            "refined+tight+edge+up900",
        ),
        (
            {
                "refine_plate": True,
                "deskew": False,
                "auto_tight_crop": True,
                "strip_borders": True,
                "binarize": True,
                "binarize_adaptive": True,
                "edge_boost": True,
                "upscale_target_w": 900,
            },
            "refined+tight+adapbin+edge+up900",
        ),
    ]

    for settings, name in settings_list:
        texts = topk(settings)
        hit = [t for t in texts if t[0] == target]
        valid = [t for t in texts if validate_italian_plate(t[0])][:10]
        print("\n---", name, "---")
        print("top10:", texts[:10])
        print("valid10:", valid)
        print("hit:", hit)


if __name__ == "__main__":
    debug_dir = Path("outputs") / "results_auto2" / "debug_crops"
    crop_path = debug_dir / "dc19e65c-4bb4-4dc6-b809-18f9b2314d5a__p01__raw.jpg"
    scan_candidates(crop_path, target="GL458GJ")
