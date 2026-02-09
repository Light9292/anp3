#!/usr/bin/env python3
"""Local HTTP API for ANPR inference.

Endpoint:
- POST /anpr  (multipart/form-data: image=<file>)

It uses the same underlying pipeline as main.py (YOLO detection + CRNN OCR)
by calling modules.inference.run_inference.

Run:
  C:/Users/scugl/Desktop/anpr_system/.conda/python.exe anpr_system/api_server.py --yolo-model <path_to_yolo.pt>

Then test with Postman:
  POST http://127.0.0.1:8000/anpr?constrain_italian=true
  Body -> form-data -> key: image (type File)

"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

# Ensure `modules.*` imports work when running as a script.
sys.path.insert(0, str(Path(__file__).parent))

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse

from modules.inference import run_inference
from modules.utils import ANPRConfig


def _safe_suffix(filename: str) -> str:
    ext = Path(filename or "").suffix.lower()
    if ext in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        return ext
    return ".jpg"


def create_app(*, default_yolo_model_path: Optional[str] = None) -> FastAPI:
    app = FastAPI(title="ANPR Local API", version="1.0")
    app.state.default_yolo_model_path = default_yolo_model_path

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "default_yolo_model_path": app.state.default_yolo_model_path or "",
            "crnn_best_exists": ANPRConfig.CRNN_BEST_WEIGHTS.exists(),
            "crnn_last_exists": ANPRConfig.CRNN_LAST_WEIGHTS.exists(),
        }

    @app.post("/anpr")
    async def anpr(
        image: UploadFile = File(...),
        yolo_model_path: Optional[str] = Query(
            default=None,
            description="Path to YOLO model (.pt or .onnx). If omitted, uses server default.",
        ),
        constrain_italian: bool = Query(default=True, description="Prefer AA999AA plates."),
        save_debug_crops: bool = Query(default=False, description="Save intermediate crops in output folder."),
        bbox_padding: float = Query(default=0.15, ge=0.0, le=0.6, description="YOLO bbox padding fraction."),
    ) -> JSONResponse:
        # Resolve YOLO model
        model_path = yolo_model_path or getattr(app.state, "default_yolo_model_path", None)
        if not model_path:
            raise HTTPException(status_code=400, detail="Missing yolo_model_path (query) and no server default set")

        # Check CRNN weights presence
        if not (ANPRConfig.CRNN_BEST_WEIGHTS.exists() or ANPRConfig.CRNN_LAST_WEIGHTS.exists()):
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "CRNN weights not found",
                    "expected_best": str(ANPRConfig.CRNN_BEST_WEIGHTS),
                    "expected_last": str(ANPRConfig.CRNN_LAST_WEIGHTS),
                },
            )

        # Prepare per-request output folder
        ANPRConfig.init_directories()
        request_id = uuid.uuid4().hex
        base_dir = ANPRConfig.RESULTS_DIR / "api" / request_id
        base_dir.mkdir(parents=True, exist_ok=True)

        # Save upload to disk (run_inference works with paths)
        suffix = _safe_suffix(image.filename or "")
        image_path = base_dir / f"input{suffix}"
        try:
            data = await image.read()
            image_path.write_bytes(data)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {e}")

        # Run inference with the same defaults used in main.py (menu option [3])
        try:
            out = run_inference(
                yolo_model_path=str(model_path),
                image_paths=[str(image_path)],
                output_dir=str(base_dir),
                yolo_bbox_padding=float(bbox_padding),
                crnn_enhance_contrast=False,
                crnn_rectify_perspective=False,
                crnn_deskew=False,
                crnn_auto_tight_crop=False,
                crnn_pre_upscale=True,
                crnn_sharpen=False,
                crnn_strip_borders=False,
                crnn_multi_pass=False,
                crnn_rotation_sweep=False,
                crnn_ctc_beam_width=1,
                crnn_constrain_italian_plate=bool(constrain_italian),
                save_debug_crops=bool(save_debug_crops),
                enable_tta=False,
                tta_variants=3,
                export_annotated_images=True,
                export_json_report=True,
                export_csv_report=False,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

        # Read per-image result from results.json
        results_path = Path(out.get("results_json") or "")
        per_image: Dict[str, Any] = {}
        if results_path.exists():
            try:
                payload = json.loads(results_path.read_text(encoding="utf-8"))
                per_image = payload.get(image_path.name, {})
            except Exception:
                per_image = {}

        # Normalize response
        plates = per_image.get("plates") or []
        best_plate = None
        if isinstance(plates, list) and plates:
            # only one plate is usually returned after selection logic
            best_plate = plates[0]

        return JSONResponse(
            {
                "request_id": request_id,
                "input_path": str(image_path),
                "output_dir": str(base_dir),
                "annotated_path": per_image.get("annotated_path", str(base_dir / "input_annotated.jpg")),
                "crnn_weights": per_image.get("crnn_weights", ""),
                "plate": best_plate,
                "plates": plates,
                "raw": per_image,
            }
        )

    return app


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run local ANPR HTTP API")
    p.add_argument("--host", default=os.environ.get("ANPR_API_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("ANPR_API_PORT", "8000")))
    p.add_argument(
        "--yolo-model",
        default=os.environ.get("ANPR_YOLO_MODEL", ""),
        help="Default YOLO model path (.pt/.onnx). Can be overridden per-request via query param.",
    )
    p.add_argument("--reload", action="store_true", help="Auto-reload on code changes (dev only)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    default_model = args.yolo_model.strip() or None
    app = create_app(default_yolo_model_path=default_model)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, reload=bool(args.reload))
