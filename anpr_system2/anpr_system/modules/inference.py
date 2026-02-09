"""Inference utilities for the ANPR pipeline.

Questo modulo fornisce `run_inference(...)` richiamata da `main.py`.

In questa repo la detection è gestita da `YOLOPlateDetector.detect(image_path)`.
Il file `modules/inference.py` era assente: questa versione lo ripristina con una
pipeline completa ma semplice:

- YOLO detection (bbox + crop)
- CRNN greedy decode (CTC)
- salvataggio `results.json`, `results.csv`, immagini annotate e (opzionale) debug crops

VERSIONE CON CORREZIONI PROSPETTICHE per targhe laterali.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .crnn_model import create_crnn
from .utils import ANPRConfig
from .yolo_detector import YOLOPlateDetector


_ITALIAN_PLATE_RE = re.compile(r"^[A-HJ-NPR-TV-Z]{2}[0-9]{3}[A-HJ-NPR-TV-Z]{2}$")


def _normalize_plate_text(text: str) -> str:
    t = (text or "").upper().replace(" ", "").replace("-", "")
    return t


def _is_valid_italian_plate(text: str) -> bool:
    t = _normalize_plate_text(text)
    return bool(_ITALIAN_PLATE_RE.match(t))


# --- PATCH: plate grammar helpers (IT: LL DDD LL) ---
_IT_LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"  # excludes I,O,Q by design
_IT_DIGITS = "0123456789"

# Confusion maps (conservative)
_TO_DIGIT = {
    "O": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
}
_TO_LETTER = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "5": "S",
    "6": "G",
    "8": "B",
}


def _allowed_charset_for_it_pos(pos: int) -> str:
    # IT: 0-1 letters, 2-4 digits, 5-6 letters
    if pos in (0, 1, 5, 6):
        return _IT_LETTERS
    if pos in (2, 3, 4):
        return _IT_DIGITS
    return _IT_LETTERS + _IT_DIGITS


def _fix_it_plate_by_position(text: str) -> str:
    """
    Corregge confusioni SOLO in base alla posizione (LL DDD LL).
    Se la stringa non è lunga 7, non forza niente (solo normalize).
    """
    t = _normalize_plate_text(text)
    if len(t) != 7:
        return t

    out = list(t)
    for i, ch in enumerate(out):
        allowed = _allowed_charset_for_it_pos(i)
        if ch in allowed:
            continue

        if allowed == _IT_DIGITS:
            ch2 = _TO_DIGIT.get(ch, ch)
            out[i] = ch2 if ch2 in _IT_DIGITS else ch
        elif allowed == _IT_LETTERS:
            ch2 = _TO_LETTER.get(ch, ch)
            out[i] = ch2 if ch2 in _IT_LETTERS else ch

    return "".join(out)


def _force_it_plate_ll_dddl_l(text: str) -> str:
    """
    Forza LL DDD LL su stringhe di lunghezza 7 usando mappe conservative.
    Più aggressiva di _fix_it_plate_by_position: se in una posizione DIGIT arriva una lettera
    convertibile, la converte SEMPRE (e viceversa).
    """
    t = _normalize_plate_text(text)
    if len(t) != 7:
        return t

    out = list(t)

    # pos 0,1,5,6 -> LETTERS
    for i in (0, 1, 5, 6):
        ch = out[i]
        if ch not in _IT_LETTERS:
            ch2 = _TO_LETTER.get(ch, ch)
            out[i] = ch2 if ch2 in _IT_LETTERS else ch

    # pos 2,3,4 -> DIGITS
    for i in (2, 3, 4):
        ch = out[i]
        if ch not in _IT_DIGITS:
            ch2 = _TO_DIGIT.get(ch, ch)
            out[i] = ch2 if ch2 in _IT_DIGITS else ch

    return "".join(out)


def _it_plate_plausibility_score(t: str) -> float:
    """
    Punteggio strutturale (0..1) per targhe IT.
    Premia: lunghezza 7 e pattern LL DDD LL.
    Penalizza: lettere nei numeri e cifre nelle lettere.
    """
    s = _normalize_plate_text(t)
    if not s:
        return 0.0
    if len(s) != 7:
        return 0.1
    ok = 0
    for i, ch in enumerate(s):
        if ch in _allowed_charset_for_it_pos(i):
            ok += 1
    return ok / 7.0


def _vote_it_plate_positionwise(cands: Sequence[Tuple[str, float]]) -> Tuple[str, float]:
    """
    Voting per posizione su targhe da 7 char (LL DDD LL).
    Usa come peso la confidence del candidato.
    Ritorna (plate, conf_media_pesata).
    """
    filtered: List[Tuple[str, float]] = []
    for t, c in cands:
        tt = _normalize_plate_text(t)
        if len(tt) == 7:
            filtered.append((tt, float(c)))

    if not filtered:
        return "", 0.0

    pos_scores: List[Dict[str, float]] = [dict() for _ in range(7)]
    confs: List[float] = []

    for t, c in filtered:
        confs.append(c)
        for i, ch in enumerate(t):
            allowed = _allowed_charset_for_it_pos(i)
            if ch not in allowed:
                if allowed == _IT_DIGITS:
                    ch2 = _TO_DIGIT.get(ch, ch)
                    if ch2 in _IT_DIGITS:
                        ch = ch2
                elif allowed == _IT_LETTERS:
                    ch2 = _TO_LETTER.get(ch, ch)
                    if ch2 in _IT_LETTERS:
                        ch = ch2
            pos_scores[i][ch] = pos_scores[i].get(ch, 0.0) + c

    out = []
    for i in range(7):
        allowed = _allowed_charset_for_it_pos(i)
        valid_items = [(ch, sc) for ch, sc in pos_scores[i].items() if ch in allowed]
        items = valid_items if valid_items else list(pos_scores[i].items())
        out.append(max(items, key=lambda kv: kv[1])[0])

    plate = _force_it_plate_ll_dddl_l("".join(out))
    conf_out = float(np.mean(confs)) if confs else 0.0
    return plate, conf_out


def _score_it_plate(text: str, conf: float) -> float:
    """Score candidate with hard/soft IT format constraints."""
    t = _normalize_plate_text(text)
    if not t:
        return -1.0

    base = float(conf)
    hard = 0.25 if _is_valid_italian_plate(t) else 0.0
    len_pen = 0.6 if len(t) != 7 else 0.0

    # Positional mismatch penalty
    mismatch = 0
    for i, ch in enumerate(t):
        allowed = _allowed_charset_for_it_pos(i)
        if ch not in allowed:
            mismatch += 1
    pos_pen = 0.15 * float(mismatch)

    return base + hard - len_pen - pos_pen


def _generate_it_plate_variants(text: str) -> List[str]:
    """Generate IT plate variants (len 6/7/8) with position-aware fixes."""
    t = _normalize_plate_text(text)
    if not t:
        return []

    variants: List[str] = []

    if len(t) == 7:
        variants.append(_force_it_plate_ll_dddl_l(t))
        return list(dict.fromkeys(variants))

    if len(t) == 8:
        # Drop one char and keep 7
        for i in range(8):
            v = t[:i] + t[i + 1 :]
            if len(v) == 7:
                variants.append(_force_it_plate_ll_dddl_l(v))

    # Fallback: if length is 6-8 but no variants, just keep normalized
    if not variants and 6 <= len(t) <= 8:
        variants.append(t)

    # Dedup
    return list(dict.fromkeys(variants))


def _pos_mismatch_count(text: str) -> int:
    t = _normalize_plate_text(text)
    if not t:
        return 0
    mismatch = 0
    for i, ch in enumerate(t):
        allowed = _allowed_charset_for_it_pos(i)
        if ch not in allowed:
            mismatch += 1
    return mismatch


def _logsumexp(a: float, b: float) -> float:
    """Stable log(exp(a)+exp(b)) for scalars."""
    if a == -float("inf"):
        return b
    if b == -float("inf"):
        return a
    m = a if a > b else b
    return m + float(np.log(np.exp(a - m) + np.exp(b - m)))


def _logsumexp_many(values: Sequence[float]) -> float:
    out = -float("inf")
    for v in values:
        out = _logsumexp(out, float(v))
    return out


def _imwrite_unicode(path: Path, image: np.ndarray) -> bool:
    """Write image handling Unicode paths on Windows."""
    try:
        ext = path.suffix or ".jpg"
        ok, buf = cv2.imencode(ext, image)
        if not ok:
            return False
        buf.tofile(str(path))
        return True
    except Exception:
        return False


def _to_gray(bgr: np.ndarray) -> np.ndarray:
    if bgr.ndim == 2:
        return bgr
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _denoise_gray(gray: np.ndarray) -> np.ndarray:
    """Light denoise for OCR stability."""
    if gray is None or gray.size == 0:
        return gray
    try:
        g = gray if gray.ndim == 2 else _to_gray(gray)
        return cv2.fastNlMeansDenoising(g, None, h=10, templateWindowSize=7, searchWindowSize=21)
    except Exception:
        return gray


def _laplacian_variance(gray: np.ndarray) -> float:
    """Estimate blur: lower variance => blurrier."""
    if gray is None or gray.size == 0:
        return 0.0
    try:
        g = gray if gray.ndim == 2 else _to_gray(gray)
        return float(cv2.Laplacian(g, cv2.CV_64F).var())
    except Exception:
        return 0.0


def _plate_peaks(gray: np.ndarray) -> int:
    """Estimate peak count of column projection for a plate-like crop."""
    if gray is None or gray.size == 0:
        return 0
    try:
        g = gray if gray.ndim == 2 else _to_gray(gray)
        g_blur = cv2.GaussianBlur(g, (3, 3), 0)
        _, th = cv2.threshold(g_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th = 255 - th
        col_proj = th.sum(axis=0).astype(np.float32)
        if col_proj.max() > 0:
            col_proj /= col_proj.max()
        smooth = cv2.GaussianBlur(col_proj.reshape(1, -1), (1, 9), 0).ravel()
        peak_thr = float(np.mean(smooth) + np.std(smooth) * 0.5)
        peaks = int(np.sum((smooth[1:-1] > smooth[:-2]) & (smooth[1:-1] > smooth[2:]) & (smooth[1:-1] > peak_thr)))
        return int(peaks)
    except Exception:
        return 0


def _char_components_ok(gray: np.ndarray) -> int:
    """Count character-like components in a binarized image."""
    if gray is None or gray.size == 0:
        return 0
    try:
        g = gray if gray.ndim == 2 else _to_gray(gray)
        g = cv2.GaussianBlur(g, (3, 3), 0)
        _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th = 255 - th
        num, labels, stats, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
        h, w = th.shape[:2]
        comp_ok = 0
        for i in range(1, num):
            x, y, cw, ch, area = stats[i]
            if area < 10:
                continue
            if 0.15 * h <= ch <= 0.95 * h and 0.01 * w <= cw <= 0.25 * w:
                comp_ok += 1
        return int(comp_ok)
    except Exception:
        return 0


def _resize_with_padding(
    image: np.ndarray,
    target_height: int,
    target_width: int,
    pad_value: int = 255,
) -> np.ndarray:
    if image is None or image.size == 0:
        return np.full((target_height, target_width), pad_value, dtype=np.uint8)

    img_u8 = image if image.dtype == np.uint8 else np.clip(image, 0, 255).astype(np.uint8)
    h, w = img_u8.shape[:2]
    if h == 0 or w == 0:
        return np.full((target_height, target_width), pad_value, dtype=np.uint8)

    scale = min(float(target_width) / float(w), float(target_height) / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img_u8, (new_w, new_h), interpolation=interp)

    canvas = np.full((target_height, target_width), pad_value, dtype=np.uint8)
    y0 = (target_height - new_h) // 2
    x0 = (target_width - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def _auto_tight_crop(gray: np.ndarray, threshold_percentile: int = 15) -> np.ndarray:
    """Crop automatico rimuovendo bordi uniformi (chiari o scuri).
    
    Utile per rimuovere padding/sfondo dal crop YOLO.
    """
    if gray.size == 0 or gray.shape[0] < 10 or gray.shape[1] < 10:
        return gray
    try:
        # Calcola varianza per righe/colonne: alto => probabile presenza di testo/bordi utili.
        # Nota: in precedenza veniva confrontata la varianza con un percentile delle intensità,
        # che produceva tight-crop erratico.
        row_variance = gray.var(axis=1)
        col_variance = gray.var(axis=0)

        row_thr = float(np.percentile(row_variance, threshold_percentile))
        col_thr = float(np.percentile(col_variance, threshold_percentile))
        # Evita soglie nulle su immagini molto uniformi
        row_thr = max(row_thr, 1e-6)
        col_thr = max(col_thr, 1e-6)

        # Trova righe e colonne con contenuto significativo (alta varianza)
        rows_with_content = np.where(row_variance > row_thr)[0]
        cols_with_content = np.where(col_variance > col_thr)[0]
        
        if len(rows_with_content) > 0 and len(cols_with_content) > 0:
            y1 = max(0, rows_with_content[0] - 2)
            y2 = min(gray.shape[0], rows_with_content[-1] + 3)
            x1 = max(0, cols_with_content[0] - 2)
            x2 = min(gray.shape[1], cols_with_content[-1] + 3)
            
            cropped = gray[y1:y2, x1:x2]
            # Verifica che il crop sia sensato (almeno 20% dell'originale)
            if cropped.size > gray.size * 0.2:
                return cropped
    except Exception:
        pass
    
    return gray


def _crop_by_fractions(
    bgr: np.ndarray,
    *,
    left: float = 0.0,
    right: float = 0.0,
    top: float = 0.0,
    bottom: float = 0.0,
) -> np.ndarray:
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.size == 0:
        return bgr
    h, w = bgr.shape[:2]
    if h <= 2 or w <= 2:
        return bgr

    lf = float(np.clip(left, 0.0, 0.45))
    rf = float(np.clip(right, 0.0, 0.45))
    tf = float(np.clip(top, 0.0, 0.45))
    bf = float(np.clip(bottom, 0.0, 0.45))

    x1 = int(round(w * lf))
    x2 = int(round(w * (1.0 - rf)))
    y1 = int(round(h * tf))
    y2 = int(round(h * (1.0 - bf)))

    # Clamp & validate
    x1 = max(0, min(x1, w - 2))
    x2 = max(x1 + 2, min(x2, w))
    y1 = max(0, min(y1, h - 2))
    y2 = max(y1 + 2, min(y2, h))
    return bgr[y1:y2, x1:x2]


def _strip_plate_borders(bgr: np.ndarray) -> np.ndarray:
    """Prova a rimuovere bande laterali (es. blu UE) e bordi non-informativi.

    Heuristica conservativa: se ai margini c'è molto blu, taglia una piccola
    frazione. Se non rileva blu, ritorna l'originale.
    """
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.size == 0:
        return bgr
    h, w = bgr.shape[:2]
    if h < 20 or w < 80:
        return bgr

    try:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        # Range blu (UE) abbastanza ampio
        blue = cv2.inRange(hsv, (90, 40, 40), (140, 255, 255))
        blue01 = (blue.astype(np.float32) / 255.0)

        edge_w = max(8, int(round(w * 0.18)))
        left_ratio = float(blue01[:, :edge_w].mean())
        right_ratio = float(blue01[:, w - edge_w :].mean())

        # Tagli conservativi; non tagliare troppo.
        cut_left = 0.0
        cut_right = 0.0
        if left_ratio > 0.08:
            cut_left = 0.08
        if right_ratio > 0.08:
            cut_right = 0.05

        if (cut_left + cut_right) >= 0.25:
            # sarebbe troppo aggressivo
            return bgr

        if cut_left > 0.0 or cut_right > 0.0:
            cropped = _crop_by_fractions(bgr, left=cut_left, right=cut_right)
            # Evita crop troppo stretto
            if cropped is not None and cropped.size > 0 and cropped.shape[1] >= int(w * 0.65):
                return cropped
    except Exception:
        pass

    return bgr


def _trim_border_px(bgr: np.ndarray, px: int = 3) -> np.ndarray:
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.size == 0:
        return bgr
    h, w = bgr.shape[:2]
    p = int(max(0, px))
    if h <= 2 * p + 2 or w <= 2 * p + 2:
        return bgr
    return bgr[p : h - p, p : w - p]


def _left_clean_if_needed(bgr: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Try to clean left band (EU blue) and a small left trim."""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.size == 0:
        return bgr, False
    h, w = bgr.shape[:2]
    if h < 20 or w < 80:
        return bgr, False
    cleaned = _strip_plate_borders(bgr)
    did = cleaned.shape != bgr.shape
    # If left band is strong, trim a bit more on the left
    try:
        hsv = cv2.cvtColor(cleaned, cv2.COLOR_BGR2HSV)
        blue = cv2.inRange(hsv, (90, 40, 40), (140, 255, 255))
        blue01 = (blue.astype(np.float32) / 255.0)
        edge_w = max(8, int(round(w * 0.18)))
        left_ratio = float(blue01[:, :edge_w].mean())
        if left_ratio > 0.08:
            cleaned2 = _crop_by_fractions(cleaned, left=0.12, right=0.02, top=0.02, bottom=0.02)
            if cleaned2 is not None and cleaned2.size > 0:
                return cleaned2, True
    except Exception:
        pass
    return cleaned, did


def _trim_green_hsv(bgr: np.ndarray) -> np.ndarray:
    """Trim green border using HSV mask (conservative)."""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.size == 0:
        return bgr
    h, w = bgr.shape[:2]
    if h < 20 or w < 40:
        return bgr
    try:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
        green01 = (green.astype(np.float32) / 255.0)

        edge_h = max(6, int(round(h * 0.12)))
        edge_w = max(6, int(round(w * 0.12)))

        top_ratio = float(green01[:edge_h, :].mean())
        bottom_ratio = float(green01[h - edge_h :, :].mean())
        left_ratio = float(green01[:, :edge_w].mean())
        right_ratio = float(green01[:, w - edge_w :].mean())

        cut_top = 0.0
        cut_bottom = 0.0
        cut_left = 0.0
        cut_right = 0.0

        if top_ratio > 0.10:
            cut_top = 0.08
        if bottom_ratio > 0.10:
            cut_bottom = 0.08
        if left_ratio > 0.10:
            cut_left = 0.08
        if right_ratio > 0.10:
            cut_right = 0.08

        if (cut_top + cut_bottom) >= 0.30 or (cut_left + cut_right) >= 0.30:
            return bgr

        if cut_top > 0.0 or cut_bottom > 0.0 or cut_left > 0.0 or cut_right > 0.0:
            cropped = _crop_by_fractions(bgr, left=cut_left, right=cut_right, top=cut_top, bottom=cut_bottom)
            if cropped is not None and cropped.size > 0 and cropped.shape[1] >= int(w * 0.65):
                return cropped
    except Exception:
        pass
    return bgr


def _jitter_crops_3(base_bgr: np.ndarray) -> List[Tuple[str, np.ndarray]]:
    """Generate 3 jitter crops: base + left/right shifts."""
    if base_bgr is None or not isinstance(base_bgr, np.ndarray) or base_bgr.size == 0:
        return []
    h, w = base_bgr.shape[:2]
    if h < 10 or w < 10:
        return [("base", base_bgr)]

    variants: List[Tuple[str, np.ndarray]] = [("base", base_bgr)]

    specs = [
        (2, 0),
        (-2, 0),
    ]

    for dx, dy in specs:
        try:
            pad = 2
            padded = cv2.copyMakeBorder(
                base_bgr,
                pad,
                pad,
                pad,
                pad,
                borderType=cv2.BORDER_CONSTANT,
                value=(255, 255, 255),
            )
            x0 = pad + int(dx)
            y0 = pad + int(dy)
            x0 = max(0, min(x0, padded.shape[1] - w))
            y0 = max(0, min(y0, padded.shape[0] - h))
            crop = padded[y0 : y0 + h, x0 : x0 + w]
            if crop is not None and crop.size > 0:
                name = f"jit_dx{dx}_dy{dy}"
                variants.append((name, crop))
        except Exception:
            continue

    # Dedup by shape+mean
    dedup: List[Tuple[str, np.ndarray]] = []
    seen = set()
    for name, img in variants:
        key = (img.shape[0], img.shape[1], int(float(img.mean()) * 10))
        if key in seen:
            continue
        seen.add(key)
        dedup.append((name, img))
    return dedup


def _jitter_crops_9(base_bgr: np.ndarray) -> List[Tuple[str, np.ndarray]]:
    """Generate up to 9 jitter crops: scale + small shifts."""
    if base_bgr is None or not isinstance(base_bgr, np.ndarray) or base_bgr.size == 0:
        return []
    h, w = base_bgr.shape[:2]
    if h < 10 or w < 10:
        return [("base", base_bgr)]

    variants: List[Tuple[str, np.ndarray]] = []
    specs = [
        (1.00, 0, 0),
        (1.00, -2, 0),
        (1.00, 2, 0),
        (1.00, 0, -1),
        (1.00, 0, 1),
        (0.95, 0, 0),
        (1.05, 0, 0),
        (0.95, -2, 0),
        (1.05, 2, 0),
    ]

    for scale, dx, dy in specs:
        try:
            nh = max(2, int(round(h * scale)))
            nw = max(2, int(round(w * scale)))
            resized = cv2.resize(base_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)

            canvas = np.full((h, w, 3), 255, dtype=resized.dtype)
            x0 = (w - nw) // 2 + int(dx)
            y0 = (h - nh) // 2 + int(dy)
            x0 = max(min(x0, w - 2), 0)
            y0 = max(min(y0, h - 2), 0)
            x1 = max(0, x0)
            y1 = max(0, y0)
            x2 = min(w, x0 + nw)
            y2 = min(h, y0 + nh)

            rx1 = max(0, -x0)
            ry1 = max(0, -y0)
            rx2 = rx1 + (x2 - x1)
            ry2 = ry1 + (y2 - y1)

            canvas[y1:y2, x1:x2] = resized[ry1:ry2, rx1:rx2]
            name = f"jit_s{scale:.2f}_dx{dx}_dy{dy}"
            variants.append((name, canvas))
        except Exception:
            continue

    # Dedup by shape+mean
    dedup: List[Tuple[str, np.ndarray]] = []
    seen = set()
    for name, img in variants:
        key = (img.shape[0], img.shape[1], int(float(img.mean()) * 10))
        if key in seen:
            continue
        seen.add(key)
        dedup.append((name, img))
    return dedup


def _generate_crop_variants(crop_bgr: np.ndarray, *, strip_borders: bool) -> List[Tuple[str, np.ndarray]]:
    """Genera varianti del crop per rendere l'OCR più robusto."""
    variants: List[Tuple[str, np.ndarray]] = []
    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
        return variants

    variants.append(("orig", crop_bgr))

    # Piccoli trim simmetrici
    for i, f in enumerate((0.02, 0.04), start=1):
        v = _crop_by_fractions(crop_bgr, left=f, right=f, top=0.02, bottom=0.02)
        if v is not None and v.size > 0:
            variants.append((f"trim{i}", v))

    # Trim asimmetrico (utile se la banda UE disturba a sinistra)
    for i, (lf, rf) in enumerate(((0.06, 0.02), (0.08, 0.02)), start=1):
        v = _crop_by_fractions(crop_bgr, left=lf, right=rf, top=0.02, bottom=0.02)
        if v is not None and v.size > 0:
            variants.append((f"ltrim{i}", v))

    if strip_borders:
        sb = _strip_plate_borders(crop_bgr)
        if sb is not None and sb.size > 0:
            variants.append(("strip", sb))

            # Anche un trim leggero dopo strip
            v2 = _crop_by_fractions(sb, left=0.02, right=0.02, top=0.02, bottom=0.02)
            if v2 is not None and v2.size > 0:
                variants.append(("strip_trim", v2))

    # Dedup per shape+mean (evita ripetizioni)
    dedup: List[Tuple[str, np.ndarray]] = []
    seen = set()
    for name, img in variants:
        key = (img.shape[0], img.shape[1], int(float(img.mean()) * 10))
        if key in seen:
            continue
        seen.add(key)
        dedup.append((name, img))
    return dedup


def _rectify_perspective(crop: np.ndarray) -> np.ndarray:
    """Corregge la distorsione prospettica di targhe viste lateralmente.
    
    Cerca un quadrilatero nella crop e lo raddrizza assumendo che sia una targa
    con aspect ratio standard italiano (~4.7:1).
    """
    if crop is None or crop.size == 0:
        return crop
    
    h, w = crop.shape[:2]
    if h < 20 or w < 40:  # Troppo piccola per fare perspective transform
        return crop
    
    try:
        gray = _to_gray(crop)

        # Pre-processing per migliorare l'edge detection
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Edge detection con parametri calibrati per targhe
        edges = cv2.Canny(blurred, 30, 110, apertureSize=3)

        # Close/dilate per connettere bordi frammentati
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)
        edges = cv2.dilate(edges, kernel, iterations=1)

        # Trova contorni
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return crop

        # Filtra contorni per area e aspect ratio (targa ~ 3-6:1)
        min_area = (w * h) * 0.02  # anche targhe piccole nel crop
        candidates = []
        for c in contours:
            area = float(cv2.contourArea(c))
            if area < min_area:
                continue
            rect = cv2.minAreaRect(c)
            (rw, rh) = rect[1]
            rw = float(rw)
            rh = float(rh)
            if rw <= 1 or rh <= 1:
                continue
            ar = max(rw, rh) / max(1.0, min(rw, rh))
            if not (2.2 <= ar <= 7.5):
                continue
            extent = area / max(1.0, (rw * rh))
            score = area * extent
            candidates.append((score, c, rect))

        if not candidates:
            return crop

        # Best candidate
        _, cnt, min_rect = max(candidates, key=lambda x: x[0])

        # Try quadrilateral approximation first
        epsilon = 0.02 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        if len(approx) != 4:
            epsilon = 0.05 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)

        if len(approx) == 4:
            pts = approx.reshape(4, 2).astype(np.float32)
        else:
            # Fallback to minAreaRect box
            pts = cv2.boxPoints(min_rect).astype(np.float32)

        # Order points: tl, tr, br, bl
        rect_pts = np.zeros((4, 2), dtype=np.float32)
        s = pts.sum(axis=1)
        rect_pts[0] = pts[np.argmin(s)]
        rect_pts[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1)
        rect_pts[1] = pts[np.argmin(diff)]
        rect_pts[3] = pts[np.argmax(diff)]

        widthA = np.linalg.norm(rect_pts[0] - rect_pts[1])
        widthB = np.linalg.norm(rect_pts[2] - rect_pts[3])
        maxWidth = max(int(widthA), int(widthB))
        if maxWidth < 80:
            # Too small to be reliable
            return crop

        # Use Italian plate ratio, but keep close to measured height
        target_width = max(200, maxWidth)
        target_height = max(50, int(target_width / 4.7))

        dst = np.array(
            [[0, 0], [target_width - 1, 0], [target_width - 1, target_height - 1], [0, target_height - 1]],
            dtype=np.float32,
        )

        M = cv2.getPerspectiveTransform(rect_pts, dst)
        warped = cv2.warpPerspective(
            crop,
            M,
            (target_width, target_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )

        if warped.size > 0:
            gray_warped = _to_gray(warped)
            if 10 < gray_warped.mean() < 245:
                return warped

    except Exception:
        pass
    
    return crop


def _deskew(gray: np.ndarray) -> np.ndarray:
    """Raddrizza l'immagine se inclinata (rotation correction).
    
    Usa Hough line detection per stimare l'angolo di inclinazione.
    """
    if gray is None or gray.size == 0 or gray.shape[0] < 20 or gray.shape[1] < 40:
        return gray
    
    try:
        # Edge detection
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        
        # Hough line detection
        lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=50)
        
        if lines is not None and len(lines) > 0:
            # Calcola l'angolo mediano delle linee (più robusto della media)
            angles = []
            for line in lines:
                rho, theta = line[0]
                # Converti in gradi e normalizza
                angle = np.degrees(theta) - 90
                # Considera solo piccole inclinazioni (±30°)
                if -30 < angle < 30:
                    angles.append(angle)
            
            if angles:
                # Usa mediana per essere robusto agli outlier
                median_angle = np.median(angles)
                
                # Ruota solo se l'angolo è significativo (> 0.5°)
                if abs(median_angle) > 0.5:
                    h, w = gray.shape[:2]
                    center = (w // 2, h // 2)
                    M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
                    
                    # Calcola nuove dimensioni per contenere l'immagine ruotata
                    cos = np.abs(M[0, 0])
                    sin = np.abs(M[0, 1])
                    new_w = int((h * sin) + (w * cos))
                    new_h = int((h * cos) + (w * sin))
                    
                    # Aggiusta la traslazione
                    M[0, 2] += (new_w / 2) - center[0]
                    M[1, 2] += (new_h / 2) - center[1]
                    
                    rotated = cv2.warpAffine(gray, M, (new_w, new_h),
                                            flags=cv2.INTER_LINEAR,
                                            borderMode=cv2.BORDER_CONSTANT,
                                            borderValue=255)
                    
                    if rotated.size > 0:
                        return rotated
    
    except Exception:
        pass
    
    return gray


def _enhance_contrast(gray: np.ndarray) -> np.ndarray:
    """Migliora il contrasto usando CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
    if gray is None or gray.size == 0:
        return gray
    
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        return enhanced
    except Exception:
        return gray


def _sharpen(gray: np.ndarray) -> np.ndarray:
    """Applica sharpening per migliorare i bordi dei caratteri."""
    if gray is None or gray.size == 0:
        return gray
    
    try:
        # Unsharp mask (più stabile del kernel fisso)
        blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
        return cv2.addWeighted(gray, 1.5, blur, -0.5, 0)
    except Exception:
        return gray


def _binarize(gray: np.ndarray) -> np.ndarray:
    """Binarize text with Otsu/adaptive threshold.

    Helps on very small / low-contrast plates where digits like 2/4 or letters C/G are ambiguous.
    """
    if gray is None or gray.size == 0:
        return gray
    try:
        g = gray if gray.ndim == 2 else _to_gray(gray)
        g = cv2.GaussianBlur(g, (3, 3), 0)
        _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return th
    except Exception:
        return gray


def _load_crnn(device: str):
    import torch

    weights_path = ANPRConfig.CRNN_BEST_WEIGHTS if ANPRConfig.CRNN_BEST_WEIGHTS.exists() else ANPRConfig.CRNN_LAST_WEIGHTS
    if not weights_path.exists():
        raise FileNotFoundError(f"CRNN weights not found: {weights_path}")

    model = create_crnn(
        img_height=ANPRConfig.CRNN_IMG_HEIGHT,
        num_classes=ANPRConfig.NUM_CLASSES,
    )
    try:
        checkpoint = torch.load(str(weights_path), map_location=device, weights_only=True)
    except TypeError:
        # Older torch versions don't support weights_only.
        checkpoint = torch.load(str(weights_path), map_location=device)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, str(weights_path)


def _crnn_greedy_ocr(
    model, 
    crop_bgr: np.ndarray, 
    device: str,
    ctc_decode_method: str = "greedy",
    ctc_beam_width: int = 10,
    constrain_italian_plate: bool = False,
    enhance_contrast: bool = False,
    rectify_perspective: bool = False,
    deskew: bool = False,
    auto_tight_crop: bool = False,
    pre_upscale: bool = False,
    binarize: bool = False,
    sharpen: bool = False,
    denoise: bool = False,
    debug_output_dir: Optional[Path] = None,
    debug_prefix: str = "",
) -> Tuple[str, float]:
    """OCR greedy con preprocessing opzionale.
    
    Args:
        model: CRNN model
        crop_bgr: Crop BGR della targa
        device: 'cuda' o 'cpu'
        enhance_contrast: Applica CLAHE
        rectify_perspective: Corregge distorsione prospettica
        deskew: Raddrizza immagine ruotata
        auto_tight_crop: Rimuove bordi uniformi
        sharpen: Applica sharpening
        debug_output_dir: Se specificato, salva step intermedi
        debug_prefix: Prefisso per i file debug
    
    Returns:
        (text, confidence)
    """
    import torch

    if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
        return "", 0.0
    
    # Optional/adaptive: upscale crop early (only if requested or very small).
    try:
        h0, w0 = crop_bgr.shape[:2]
        if h0 > 0 and w0 > 0:
            scale = 1
            if pre_upscale:
                scale = 2
            else:
                # auto-soft: only if height is very small
                if h0 < 40:
                    scale = 2
            if scale > 1:
                crop_bgr = cv2.resize(crop_bgr, (w0 * scale, h0 * scale), interpolation=cv2.INTER_LINEAR)
            if debug_output_dir:
                _imwrite_unicode(debug_output_dir / f"{debug_prefix}_0_upscaled.jpg", crop_bgr)
    except Exception:
        pass

    # Step 1: Perspective correction (se richiesto, prima di tutto)
    if rectify_perspective:
        crop_bgr = _rectify_perspective(crop_bgr)
        if debug_output_dir:
            _imwrite_unicode(debug_output_dir / f"{debug_prefix}_1_rectified.jpg", crop_bgr)
    
    # Step 2: Converti in grayscale
    gray = _to_gray(crop_bgr)
    if debug_output_dir:
        _imwrite_unicode(debug_output_dir / f"{debug_prefix}_2_gray.jpg", gray)
    
    # Step 3: Deskew (raddrizza rotazioni)
    if deskew:
        gray = _deskew(gray)
        if debug_output_dir:
            _imwrite_unicode(debug_output_dir / f"{debug_prefix}_3_deskewed.jpg", gray)
    
    # Step 4: Tight crop (rimuovi bordi)
    if auto_tight_crop:
        gray = _auto_tight_crop(gray)
        if debug_output_dir:
            _imwrite_unicode(debug_output_dir / f"{debug_prefix}_4_tight_crop.jpg", gray)
    
    # Step 5: Enhance contrast
    if enhance_contrast:
        gray = _enhance_contrast(gray)
        if debug_output_dir:
            _imwrite_unicode(debug_output_dir / f"{debug_prefix}_5_contrast.jpg", gray)

    # Optional: denoise (useful on blur/compression)
    if denoise:
        gray = _denoise_gray(gray)
        if debug_output_dir:
            _imwrite_unicode(debug_output_dir / f"{debug_prefix}_5a_denoised.jpg", gray)

    def _infer_from_gray(gray_in: np.ndarray) -> Tuple[str, float]:
        g = _resize_with_padding(gray_in, ANPRConfig.CRNN_IMG_HEIGHT, ANPRConfig.CRNN_IMG_WIDTH, pad_value=255)
        if debug_output_dir:
            _imwrite_unicode(debug_output_dir / f"{debug_prefix}_7_final.jpg", g)

        x = g.astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        x = torch.from_numpy(x).unsqueeze(0).unsqueeze(0).to(device)  # [1,1,H,W]

        with torch.no_grad():
            logits = model(x)  # [T,1,C]
            if str(ctc_decode_method).lower() in {"beam", "beam_search", "beamsearch"} and int(ctc_beam_width) > 1:
                log_probs = torch.log_softmax(logits, dim=-1).squeeze(1).cpu().numpy()  # [T,C]
                text, conf = _ctc_beam_search_decode(
                    log_probs,
                    beam_width=int(ctc_beam_width),
                    blank_index=int(ANPRConfig.BLANK_TOKEN),
                    constrain_italian_plate=bool(constrain_italian_plate),
                )
                return text, conf

            probs = torch.softmax(logits, dim=-1)  # [T,1,C]
            best_probs, best_idx = probs.max(dim=-1)  # [T,1]
            seq = best_idx.squeeze(1).cpu().tolist()
            text = ANPRConfig.indices_to_text(seq)

            try:
                p_seq = best_probs.squeeze(1).detach().cpu().tolist()  # [T]
                selected: List[float] = []
                prev_idx = int(ANPRConfig.BLANK_TOKEN)

                for idx_i, p_i in zip(seq, p_seq):
                    idx_i = int(idx_i)
                    if idx_i == int(ANPRConfig.BLANK_TOKEN):
                        prev_idx = idx_i
                        continue
                    if idx_i == prev_idx:
                        continue
                    selected.append(float(p_i))
                    prev_idx = idx_i

                if not selected:
                    conf = 0.0
                else:
                    eps = 1e-8
                    conf = float(np.exp(float(np.mean(np.log(np.clip(selected, eps, 1.0))))))
            except Exception:
                conf = float(best_probs.squeeze(1).mean().cpu().item())

            return text, conf

    def _score_local(text_in: str, conf_in: float) -> float:
        if constrain_italian_plate:
            return _score_it_plate(text_in, conf_in)
        return float(conf_in)

    # Optional: binarize
    if binarize:
        gray = _binarize(gray)
        if debug_output_dir:
            _imwrite_unicode(debug_output_dir / f"{debug_prefix}_5b_binarized.jpg", gray)

    # Non-binarized path
    if sharpen:
        gray = _sharpen(gray)
        if debug_output_dir:
            _imwrite_unicode(debug_output_dir / f"{debug_prefix}_6_sharpened.jpg", gray)

    text, conf = _infer_from_gray(gray)
    return text, conf


def _ctc_beam_search_decode(
    log_probs: np.ndarray,
    *,
    beam_width: int,
    blank_index: int,
    constrain_italian_plate: bool,
    topk_per_timestep: int = 12,
) -> Tuple[str, float]:
    """CTC prefix beam search on log-probabilities.

    Args:
        log_probs: array [T, C] in log-space.
        beam_width: number of beams to keep.
        blank_index: index of the CTC blank token.
        constrain_italian_plate: if True, prefer outputs matching Italian regex.
        topk_per_timestep: prune expansions per timestep for speed.

    Returns:
        (best_text, confidence)
    """
    if log_probs.ndim != 2 or log_probs.shape[0] == 0:
        return "", 0.0

    T, C = log_probs.shape
    bw = max(1, int(beam_width))
    topk = max(2, int(min(topk_per_timestep, C)))

    # beam: prefix -> (log_pb, log_pnb)
    beam: Dict[str, Tuple[float, float]] = {"": (0.0, -float("inf"))}

    for t in range(T):
        lp = log_probs[t]
        # Expand only top-k classes at this timestep.
        top_idx = np.argpartition(lp, -topk)[-topk:]
        # Sort by probability (descending)
        top_idx = top_idx[np.argsort(lp[top_idx])[::-1]]

        new_beam: Dict[str, Tuple[float, float]] = {}

        for prefix, (log_pb, log_pnb) in beam.items():
            for idx in top_idx:
                idx_i = int(idx)
                logp = float(lp[idx_i])
                if idx_i == blank_index:
                    nb_pb, nb_pnb = new_beam.get(prefix, (-float("inf"), -float("inf")))
                    nb_pb = _logsumexp_many([nb_pb, log_pb + logp, log_pnb + logp])
                    new_beam[prefix] = (nb_pb, nb_pnb)
                    continue

                ch = ANPRConfig.idx_to_char(idx_i)
                if not ch:
                    continue

                # --- PATCH: positional constraints for Italian plates (LL DDD LL) ---
                if constrain_italian_plate:
                    if len(prefix) >= 7:
                        continue
                    pos = len(prefix)
                    allowed = _allowed_charset_for_it_pos(pos)
                    if ch not in allowed:
                        if allowed == _IT_DIGITS:
                            ch2 = _TO_DIGIT.get(ch, "")
                            if ch2 and ch2 in _IT_DIGITS:
                                ch = ch2
                            else:
                                continue
                        elif allowed == _IT_LETTERS:
                            ch2 = _TO_LETTER.get(ch, "")
                            if ch2 and ch2 in _IT_LETTERS:
                                ch = ch2
                            else:
                                continue

                last = prefix[-1] if prefix else ""

                if ch == last:
                    # If we repeat the same char:
                    # - staying on same prefix can come only from non-blank
                    nb_pb, nb_pnb = new_beam.get(prefix, (-float("inf"), -float("inf")))
                    nb_pnb = _logsumexp(nb_pnb, log_pnb + logp)
                    new_beam[prefix] = (nb_pb, nb_pnb)

                    # - extending prefix with same char is allowed only from blank
                    new_prefix = prefix + ch
                    nb_pb2, nb_pnb2 = new_beam.get(new_prefix, (-float("inf"), -float("inf")))
                    nb_pnb2 = _logsumexp(nb_pnb2, log_pb + logp)
                    new_beam[new_prefix] = (nb_pb2, nb_pnb2)
                else:
                    new_prefix = prefix + ch
                    nb_pb2, nb_pnb2 = new_beam.get(new_prefix, (-float("inf"), -float("inf")))
                    nb_pnb2 = _logsumexp_many([nb_pnb2, log_pb + logp, log_pnb + logp])
                    new_beam[new_prefix] = (nb_pb2, nb_pnb2)

        # Prune
        def total_score(item: Tuple[str, Tuple[float, float]]) -> float:
            pb, pnb = item[1]
            return _logsumexp(pb, pnb)

        beam_items = sorted(new_beam.items(), key=total_score, reverse=True)[:bw]
        beam = dict(beam_items)

    # Final selection
    scored = []
    for prefix, (pb, pnb) in beam.items():
        score = _logsumexp(pb, pnb)
        scored.append((prefix, score))
    scored.sort(key=lambda x: x[1], reverse=True)

    best_text = scored[0][0] if scored else ""
    best_score = scored[0][1] if scored else -float("inf")

    if constrain_italian_plate and scored:
        for txt, s in scored:
            if _is_valid_italian_plate(txt):
                best_text, best_score = txt, s
                break

    # Convert log-prob sequence score to a [0,1] confidence-like value.
    # Use geometric mean probability per timestep: exp(score / T)
    try:
        conf = float(np.exp(best_score / float(T)))
    except Exception:
        conf = 0.0

    return best_text, conf


def _pick_best_candidate(candidates: Sequence[Tuple[str, float]], constrain_italian_plate: bool) -> Tuple[str, float]:
    if not candidates:
        return "", 0.0

    # Aggregate by text to avoid picking a one-off high-confidence mistake.
    agg: Dict[str, Dict[str, float]] = {}
    for text, conf in candidates:
        norm = _normalize_plate_text(text)
        if constrain_italian_plate:
            variants = [norm]
            if 6 <= len(norm) <= 8 and float(conf) < 0.60 and _pos_mismatch_count(norm) <= 2:
                variants = list(dict.fromkeys(variants + _generate_it_plate_variants(norm)))
        else:
            variants = [norm]
        for t in variants:
            if not t:
                continue
            if t not in agg:
                agg[t] = {"count": 0.0, "sum": 0.0, "max": 0.0}
            agg[t]["count"] += 1.0
            agg[t]["sum"] += float(conf)
            agg[t]["max"] = max(float(agg[t]["max"]), float(conf))

    if not agg:
        return "", 0.0

    # --- PATCH D: position-wise voting (solo se constrain IT) ---
    if constrain_italian_plate:
        voted_text, voted_conf = _vote_it_plate_positionwise(candidates)
        if voted_text:
            plaus = _it_plate_plausibility_score(voted_text)
            if _is_valid_italian_plate(voted_text) or plaus >= 0.95:
                return voted_text, voted_conf

    def score_text(t: str) -> Tuple[float, int, float, float, int]:
        d = agg[t]
        count = int(d["count"])
        mean = float(d["sum"] / max(1.0, d["count"]))
        maxc = float(d["max"])
        is_valid = 1 if _is_valid_italian_plate(t) else 0
        plaus = _it_plate_plausibility_score(t)
        scored = _score_it_plate(t, mean)
        # Primary: validity (if requested), then format score, then plausibility, then vote count, then mean conf.
        if constrain_italian_plate:
            return (float(is_valid), float(scored), float(plaus), count, mean)
        return (1.0, float(scored), float(plaus), count, mean)

    # If constrain=True and we have any valid candidate, ignore invalid ones.
    texts = list(agg.keys())
    if constrain_italian_plate:
        valid_texts = [t for t in texts if _is_valid_italian_plate(t)]
        if valid_texts:
            texts = valid_texts

    best_text = max(texts, key=lambda t: score_text(t))
    d = agg[best_text]
    best_conf = float(d["sum"] / max(1.0, d["count"]))
    return best_text, best_conf


def _format_score_it(text: str) -> float:
    """Format score in [0,1] for IT plates."""
    t = _normalize_plate_text(text)
    if len(t) != 7:
        return 0.0
    if _is_valid_italian_plate(t):
        return 1.0
    mism = _pos_mismatch_count(t)
    return max(0.0, 1.0 - (mism / 7.0))


def _topk_scored_candidates(
    candidates: Sequence[Tuple[str, float]],
    constrain_italian_plate: bool,
    topk: int = 5,
) -> List[Tuple[str, float, float, int]]:
    """Return top-k (text, score, mean_conf, count) for logging."""
    if not candidates:
        return []
    agg: Dict[str, Dict[str, float]] = {}
    for text, conf in candidates:
        norm = _normalize_plate_text(text)
        if not norm:
            continue
        variants = [norm]
        if constrain_italian_plate and 6 <= len(norm) <= 8 and float(conf) < 0.60 and _pos_mismatch_count(norm) <= 2:
            variants = list(dict.fromkeys(variants + _generate_it_plate_variants(norm)))
        for t in variants:
            if not t:
                continue
            if t not in agg:
                agg[t] = {"count": 0.0, "sum": 0.0}
            agg[t]["count"] += 1.0
            agg[t]["sum"] += float(conf)
    items: List[Tuple[str, float, float, int]] = []
    for t, d in agg.items():
        mean = float(d["sum"] / max(1.0, d["count"]))
        score = _score_it_plate(t, mean) if constrain_italian_plate else mean
        items.append((t, float(score), float(mean), int(d["count"])))
    items.sort(key=lambda x: x[1], reverse=True)
    return items[: max(1, int(topk))]


def run_inference(
    *,
    yolo_model_path: str,
    image_paths: Sequence[str],
    output_dir: str,
    yolo_bbox_padding: float = 0.2,
    crnn_enhance_contrast: bool = False,
    crnn_rectify_perspective: bool = False,  # default off; enable on lowq
    crnn_deskew: bool = False,  # default off; enable on lowq
    crnn_auto_tight_crop: bool = True,  # cheap and helpful
    crnn_pre_upscale: bool = False,
    crnn_sharpen: bool = False,
    crnn_strip_borders: bool = False,
    crnn_multi_pass: bool = False,
    crnn_rotation_sweep: bool = False,
    crnn_ctc_beam_width: int = 10,
    crnn_constrain_italian_plate: bool = False,
    save_debug_crops: bool = False,
    enable_tta: bool = False,
    tta_variants: int = 1,
    export_annotated_images: bool = True,
    export_json_report: bool = True,
    export_csv_report: bool = True,
) -> Dict[str, Any]:
    """Inferenza completa: YOLO detection + CRNN OCR.

    Nota: usa beam search CTC quando `crnn_ctc_beam_width > 1`, altrimenti greedy.
    
    NOVITÀ:
    - crnn_rectify_perspective: corregge distorsione prospettica (targhe laterali)
    - crnn_deskew: raddrizza targhe ruotate
    - crnn_auto_tight_crop: rimuove bordi/sfondo dal crop
    - save_debug_crops: salva step intermedi in debug_crops/
    """

    # Keep currently-unimplemented params referenced (compat) without warning
    _ = (enable_tta, tta_variants)

    ANPRConfig.init_directories()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    debug_dir: Optional[Path] = None
    if save_debug_crops:
        debug_dir = out_dir / "debug_crops"
        debug_dir.mkdir(parents=True, exist_ok=True)

    # Device
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"

    crnn_model, crnn_weights_path = _load_crnn(device)
    detector = YOLOPlateDetector(yolo_model_path, bbox_padding=float(yolo_bbox_padding))

    results_json: Dict[str, Any] = {} if export_json_report else {}
    csv_rows: List[List[Any]] = [] if export_csv_report else []

    for image_path in image_paths:
        image_path_str = str(image_path)
        image_name = Path(image_path_str).name

        detections = detector.detect(image_path_str)

        # Se ci sono più targhe, NON scegliere subito con YOLO.
        # Facciamo OCR su più detection e poi selezioniamo la migliore in base a:
        # - validità targa italiana (se constrain=True)
        # - confidenza OCR
        # - confidenza YOLO / area bbox (tie-break)
        if len(detections) > 1:
            def _det_score_for_prefilter(det: Dict[str, Any]) -> Tuple[float, float]:
                conf = float(det.get("confidence", 0.0) or 0.0)
                bbox = det.get("bbox")
                if isinstance(bbox, list) and len(bbox) == 4 and all(isinstance(v, (int, float)) for v in bbox):
                    x1, y1, x2, y2 = bbox
                    area = float(max(0.0, (x2 - x1)) * max(0.0, (y2 - y1)))
                else:
                    area = 0.0
                return (conf, area)

            # Limita le OCR candidate per velocità
            max_detections_to_try = 3
            detections = sorted(detections, key=_det_score_for_prefilter, reverse=True)[:max_detections_to_try]
        
        plate_texts: List[str] = []
        plate_confs: List[float] = []
        rows_before = len(csv_rows)

        for i, det in enumerate(detections, start=1):
            crop = det.get("crop")
            yolo_conf = float(det.get("confidence", 0.0) or 0.0)
            if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
                text, conf = "", 0.0
            else:
                crop_base = _trim_border_px(crop, px=3)
                crop_base = _trim_green_hsv(crop_base)
                crop_fast, left_cleaned = _left_clean_if_needed(crop_base)
                debug_prefix = f"{Path(image_name).stem}_p{i}" if debug_dir else ""
                decode_method = "beam_search" if int(crnn_ctc_beam_width) > 1 else "greedy"
                candidates: List[Tuple[str, float]] = []
                lowq = False

                # Fast path: single OCR call, early exit if good.
                fast_text, fast_conf = _crnn_greedy_ocr(
                    crnn_model,
                    crop_fast,
                    device,
                    ctc_decode_method=decode_method,
                    ctc_beam_width=int(crnn_ctc_beam_width),
                    constrain_italian_plate=bool(crnn_constrain_italian_plate),
                    enhance_contrast=bool(crnn_enhance_contrast),
                    rectify_perspective=bool(left_cleaned),
                    deskew=bool(left_cleaned),
                    auto_tight_crop=bool(crnn_auto_tight_crop),
                    pre_upscale=bool(crnn_pre_upscale),
                    binarize=False,
                    sharpen=bool(crnn_sharpen),
                    debug_output_dir=None,
                    debug_prefix="",
                )
                fast_text = _normalize_plate_text(fast_text)
                if crnn_constrain_italian_plate:
                    fast_text = _force_it_plate_ll_dddl_l(fast_text)
                # Second fast pass with geometry correction when weak
                if (not fast_text) or (float(fast_conf) < 0.75) or (len(fast_text) != 7):
                    fast2_text, fast2_conf = _crnn_greedy_ocr(
                        crnn_model,
                        crop_fast,
                        device,
                        ctc_decode_method=decode_method,
                        ctc_beam_width=int(crnn_ctc_beam_width),
                        constrain_italian_plate=bool(crnn_constrain_italian_plate),
                        enhance_contrast=bool(crnn_enhance_contrast),
                        rectify_perspective=bool(crnn_rectify_perspective),
                        deskew=bool(crnn_deskew),
                        auto_tight_crop=bool(crnn_auto_tight_crop),
                        pre_upscale=bool(crnn_pre_upscale),
                        binarize=False,
                        sharpen=bool(crnn_sharpen),
                        debug_output_dir=None,
                        debug_prefix="",
                    )
                    fast2_text = _normalize_plate_text(fast2_text)
                    if crnn_constrain_italian_plate:
                        fast2_text = _force_it_plate_ll_dddl_l(fast2_text)
                    if float(fast2_conf) > float(fast_conf):
                        fast_text, fast_conf = fast2_text, float(fast2_conf)

                good_len = (len(fast_text) == 7)
                good_conf = float(fast_conf) >= 0.90
                good_regex = bool(crnn_constrain_italian_plate and _is_valid_italian_plate(fast_text) and float(fast_conf) >= 0.85)

                if (good_conf and good_len) or good_regex:
                    text, conf = fast_text, float(fast_conf)
                    if text:
                        candidates.append((text, float(conf)))
                else:
                    # Low-quality gate to decide whether to try more variants.
                    lowq = False
                    ar = 0.0
                    try:
                        ch, cw = crop_base.shape[:2]
                        ar = float(cw) / max(1.0, float(ch))
                        g0 = _to_gray(crop_base)
                        blur_val = float(_laplacian_variance(g0))
                        contrast_val = float(g0.std())
                        peaks = _plate_peaks(g0)
                        comp_ok = _char_components_ok(g0)
                        if (cw < 180 or ch < 45 or ar < 3.2 or ar > 7.0 or peaks < 4 or comp_ok < 5):
                            lowq = True
                        if (blur_val > 0.0 and blur_val < 80.0) or (contrast_val > 0.0 and contrast_val < 35.0):
                            lowq = True
                    except Exception:
                        lowq = False
                        ar = 0.0

                    need_geom = bool(
                        lowq
                        or (float(fast_conf) < 0.75)
                        or (ar > 0.0 and (ar < 3.4 or ar > 7.2))
                    )

                    # Save debug only when low quality or weak result.
                    if debug_dir and (lowq or float(fast_conf) < 0.60 or not fast_text):
                        _imwrite_unicode(debug_dir / f"{Path(image_name).stem}_p{i}_0_original.jpg", crop_base)

                    # pass_settings: (enhance_contrast, sharpen, binarize)
                    pass_settings: List[Tuple[bool, bool, bool]] = [
                        (bool(crnn_enhance_contrast), bool(crnn_sharpen), False),
                    ]
                    if lowq:
                        pass_settings = [
                            (True, True, False),
                            (True, True, True),
                        ]
                    if crnn_multi_pass and lowq:
                        pass_settings = [
                            (False, False, False),
                            (True, False, False),
                            (True, True, False),
                            (True, True, True),
                        ]

                    angles = [0.0]
                    if crnn_rotation_sweep and lowq:
                        angles = [-2.0, -1.0, 0.0, 1.0, 2.0]

                    # Reduce variants by default; expand only on lowq.
                    if lowq or float(fast_conf) < 0.55 or (crnn_constrain_italian_plate and len(fast_text) != 7):
                        crop_variants = _jitter_crops_9(crop_base)
                    else:
                        crop_variants = [("base", crop_base)]
                    if lowq and not crop_variants:
                        crop_variants = _generate_crop_variants(crop_base, strip_borders=bool(crnn_strip_borders))

                    if lowq and debug_dir:
                        for vname, vimg in crop_variants:
                            _imwrite_unicode(debug_dir / f"{Path(image_name).stem}_p{i}_var_{vname}.jpg", vimg)

                    for pass_idx, (enh_contrast, sharp, binz) in enumerate(pass_settings, start=1):
                        for vname, vimg in crop_variants:
                            for ang in angles:
                                crop_in = vimg
                                if ang != 0.0:
                                    try:
                                        h, w = vimg.shape[:2]
                                        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(ang), 1.0)
                                        crop_in = cv2.warpAffine(
                                            vimg,
                                            M,
                                            (w, h),
                                            flags=cv2.INTER_LINEAR,
                                            borderMode=cv2.BORDER_CONSTANT,
                                            borderValue=(255, 255, 255),
                                        )
                                    except Exception:
                                        crop_in = vimg

                                dbg_pfx = debug_prefix
                                if debug_dir and lowq:
                                    dbg_pfx = f"{debug_prefix}__pass{pass_idx}__var{vname}__rot{int(ang)}"
                                    if binz:
                                        dbg_pfx = f"{dbg_pfx}__bin"

                                cand_text, cand_conf = _crnn_greedy_ocr(
                                    crnn_model,
                                    crop_in,
                                    device,
                                    ctc_decode_method=decode_method,
                                    ctc_beam_width=int(crnn_ctc_beam_width),
                                    constrain_italian_plate=bool(crnn_constrain_italian_plate),
                                    enhance_contrast=bool(enh_contrast),
                                    rectify_perspective=bool(crnn_rectify_perspective and need_geom),
                                    deskew=bool(crnn_deskew and need_geom),
                                    auto_tight_crop=bool(crnn_auto_tight_crop),
                                    pre_upscale=crnn_pre_upscale,
                                    binarize=bool(binz),
                                    sharpen=bool(sharp),
                                    denoise=bool(lowq),
                                    debug_output_dir=debug_dir if (debug_dir and lowq) else None,
                                    debug_prefix=dbg_pfx if (debug_dir and lowq) else "",
                                )
                                cand_text = _normalize_plate_text(cand_text)
                                if crnn_constrain_italian_plate:
                                    cand_text = _force_it_plate_ll_dddl_l(cand_text)
                                if cand_text:
                                    candidates.append((cand_text, float(cand_conf)))

                    if candidates:
                        text, conf = _pick_best_candidate(candidates, bool(crnn_constrain_italian_plate))
                        text = _normalize_plate_text(text)
                        if crnn_constrain_italian_plate:
                            text = _force_it_plate_ll_dddl_l(text)
                    else:
                        text, conf = fast_text, float(fast_conf)
                        if text:
                            candidates.append((text, float(conf)))

                    # Green trim fallback when low quality or format not matching
                    need_green = bool(crnn_constrain_italian_plate and (float(conf) < 0.35 or not _is_valid_italian_plate(text)))
                    if need_green:
                        green_crop = _trim_green_hsv(crop_base)
                        if green_crop is not None and green_crop.size > 0 and green_crop.shape != crop_base.shape:
                            green_variants = _jitter_crops_9(green_crop)
                            for pass_idx, (enh_contrast, sharp, binz) in enumerate(pass_settings, start=1):
                                for vname, vimg in green_variants:
                                    for ang in angles:
                                        crop_in = vimg
                                        if ang != 0.0:
                                            try:
                                                h, w = vimg.shape[:2]
                                                M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(ang), 1.0)
                                                crop_in = cv2.warpAffine(
                                                    vimg,
                                                    M,
                                                    (w, h),
                                                    flags=cv2.INTER_LINEAR,
                                                    borderMode=cv2.BORDER_CONSTANT,
                                                    borderValue=(255, 255, 255),
                                                )
                                            except Exception:
                                                crop_in = vimg

                                        cand_text, cand_conf = _crnn_greedy_ocr(
                                            crnn_model,
                                            crop_in,
                                            device,
                                            ctc_decode_method=decode_method,
                                            ctc_beam_width=int(crnn_ctc_beam_width),
                                            constrain_italian_plate=bool(crnn_constrain_italian_plate),
                                            enhance_contrast=bool(enh_contrast),
                                            rectify_perspective=bool(crnn_rectify_perspective),
                                            deskew=bool(crnn_deskew),
                                            auto_tight_crop=bool(crnn_auto_tight_crop),
                                            pre_upscale=crnn_pre_upscale,
                                            binarize=bool(binz),
                                            sharpen=bool(sharp),
                                            denoise=True,
                                            debug_output_dir=None,
                                            debug_prefix="",
                                        )
                                        cand_text = _normalize_plate_text(cand_text)
                                        if crnn_constrain_italian_plate:
                                            cand_text = _force_it_plate_ll_dddl_l(cand_text)
                                        if cand_text:
                                            candidates.append((cand_text, float(cand_conf)))

                            if candidates:
                                text, conf = _pick_best_candidate(candidates, bool(crnn_constrain_italian_plate))
                                text = _normalize_plate_text(text)
                                if crnn_constrain_italian_plate:
                                    text = _force_it_plate_ll_dddl_l(text)

                # Automatic fallback for hard cases (small/low-contrast plates or weak detections).
                # Triggered aggressively to improve recall on distant/small plates.
                ocr_fallback_threshold = 0.35
                yolo_fallback_threshold = 0.55
                fb_candidates: List[Tuple[str, float]] = []
                try:
                    ch, cw = crop_base.shape[:2]
                except Exception:
                    ch, cw = 0, 0
                # Heuristic: small crops are the most error-prone.
                small_crop = (max(int(ch), int(cw)) > 0) and (max(int(ch), int(cw)) < 260)

                if (not text) or (float(conf) < ocr_fallback_threshold) or ((yolo_conf < yolo_fallback_threshold) and (small_crop and float(conf) < 0.50)):
                    fb_beam_width = max(5, int(crnn_ctc_beam_width))
                    fb_decode_method = "beam_search" if fb_beam_width > 1 else "greedy"

                    fb_pass_settings: List[Tuple[bool, bool, bool]] = [
                        (True, True, False),
                    ]
                    fb_angles = [0.0]
                    fb_variants = _generate_crop_variants(crop_base, strip_borders=False)[:3]

                    if debug_dir and float(conf) < 0.50:
                        for vname, vimg in fb_variants:
                            _imwrite_unicode(debug_dir / f"{Path(image_name).stem}_p{i}_fb_var_{vname}.jpg", vimg)

                    for pass_idx, (enh_contrast, sharp, binz) in enumerate(fb_pass_settings, start=1):
                        for vname, vimg in fb_variants:
                            for ang in fb_angles:
                                crop_in = vimg
                                if ang != 0.0:
                                    try:
                                        h, w = vimg.shape[:2]
                                        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(ang), 1.0)
                                        crop_in = cv2.warpAffine(
                                            vimg,
                                            M,
                                            (w, h),
                                            flags=cv2.INTER_LINEAR,
                                            borderMode=cv2.BORDER_CONSTANT,
                                            borderValue=(255, 255, 255),
                                        )
                                    except Exception:
                                        crop_in = vimg

                                dbg_pfx = debug_prefix
                                if debug_dir:
                                    dbg_pfx = f"{debug_prefix}__fb__pass{pass_idx}__var{vname}__rot{int(ang)}"
                                    if binz:
                                        dbg_pfx = f"{dbg_pfx}__bin"

                                cand_text, cand_conf = _crnn_greedy_ocr(
                                    crnn_model,
                                    crop_in,
                                    device,
                                    ctc_decode_method=fb_decode_method,
                                    ctc_beam_width=int(fb_beam_width),
                                    constrain_italian_plate=bool(crnn_constrain_italian_plate),
                                    enhance_contrast=bool(enh_contrast),
                                    rectify_perspective=True,
                                    deskew=True,
                                    auto_tight_crop=True,
                                    pre_upscale=True,
                                    binarize=bool(binz),
                                    sharpen=bool(sharp),
                                    denoise=True,
                                    debug_output_dir=debug_dir,
                                    debug_prefix=dbg_pfx,
                                )
                                cand_text = _normalize_plate_text(cand_text)
                                if crnn_constrain_italian_plate:
                                    cand_text = _force_it_plate_ll_dddl_l(cand_text)
                                if cand_text:
                                    fb_candidates.append((cand_text, float(cand_conf)))

                if fb_candidates:
                    candidates.extend(fb_candidates)
                    text, conf = _pick_best_candidate(candidates, bool(crnn_constrain_italian_plate))
                    text = _normalize_plate_text(text)
                    if crnn_constrain_italian_plate:
                        text = _force_it_plate_ll_dddl_l(text)

                if debug_dir and (lowq or float(conf) < 0.55 or (crnn_constrain_italian_plate and not _is_valid_italian_plate(text))):
                    top5 = _topk_scored_candidates(candidates, bool(crnn_constrain_italian_plate), topk=5)
                    print("[TOP5]", Path(image_name).name, top5)

                if crnn_constrain_italian_plate and text and not _is_valid_italian_plate(text):
                    # Se non valido, scarta il testo
                    text = ""
                    conf = 0.0

            plate_texts.append(text)
            plate_confs.append(conf)

            bbox = det.get("bbox") or [None, None, None, None]
            x1, y1, x2, y2 = bbox if isinstance(bbox, list) and len(bbox) == 4 else [None, None, None, None]
            if export_csv_report:
                csv_rows.append([
                    image_name,
                    i,
                    text,
                    conf,
                    x1,
                    y1,
                    x2,
                    y2,
                    "",  # annotated_path filled later
                ])

        # Se abbiamo più detection, scegli la migliore usando anche OCR.
        if len(detections) > 1:
            def _score_selected(idx: int) -> Tuple[float, float, float, float]:
                txt = str(plate_texts[idx] or "")
                ocr_c = float(plate_confs[idx] or 0.0)
                det = detections[idx]
                y_c = float(det.get("confidence", 0.0) or 0.0)
                bbox = det.get("bbox")
                if isinstance(bbox, list) and len(bbox) == 4 and all(isinstance(v, (int, float)) for v in bbox):
                    x1, y1, x2, y2 = bbox
                    area = float(max(0.0, (x2 - x1)) * max(0.0, (y2 - y1)))
                else:
                    area = 0.0

                if crnn_constrain_italian_plate:
                    fmt = _format_score_it(txt)
                else:
                    fmt = 1.0 if len(_normalize_plate_text(txt)) == 7 else 0.0

                score = (0.60 * ocr_c) + (0.37 * y_c) + (0.03 * fmt)
                return (score, ocr_c, y_c, area)

            best_idx = max(range(len(detections)), key=_score_selected)
            detections = [detections[best_idx]]
            plate_texts = [plate_texts[best_idx]]
            plate_confs = [plate_confs[best_idx]]

            # Keep CSV rows consistent: drop rows already added for other detections.
            if export_csv_report:
                try:
                    del csv_rows[rows_before:]
                except Exception:
                    pass

                # Re-add single selected row for this image
                det = detections[0]
                bbox = det.get("bbox") or [None, None, None, None]
                x1, y1, x2, y2 = bbox if isinstance(bbox, list) and len(bbox) == 4 else [None, None, None, None]
                csv_rows.append([
                    image_name,
                    1,
                    plate_texts[0],
                    float(plate_confs[0]),
                    x1,
                    y1,
                    x2,
                    y2,
                    "",  # annotated_path filled later
                ])

        annotated_path = out_dir / f"{Path(image_name).stem}_annotated.jpg"
        if export_annotated_images:
            annotated = detector.annotate_image(
                image_path_str,
                detections,
                plate_texts=plate_texts,
                plate_confs=plate_confs,
            )
            _imwrite_unicode(annotated_path, annotated)

        # Fill annotated_path in csv rows for this image
        if export_csv_report:
            for row in csv_rows[-len(detections) :] if detections else []:
                row[-1] = str(annotated_path)

        if export_json_report:
            plates_json: List[Dict[str, Any]] = []
            for det, text, conf in zip(detections, plate_texts, plate_confs):
                plates_json.append(
                    {
                        "text": text,
                        "confidence": conf,
                        "bbox": det.get("bbox"),
                    }
                )

            results_json[image_name] = {
                "image_path": image_path_str,
                "plates": plates_json,
                "annotated_path": str(annotated_path),
                "crnn_weights": crnn_weights_path,
            }

    # Write results
    json_path: Optional[Path] = None
    csv_path: Optional[Path] = None

    if export_json_report:
        json_path = out_dir / "results.json"
        json_path.write_text(json.dumps(results_json, indent=2, ensure_ascii=False), encoding="utf-8")

    if export_csv_report:
        csv_path = out_dir / "results.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "plate_idx", "text", "confidence", "x1", "y1", "x2", "y2", "annotated_path"])
            writer.writerows(csv_rows)

    return {
        "output_dir": str(out_dir),
        "results_json": str(json_path) if json_path else "",
        "results_csv": str(csv_path) if csv_path else "",
        "num_images": len(image_paths),
    }
