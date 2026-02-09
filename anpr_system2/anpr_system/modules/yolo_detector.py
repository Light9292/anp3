"""
YOLO Detector per individuazione e cropping targhe
"""
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from ultralytics import YOLO

from .utils import (
    normalize_plate_label,
    extract_plate_label_from_image_stem,
    build_crop_filename,
    ensure_dir,
    ANPRConfig
)


class YOLOPlateDetector:
    """
    Detector YOLO per targhe.
    Supporta sia .pt che .onnx
    """
    
    def __init__(self, model_path: str, conf_threshold: float = 0.25, bbox_padding: float = 0.05):
        """
        Inizializza detector YOLO.
        
        Args:
            model_path: Path al modello YOLO (.pt o .onnx)
            conf_threshold: Soglia confidenza minima
            bbox_padding: Padding relativo da aggiungere al bbox (es. 0.05 = 5%)
                per evitare crop troppo stretti che tagliano i caratteri.
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.bbox_padding = float(bbox_padding)
        
        print(f"🔧 Caricamento modello YOLO: {model_path}")
        self.model = YOLO(model_path)
        print(f"✅ Modello caricato")
    
    def detect(self, image_path: str, conf_threshold: Optional[float] = None, imgsz: Optional[int] = None) -> List[dict]:
        """
        Rileva targhe in immagine.
        
        Args:
            image_path: Path immagine
            
        Returns:
            Lista detections con formato:
            {
                'bbox': [x1, y1, x2, y2],
                'confidence': float,
                'crop': numpy array (BGR)
            }
        """
        # Carica immagine (unicode-safe su Windows)
        try:
            data = np.fromfile(image_path, dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception:
            image = None
        if image is None:
            print(f"⚠️  Impossibile caricare immagine: {image_path}")
            return []

        # Inferenza (usa l'immagine già decodificata per evitare mismatch di coordinate
        # tra loader diversi: PIL/cv2, gestione EXIF, ecc.)
        conf = float(self.conf_threshold if conf_threshold is None else conf_threshold)
        kwargs = {
            "conf": conf,
            "verbose": False,
        }
        if imgsz is not None:
            try:
                kwargs["imgsz"] = int(imgsz)
            except Exception:
                pass

        results = self.model(image, **kwargs)

        detections = []

        img_h, img_w = image.shape[:2]
        
        # Processa risultati
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                # Bbox
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                # Convert to pixel indices conservatively:
                # - floor top-left
                # - ceil bottom-right
                # This avoids systematic left/up shifts from int() truncation
                # and reduces the chance of cutting off right/bottom characters.
                x1 = int(np.floor(float(x1)))
                y1 = int(np.floor(float(y1)))
                x2 = int(np.ceil(float(x2)))
                y2 = int(np.ceil(float(y2)))

                # Aggiungi padding al bbox (evita tagli ai bordi)
                if self.bbox_padding > 0:
                    bw = max(1, x2 - x1)
                    bh = max(1, y2 - y1)
                    pad_x = int(round(bw * self.bbox_padding))
                    pad_y = int(round(bh * self.bbox_padding))
                    x1 = max(0, x1 - pad_x)
                    y1 = max(0, y1 - pad_y)
                    x2 = min(img_w, x2 + pad_x)
                    y2 = min(img_h, y2 + pad_y)

                # Sanity clamp
                x1 = max(0, min(x1, img_w - 1))
                y1 = max(0, min(y1, img_h - 1))
                x2 = max(0, min(x2, img_w))
                y2 = max(0, min(y2, img_h))
                if x2 <= x1:
                    x2 = min(img_w, x1 + 1)
                if y2 <= y1:
                    y2 = min(img_h, y1 + 1)
                if x2 <= x1 or y2 <= y1:
                    continue
                
                # Confidence
                conf = float(box.conf[0].cpu().numpy())
                
                # Crop
                crop = image[y1:y2, x1:x2].copy()
                
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': conf,
                    'crop': crop
                })
        
        return detections
    
    def detect_best(self, image_path: str) -> Optional[dict]:
        """
        Rileva e ritorna SOLO la targa migliore (area maggiore).
        
        Args:
            image_path: Path immagine
            
        Returns:
            Detection con formato:
            {
                'bbox': [x1, y1, x2, y2],
                'confidence': float,
                'crop': numpy array (BGR)
            }
            oppure None se nessuna targa rilevata
        """
        detections = self.detect(image_path)
        
        if not detections:
            return None
        
        # Seleziona targa con area maggiore (più grande/vicina)
        best_det = max(detections, key=lambda d: (
            (d['bbox'][2] - d['bbox'][0]) * (d['bbox'][3] - d['bbox'][1])
        ))
        
        return best_det
    
    def process_image_for_dataset(
        self,
        image_path: str,
        output_dir: str,
        validate_plate: bool = True
    ) -> int:
        """
        Processa immagine per creazione dataset OCR:
        - Detecta targhe
        - Croppa
        - Salva con naming convention: <LABEL>__p<idx>.jpg
        
        Args:
            image_path: Path immagine input
            output_dir: Directory output crop
            validate_plate: Se True, valida pattern targa italiana
            
        Returns:
            Numero crop salvati
        """
        # Estrai label da nome file
        filename = Path(image_path).name
        # Supporta filename complessi: es. IMG_AB123CD_20260122_101530.jpg
        label = extract_plate_label_from_image_stem(Path(image_path).stem, validate=validate_plate)
        if label is None:
            # Fallback: comportamento precedente (stem completo normalizzato)
            label = normalize_plate_label(Path(image_path).stem, validate=validate_plate)
        
        if label is None:
            print(f"⚠️  Label invalida: {filename}")
            return 0
        
        # Detect targhe
        detections = self.detect(image_path)
        
        if not detections:
            print(f"⚠️  Nessuna targa trovata: {filename}")
            return 0

        # Se c'è solo una targa per immagine, tieni la detection a confidenza più alta
        if len(detections) > 1:
            best_det = max(detections, key=lambda d: float(d.get('confidence', 0.0)))
            best_conf = float(best_det.get('confidence', 0.0))
            print(f"  🎯 Selezionata migliore detection: conf={best_conf:.2f} (scartate {len(detections) - 1})")
            detections = [best_det]
        
        # Salva crop
        saved = 0
        ensure_dir(output_dir)
        
        for idx, det in enumerate(detections, 1):
            crop = det['crop']
            
            # Build filename
            crop_filename = build_crop_filename(label, filename, idx)
            crop_path = Path(output_dir) / crop_filename

            # Evita overwrite (stessa label può comparire in più immagini)
            if crop_path.exists():
                stem = crop_path.stem
                suffix = crop_path.suffix
                k = 1
                while True:
                    candidate = crop_path.with_name(f"{stem}__{k:03d}{suffix}")
                    if not candidate.exists():
                        crop_path = candidate
                        crop_filename = crop_path.name
                        break
                    k += 1
            
            # Salva
            cv2.imwrite(str(crop_path), crop)
            print(f"  💾 Salvato: {crop_filename} (conf={det['confidence']:.2f})")
            saved += 1
        
        return saved
    
    def batch_process_for_dataset(
        self,
        image_paths: List[str],
        output_dir: str,
        validate_plate: bool = True
    ) -> Tuple[int, int]:
        """
        Processa batch immagini per dataset OCR.
        
        Args:
            image_paths: Lista path immagini
            output_dir: Directory output
            validate_plate: Se True, valida pattern targa italiana
            
        Returns:
            (totale_immagini_processate, totale_crop_salvati)
        """
        print(f"\n📦 Processamento batch: {len(image_paths)} immagini")
        print(f"📁 Output: {output_dir}")
        print(f"✅ Validazione pattern: {validate_plate}\n")
        
        total_processed = 0
        total_crops = 0
        
        for img_path in image_paths:
            print(f"🖼️  {Path(img_path).name}")
            
            crops_saved = self.process_image_for_dataset(
                img_path,
                output_dir,
                validate_plate
            )
            
            if crops_saved > 0:
                total_processed += 1
                total_crops += crops_saved
        
        print(f"\n✅ Completato:")
        print(f"   Immagini processate: {total_processed}/{len(image_paths)}")
        print(f"   Crop salvati: {total_crops}")
        
        return total_processed, total_crops
    
    def annotate_image(
        self,
        image_path: str,
        detections: List[dict],
        plate_texts: Optional[List[str]] = None,
        plate_confs: Optional[List[float]] = None,
    ) -> np.ndarray:
        """
        Annota immagine con bbox e testi targhe.
        
        Args:
            image_path: Path immagine
            detections: Lista detections da detect()
            plate_texts: Lista testi OCR (opzionale)
            
        Returns:
            Immagine annotata (BGR)
        """
        try:
            data = np.fromfile(image_path, dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception:
            image = None
        if image is None:
            return np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Se l'immagine è troppo piccola (crop), ingrandisci 4x per leggibilità
        h, w = image.shape[:2]
        scale = 1
        if h < 200 or w < 400:
            scale = 4
            image = cv2.resize(image, (w * scale, h * scale), interpolation=cv2.INTER_LINEAR)

        ih, iw = image.shape[:2]

        def _draw_label_box(
            img: np.ndarray,
            label: str,
            *,
            x: int,
            y: int,
            font_scale: float,
            font_thick: int,
            bg_color: Tuple[int, int, int],
            fg_color: Tuple[int, int, int],
            margin: int,
        ) -> Tuple[int, int]:
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
            box_w = tw + 2 * margin
            box_h = th + 2 * margin + baseline

            x0 = int(max(0, min(x, iw - max(1, box_w))))
            y0 = int(max(0, min(y, ih - max(1, box_h))))

            cv2.rectangle(img, (x0, y0), (x0 + box_w, y0 + box_h), bg_color, -1)
            cv2.putText(
                img,
                label,
                (x0 + margin, y0 + margin + th),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                fg_color,
                font_thick,
                lineType=cv2.LINE_AA,
            )
            return int(box_w), int(box_h)

        # Always draw a fixed summary at top-left so the chosen text is visible
        # even when the bbox label would be off-frame.
        if detections and plate_texts and len(plate_texts) >= 1:
            try:
                det0 = detections[0]
                yolo0 = float(det0.get("confidence", 0.0) or 0.0)
                ocr0 = float(plate_confs[0] if (plate_confs and len(plate_confs) >= 1) else 0.0)
                txt0 = str(plate_texts[0] or "")
                header = f"SELECTED: {txt0}  ocr={ocr0:.2f}  yolo={yolo0:.2f}" if txt0 else f"SELECTED  yolo={yolo0:.2f}"
                header_scale = 0.7 * (scale ** 0.5)
                header_thick = max(1, int(round(2 * (scale ** 0.5))))
                _draw_label_box(
                    image,
                    header,
                    x=10,
                    y=10,
                    font_scale=float(header_scale),
                    font_thick=int(header_thick),
                    bg_color=(0, 0, 0),
                    fg_color=(255, 255, 255),
                    margin=int(6 * (scale ** 0.5)),
                )
            except Exception:
                pass
        
        for idx, det in enumerate(detections):
            x1, y1, x2, y2 = det['bbox']
            # Scala bbox se l'immagine è stata ingrandita
            x1, y1, x2, y2 = int(x1 * scale), int(y1 * scale), int(x2 * scale), int(y2 * scale)
            conf = det['confidence']
            
            # Bbox
            thickness = max(1, 2 * scale)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), thickness)
            
            # Testo
            if plate_texts and idx < len(plate_texts):
                plate_text = str(plate_texts[idx] or "")
                if plate_confs and idx < len(plate_confs):
                    ocr_conf = float(plate_confs[idx] or 0.0)
                    text = f"{plate_text} ocr={ocr_conf:.2f} yolo={conf:.2f}"
                else:
                    text = f"{plate_text} (yolo={conf:.2f})"
            else:
                text = f"Plate (yolo={conf:.2f})"

            # Adatta dimensione testo in base alla scala (non linearmente, per evitare
            # testi enormi quando l'immagine viene upscalata).
            font_scale = 0.7 * (scale ** 0.5)
            font_thick = max(1, int(round(2 * (scale ** 0.5))))
            margin = int(6 * (scale ** 0.5))

            # Prefer above bbox, else below, else inside.
            (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, float(font_scale), int(font_thick))
            box_h = th + 2 * margin + baseline
            box_w = tw + 2 * margin
            above_y = y1 - box_h - max(1, margin)
            below_y = y2 + max(1, margin)
            if above_y >= 0:
                label_y = above_y
            elif below_y + box_h <= ih:
                label_y = below_y
            else:
                # Clamp inside the bbox as last resort
                label_y = max(0, min(y1 + max(1, margin), ih - box_h))

            # Center the label horizontally on the bbox.
            # This avoids the common "shift left" look when the bbox is near the right edge
            # and the label would otherwise be clamped into view.
            cx = int(round((float(x1) + float(x2)) / 2.0))
            label_x = int(cx - (box_w / 2.0))

            bg = (0, 255, 0)
            fg = (0, 0, 0)

            _draw_label_box(
                image,
                text,
                x=int(label_x),
                y=int(label_y),
                font_scale=float(font_scale),
                font_thick=int(font_thick),
                bg_color=bg,
                fg_color=fg,
                margin=int(margin),
            )
        
        return image