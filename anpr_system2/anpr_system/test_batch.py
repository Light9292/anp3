"""
Test batch inferenza su cartella immagini
"""
import os
import sys
from pathlib import Path
from modules.inference import CRNNInference
from modules.yolo_detector import YOLOPlateDetector
import cv2
import json
import pandas as pd

# Percorsi
TEST_FOLDER = r"C:\Users\scugl\Desktop\Nuova cartella"
OUTPUT_FOLDER = r"C:\Users\scugl\Desktop\anpr_system (1)\risultati"
YOLO_MODEL = r"C:\Users\scugl\Desktop\license_plate_detector.pt"
CRNN_WEIGHTS = r"C:\Users\scugl\Desktop\anpr_system (1)\anpr_system\outputs\crnn_weights\best.pt"

def main():
    print("=" * 70)
    print("🔍 TEST BATCH INFERENZA")
    print("=" * 70)
    print(f"📁 Cartella input: {TEST_FOLDER}")
    print(f"📁 Cartella output: {OUTPUT_FOLDER}")
    print()
    
    # Verifica cartelle
    if not os.path.exists(TEST_FOLDER):
        print(f"❌ Cartella non trovata: {TEST_FOLDER}")
        return
    
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    # Trova tutte le immagini
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_files = []
    for f in os.listdir(TEST_FOLDER):
        ext = os.path.splitext(f)[1].lower()
        if ext in image_extensions:
            image_files.append(os.path.join(TEST_FOLDER, f))
    
    print(f"✅ Trovate {len(image_files)} immagini")
    print()
    
    if not image_files:
        print("❌ Nessuna immagine trovata nella cartella")
        return
    
    # Carica modelli
    print("🔧 Caricamento YOLO...")
    yolo = YOLOPlateDetector(YOLO_MODEL)
    
    print("🔧 Caricamento CRNN...")
    crnn = CRNNInference(
        weights_path=CRNN_WEIGHTS,
        enhance_contrast=True,
        deskew=True,
        auto_tight_crop=True,
        strip_borders=True,
        multi_pass=True,
        rotation_sweep=True,
        ctc_beam_width=40,
        constrain_italian_plate=True,
        rectify_perspective=True,  # ABILITATO per targhe laterali
        pre_upscale=True  # Upscale preventivo per targhe piccole
    )
    print("✅ CRNN caricato con auto-recenter e perspective rectification")
    print()
    
    # Processa immagini
    results = []
    
    for idx, img_path in enumerate(image_files, 1):
        img_name = os.path.basename(img_path)
        print(f"[{idx}/{len(image_files)}] 📸 {img_name}")
        
        img = cv2.imread(img_path)
        if img is None:
            print(f"  ⚠️  Impossibile leggere immagine")
            continue
        
        # YOLO detection
        # Salva temporaneamente l'immagine per detect
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            tmp_path = tmp.name
            cv2.imwrite(tmp_path, img)
        
        try:
            detection = yolo.detect_best(tmp_path)  # SOLO la targa migliore
        finally:
            try:
                os.unlink(tmp_path)
            except:
                pass
        
        if not detection:
            print(f"  ⚠️  Nessuna targa rilevata")
            results.append({
                'file': img_name,
                'text': '',
                'confidence_detection': 0.0,
                'confidence_ocr': 0.0
            })
            continue
        
        # Processa SOLO la targa migliore
        bbox = detection['bbox']
        x1, y1, x2, y2 = bbox
        conf_det = detection['confidence']
        crop = detection['crop']
        
        text, conf_ocr = crnn.predict_with_logp(crop)
        
        print(f"  ✅ Targa: '{text}' (conf_det={conf_det:.3f}, conf_ocr={conf_ocr:.3f})")
        
        results.append({
            'file': img_name,
            'text': text,
            'confidence_detection': conf_det,
            'confidence_ocr': conf_ocr,
            'bbox': f"({x1},{y1},{x2},{y2})"
        })
        
        # Annota immagine
        annotated = img.copy()
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Testo con background
        label = f"{text} {conf_ocr:.2f}"
        (w_txt, h_txt), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(annotated, (x1, y1 - h_txt - 10), (x1 + w_txt, y1), (0, 255, 0), -1)
        cv2.putText(annotated, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        
        # Salva
        out_name = f"annotated_{os.path.splitext(img_name)[0]}.jpg"
        out_path = os.path.join(OUTPUT_FOLDER, out_name)
        cv2.imwrite(out_path, annotated)
        
        print()
    
    # Salva risultati
    print("=" * 70)
    print("💾 Salvataggio risultati...")
    
    df = pd.DataFrame(results)
    csv_path = os.path.join(OUTPUT_FOLDER, "results.csv")
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"✅ CSV: {csv_path}")
    
    json_path = os.path.join(OUTPUT_FOLDER, "results.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"✅ JSON: {json_path}")
    
    print()
    print("=" * 70)
    print("📊 RIEPILOGO")
    print("=" * 70)
    print(f"Immagini processate: {len(image_files)}")
    print(f"Targhe rilevate: {len(results)}")
    print()
    
    # Mostra tutte le letture
    print("📋 RISULTATI OCR:")
    for r in results:
        if r['text']:
            print(f"  {r['file']:40s} → {r['text']:10s} (conf_ocr={r.get('confidence_ocr', 0):.3f})")
    
    print()
    print("✅ Test completato!")

if __name__ == '__main__':
    main()
