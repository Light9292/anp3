"""
Debug specifico per le targhe problematiche
Salva i crop prima e dopo preprocessing per analisi
"""
import cv2
import os
import numpy as np
from pathlib import Path
from modules.inference import CRNNInference
from modules.yolo_detector import YOLOPlateDetector
import tempfile

# Immagini problematiche
PROBLEM_IMAGES = [
    "AJ0448H_1_B_D20201106_H150754_M460_N000.jpg",  # FZ243BW
    "AJ0448H_1_B_D20201106_H151435_M646_N000.jpg",  # FX145SS
    "AJ0448H_1_B_D20201106_H153729_M677_N000.jpg",  # EX787HW
    "AJ0448H_1_B_D20201106_H153731_M997_N000.jpg",  # FV010EA
]

TEST_FOLDER = r"C:\Users\scugl\Desktop\Nuova cartella"
OUTPUT_DEBUG = r"C:\Users\scugl\Desktop\anpr_system (1)\risultati\debug_preprocess"
YOLO_MODEL = r"C:\Users\scugl\Desktop\license_plate_detector.pt"
CRNN_WEIGHTS = r"C:\Users\scugl\Desktop\anpr_system (1)\anpr_system\outputs\crnn_weights\best.pt"

os.makedirs(OUTPUT_DEBUG, exist_ok=True)

print("=" * 70)
print("🔬 DEBUG PREPROCESSING TARGHE PROBLEMATICHE")
print("=" * 70)
print()

# Carica modelli
print("🔧 Caricamento YOLO...")
yolo = YOLOPlateDetector(YOLO_MODEL, bbox_padding=0.40)
print("✅ YOLO caricato (padding 0.40)")

print("🔧 Caricamento CRNN...")
crnn = CRNNInference(
    weights_path=CRNN_WEIGHTS,
    enhance_contrast=True,
    deskew=True,
    auto_tight_crop=True,
    strip_borders=True,
    multi_pass=False,  # Disabilito multi_pass per velocità
    rotation_sweep=False,  # Disabilito per velocità
    ctc_beam_width=40,
    constrain_italian_plate=True,
    rectify_perspective=True,
    pre_upscale=True
)
print("✅ CRNN caricato")
print()

for img_name in PROBLEM_IMAGES:
    img_path = os.path.join(TEST_FOLDER, img_name)
    
    if not os.path.exists(img_path):
        print(f"⚠️  {img_name} - Non trovata")
        continue
    
    print(f"📸 {img_name}")
    
    # Leggi immagine
    img = cv2.imread(img_path)
    if img is None:
        print(f"   ⚠️  Impossibile leggere")
        continue
    
    # YOLO detection
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
        tmp_path = tmp.name
        cv2.imwrite(tmp_path, img)
    
    try:
        detections = yolo.detect(tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except:
            pass
    
    if not detections:
        print(f"   ⚠️  Nessuna targa rilevata")
        continue
    
    print(f"   ✅ {len(detections)} targa/e rilevata/e")
    
    # Process each detection
    for det_idx, det in enumerate(detections):
        crop_original = det['crop'].copy()
        
        # Salva crop originale
        base_name = Path(img_name).stem
        crop_orig_path = os.path.join(OUTPUT_DEBUG, f"{base_name}_plate{det_idx+1}_00_original.jpg")
        cv2.imwrite(crop_orig_path, crop_original)
        
        # Ottieni immagini intermedie di preprocessing
        debug_imgs = crnn.preprocess_debug_images(crop_original)
        
        # Salva tutte le fasi di preprocessing
        for step_name, step_img in debug_imgs.items():
            if step_img is not None and step_img.size > 0:
                # Converti in uint8 se necessario
                if step_img.dtype != np.uint8:
                    if step_img.max() <= 1.0:
                        step_img = (step_img * 255).astype(np.uint8)
                    else:
                        step_img = step_img.astype(np.uint8)
                
                # Converti grayscale in BGR per visualizzazione
                if len(step_img.shape) == 2:
                    step_img = cv2.cvtColor(step_img, cv2.COLOR_GRAY2BGR)
                
                step_path = os.path.join(OUTPUT_DEBUG, f"{base_name}_plate{det_idx+1}_{step_name}.jpg")
                cv2.imwrite(step_path, step_img)
        
        # OCR finale
        text, conf = crnn.predict_with_logp(crop_original)
        print(f"      Targa {det_idx+1}: '{text}' (conf: {conf:.3f})")
        
        # Salva anche annotazione con OCR
        crop_annotated = crop_original.copy()
        h, w = crop_annotated.shape[:2]
        
        # Testo OCR
        font_scale = max(0.8, min(2.0, w / 200.0))
        thickness = max(1, int(font_scale * 1.5))
        label = f"{text} {conf:.2f}"
        (w_txt, h_txt), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        
        # Background per testo
        cv2.rectangle(crop_annotated, (5, 5), (5 + w_txt + 10, 5 + h_txt + 10), (0, 255, 0), -1)
        cv2.putText(crop_annotated, label, (10, 5 + h_txt), cv2.FONT_HERSHEY_SIMPLEX, 
                   font_scale, (0, 0, 0), thickness)
        
        annot_path = os.path.join(OUTPUT_DEBUG, f"{base_name}_plate{det_idx+1}_99_final_annotated.jpg")
        cv2.imwrite(annot_path, crop_annotated)
    
    print()

print("=" * 70)
print(f"✅ Debug completato!")
print(f"📁 Immagini salvate in: {OUTPUT_DEBUG}")
print("=" * 70)
print()
print("Controlla le immagini per vedere:")
print("  00_original.jpg - Crop originale YOLO")
print("  01_recentered.jpg - Dopo ri-centraggio (se applicato)")
print("  02_upscaled.jpg - Dopo upscaling")
print("  03_refined.jpg - Dopo raffinamento")
print("  ... altre fasi di preprocessing ...")
print("  99_final_annotated.jpg - Risultato finale con OCR")
