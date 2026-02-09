"""
Test rapido sulle peggiori immagini per verificare miglioramenti
"""
import os
import pandas as pd
import cv2
from modules.inference import CRNNInference
from modules.yolo_detector import YOLOPlateDetector
import tempfile

# Percorsi
RESULTS_CSV = r"C:\Users\scugl\Desktop\anpr_system (1)\risultati\results.csv"
TEST_FOLDER = r"C:\Users\scugl\Desktop\Nuova cartella"
YOLO_MODEL = r"C:\Users\scugl\Desktop\license_plate_detector.pt"
CRNN_WEIGHTS = r"C:\Users\scugl\Desktop\anpr_system (1)\anpr_system\outputs\crnn_weights\best.pt"

print("=" * 70)
print("🔬 TEST MIGLIORAMENTI SU PEGGIORI LETTURE")
print("=" * 70)
print()

# Carica CSV e trova le 10 peggiori
df = pd.read_csv(RESULTS_CSV)
df['confidence_ocr'] = df['confidence_ocr'].astype(float)
worst_10 = df.sort_values('confidence_ocr').head(10)

print(f"📋 Testing su 10 peggiori letture precedenti:")
for idx, row in worst_10.iterrows():
    print(f"  - {row['file']:50s} OCR: {row['text']:10s} (conf: {row['confidence_ocr']:.2f})")
print()

# Carica modelli
print("🔧 Caricamento YOLO...")
yolo = YOLOPlateDetector(YOLO_MODEL, bbox_padding=0.40)  # Padding aumentato
print("✅ YOLO caricato (padding 0.40)")

print("🔧 Caricamento CRNN con nuovi miglioramenti...")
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
    rectify_perspective=True,
    pre_upscale=True
)
print("✅ CRNN caricato (auto-recenter + perspective rectification attivi)")
print()

# Testa ciascuna immagine
print("=" * 70)
print("🧪 CONFRONTO PRIMA/DOPO")
print("=" * 70)
print()

for idx, row in worst_10.iterrows():
    img_name = row['file']
    img_path = os.path.join(TEST_FOLDER, img_name)
    
    if not os.path.exists(img_path):
        print(f"⚠️  {img_name} - File non trovato")
        continue
    
    print(f"📸 {img_name}")
    print(f"   PRIMA: '{row['text']}' (conf: {row['confidence_ocr']:.3f})")
    
    # Leggi immagine
    img = cv2.imread(img_path)
    if img is None:
        print(f"   ⚠️  Impossibile leggere immagine")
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
    
    # Prendi la prima detection (quella con conf maggiore)
    det = detections[0]
    crop = det['crop']
    
    # OCR con nuove impostazioni
    text_new, conf_new = crnn.predict_with_logp(crop)
    
    # Confronto
    improved = conf_new > row['confidence_ocr']
    symbol = "✅" if improved else "⚠️ "
    delta = conf_new - row['confidence_ocr']
    
    print(f"   DOPO:  '{text_new}' (conf: {conf_new:.3f}) {symbol} Δ{delta:+.3f}")
    
    if text_new != row['text']:
        print(f"   🔄 LETTURA CAMBIATA!")
    
    print()

print("=" * 70)
print("✅ Test completato!")
print("=" * 70)
