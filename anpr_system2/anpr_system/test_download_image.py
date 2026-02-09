"""
Test rapido per l'immagine download.jpg
Usa run_inference per processare l'immagine
"""
import cv2
import os
import sys
from pathlib import Path

# Fix encoding for Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Percorsi
TEST_IMAGE = r"C:\Users\scugl\Desktop\download.jpg"
OUTPUT_DIR = r"C:\Users\scugl\Desktop\anpr_system (1)\risultati\debug_download"
YOLO_MODEL = r"C:\Users\scugl\Desktop\license_plate_detector.pt"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("DEBUG IMMAGINE: download.jpg")
print("=" * 70)
print()

# Verifica esistenza immagine
if not os.path.exists(TEST_IMAGE):
    print(f"Immagine non trovata: {TEST_IMAGE}")
    exit(1)

print(f"Immagine trovata: {TEST_IMAGE}")
print()

# Importa la funzione di inferenza
from modules.inference import run_inference

print("Avvio inferenza con preprocessing completo...")
print()

# Esegui inferenza con tutte le opzioni di preprocessing abilitate
result = run_inference(
    yolo_model_path=YOLO_MODEL,
    image_paths=[TEST_IMAGE],
    output_dir=OUTPUT_DIR,
    yolo_bbox_padding=0.40,
    crnn_enhance_contrast=True,
    crnn_rectify_perspective=True,  # Correzione prospettica
    crnn_deskew=True,  # Raddrizza rotazioni
    crnn_auto_tight_crop=True,  # Rimuove bordi
    crnn_sharpen=True,  # Sharpening
    crnn_constrain_italian_plate=True,  # Validazione formato italiano
    save_debug_crops=True,  # Salva step intermedi
)

print()
print("=" * 70)
print("📋 RISULTATI")
print("=" * 70)

# Leggi i risultati dal JSON
import json
results_json_path = Path(result['results_json'])
with open(results_json_path, 'r', encoding='utf-8') as f:
    results = json.load(f)

# Mostra risultati
for img_name, img_data in results.items():
    print(f"\n📸 {img_name}")
    plates = img_data.get('plates', [])

    if not plates:
        print("   ⚠️  Nessuna targa rilevata")
    else:
        for idx, plate in enumerate(plates, 1):
            text = plate.get('text', '')
            conf = plate.get('confidence', 0)
            bbox = plate.get('bbox', [])

            print(f"\n   Targa {idx}:")
            print(f"   ✅ Testo: '{text}'")
            print(f"   📊 Confidenza: {conf:.3f}")
            print(f"   📍 BBox: {bbox}")

print()
print("=" * 70)
print(f"✅ Debug completato!")
print(f"📁 File salvati in: {OUTPUT_DIR}")
print("=" * 70)
print()
print("📝 File generati:")
print(f"   - results.json: Risultati dettagliati")
print(f"   - results.csv: Tabella risultati")
print(f"   - *_annotated.jpg: Immagine annotata")
print(f"   - debug_crops/*: Step di preprocessing intermedi")
print()
