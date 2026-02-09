"""
Croppa batch tutte le immagini in una cartella con YOLO
"""
import os
import sys
from pathlib import Path
from modules.yolo_detector import YOLOPlateDetector
import cv2

# Configurazione
INPUT_DIR = r"C:\Users\scugl\Desktop\Lavoro\Nuova cartella\nome_7_caratteri"
OUTPUT_DIR = r"C:\Users\scugl\Desktop\anpr_system (1)\anpr_system\outputs\crops_extracted"
YOLO_MODEL = r"C:\Users\scugl\Desktop\license_plate_detector.pt"

def main():
    print("=" * 70)
    print("📦 BATCH CROPPING TARGHE CON YOLO")
    print("=" * 70)
    print(f"📁 Input: {INPUT_DIR}")
    print(f"📁 Output: {OUTPUT_DIR}")
    print()
    
    # Crea output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Trova tutte le immagini
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    image_files = []
    for f in os.listdir(INPUT_DIR):
        ext = os.path.splitext(f)[1].lower()
        if ext in image_extensions:
            image_files.append(os.path.join(INPUT_DIR, f))
    
    print(f"✅ Trovate {len(image_files)} immagini")
    print()
    
    if not image_files:
        print("❌ Nessuna immagine trovata")
        return
    
    # Carica YOLO
    print("🔧 Caricamento YOLO...")
    yolo = YOLOPlateDetector(YOLO_MODEL, bbox_padding=0.40)
    print()
    
    # Processa immagini
    total_crops = 0
    
    for idx, img_path in enumerate(image_files, 1):
        img_name = os.path.basename(img_path)
        print(f"[{idx}/{len(image_files)}] 📸 {img_name}", end="")
        
        # Rileva SOLO la targa migliore (area maggiore)
        detection = yolo.detect_best(img_path)
        
        if detection is None:
            print(" ⚠️  Nessuna targa")
            continue
        
        print(" ✅ Targa rilevata")
        
        # Salva crop
        crop = detection['crop']
        
        # Estrai label dal nome file (es: AB123CD.png -> AB123CD)
        label = os.path.splitext(img_name)[0].upper()
        
        # Nome output: LABEL.jpg
        output_name = f"{label}.jpg"
        output_path = os.path.join(OUTPUT_DIR, output_name)
        
        cv2.imwrite(output_path, crop)
        total_crops += 1
    
    print()
    print("=" * 70)
    print(f"✅ COMPLETATO: {total_crops} crop estratti")
    print(f"📁 Salvati in: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
