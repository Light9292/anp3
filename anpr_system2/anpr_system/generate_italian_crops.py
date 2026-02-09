"""
Genera crop sintetici di targhe italiane nel formato AA123BB
e li salva in outputs/crops_extracted
"""
import cv2
import numpy as np
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import random
import string


def generate_italian_plate_crop(text: str, width=200, height=60):
    """
    Genera crop immagine targa italiana con testo.
    
    Args:
        text: Testo targa formato italiano (es. "AB123CD")
        width: Larghezza immagine
        height: Altezza immagine
        
    Returns:
        numpy array (BGR)
    """
    # Crea immagine bianca (fondo targa europea)
    img = Image.new('RGB', (width, height), color='white')
    draw = ImageDraw.Draw(img)
    
    # Usa font Arial bold per simulare targa reale
    try:
        font = ImageFont.truetype("C:\\Windows\\Fonts\\arialbd.ttf", 42)
    except:
        try:
            font = ImageFont.truetype("C:\\Windows\\Fonts\\Arial.ttf", 40)
        except:
            font = ImageFont.load_default()
    
    # Calcola posizione centrata
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x = (width - text_width) // 2
    y = (height - text_height) // 2
    
    # Disegna testo nero
    draw.text((x, y), text, fill='black', font=font)
    
    # Aggiungi bordo blu targa europea (opzionale)
    # draw.rectangle([0, 0, width-1, height-1], outline='blue', width=2)
    
    # Converti a numpy BGR
    img_np = np.array(img)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    
    return img_bgr


def generate_random_italian_plate():
    """
    Genera targa italiana random nel formato AA123BB.
    
    Returns:
        str: Targa random (es. "AB123CD")
    """
    # 2 lettere iniziali
    letters1 = random.choices(string.ascii_uppercase, k=2)
    
    # 3 cifre
    digits = random.choices(string.digits, k=3)
    
    # 2 lettere finali
    letters2 = random.choices(string.ascii_uppercase, k=2)
    
    return ''.join(letters1 + digits + letters2)


def generate_crops_dataset(output_dir: str, num_samples: int = 100):
    """
    Genera dataset di crop sintetici con formato italiano.
    
    Args:
        output_dir: Directory output per salvare i crop
        num_samples: Numero di crop da generare
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 70)
    print("🇮🇹 GENERAZIONE CROP TARGHE ITALIANE")
    print("=" * 70)
    print(f"📁 Output: {output_dir}")
    print(f"📊 Numero samples: {num_samples}")
    print(f"📋 Formato: AA123BB (italiano)")
    print()
    
    generated = 0
    plates_set = set()  # Per evitare duplicati
    
    print("🔧 Generazione crop...")
    print()
    
    while generated < num_samples:
        # Genera targa random
        plate_text = generate_random_italian_plate()
        
        # Evita duplicati
        if plate_text in plates_set:
            continue
        
        plates_set.add(plate_text)
        
        # Genera immagine crop
        img = generate_italian_plate_crop(plate_text)
        
        # Salva con nome file = targa
        filename = f"{plate_text}.jpg"
        output_path = os.path.join(output_dir, filename)
        
        cv2.imwrite(output_path, img)
        generated += 1
        
        if generated % 10 == 0:
            print(f"  ✅ Generati {generated}/{num_samples} crop")
    
    print()
    print("=" * 70)
    print(f"✅ COMPLETATO: {generated} crop generati")
    print(f"📁 Salvati in: {output_dir}")
    print("=" * 70)
    print()
    print("💡 UTILIZZO:")
    print("  - I crop sono pronti per il training OCR")
    print("  - Nome file = label della targa (es: AB123CD.jpg)")
    print("  - Formato compatibile con dataset.py del progetto")
    print()


def main():
    # Configurazione
    OUTPUT_DIR = r"C:\Users\scugl\Desktop\anpr_system (1)\anpr_system\outputs\crops_extracted"
    NUM_SAMPLES = 500  # Genera 500 crop sintetici
    
    # Genera dataset
    generate_crops_dataset(
        output_dir=OUTPUT_DIR,
        num_samples=NUM_SAMPLES
    )


if __name__ == "__main__":
    main()
