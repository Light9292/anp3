"""
Crea esempi augmentati specifici per caratteri difficili C/F/K/X/M/H
"""
import cv2
import numpy as np
import os
from pathlib import Path
import albumentations as A
from PIL import Image, ImageDraw, ImageFont

# Caratteri problematici identificati
PROBLEM_CHARS = {
    'C': ['F'],  # C confuso con F
    'F': ['C'],  # F confuso con C
    'K': ['X'],  # K confuso con X
    'X': ['K'],  # X confuso con K
    'M': ['H'],  # M confuso con H
    'H': ['M'],  # H confuso con M
    'A': ['S'],  # A confuso con S
    'S': ['A']   # S confuso con A
}

# Augmentation aggressive per enfatizzare differenze
HARD_AUGMENTATION = A.Compose([
    # Blur per simulare targhe sfocate
    A.OneOf([
        A.MotionBlur(blur_limit=7, p=1.0),
        A.GaussianBlur(blur_limit=(3, 7), p=1.0),
    ], p=0.8),
    
    # Illuminazione estrema
    A.OneOf([
        A.RandomBrightnessContrast(
            brightness_limit=(-0.3, 0.3),
            contrast_limit=(-0.3, 0.3),
            p=1.0
        ),
        A.RandomGamma(gamma_limit=(70, 130), p=1.0),
    ], p=0.9),
    
    # Distorsione prospettiva
    A.Perspective(scale=(0.05, 0.15), p=0.7),
    
    # Rumore
    A.GaussNoise(var_limit=(10, 50), p=0.5),
    
    # Compressione JPEG
    A.ImageCompression(quality_lower=60, quality_upper=90, p=0.6),
    
    # Ombre/occlusioni parziali
    A.CoarseDropout(
        max_holes=2,
        max_height=8,
        max_width=20,
        min_holes=1,
        min_height=4,
        min_width=10,
        fill_value=0,
        p=0.3
    ),
])


def generate_synthetic_plate(text: str, width=200, height=50):
    """
    Genera immagine targa sintetica con testo FORMATO ITALIANO AA123BB.
    
    Args:
        text: Testo targa formato italiano (es. "CK145SA")
        width: Larghezza immagine
        height: Altezza immagine
        
    Returns:
        numpy array (BGR)
    """
    # VALIDAZIONE: solo formato italiano AA123BB
    # Lettere escluse: I, O, Q, U (per evitare confusione con 1, 0)
    # Lettere valide: A, B, C, D, E, F, G, H, J, K, L, M, N, P, R, S, T, V, W, X, Y, Z
    import re
    if not re.match(r'^[ABCDEFGHJKLMNPRSTVWXYZ]{2}[0-9]{3}[ABCDEFGHJKLMNPRSTVWXYZ]{2}$', text):
        raise ValueError(f"Formato non valido: {text}. Richiesto AA123BB")
    
    # Crea immagine bianca
    img = Image.new('RGB', (width, height), color='white')
    draw = ImageDraw.Draw(img)
    
    # Usa font predefinito (non richiede font file)
    # Per font migliori, serve font file .ttf
    from PIL import ImageFont
    try:
        # Prova a usare font del sistema Windows
        font = ImageFont.truetype("C:\\Windows\\Fonts\\Arial.ttf", 36)
    except:
        # Fallback a font default
        font = ImageFont.load_default()
    
    # Calcola posizione centrata
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x = (width - text_width) // 2
    y = (height - text_height) // 2 - 5
    
    # Disegna testo nero
    draw.text((x, y), text, fill='black', font=font)
    
    # Converti a numpy BGR
    img_np = np.array(img)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    
    return img_bgr


def scan_existing_crops_for_problem_chars(crops_dir: str):
    """
    Scansiona crop esistenti e trova quelli con caratteri problematici.
    
    Args:
        crops_dir: Directory con crop esistenti
        
    Returns:
        dict: {char: [list of crop paths]}
    """
    if not os.path.exists(crops_dir):
        print(f"⚠️  Directory crop non trovata: {crops_dir}")
        return {}
    
    found_chars = {char: [] for char in PROBLEM_CHARS.keys()}
    
    for filename in os.listdir(crops_dir):
        if not filename.lower().endswith(('.jpg', '.png')):
            continue
        
        # Estrai label da filename (es: "AB123CD_crop.jpg" -> "AB123CD")
        label = filename.split('_')[0].upper()
        
        # Cerca caratteri problematici
        for char in PROBLEM_CHARS.keys():
            if char in label:
                crop_path = os.path.join(crops_dir, filename)
                found_chars[char].append((crop_path, label))
    
    return found_chars


def create_hard_examples(
    output_dir: str,
    num_synthetic_per_char: int = 50,
    num_augment_per_real: int = 10,
    existing_crops_dir: str = None
):
    """
    Crea esempi augmentati per caratteri difficili.
    
    Args:
        output_dir: Directory output per crop augmentati
        num_synthetic_per_char: Numero targhe sintetiche per carattere
        num_augment_per_real: Numero augmentation per crop reale
        existing_crops_dir: Directory con crop esistenti (opzionale)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 70)
    print("🔧 GENERAZIONE ESEMPI DIFFICILI PER OCR")
    print("=" * 70)
    print(f"📁 Output: {output_dir}")
    print(f"🎯 Caratteri target: {', '.join(PROBLEM_CHARS.keys())}")
    print()
    
    total_generated = 0
    
    # 1. Genera targhe sintetiche per ogni carattere problematico
    print("📝 GENERAZIONE TARGHE SINTETICHE")
    print("-" * 70)
    
    for char in PROBLEM_CHARS.keys():
        print(f"\n🔤 Carattere: {char}")
        
        for i in range(num_synthetic_per_char):
            # Genera targa casuale FORMATO ITALIANO: AA123BB
            import random
            import string
            
            # Inserisci il carattere in posizione casuale (solo lettere: pos 0,1,5,6)
            letter_positions = [0, 1, 5, 6]
            pos = random.choice(letter_positions)
            
            # Genera targa formato italiano AA123BB
            # Lettere escluse: I, O, Q, U (confusione con 1, 0)
            letters = 'ABCDEFGHJKLMNPRSTVWXYZ'  # 22 lettere valide
            digits = '0123456789'
            
            plate_chars = []
            for j in range(7):
                if j == pos:
                    # Inserisci carattere problematico
                    plate_chars.append(char)
                elif j < 2 or j >= 5:
                    # Posizioni lettere (0,1,5,6)
                    plate_chars.append(random.choice(letters))
                else:
                    # Posizioni numeri (2,3,4)
                    plate_chars.append(random.choice(digits))
            
            plate_text = ''.join(plate_chars)
            
            # Genera immagine
            img = generate_synthetic_plate(plate_text)
            
            # Applica augmentation casuale
            if random.random() < 0.8:
                augmented = HARD_AUGMENTATION(image=img)
                img = augmented['image']
            
            # Salva con nome univoco: aggiungi suffisso per evitare collisioni
            filename = f"{plate_text}_syn{i:03d}.jpg"
            output_path = os.path.join(output_dir, filename)
            
            # Verifica che non esista già
            counter = 0
            while os.path.exists(output_path):
                filename = f"{plate_text}_syn{i:03d}_{counter}.jpg"
                output_path = os.path.join(output_dir, filename)
                counter += 1
            
            cv2.imwrite(output_path, img)
            total_generated += 1
        
        print(f"  ✅ Generate {num_synthetic_per_char} targhe sintetiche")
    
    # 2. Augmenta crop reali esistenti (se forniti)
    if existing_crops_dir and os.path.exists(existing_crops_dir):
        print("\n" + "=" * 70)
        print("📸 AUGMENTATION CROP ESISTENTI")
        print("-" * 70)
        
        found_chars = scan_existing_crops_for_problem_chars(existing_crops_dir)
        
        for char, crop_list in found_chars.items():
            if not crop_list:
                print(f"\n🔤 {char}: Nessun crop trovato")
                continue
            
            print(f"\n🔤 {char}: {len(crop_list)} crop trovati")
            
            for crop_path, label in crop_list:
                # Carica crop
                img = cv2.imread(crop_path)
                if img is None:
                    continue
                
                # Genera N versioni augmentate
                for i in range(num_augment_per_real):
                    augmented = HARD_AUGMENTATION(image=img)
                    aug_img = augmented['image']
                    
                    # Salva
                    base_name = os.path.splitext(os.path.basename(crop_path))[0]
                    filename = f"augmented_{char}_{base_name}_v{i:02d}.jpg"
                    output_path = os.path.join(output_dir, filename)
                    cv2.imwrite(output_path, aug_img)
                    total_generated += 1
            
            print(f"  ✅ Generate {len(crop_list) * num_augment_per_real} versioni augmentate")
    
    print("\n" + "=" * 70)
    print(f"✅ COMPLETATO: {total_generated} esempi generati")
    print(f"📁 Salvati in: {output_dir}")
    print("=" * 70)
    print("\n💡 PROSSIMI PASSI:")
    print("  1. Copia questi crop nella cartella training esistente")
    print("  2. Riavvia il training CRNN per includere i nuovi esempi")
    print("  3. Monitora se la confusione C/F/K/X/M/H diminuisce")
    print()


def main():
    # Configurazione
    OUTPUT_DIR = r"C:\Users\scugl\Desktop\anpr_system (1)\anpr_system\outputs\crops_extracted"
    
    # Genera 5000 crop sintetici formato italiano (625 per carattere × 8)
    create_hard_examples(
        output_dir=OUTPUT_DIR,
        num_synthetic_per_char=625,  # 625 × 8 caratteri = 5000 totali
        num_augment_per_real=0,      # Non augmentare crop reali
        existing_crops_dir=None      # Non servono crop esistenti
    )


if __name__ == "__main__":
    main()
