#!/usr/bin/env python3
"""
Visualizza esempi di augmentations su crop targhe
Crea griglia comparativa dei 3 preset
"""
import cv2
import numpy as np
from pathlib import Path
import sys
import argparse
import random

# Add modules to path
sys.path.insert(0, str(Path(__file__).parent))

from modules.augmentation import create_augmentation_pipeline
from modules.utils import ANPRConfig


def imread_grayscale_unicode_safe(path: Path) -> np.ndarray | None:
    """Legge un'immagine grayscale anche con path Unicode (Windows-safe)."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None


def create_comparison_grid(
    image: np.ndarray,
    num_samples: int = 5
) -> np.ndarray:
    """
    Crea griglia comparativa augmentations.
    
    Args:
        image: Immagine crop originale
        num_samples: Numero esempi per preset
        
    Returns:
        Griglia comparativa
    """
    presets = ['light', 'medium', 'heavy']
    
    # Lista per raccogliere immagini
    rows = []
    
    # Prima riga: originale
    original_row = [image.copy() for _ in range(num_samples)]
    rows.append(np.hstack(original_row))
    
    # Riga per ogni preset
    for preset in presets:
        aug_pipeline = create_augmentation_pipeline(preset)
        
        preset_samples = []
        for _ in range(num_samples):
            augmented = aug_pipeline(image.copy())
            preset_samples.append(augmented)
        
        rows.append(np.hstack(preset_samples))
    
    # Stack verticale
    grid = np.vstack(rows)
    
    # Aggiungi labels
    labeled_grid = add_labels(grid, num_samples)
    
    return labeled_grid


def add_labels(grid: np.ndarray, num_samples: int) -> np.ndarray:
    """Aggiunge label a griglia."""
    h, w = grid.shape[:2]
    
    # Crea immagine con spazio per labels
    label_height = 30
    output = np.zeros((h + label_height * 4, w), dtype=np.uint8)
    output.fill(255)  # White background
    
    # Copia grid
    output[label_height*4:, :] = grid
    
    # Font
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_thickness = 2
    color = (0, 0, 0)
    
    # Labels
    labels = ['ORIGINAL', 'LIGHT', 'MEDIUM', 'HEAVY']
    
    for i, label in enumerate(labels):
        y = label_height * (i + 1) - 10
        cv2.putText(
            output,
            label,
            (10, y),
            font,
            font_scale,
            color,
            font_thickness
        )
    
    return output


def main():
    """Main function."""
    print("\n🎨 Visualizzazione Augmentations\n")

    parser = argparse.ArgumentParser(description="Visualizza esempi augmentation su crop targhe")
    parser.add_argument("--preset", choices=["all", "light", "medium", "heavy"], default="all")
    parser.add_argument("--samples", type=int, default=5, help="Numero esempi per preset")
    parser.add_argument("--seed", type=int, default=0, help="Seed random (0 = non fissato)")
    parser.add_argument("--crop", type=str, default="", help="Path crop specifico (opzionale)")
    parser.add_argument("--out", type=str, default="", help="File output jpg (opzionale)")
    args = parser.parse_args()

    if args.seed != 0:
        random.seed(args.seed)
        np.random.seed(args.seed)
    
    # Check crop directory
    crops_dir = ANPRConfig.CROPS_DIR
    
    if not crops_dir.exists():
        print(f"❌ Directory crop non trovata: {crops_dir}")
        print("\nEsegui prima: python main.py -> [1] Genera dataset OCR")
        return
    
    # Trova crop
    crop_files = list(crops_dir.glob("*__p*.jpg"))
    crop_files += list(crops_dir.glob("*_p*.jpg"))
    crop_files += list(crops_dir.glob("PLATE__*.jpg"))
    crop_files += list(crops_dir.glob("PLATE_*.jpg"))
    
    if not crop_files:
        print(f"❌ Nessun crop trovato in: {crops_dir}")
        return
    
    print(f"✅ Trovati {len(crop_files)} crop")

    # Selezione crop
    if args.crop:
        chosen = Path(args.crop)
        if not chosen.exists():
            print(f"❌ Crop non trovato: {chosen}")
            return
    else:
        chosen = random.choice(crop_files)

    print(f"\nUsando crop: {chosen.name}")

    # Carica immagine (unicode-safe)
    image = imread_grayscale_unicode_safe(chosen)
    
    if image is None:
        print(f"❌ Impossibile caricare immagine")
        return
    
    print(f"Dimensioni: {image.shape}")
    
    # Crea griglia comparativa
    print("\n📸 Generazione esempi augmentation...")
    print("   - 5 samples per preset")
    print("   - 4 righe: Original, Light, Medium, Heavy")
    
    grid = create_comparison_grid(image, num_samples=int(args.samples))
    
    # Salva
    if args.out:
        output_path = args.out
    else:
        out_dir = Path("outputs") / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(out_dir / "augmentation_comparison.jpg")

    cv2.imwrite(output_path, grid)
    
    print(f"\n✅ Griglia salvata: {output_path}")
    print("\n📊 Interpretazione:")
    print("   - Riga 1: Originale (nessuna aug)")
    print("   - Riga 2: Light preset (leggera)")
    print("   - Riga 3: Medium preset (bilanciata) ⭐")
    print("   - Riga 4: Heavy preset (aggressiva)")
    print("\n💡 Osserva le differenze:")
    print("   - Blur progressivo")
    print("   - Variazioni luminosità/contrasto")
    print("   - Rumore e artefatti")
    print("   - Rotazioni e prospettive sottili")
    print()
    
    # Mostra statistiche
    print("📈 Statistiche augmentation:\n")
    
    for preset in ['light', 'medium', 'heavy']:
        aug_pipeline = create_augmentation_pipeline(preset)
        
        # Genera 100 samples
        samples = []
        for _ in range(100):
            aug = aug_pipeline(image.copy())
            samples.append(aug)
        
        # Calcola stats
        mean_intensity = np.mean([s.mean() for s in samples])
        std_intensity = np.std([s.mean() for s in samples])
        
        print(f"  {preset.upper()}:")
        print(f"    Mean intensity: {mean_intensity:.1f} ± {std_intensity:.1f}")
        print(f"    Variazione: {std_intensity/mean_intensity*100:.1f}%")
        print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interruzione utente")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Errore: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
