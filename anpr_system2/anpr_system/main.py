#!/usr/bin/env python3
"""
Sistema ANPR - Automatic Number-Plate Recognition
Entry point principale con menu interattivo
"""
import sys
import os
import cv2
from pathlib import Path

# Force UTF-8 output on Windows consoles that default to cp1252.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# Aggiungi modules al path
sys.path.insert(0, str(Path(__file__).parent))

from modules.utils import (
    select_file,
    select_files,
    select_folder,
    get_image_files,
    ANPRConfig
)

# Import pesanti (torch/ultralytics) vengono caricati lazy dentro i workflow,
# per evitare overhead e problemi con multiprocessing su Windows.


def print_banner():
    """Stampa banner applicazione."""
    print("\n" + "="*70)
    print("  🚗  SISTEMA ANPR - Automatic Number-Plate Recognition  🚗")
    print("="*70)
    print("  Pipeline: YOLO Detection → CRNN OCR")
    print("  GPU-Accelerated Training | Local Inference")
    print("="*70 + "\n")


def print_menu():
    """Stampa menu principale."""
    print("\n📋 MENU PRINCIPALE\n")
    print("  [1] 📦 Genera dataset OCR da immagini")
    print("      → Usa YOLO per croppare targhe e creare dataset training")
    print()
    print("  [2] 🎓 Addestra CRNN")
    print("      → Training GPU su crop YOLO → salva best.pt e last.pt")
    print()
    print("  [3] 🔍 Inferenza completa")
    print("      → YOLO + CRNN su nuove immagini → output annotati + report")
    print()
    print("  [4] ℹ️  Info sistema")
    print()
    print("  [0] 🚪 Esci")
    print()


def generate_ocr_dataset():
    """Workflow: Genera dataset OCR da immagini."""
    print("\n" + "="*70)
    print("📦 GENERAZIONE DATASET OCR")
    print("="*70 + "\n")

    print("ℹ️  Questa funzione:")
    print("   1. Seleziona modello YOLO per detection")
    print("   2. Seleziona cartella immagini (nome file = label targa)")
    print("   3. Detecta e croppa targhe")
    print("   4. Salva crop con naming: <LABEL>__p<idx>.jpg")
    print()

    # Seleziona modello YOLO
    print("📂 Seleziona modello YOLO (.pt o .onnx)...")
    yolo_path = select_file(
        title="Seleziona modello YOLO",
        filetypes=[
            ("YOLO models", "*.pt *.onnx"),
            ("All files", "*.*")
        ]
    )

    if not yolo_path:
        print("❌ Selezione annullata")
        return

    print(f"✅ Selezionato: {yolo_path}")

    # Seleziona cartella immagini
    print("\n📂 Seleziona cartella immagini...")
    print("   ⚠️  Il nome file deve contenere la targa (es. AB123CD.jpg o IMG_AB123CD_001.jpg)")

    images_dir = select_folder(title="Seleziona cartella immagini")

    if not images_dir:
        print("❌ Selezione annullata")
        return

    print(f"✅ Selezionato: {images_dir}")

    # Trova immagini
    image_files = get_image_files(images_dir)

    if not image_files:
        print(f"❌ Nessuna immagine trovata in: {images_dir}")
        return

    print(f"✅ Trovate {len(image_files)} immagini")

    # Validazione pattern targa
    print("\n⚙️  Validare pattern targa italiana (AA111BB)? [y/n]: ", end="")
    validate = input().strip().lower() == 'y'

    # Output directory
    output_dir = ANPRConfig.CROPS_DIR
    ANPRConfig.init_directories()

    print(f"\n📁 Directory output: {output_dir}")

    # Conferma
    print("\n⚠️  Procedere con la generazione? [y/n]: ", end="")
    if input().strip().lower() != 'y':
        print("❌ Operazione annullata")
        return

    # Inizializza detector
    from modules.yolo_detector import YOLOPlateDetector
    detector = YOLOPlateDetector(yolo_path)

    # Processa batch
    processed, crops = detector.batch_process_for_dataset(
        image_files,
        str(output_dir),
        validate_plate=validate
    )

    print("\n" + "="*70)
    print("✅ DATASET GENERATO")
    print("="*70)
    print(f"Crop salvati in: {output_dir}")
    print(f"Pronti per training CRNN!")
    print("="*70 + "\n")


def train_crnn():
    """Workflow: Addestra CRNN."""
    print("\n" + "="*70)
    print("🎓 TRAINING CRNN")
    print("="*70 + "\n")

    # Check crop directory
    crops_dir = ANPRConfig.CROPS_DIR

    if not crops_dir.exists():
        print(f"❌ Directory crop non trovata: {crops_dir}")
        print("\nEsegui prima: [1] Genera dataset OCR")
        return

    # Count samples
    crop_files = list(crops_dir.glob("*__p*.jpg"))
    crop_files += list(crops_dir.glob("*_p*.jpg"))
    crop_files += list(crops_dir.glob("PLATE__*.jpg"))
    crop_files += list(crops_dir.glob("PLATE_*.jpg"))
    # Supporta anche formato diretto: AB123CD.jpg e AB123CD_syn001.jpg
    crop_files += list(crops_dir.glob("*.jpg"))

    # Rimuovi duplicati
    crop_files = list(set(crop_files))

    if not crop_files:
        print(f"❌ Nessun crop trovato in: {crops_dir}")
        print("\nEsegui prima: [1] Genera dataset OCR")
        return

    print(f"✅ Trovati {len(crop_files)} crop per training")
    print(f"📁 Dataset: {crops_dir}")

    # Configurazione training
    print("\n⚙️  CONFIGURAZIONE TRAINING\n")

    # Epochs
    print("Numero epochs [default=50]: ", end="")
    epochs_input = input().strip()
    epochs = int(epochs_input) if epochs_input else 50

    # Batch size
    print("Batch size [default=32]: ", end="")
    batch_input = input().strip()
    batch_size = int(batch_input) if batch_input else 32

    # Learning rate
    print("Learning rate [default=0.001]: ", end="")
    lr_input = input().strip()
    learning_rate = float(lr_input) if lr_input else 0.001

    # Augmentation preset
    print("\nPreset augmentation:")
    print("  [1] light  - Augmentation leggera (training veloce)")
    print("  [2] medium - Bilanciata per produzione (CONSIGLIATO)")
    print("  [3] heavy  - Aggressiva per robustezza massima")
    print("Scegli preset [default=2]: ", end="")
    aug_input = input().strip()

    aug_presets = {
        '1': 'light',
        '2': 'medium',
        '3': 'heavy',
        '': 'medium'  # default
    }
    augment_preset = aug_presets.get(aug_input, 'medium')

    # Live plots
    print("\nMostrare grafici live durante il training? [Y/n]: ", end="")
    live_input = input().strip().lower()
    live_plots = (live_input != 'n')

    # Riepilogo
    print(f"\n📋 RIEPILOGO TRAINING:")
    print(f"   Dataset: {crops_dir}")
    print(f"   Samples: {len(crop_files)}")
    print(f"   Epochs: {epochs}")
    print(f"   Batch Size: {batch_size}")
    print(f"   Learning Rate: {learning_rate}")
    print(f"   Augmentation: {augment_preset}")
    print(f"   Live Plots: {live_plots}")
    print(f"   Output: {ANPRConfig.CRNN_WEIGHTS_DIR}")
    print()

    # Opzione: riparti da best.pt se presente (fine-tune / resume)
    resume_from = None
    load_optimizer_state = False
    if ANPRConfig.CRNN_BEST_WEIGHTS.exists():
        print(f"\n🔁 Trovato checkpoint BEST: {ANPRConfig.CRNN_BEST_WEIGHTS}")
        print("Ripartire da best.pt? [y/N]: ", end="")
        if input().strip().lower() == 'y':
            resume_from = str(ANPRConfig.CRNN_BEST_WEIGHTS)
            print("Caricare anche lo stato dell'optimizer (resume puro)? [y/N]: ", end="")
            load_optimizer_state = (input().strip().lower() == 'y')

    # Conferma + check CUDA
    allow_cpu = False
    try:
        import torch

        if not torch.cuda.is_available():
            print("\n⚠️  GPU CUDA non disponibile su questo ambiente.")
            print("   Puoi comunque fare training su CPU (MOLTO lento) per test/debug.")
            print("   Procedere su CPU? [y/N]: ", end="")
            allow_cpu = (input().strip().lower() == 'y')
            if not allow_cpu:
                print("❌ Training annullato")
                return
    except Exception:
        # Se torch non e' importabile qui, lo gestira' il trainer con messaggio chiaro.
        pass

    print("⚠️  Avviare training? [y/n]: ", end="")
    if input().strip().lower() != 'y':
        print("❌ Training annullato")
        return

    # Training
    try:
        from modules.crnn_trainer import train_crnn_from_crops
        train_crnn_from_crops(
            crops_dir=str(crops_dir),
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=learning_rate,
            augment_preset=augment_preset,
            resume_from=resume_from,
            load_optimizer_state=bool(load_optimizer_state),
            live_plots=bool(live_plots),
            allow_cpu=bool(allow_cpu),
        )

        print("\n" + "="*70)
        print("✅ TRAINING COMPLETATO CON SUCCESSO")
        print("="*70)
        print(f"Best weights: {ANPRConfig.CRNN_BEST_WEIGHTS}")
        print(f"Last weights: {ANPRConfig.CRNN_LAST_WEIGHTS}")
        print("\nPronti per inferenza!")
        print("="*70 + "\n")

    except RuntimeError as e:
        print(f"\n❌ ERRORE TRAINING: {e}")
        print("\nVerifica:")
        print("  - GPU CUDA disponibile")
        print("  - Driver NVIDIA aggiornati")
        print("  - PyTorch con CUDA installato")
        print()


def run_full_inference():
    """Workflow: Inferenza completa YOLO + CRNN."""
    print("\n" + "="*70)
    print("🔍 INFERENZA COMPLETA")
    print("="*70 + "\n")

    # Check CRNN weights
    if not ANPRConfig.CRNN_BEST_WEIGHTS.exists() and not ANPRConfig.CRNN_LAST_WEIGHTS.exists():
        print("❌ Weights CRNN non trovati!")
        print(f"   Attesi: {ANPRConfig.CRNN_BEST_WEIGHTS}")
        print(f"        o: {ANPRConfig.CRNN_LAST_WEIGHTS}")
        print("\nEsegui prima: [2] Addestra CRNN")
        return

    print("ℹ️  Questa funzione:")
    print("   1. Seleziona modello YOLO")
    print("   2. Seleziona immagini per test")
    print("   3. Detecta targhe con YOLO")
    print("   4. Legge targhe con CRNN (auto best.pt)")
    print("   5. Salva immagini annotate + JSON + CSV")
    print()

    # Seleziona modello YOLO
    print("📂 Seleziona modello YOLO (.pt o .onnx)...")
    yolo_path = select_file(
        title="Seleziona modello YOLO",
        filetypes=[
            ("YOLO models", "*.pt *.onnx"),
            ("All files", "*.*")
        ]
    )

    if not yolo_path:
        print("❌ Selezione annullata")
        return

    print(f"✅ Selezionato: {yolo_path}")

    # Seleziona immagini
    print("\n📂 Seleziona immagini per test (selezione multipla)...")
    image_paths = select_files(
        title="Seleziona immagini di test",
        filetypes=[
            ("Images", "*.jpg *.jpeg *.png *.bmp"),
            ("All files", "*.*")
        ]
    )

    if not image_paths:
        print("❌ Selezione annullata")
        return

    print(f"\n✅ Selezionate {len(image_paths)} immagini:")
    for i, img_path in enumerate(image_paths, start=1):
        img_name = os.path.basename(img_path)
        print(f"   {i}. {img_name}")

    # Output directory
    output_dir = ANPRConfig.RESULTS_DIR
    ANPRConfig.init_directories()

    print(f"\n📁 Directory output: {output_dir}")

    # Hardcoded options (no prompts)
    bbox_padding = 0.10  # Più stretto per evitare crop troppo larghi
    enhance_contrast = False
    ocr_rectify_perspective = False
    ocr_deskew = False
    ocr_tight_crop = True  # Attivo tight crop per tutte le posizioni
    ocr_pre_upscale = True
    ocr_strip_borders = True  # Attivo strip anche per center/right
    ocr_multi_pass = False
    ocr_rotation_sweep = False
    ocr_beam_width = 1
    ocr_sharpen = False
    constrain_italian = True
    save_debug_crops = True
    enable_tta = False
    tta_variants = 3

    print("\n⚙️  Opzioni inferenza (hardcoded)")
    print(f"   - YOLO bbox padding: {bbox_padding:.2f}")
    print(f"   - OCR: auto-recenter=True rectify={ocr_rectify_perspective} enhance={enhance_contrast}")
    print(f"   - OCR: deskew={ocr_deskew} tight={ocr_tight_crop} strip={ocr_strip_borders}")
    print(f"   - OCR: pre_upscale={ocr_pre_upscale} sharpen={ocr_sharpen}")
    print(f"   - OCR: multi_pass={ocr_multi_pass} rotation_sweep={ocr_rotation_sweep} beam={ocr_beam_width}")
    print(f"   - TTA: enable={enable_tta} variants={tta_variants}")
    print(f"   - Vincolo targa italiana: {constrain_italian} | Debug crops: {save_debug_crops}")
    print("   - Output: SOLO immagini annotate (no JSON/CSV)")

    # Run inferenza
    try:
        from modules.inference import run_inference
        results = run_inference(
            yolo_model_path=yolo_path,
            image_paths=image_paths,
            output_dir=str(output_dir),
            yolo_bbox_padding=bbox_padding,
            crnn_enhance_contrast=enhance_contrast,
            crnn_rectify_perspective=ocr_rectify_perspective,
            crnn_deskew=ocr_deskew,
            crnn_auto_tight_crop=ocr_tight_crop,
            crnn_pre_upscale=ocr_pre_upscale,
            crnn_sharpen=ocr_sharpen,
            crnn_strip_borders=ocr_strip_borders,
            crnn_multi_pass=ocr_multi_pass,
            crnn_rotation_sweep=ocr_rotation_sweep,
            crnn_ctc_beam_width=ocr_beam_width,
            crnn_constrain_italian_plate=constrain_italian,
            save_debug_crops=save_debug_crops,
            enable_tta=enable_tta,
            tta_variants=tta_variants,
            export_annotated_images=True,
            export_json_report=False,
            export_csv_report=False,
        )

        print("\n" + "="*70)
        print("✅ INFERENZA COMPLETATA")
        print("="*70)
        print(f"Risultati salvati in: {output_dir}")
        print("  - Immagini annotate")
        print("="*70 + "\n")

    except Exception as e:
        import traceback

        print(f"\n❌ ERRORE INFERENZA: {e}")
        try:
            import numpy as _np
            print(f"   Python: {sys.executable}")
            print(f"   NumPy:  {_np.__version__} ({_np.__file__})")
        except Exception:
            print(f"   Python: {sys.executable}")
        print("\n--- Traceback ---")
        traceback.print_exc()
        print()


def show_info():
    """Mostra informazioni sistema."""
    print("\n" + "="*70)
    print("ℹ️  INFORMAZIONI SISTEMA")
    print("="*70 + "\n")

    # Directory outputs
    print("📁 DIRECTORY OUTPUT:")
    print(f"   Base:          {ANPRConfig.OUTPUT_DIR}")
    print(f"   Crop OCR:      {ANPRConfig.CROPS_DIR}")
    print(f"   CRNN Weights:  {ANPRConfig.CRNN_WEIGHTS_DIR}")
    print(f"   Risultati:     {ANPRConfig.RESULTS_DIR}")
    print()

    # CRNN Config
    print("⚙️  CONFIGURAZIONE CRNN:")
    print(f"   Charset:       {ANPRConfig.CHARSET}")
    print(f"   Num Classes:   {ANPRConfig.NUM_CLASSES}")
    print(f"   Img Height:    {ANPRConfig.CRNN_IMG_HEIGHT}px")
    print(f"   Img Width:     {ANPRConfig.CRNN_IMG_WIDTH}px")
    print()

    # Weights status
    print("📊 STATO WEIGHTS:")

    best_exists = ANPRConfig.CRNN_BEST_WEIGHTS.exists()
    last_exists = ANPRConfig.CRNN_LAST_WEIGHTS.exists()

    print(f"   Best weights:  {'✅ Presente' if best_exists else '❌ Non trovato'}")
    if best_exists:
        print(f"                  {ANPRConfig.CRNN_BEST_WEIGHTS}")

    print(f"   Last weights:  {'✅ Presente' if last_exists else '❌ Non trovato'}")
    if last_exists:
        print(f"                  {ANPRConfig.CRNN_LAST_WEIGHTS}")
    print()

    # Dataset status
    print("📦 STATO DATASET:")

    if ANPRConfig.CROPS_DIR.exists():
        crop_files = list(ANPRConfig.CROPS_DIR.glob("*__p*.jpg"))
        crop_files += list(ANPRConfig.CROPS_DIR.glob("*_p*.jpg"))
        crop_files += list(ANPRConfig.CROPS_DIR.glob("PLATE__*.jpg"))
        crop_files += list(ANPRConfig.CROPS_DIR.glob("PLATE_*.jpg"))
        print(f"   Crop OCR:      ✅ {len(crop_files)} samples")
        print(f"                  {ANPRConfig.CROPS_DIR}")
    else:
        print(f"   Crop OCR:      ❌ Directory non trovata")
    print()

    # GPU status
    print("🎮 GPU STATUS:")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"   CUDA:          ✅ Disponibile")
            print(f"   Device:        {torch.cuda.get_device_name(0)}")
            print(f"   CUDA Version:  {torch.version.cuda}")
            vram_total = torch.cuda.get_device_properties(0).total_memory / 1e9
            vram_free = torch.cuda.mem_get_info()[0] / 1e9
            print(f"   VRAM Totale:   {vram_total:.2f} GB")
            print(f"   VRAM Libera:   {vram_free:.2f} GB")
        else:
            print(f"   CUDA:          ❌ Non disponibile")
            print(f"                  Training CRNN richiede GPU!")
    except ImportError:
        print(f"   PyTorch:       ❌ Non installato")
    print()

    print("="*70 + "\n")


def main():
    """Main entry point."""
    ANPRConfig.init_directories()

    while True:
        print_banner()
        print_menu()

        choice = input("Seleziona opzione: ").strip()

        if choice == '1':
            generate_ocr_dataset()

        elif choice == '2':
            train_crnn()

        elif choice == '3':
            run_full_inference()

        elif choice == '4':
            show_info()

        elif choice == '0':
            print("\n👋 Arrivederci!\n")
            break

        else:
            print("\n❌ Opzione non valida. Riprova.\n")

        # Pausa
        input("\nPremi INVIO per continuare...")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interruzione utente (Ctrl+C)")
        print("👋 Arrivederci!\n")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ ERRORE CRITICO: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
