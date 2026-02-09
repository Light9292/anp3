#!/usr/bin/env python3
"""
Example: Uso programmatico API ANPR

Questo script mostra come usare le componenti del sistema
senza menu interattivo.
"""
from pathlib import Path
from modules.yolo_detector import YOLOPlateDetector
from modules.crnn_trainer import train_crnn_from_crops
from modules.inference import run_inference
from modules.utils import ANPRConfig


def example_1_generate_dataset():
    """
    Esempio 1: Generazione dataset OCR da immagini.
    
    Prerequisiti:
    - Modello YOLO (es. best.pt)
    - Cartella immagini con nome file = targa (es. AB123CD.jpg)
    """
    print("\n" + "="*60)
    print("ESEMPIO 1: Generazione Dataset OCR")
    print("="*60 + "\n")
    
    # Parametri
    yolo_model_path = "path/to/yolo/best.pt"  # <-- MODIFICA QUI
    images_directory = "path/to/images"        # <-- MODIFICA QUI
    output_directory = str(ANPRConfig.CROPS_DIR)
    validate_italian = True  # Valida pattern AA111BB
    
    # Check esistenza
    if not Path(yolo_model_path).exists():
        print(f"⚠️  Modello YOLO non trovato: {yolo_model_path}")
        print("Modifica yolo_model_path in questo script")
        return
    
    if not Path(images_directory).exists():
        print(f"⚠️  Directory immagini non trovata: {images_directory}")
        print("Modifica images_directory in questo script")
        return
    
    # Inizializza detector
    detector = YOLOPlateDetector(yolo_model_path)
    
    # Trova immagini
    from modules.utils import get_image_files
    image_files = get_image_files(images_directory)
    
    if not image_files:
        print(f"❌ Nessuna immagine trovata in {images_directory}")
        return
    
    print(f"Trovate {len(image_files)} immagini")
    
    # Processa batch
    processed, crops_saved = detector.batch_process_for_dataset(
        image_files,
        output_directory,
        validate_plate=validate_italian
    )
    
    print(f"\n✅ Dataset generato: {crops_saved} crop in {output_directory}")


def example_2_train_crnn():
    """
    Esempio 2: Training CRNN su dataset crop.
    
    Prerequisiti:
    - Dataset crop generato (Esempio 1)
    - GPU CUDA disponibile
    """
    print("\n" + "="*60)
    print("ESEMPIO 2: Training CRNN")
    print("="*60 + "\n")
    
    # Parametri training
    crops_directory = str(ANPRConfig.CROPS_DIR)
    batch_size = 32
    epochs = 50
    learning_rate = 0.001
    
    # Check dataset
    if not Path(crops_directory).exists():
        print(f"❌ Directory crop non trovata: {crops_directory}")
        print("Esegui prima example_1_generate_dataset()")
        return
    
    crop_files = list(Path(crops_directory).glob("*__p*.jpg"))
    crop_files += list(Path(crops_directory).glob("*_p*.jpg"))
    crop_files += list(Path(crops_directory).glob("PLATE__*.jpg"))
    crop_files += list(Path(crops_directory).glob("PLATE_*.jpg"))
    
    if not crop_files:
        print(f"❌ Nessun crop trovato in {crops_directory}")
        print("Esegui prima example_1_generate_dataset()")
        return
    
    print(f"Dataset: {len(crop_files)} samples")
    
    # Training
    try:
        train_crnn_from_crops(
            crops_dir=crops_directory,
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=learning_rate
        )
        
        print(f"\n✅ Training completato")
        print(f"Best weights: {ANPRConfig.CRNN_BEST_WEIGHTS}")
        print(f"Last weights: {ANPRConfig.CRNN_LAST_WEIGHTS}")
        
    except RuntimeError as e:
        print(f"\n❌ Errore training: {e}")
        print("Verifica disponibilità GPU CUDA")


def example_3_inference():
    """
    Esempio 3: Inferenza YOLO + CRNN su nuove immagini.
    
    Prerequisiti:
    - Modello YOLO (es. best.pt)
    - CRNN weights (best.pt o last.pt)
    - Immagini di test
    """
    print("\n" + "="*60)
    print("ESEMPIO 3: Inferenza Completa")
    print("="*60 + "\n")
    
    # Parametri
    yolo_model_path = "path/to/yolo/best.pt"     # <-- MODIFICA QUI
    test_images = [                               # <-- MODIFICA QUI
        "path/to/test/image1.jpg",
        "path/to/test/image2.jpg",
    ]
    output_directory = str(ANPRConfig.RESULTS_DIR)
    
    # Check modello YOLO
    if not Path(yolo_model_path).exists():
        print(f"⚠️  Modello YOLO non trovato: {yolo_model_path}")
        print("Modifica yolo_model_path in questo script")
        return
    
    # Check CRNN weights
    if not ANPRConfig.CRNN_BEST_WEIGHTS.exists() and not ANPRConfig.CRNN_LAST_WEIGHTS.exists():
        print(f"❌ CRNN weights non trovati")
        print(f"Attesi: {ANPRConfig.CRNN_BEST_WEIGHTS}")
        print(f"     o: {ANPRConfig.CRNN_LAST_WEIGHTS}")
        print("Esegui prima example_2_train_crnn()")
        return
    
    # Check immagini test
    existing_images = [img for img in test_images if Path(img).exists()]
    
    if not existing_images:
        print(f"⚠️  Nessuna immagine test trovata")
        print("Modifica test_images in questo script")
        return
    
    print(f"Immagini test: {len(existing_images)}")
    
    # Run inferenza
    try:
        results = run_inference(
            yolo_model_path=yolo_model_path,
            image_paths=existing_images,
            output_dir=output_directory
        )
        
        print(f"\n✅ Inferenza completata")
        print(f"Risultati salvati in: {output_directory}")
        
        # Stampa risultati
        print("\n📊 Risultati:")
        for img_name, data in results.items():
            print(f"\n{img_name}:")
            for plate in data['plates']:
                print(f"  - {plate['text']} (conf={plate['confidence']:.2f})")
        
    except Exception as e:
        import sys
        import traceback

        print(f"\n❌ Errore inferenza: {e}")
        try:
            import numpy as _np

            print(f"   Python: {sys.executable}")
            print(f"   NumPy:  {_np.__version__} ({_np.__file__})")
        except Exception:
            print(f"   Python: {sys.executable}")
        print("\n--- Traceback ---")
        traceback.print_exc()


def example_4_single_image_inference():
    """
    Esempio 4: Inferenza su singola immagine con API diretta.
    """
    print("\n" + "="*60)
    print("ESEMPIO 4: Inferenza Singola Immagine (API diretta)")
    print("="*60 + "\n")
    
    from modules.inference import ANPRPipeline
    
    # Parametri
    yolo_model_path = "path/to/yolo/best.pt"  # <-- MODIFICA QUI
    test_image = "path/to/test/image.jpg"      # <-- MODIFICA QUI
    
    # Check
    if not Path(yolo_model_path).exists() or not Path(test_image).exists():
        print("⚠️  Modifica i path in questo script")
        return
    
    # Inizializza pipeline
    pipeline = ANPRPipeline(yolo_model_path)
    
    # Processa singola immagine
    result = pipeline.process_image(test_image)
    
    # Risultati
    print(f"\nImmagine: {result['image_path']}")
    print(f"Targhe trovate: {len(result['plates'])}")
    
    for i, plate in enumerate(result['plates'], 1):
        print(f"\nTarga {i}:")
        print(f"  Testo:      {plate['text']}")
        print(f"  Confidence: {plate['confidence']:.2f}")
        print(f"  Bbox:       {plate['bbox']}")


if __name__ == "__main__":
    """
    Decommentare l'esempio che vuoi eseguire.
    
    WORKFLOW COMPLETO:
    1. example_1_generate_dataset()  # Genera dataset OCR
    2. example_2_train_crnn()        # Training CRNN
    3. example_3_inference()         # Inferenza completa
    
    o direttamente:
    4. example_4_single_image_inference()  # API diretta
    """
    
    print("\n🧪 ANPR System - API Usage Examples\n")
    print("⚠️  Modifica i path negli esempi prima di eseguire!\n")
    
    # Decommentare l'esempio desiderato:
    
    # example_1_generate_dataset()
    # example_2_train_crnn()
    # example_3_inference()
    # example_4_single_image_inference()
    
    print("\n💡 Decommentare l'esempio desiderato in __main__\n")
