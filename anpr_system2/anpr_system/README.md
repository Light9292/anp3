# Sistema ANPR - Automatic Number-Plate Recognition

Sistema completo per riconoscimento targhe italiane/europee con pipeline YOLO + CRNN.

## Caratteristiche

✅ **Detection YOLO**: Individua e croppa targhe da immagini  
✅ **OCR CRNN**: Legge caratteri con architettura CRNN + CTC Loss  
✅ **Training GPU**: Addestramento CRNN accelerato CUDA  
✅ **Augmentations Robuste**: Pipeline avanzata per robustezza real-world  
✅ **Selezione Manuale**: File picker integrato per modelli e immagini  
✅ **Pipeline Automatica**: YOLO → Crop → Training → Inferenza  
✅ **Export Completo**: Immagini annotate + JSON + CSV  

## Requisiti

- Python 3.10+
- CUDA-capable GPU (per training CRNN)
- Linux/Windows

## Installazione

```bash
# Clona/crea directory progetto
cd anpr_system

# Installa dipendenze
pip install -r requirements.txt
```

## Struttura Progetto

```
anpr_system/
├── main.py                    # Entry point
├── requirements.txt
├── modules/
│   ├── yolo_detector.py      # Detection + cropping
│   ├── crnn_model.py         # Architettura CRNN
│   ├── crnn_trainer.py       # Training GPU
│   ├── dataset.py            # Dataset OCR
│   ├── inference.py          # Pipeline inferenza
│   └── utils.py              # Utilità
└── outputs/
    ├── crops/                # Crop YOLO per training
    ├── crnn_weights/         # best.pt, last.pt
    └── results/              # Risultati inferenza
```

## Workflow

### 1. Preparazione Dataset OCR

```bash
python main.py
# Seleziona: [1] Genera dataset OCR da immagini
# - Seleziona modello YOLO (best.pt/best.onnx)
# - Seleziona cartella immagini (nome file = targa)
# - Sistema croppa targhe e salva come: PLATE__AB123CD__image.jpg__p01.jpg
```

### 2. Training CRNN (GPU)

```bash
python main.py
# Seleziona: [2] Addestra CRNN
# - Configura epochs, batch size, learning rate
# - Training su GPU (richiede CUDA)
# - Salva best.pt e last.pt in outputs/crnn_weights/
```

### 3. Inferenza su Nuove Immagini

```bash
python main.py
# Seleziona: [3] Inferenza completa
# - Seleziona modello YOLO
# - Seleziona immagini di test
# - Sistema usa automaticamente best.pt CRNN
# - Output: immagini annotate + report.json + report.csv
```

## Naming Convention Crop OCR

I crop salvati seguono il pattern:
```
PLATE__<LABEL>__<original_filename>__p<idx>.jpg

Esempio:
PLATE__AB567CV__IMG_1234.jpg__p01.jpg
      ^^^^^^^^  label estratta per training
```

## Validazione Targhe Italiane

Pattern: `^[A-Z]{2}[0-9]{3}[A-Z]{2}$`

Esempi validi:
- AB123CD
- FG456HI

## GPU Requirements

Training CRNN richiede:
- CUDA-capable GPU
- PyTorch con CUDA support
- Minimo 4GB VRAM (consigliato 6GB+)

## Output Inferenza

### Immagini Annotate
- Bounding box targhe
- Testo riconosciuto
- Confidence score

### Report JSON
```json
{
  "image_001.jpg": {
    "plates": [
      {
        "text": "AB123CD",
        "confidence": 0.95,
        "bbox": [x1, y1, x2, y2]
      }
    ]
  }
}
```

### Report CSV
```
image,plate_text,confidence,x1,y1,x2,y2
image_001.jpg,AB123CD,0.95,100,200,300,250
```

## Note

- Ground truth = nome file immagine originale
- CRNN model generato automaticamente (non selezionabile)
- Validazione pattern targa italiana configurabile
- Salvataggio automatico best weights su validation loss minima
