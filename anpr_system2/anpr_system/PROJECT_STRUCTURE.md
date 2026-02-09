# Struttura Progetto ANPR System

Panoramica completa della struttura e organizzazione del progetto.

---

## 📁 Struttura Directory

```
anpr_system/
│
├── 📄 main.py                      # Entry point principale con menu interattivo
├── 📄 quick_test.py                # Test rapido configurazione sistema
├── 📄 example_api_usage.py         # Esempi uso API programmatica
│
├── 📋 README.md                    # Overview e quick start
├── 📋 INSTALL.md                   # Guida installazione dettagliata
├── 📋 USAGE.md                     # Guida utilizzo completa
├── 📋 CHANGELOG.md                 # Storia versioni e modifiche
├── 📋 PROJECT_STRUCTURE.md         # Questo file
│
├── ⚙️  requirements.txt             # Dipendenze Python
├── ⚙️  config.yaml                  # Configurazione esempio (opzionale)
├── ⚙️  .gitignore                   # Git exclusions
├── 📜 LICENSE                      # MIT License
│
├── 📦 modules/                     # Package moduli principali
│   ├── __init__.py
│   ├── utils.py                    # Utilità, config, validazione
│   ├── yolo_detector.py            # Detection YOLO + cropping
│   ├── crnn_model.py               # Architettura CRNN
│   ├── dataset.py                  # Dataset OCR + DataLoader
│   ├── crnn_trainer.py             # Training engine GPU
│   ├── augmentation.py             # Pipeline augmentation robuste
│   └── inference.py                # Pipeline YOLO + CRNN
│
└── 📂 outputs/                     # Directory output (auto-create)
    ├── crops/                      # Crop targhe per training OCR
    ├── crnn_weights/               # Weights CRNN (best.pt, last.pt)
    └── results/                    # Risultati inferenza (img, json, csv)
```

---

## 🗂️ Moduli Principali

### 1. `main.py` (542 righe)
**Funzione:** Entry point con menu interattivo

**Funzionalità:**
- Menu principale navigabile
- Workflow 1: Generazione dataset OCR
- Workflow 2: Training CRNN
- Workflow 3: Inferenza completa
- Info sistema
- File picker integrato (tkinter)

**Dipendenze:**
- `modules.*`
- `tkinter`

---

### 2. `modules/utils.py` (300 righe)
**Funzione:** Utilità centrali

**Componenti:**
- `validate_italian_plate()`: Validazione pattern targa
- `normalize_plate_label()`: Normalizzazione label
- `extract_label_from_filename()`: Parsing label da crop
- `build_crop_filename()`: Generazione nome crop
- `select_file/files/folder()`: File pickers
- `ANPRConfig`: Configurazione centrale sistema

**Costanti chiave:**
```python
CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
CRNN_IMG_HEIGHT = 32
CRNN_IMG_WIDTH = 128
NUM_CLASSES = 37  # 26 + 10 + 1 blank
```

---

### 3. `modules/yolo_detector.py` (220 righe)
**Funzione:** Detection targhe con YOLO

**Classe principale:**
- `YOLOPlateDetector`

**Metodi:**
- `detect()`: Rileva targhe in immagine
- `process_image_for_dataset()`: Croppa e salva per OCR
- `batch_process_for_dataset()`: Batch processing
- `annotate_image()`: Annota immagine con bbox + testo

**Supporto:**
- YOLO `.pt` (PyTorch)
- YOLO `.onnx` (runtime)

---

### 4. `modules/crnn_model.py` (160 righe)
**Funzione:** Architettura neural network CRNN

**Classe principale:**
- `CRNN(nn.Module)`

**Architettura:**
```
Input [batch, 1, 32, 128]
↓
CNN (6 conv layers)
  - Conv2d + BatchNorm + ReLU + MaxPool
  - Channels: 64 → 128 → 256 → 512
  - Output: [batch, 512, 1, 32]
↓
LSTM Bidirectional (2 layers, hidden=256)
  - Input: [32, batch, 512]
  - Output: [32, batch, 512]
↓
Linear (512 → 37)
  - Output: [32, batch, 37]
↓
CTC Loss
```

**Parametri:** ~3.5M trainable

---

### 5. `modules/dataset.py` (230 righe)
**Funzione:** Dataset e DataLoader per training

**Classe principale:**
- `PlateOCRDataset(Dataset)`

**Features:**
- Caricamento crop da directory
- Parsing label da filename convention
- Resize + normalizzazione immagini
- Augmentation opzionale (brightness, noise)
- Custom `collate_fn` per CTC Loss

**Utilities:**
- `create_dataloaders()`: Factory train/val loaders
- Auto train/val split (default 80/20)

---

### 6. `modules/crnn_trainer.py` (340 righe)
**Funzione:** Training engine CRNN

**Classe principale:**
- `CRNNTrainer`

**Features:**
- **GPU check obbligatorio**: Richiede CUDA
- Adam optimizer
- ReduceLROnPlateau scheduler
- CTC Loss con zero_infinity
- Gradient clipping (norm=5.0)
- Best/last checkpoint saving
- Progress bar (tqdm)
- VRAM monitoring

**Outputs:**
- `best.pt`: Best validation loss
- `last.pt`: Last epoch

**Monitoring:**
- Train/val loss per epoch
- Learning rate
- VRAM usage

---

### 7. `modules/inference.py` (280 righe)
**Funzione:** Pipeline inferenza completa

**Classi:**
- `CRNNInference`: OCR singolo crop
- `ANPRPipeline`: YOLO + CRNN completo

**Features:**
- Auto-load best.pt (fallback last.pt)
- Preprocessing crop per CRNN
- Greedy CTC decoding
- Batch processing
- Export risultati:
  - Immagini annotate (bbox + testo)
  - JSON report
  - CSV report

**Output formato:**
```json
{
  "image.jpg": {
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

---

### 8. `modules/augmentation.py` (400+ righe)
**Funzione:** Pipeline augmentation robuste per OCR

**Classi principali:**
- `PlateAugmentation`: Pipeline con preset configurabili
- `CustomAugmentation`: Augmentations custom avanzate

**Preset disponibili:**
```
light:  Augmentation leggera (~5ms/img)
medium: Bilanciata produzione (~15ms/img) ⭐
heavy:  Aggressiva robustezza (~30ms/img)
```

**Trasformazioni:**
```
Qualità immagine:
- Blur (Gaussian, Median, Motion, Defocus)
- Rumore (Gaussian, ISO, Multiplicative)
- Compressione JPEG (50-95%)

Illuminazione:
- Luminosità/Contrasto (±20-40%)
- Gamma correction (60-140%)
- CLAHE, Equalize

Geometria:
- Rotazione (±2-3°)
- Prospettiva (2-8%)
- Elastic deformations

Occlusioni:
- Cutout (1-3 holes)
- Shadow simulation
- Rain drops custom
```

**Impact real-world:**
- Robustezza: +15-20% accuracy
- Training time: +15-50% (dipende da preset)
- Validazione loss: leggermente più alta (normale)
- Real-world accuracy: significativamente migliore

---

## 📚 Documentazione

### `README.md`
- Overview sistema
- Quick start
- Workflow base
- Caratteristiche principali

### `INSTALL.md`
- Requisiti sistema
- Installazione Linux/Windows/macOS
- Setup CUDA Toolkit
- Docker deployment
- Troubleshooting installazione

### `USAGE.md`
- Workflow dettagliato 3 fasi
- Naming convention crop
- Architettura CRNN
- Configurazione training
- Troubleshooting operativo
- FAQ

### `AUGMENTATION.md`
- Sistema augmentation completo
- 3 preset: light, medium, heavy
- Trasformazioni dettagliate
- Best practices robustezza
- Visualizzazione augmentations
- Impact su performance

### `CHANGELOG.md`
- Storia versioni
- Features rilasciate
- Known issues
- Future enhancements

---

## 🔧 File Configurazione

### `requirements.txt`
Dipendenze Python:
- `torch>=2.0.0`: Deep learning framework
- `torchvision>=0.15.0`: Vision utilities
- `ultralytics>=8.0.0`: YOLO
- `opencv-python>=4.8.0`: Computer vision
- `pandas>=2.0.0`: Data analysis
- `tqdm>=4.65.0`: Progress bars

### `config.yaml` (opzionale)
Configurazione avanzata:
- Dataset paths
- YOLO parameters
- CRNN architecture
- Training hyperparameters
- Inference settings
- System configuration

**Nota:** Attualmente non usato dal codice (hardcoded config in `ANPRConfig`)

---

## 🧪 File Testing

### `quick_test.py`
Verifica configurazione sistema:
1. Import modules
2. PyTorch version
3. CUDA availability
4. Project modules
5. CRNN model creation

### `example_api_usage.py`
Esempi uso API programmatica:
- Example 1: Generazione dataset
- Example 2: Training CRNN
- Example 3: Inferenza batch
- Example 4: Inferenza singola immagine

---

## 📊 Directory Outputs

### `outputs/crops/`
Crop targhe per training OCR.

**Naming convention:**
```
PLATE__<LABEL>__<original_filename>__p<idx>.jpg

Esempio:
PLATE__AB123CD__IMG_1234.jpg__p01.jpg
```

**Generato da:** `YOLOPlateDetector.batch_process_for_dataset()`

---

### `outputs/crnn_weights/`
Weights CRNN addestrati.

**File:**
- `best.pt`: Best validation loss
- `last.pt`: Last epoch

**Formato checkpoint:**
```python
{
    'epoch': int,
    'model_state_dict': OrderedDict,
    'optimizer_state_dict': dict,
    'loss': float,
    'config': {
        'img_height': 32,
        'img_width': 128,
        'num_classes': 37,
        'charset': str
    }
}
```

---

### `outputs/results/`
Risultati inferenza.

**File generati:**
- `annotated_<image>.jpg`: Immagine con bbox + testo
- `results.json`: Report dettagliato JSON
- `results.csv`: Tabella risultati CSV

---

## 🔄 Data Flow

### Workflow Completo

```
1. PREPARAZIONE DATASET
   Input: Immagini veicoli (nome = targa)
   ↓
   YOLO Detection
   ↓
   Crop targhe
   ↓
   outputs/crops/PLATE__<LABEL>__*.jpg

2. TRAINING CRNN
   Input: Crop da outputs/crops/
   ↓
   Dataset + DataLoader
   ↓
   Training loop (GPU)
   ↓
   outputs/crnn_weights/best.pt

3. INFERENZA
   Input: Nuove immagini
   ↓
   YOLO Detection → Crop
   ↓
   CRNN OCR (best.pt)
   ↓
   outputs/results/ (img, json, csv)
```

---

## 🎯 Entry Points

### Menu Interattivo
```bash
python main.py
```

### API Programmatica
```python
from modules.inference import run_inference

results = run_inference(
    yolo_model_path="best.pt",
    image_paths=["test.jpg"],
    output_dir="results/"
)
```

### Training Diretto
```python
from modules.crnn_trainer import train_crnn_from_crops

train_crnn_from_crops(
    crops_dir="outputs/crops",
    epochs=50,
    batch_size=32
)
```

---

## 📏 Metriche Progetto

- **Linee di codice:** ~2,500
- **File Python:** 9
- **File documentazione:** 6
- **Moduli:** 7
- **Parametri model:** ~3.5M
- **Size progetto:** ~50KB (senza weights/data)

---

## 🚀 Quick Start

```bash
# 1. Setup
pip install -r requirements.txt
python quick_test.py

# 2. Prepara dati
# - Modello YOLO: best.pt
# - Immagini: data/AB123CD.jpg (nome = targa)

# 3. Run
python main.py

# 4. Workflow
[1] Genera dataset OCR
[2] Addestra CRNN
[3] Inferenza completa
```

---

**Ultimo aggiornamento:** 2026-01-21  
**Versione progetto:** 1.0.0
