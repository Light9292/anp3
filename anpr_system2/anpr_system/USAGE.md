# Guida Utilizzo - Sistema ANPR

Guida completa all'utilizzo del sistema ANPR per riconoscimento targhe.

---

## 📋 Indice

1. [Setup Iniziale](#setup-iniziale)
2. [Workflow Completo](#workflow-completo)
3. [Dettagli Operativi](#dettagli-operativi)
4. [Troubleshooting](#troubleshooting)
5. [FAQ](#faq)

---

## Setup Iniziale

### 1. Installazione Dipendenze

```bash
cd anpr_system
pip install -r requirements.txt
```

### 2. Verifica Configurazione

```bash
python quick_test.py
```

**Output atteso:**
```
✅ All modules imported successfully
✅ CUDA available
✅ Project modules OK
✅ Model created successfully
✅ SYSTEM CHECK PASSED
```

### 3. Verifica GPU (per Training)

Il training CRNN **richiede obbligatoriamente GPU CUDA**.

**Check GPU:**
```python
import torch
print(torch.cuda.is_available())  # Deve essere True
print(torch.cuda.get_device_name(0))  # Nome GPU
```

**Se GPU non disponibile:**
1. Installa driver NVIDIA
2. Reinstalla PyTorch con CUDA:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   ```

---

## Workflow Completo

### Fase 1️⃣: Preparazione Dataset

**Cosa serve:**
- Modello YOLO addestrato per detection targhe (`.pt` o `.onnx`)
- Immagini veicoli/scene con targhe visibili
- **Naming convention**: `<TARGA>.jpg` (es. `AB123CD.jpg`)

**Esecuzione:**
```bash
python main.py
# Seleziona: [1] Genera dataset OCR da immagini
```

**Passaggi interattivi:**
1. Seleziona modello YOLO (file picker)
2. Seleziona cartella immagini (folder picker)
3. Scegli se validare pattern targa italiana (y/n)
4. Conferma generazione

**Risultato:**
- Crop targhe salvati in `outputs/crops/`
- Naming: `PLATE__AB123CD__IMG_001.jpg__p01.jpg`
- Pronti per training CRNN

**Esempio struttura:**
```
training_images/
├── AB123CD.jpg      # Immagine veicolo, nome = targa
├── FG456HI.png
└── LM789NO.jpg

↓ Dopo processing ↓

outputs/crops/
├── PLATE__AB123CD__AB123CD.jpg__p01.jpg
├── PLATE__FG456HI__FG456HI.png__p01.jpg
└── PLATE__LM789NO__LM789NO.jpg__p01.jpg
```

---

### Fase 2️⃣: Training CRNN

**Prerequisiti:**
- Dataset crop generato (Fase 1)
- GPU CUDA disponibile
- Minimo 4GB VRAM (consigliato 6GB+)

**Esecuzione:**
```bash
python main.py
# Seleziona: [2] Addestra CRNN
```

**Configurazione Training:**
- **Epochs**: 50-100 (default: 50)
- **Batch Size**: 16-32 (dipende da VRAM)
- **Learning Rate**: 0.001 (default)

**Output Training:**
```
Epoch 1/50
Training:  100%|████| 125/125 [00:45<00:00, 2.75it/s, loss=3.45]
Validation: 100%|████| 32/32 [00:08<00:00, 3.84it/s, loss=2.89]

📊 Epoch 1 Results:
   Train Loss: 3.4521
   Val Loss:   2.8934
   LR:         0.001000
   VRAM Peak:  3.24 GB
   ✅ Nuovo best model!
```

**Risultato:**
- `outputs/crnn_weights/best.pt` → Migliore val loss
- `outputs/crnn_weights/last.pt` → Ultimo epoch

**Monitoring Training:**
- Loss train/val stampata ogni epoch
- Best model salvato automaticamente
- Learning rate reduction su plateau

---

### Fase 3️⃣: Inferenza Completa

**Prerequisiti:**
- Modello YOLO
- CRNN weights addestrati (best.pt)
- Immagini di test

**Esecuzione:**
```bash
python main.py
# Seleziona: [3] Inferenza completa
```

**Passaggi interattivi:**
1. Seleziona modello YOLO
2. Seleziona immagini test (selezione multipla)
3. Conferma inferenza

**Sistema usa automaticamente:**
- `outputs/crnn_weights/best.pt` (se esiste)
- Altrimenti `last.pt`

**Output:**
```
outputs/results/
├── annotated_image1.jpg    # Immagine con bbox + testo
├── annotated_image2.jpg
├── results.json            # Report dettagliato
└── results.csv             # Tabella risultati
```

**Formato JSON:**
```json
{
  "image1.jpg": {
    "plates": [
      {
        "text": "AB123CD",
        "confidence": 0.95,
        "bbox": [120, 200, 380, 280]
      }
    ]
  }
}
```

**Formato CSV:**
```csv
image,plate_text,confidence,x1,y1,x2,y2
image1.jpg,AB123CD,0.95,120,200,380,280
image2.jpg,FG456HI,0.89,150,210,400,290
```

---

## Dettagli Operativi

### Naming Convention Crop

**Pattern obbligatorio:**
```
PLATE__<LABEL>__<original_filename>__p<idx>.jpg
```

**Esempio:**
```
PLATE__AB567CV__IMG_1234.jpg__p01.jpg
      ^^^^^^^^ 
      Label estratta per training (uppercase, solo A-Z0-9)
```

**Parsing label:**
1. Split su `__`
2. Token 1 = "PLATE" (marker)
3. Token 2 = Label targa
4. Token 3 = Filename originale
5. Token 4 = Indice (`p01`, `p02`, ...)

### Validazione Targhe Italiane

**Pattern:** `^[A-Z]{2}[0-9]{3}[A-Z]{2}$`

**Valide:**
- `AB123CD`
- `FG456HI`
- `LM789NO`

**Invalide:**
- `A1234BC` (lunghezza)
- `AB12CDE` (formato)
- `ab123cd` (lowercase)

**Configurabile in:**
- `modules/utils.py` → `ITALIAN_PLATE_PATTERN`

### Architettura CRNN

```
Input: [batch, 1, 32, 128]
↓
CNN Feature Extractor:
  - Conv layers (64→128→256→512)
  - BatchNorm + ReLU
  - MaxPool strategici
↓
Output CNN: [batch, 512, 1, 32]
↓
RNN (Bidirectional LSTM):
  - 2 layers
  - Hidden: 256
↓
Output RNN: [32, batch, 512]
↓
Linear (CTC):
  - Output: [32, batch, 37] (26 lettere + 10 numeri + blank)
↓
CTC Loss
```

**Parametri totali:** ~3.5M (trainable)

### CTC Loss

**Vantaggi:**
- Non richiede allineamento caratteri
- Gestisce lunghezze variabili
- Robustezza a spacing irregolare

**Durante training:**
- Input lengths: 32 (seq length da CNN)
- Target lengths: variabili (lunghezza targa)
- Blank token: index 36

---

## Troubleshooting

### ❌ GPU CUDA non disponibile

**Errore:**
```
RuntimeError: GPU CUDA non disponibile
```

**Soluzioni:**
1. Verifica driver NVIDIA:
   ```bash
   nvidia-smi
   ```

2. Reinstalla PyTorch con CUDA:
   ```bash
   pip uninstall torch torchvision
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   ```

3. Verifica compatibilità GPU:
   - Minimo: NVIDIA GPU con CUDA Compute Capability 3.5+
   - Consigliato: RTX series (Turing/Ampere/Ada)

### ❌ Out of Memory (OOM)

**Errore:**
```
RuntimeError: CUDA out of memory
```

**Soluzioni:**
1. Riduci batch size:
   ```python
   # Da 32 a 16 o 8
   batch_size = 16
   ```

2. Libera VRAM cache:
   ```python
   import torch
   torch.cuda.empty_cache()
   ```

3. Monitor VRAM:
   ```bash
   watch -n 1 nvidia-smi
   ```

### ❌ Nessuna targa rilevata

**Possibili cause:**
1. Modello YOLO non addestrato correttamente
2. Confidence threshold troppo alta
3. Immagini bassa qualità

**Soluzioni:**
1. Abbassa threshold YOLO:
   ```python
   detector = YOLOPlateDetector(
       model_path,
       conf_threshold=0.15  # Default: 0.25
   )
   ```

2. Verifica quality immagini

### ❌ OCR errato

**Possibili cause:**
1. CRNN non addestrata abbastanza
2. Dataset troppo piccolo
3. Crop di bassa qualità

**Soluzioni:**
1. Aumenta epochs:
   ```python
   epochs = 100  # Da 50 a 100
   ```

2. Aumenta dataset (min 1000+ samples)

3. Verifica quality crop in `outputs/crops/`

---

## FAQ

### Q: Quante immagini servono per training?

**A:** Minimo 500-1000 crop targhe. Per risultati ottimali: 5000+

### Q: Quanto dura il training?

**A:** Dipende da:
- Dataset size
- GPU
- Epochs

**Esempio:** 2000 samples, RTX 3060, 50 epochs = ~30-40 minuti

### Q: Posso usare CPU per training?

**A:** No, il sistema richiede GPU CUDA per training CRNN. Per inferenza è possibile CPU ma molto più lento.

### Q: Supporta targhe non italiane?

**A:** Sì, basta:
1. Disabilitare validazione pattern
2. Modificare `CHARSET` in `ANPRConfig` se servono altri caratteri

### Q: Come miglioro accuracy OCR?

**A:**
1. Più dati training
2. Crop di qualità (YOLO ben addestrato)
3. Data augmentation (già abilitata)
4. Aumentare epochs
5. Tuning hyperparameters (LR, batch size)

### Q: Posso usare ONNX per CRNN?

**A:** CRNN è solo PyTorch (`.pt`). YOLO supporta `.pt` e `.onnx`.

### Q: Come esporto modello per production?

**A:**
```python
# CRNN già salvato in .pt
# Per deploy, usa best.pt con:
from modules.inference import CRNNInference

crnn = CRNNInference("outputs/crnn_weights/best.pt")
text = crnn.predict(crop_image)
```

---

## Contatti & Supporto

Per bug report, feature request o domande:
- GitHub Issues (se progetto pubblico)
- Email supporto

**Documentazione aggiuntiva:**
- `README.md` → Overview sistema
- `example_api_usage.py` → Esempi API programmatica
- `quick_test.py` → Verifica setup

---

**Ultimo aggiornamento:** Gennaio 2026  
**Versione:** 1.0.0
