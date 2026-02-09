# Augmentation System - Documentazione

Sistema avanzato di augmentation per training CRNN OCR robusto su targhe.

---

## 📋 Overview

Le **augmentations sono cruciali** per ottenere un modello OCR che funziona su targhe reali in condizioni variabili:
- Illuminazione diversa (giorno/notte, sole/ombra)
- Qualità immagine (blur, rumore, compressione)
- Angolazione (prospettiva, rotazione)
- Occlusioni (sporco, riflessi, danni)

Il sistema implementa **3 preset configurabili** + augmentations custom avanzate.

---

## 🎯 Presets Augmentation

### 1. **Light** - Training Veloce
**Quando usarlo:**
- Dataset pulito con poche variazioni
- Immagini ad alta qualità
- Testing rapido architettura
- Fine-tuning su dataset specifico

**Trasformazioni:**
- ✅ Blur leggero (Gaussian/Median)
- ✅ Luminosità/Contrasto (±20%)
- ✅ Rumore Gaussian leggero
- ✅ Gamma correction

**Performance:**
- Tempo augmentation: ~5ms/immagine
- Uso RAM: Basso
- Robustezza: Media

---

### 2. **Medium** - Produzione (CONSIGLIATO) ⭐
**Quando usarlo:**
- Dataset reale con condizioni normali
- Training produzione generale
- Balance tra robustezza e velocità
- **Default consigliato**

**Trasformazioni:**
- ✅ Blur variato (Gaussian/Median/Motion)
- ✅ Luminosità/Contrasto/Gamma aggressive
- ✅ Rumore (Gaussian + ISO noise)
- ✅ Compressione JPEG (70-95%)
- ✅ Rotazione piccola (±2°)
- ✅ Prospettiva lieve (2-5%)
- ✅ Cutout piccolo (occlusioni)

**Performance:**
- Tempo augmentation: ~15ms/immagine
- Uso RAM: Medio
- Robustezza: Alta

**Esempi condizioni simulate:**
```
✓ Foto da smartphone (compressione JPEG)
✓ Telecamere bassa qualità (blur, rumore)
✓ Angolazioni non perfette (rotazione, prospettiva)
✓ Sporco/riflessi parziali (cutout)
✓ Condizioni luce variabile (gamma, contrasto)
```

---

### 3. **Heavy** - Robustezza Massima
**Quando usarlo:**
- Dataset difficile con condizioni estreme
- Necessità robustezza massima
- Deployment in ambienti critici
- Training lungo accettabile

**Trasformazioni:**
- ✅ Blur forte (Gaussian/Median/Motion/Defocus)
- ✅ Luminosità/Contrasto aggressive (±40%)
- ✅ Rumore pesante (Gaussian + ISO + Multiplicative)
- ✅ Compressione JPEG forte (50-95%)
- ✅ Rotazione (±3°)
- ✅ Prospettiva marcata (3-8%)
- ✅ Occlusioni multiple (cutout)
- ✅ Shadow simulation
- ✅ Elastic deformations

**Performance:**
- Tempo augmentation: ~30ms/immagine
- Uso RAM: Alto
- Robustezza: Massima

**Esempi condizioni simulate:**
```
✓ Telecamere molto bassa qualità
✓ Condizioni meteo difficili (pioggia, nebbia)
✓ Angolazioni estreme
✓ Immagini molto compresse
✓ Illuminazione notturna/controluce
✓ Targhe danneggiate/sporche
```

---

## 🔧 Configurazione

### Durante Training

**Menu interattivo:**
```bash
python main.py
# [2] Addestra CRNN

Preset augmentation:
  [1] light  - Augmentation leggera (training veloce)
  [2] medium - Bilanciata per produzione (CONSIGLIATO)
  [3] heavy  - Aggressiva per robustezza massima
Scegli preset [default=2]:
```

**API programmatica:**
```python
from modules.crnn_trainer import train_crnn_from_crops

train_crnn_from_crops(
    crops_dir="outputs/crops",
    batch_size=32,
    epochs=50,
    augment_preset='medium'  # 'light', 'medium', 'heavy'
)
```

---

## 📊 Trasformazioni Dettagliate

### Blur
**Simula:** Motion blur, out-of-focus, qualità camera

**Tipi implementati:**
- **Gaussian Blur**: Sfocatura uniforme
- **Median Blur**: Riduzione rumore mantenendo bordi
- **Motion Blur**: Movimento camera/veicolo
- **Defocus Blur**: Fuori fuoco

**Parametri:**
- Light: kernel 3-5px
- Medium: kernel 3-7px
- Heavy: kernel 3-9px

---

### Luminosità/Contrasto/Gamma
**Simula:** Condizioni illuminazione variabili

**Variazioni:**
- **Brightness**: ±20-40%
- **Contrast**: ±20-40%
- **Gamma**: 60-140% range

**Esempi:**
- Controluce (brightness down, gamma up)
- Sovraesposizione (brightness up)
- Foto notturna (gamma down, contrast up)

---

### Rumore
**Simula:** Qualità sensor camera, ISO alto, interferenze

**Tipi:**
- **Gaussian Noise**: Rumore termico sensor
- **ISO Noise**: Simulazione ISO camera alto
- **Multiplicative Noise**: Rumore moltiplicativo

**Parametri:**
- Light: var 5-15
- Medium: var 10-30
- Heavy: var 15-50

---

### Compressione JPEG
**Simula:** Compressione immagini (smartphone, streaming)

**Qualità:**
- Light: Non applicato
- Medium: 70-95%
- Heavy: 50-95%

**Artefatti simulati:**
- Blocking
- Ringing
- Color banding

---

### Rotazione
**Simula:** Angolazione camera non perfetta

**Range:**
- Medium: ±2°
- Heavy: ±3°

**Importante:** Rotazioni piccole per evitare distorsione caratteri

---

### Prospettiva
**Simula:** Vista non frontale targa

**Scale:**
- Medium: 2-5%
- Heavy: 3-8%

**Effetto:** Distorsione trapezoidale realistica

---

### Cutout/Occlusioni
**Simula:** Sporco, riflessi, danni parziali

**Parametri:**
- Numero hole: 1-3
- Dimensione: 4-12px

**Esempi:**
- Gocce acqua
- Sporco localizzato
- Riflessi luce
- Piccoli danni

---

### Shadow Simulation
**Simula:** Ombre su targa

**Heavy preset only:**
- Numero shadows: 1-2
- Shadow dimension: 3

---

### Elastic Deformations
**Simula:** Deformazioni leggere (targa non perfettamente piatta)

**Heavy preset only:**
- Alpha: 1
- Sigma: 10

---

## 🎨 Custom Augmentations

### Uso avanzato

```python
from modules.augmentation import CustomAugmentation

custom = CustomAugmentation()

# Motion blur specifico
blurred = custom.motion_blur(image, kernel_size=7, angle=45)

# Gocce pioggia
rain = custom.rain_drops(image, num_drops=10, drop_length=15)

# Pixel dropout (dead pixels)
dropout = custom.pixel_dropout(image, dropout_prob=0.02)

# Compressione JPEG pesante
compressed = custom.jpeg_artifacts(image, quality=60)

# Aberrazione cromatica (solo RGB)
aberration = custom.chromatic_aberration(image, shift=3)
```

---

## 📈 Impact su Performance

### Training Time
```
Preset      Aug Time/Img    Total Overhead    Raccomandato
------      ------------    --------------    ------------
None        0ms             0%                No (no robustezza)
Light       ~5ms            +15%              Dataset pulito
Medium      ~15ms           +30%              ✅ Produzione
Heavy       ~30ms           +50%              Casi critici
```

### Accuracy Impact (esempio)
```
Dataset: 2000 samples, 50 epochs

Preset      Train Acc    Val Acc    Real-World Acc
------      ---------    -------    --------------
None        98.5%        96.0%      75.0%  ⚠️
Light       97.8%        95.5%      85.0%
Medium      96.2%        94.8%      92.0%  ✅
Heavy       95.0%        94.2%      94.5%
```

**Osservazione chiave:**
- Accuracy training più bassa con augmentation
- **Accuracy real-world molto più alta** (questo è l'obiettivo!)
- Medium è il miglior balance

---

## 💡 Best Practices

### 1. Start Medium
Usa sempre `medium` come baseline, è ottimizzato per casi reali.

### 2. Light solo per testing
Usa `light` solo per:
- Test rapidi architettura
- Dataset già molto augmentato
- Fine-tuning

### 3. Heavy per robustezza critica
Usa `heavy` quando:
- Deployment in condizioni difficili
- Necessità robustezza massima
- Tempo training non è problema

### 4. Monitora overfitting
Se validation loss >> train loss:
- Aumenta augmentation (medium → heavy)
- Aumenta dataset
- Riduci complessità modello

### 5. Verifica su test real-world
Testa sempre su immagini reali non viste:
```python
# Test su dataset separato "difficile"
python main.py
# [3] Inferenza su immagini reali difficili
```

---

## 🔬 Visualizzazione Augmentations

### Script test augmentation

```python
import cv2
import numpy as np
from modules.augmentation import create_augmentation_pipeline

# Carica immagine crop
image = cv2.imread('outputs/crops/PLATE__AB123CD__img.jpg__p01.jpg', 
                   cv2.IMREAD_GRAYSCALE)

# Crea pipeline
aug = create_augmentation_pipeline(preset='medium')

# Applica 10 volte per vedere variazioni
for i in range(10):
    augmented = aug(image)
    cv2.imwrite(f'aug_sample_{i}.jpg', augmented)
```

---

## 🎯 Quando Modificare Augmentations

### Aumentare robustezza se:
- ❌ Accuracy alta su validation, bassa su real-world
- ❌ Errori su immagini blur/noise
- ❌ Problemi con angolazioni
- ➡️ Soluzione: medium → heavy

### Ridurre augmentation se:
- ❌ Validation loss non scende
- ❌ Training molto lento
- ❌ Dataset già molto variato
- ➡️ Soluzione: heavy → medium o medium → light

### Parametri custom se:
- 🎯 Problema specifico identificato
- 🎯 Necessità simulare condizione particolare
- ➡️ Soluzione: Usa CustomAugmentation

---

## 📚 Riferimenti Tecnici

**Librerie utilizzate:**
- [Albumentations](https://albumentations.ai/) - Pipeline augmentation
- OpenCV - Trasformazioni base
- NumPy - Operazioni array

**Papers consigliati:**
- "A survey on Image Data Augmentation" (Shorten & Khoshgoftaar, 2019)
- "Albumentations: Fast and Flexible Image Augmentations" (Buslaev et al., 2020)

---

## ✅ Checklist Augmentation

Quando configuri training:

- [ ] Dataset > 1000 samples → `medium`
- [ ] Dataset < 1000 samples → `heavy` (più robustezza)
- [ ] Dataset molto pulito → `light` o `medium`
- [ ] Deployment critico → `heavy`
- [ ] Testing veloce → `light`
- [ ] Produzione standard → `medium` ✅

---

**Ultimo aggiornamento:** 2026-01-21  
**Versione sistema:** 1.0.0
