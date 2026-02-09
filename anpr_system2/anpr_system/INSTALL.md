# Installazione Sistema ANPR

Guida completa all'installazione su Linux e Windows.

---

## 📋 Requisiti di Sistema

### Hardware Minimo
- **CPU**: Intel i5 / AMD Ryzen 5 (o superiore)
- **RAM**: 8GB minimo, 16GB consigliato
- **Storage**: 10GB spazio libero
- **GPU**: NVIDIA GPU con CUDA support (per training)
  - Minimo: GTX 1060 (6GB VRAM)
  - Consigliato: RTX 3060+ (12GB+ VRAM)

### Software Richiesto
- **Python**: 3.10 o superiore
- **CUDA Toolkit**: 11.8+ (per GPU training)
- **Driver NVIDIA**: Ultimi driver stabili

---

## 🐧 Installazione Linux (Ubuntu/Debian)

### 1. Installa Python 3.10+

```bash
# Ubuntu 22.04 (ha già Python 3.10)
python3 --version

# Se versione < 3.10, aggiorna:
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
sudo apt install python3.10 python3.10-venv python3.10-dev
```

### 2. Installa CUDA Toolkit (per GPU)

```bash
# Verifica GPU NVIDIA
lspci | grep -i nvidia

# Installa driver NVIDIA (se non presente)
sudo ubuntu-drivers autoinstall

# Installa CUDA Toolkit 11.8
wget https://developer.download.nvidia.com/compute/cuda/11.8.0/local_installers/cuda_11.8.0_520.61.05_linux.run
sudo sh cuda_11.8.0_520.61.05_linux.run

# Aggiungi al PATH
echo 'export PATH=/usr/local/cuda-11.8/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc

# Verifica installazione
nvidia-smi
nvcc --version
```

### 3. Clona/Scarica Progetto

```bash
cd ~
# Se da git:
# git clone https://github.com/user/anpr_system.git

# Oppure scarica ed estrai ZIP
unzip anpr_system.zip
cd anpr_system
```

### 4. Crea Virtual Environment

```bash
python3.10 -m venv venv
source venv/bin/activate
```

### 5. Installa Dipendenze

```bash
# Upgrade pip
pip install --upgrade pip

# Installa PyTorch con CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Installa altre dipendenze
pip install -r requirements.txt
```

### 6. Verifica Installazione

```bash
python quick_test.py
```

**Output atteso:**
```
✅ All modules imported successfully
✅ CUDA available
✅ Device: NVIDIA GeForce RTX 3060
✅ CUDA version: 11.8
✅ VRAM: 12.00 GB
✅ Project modules OK
✅ Model created successfully
✅ SYSTEM CHECK PASSED
```

---

## 🪟 Installazione Windows 10/11

### 1. Installa Python 3.10+

1. Scarica Python da: https://www.python.org/downloads/
2. Durante installazione:
   - ✅ Seleziona "Add Python to PATH"
   - ✅ Installa per tutti gli utenti
3. Verifica:
   ```cmd
   python --version
   ```

### 2. Installa CUDA Toolkit (per GPU)

1. Scarica CUDA 11.8:
   https://developer.nvidia.com/cuda-11-8-0-download-archive

2. Installa seguendo wizard (default settings)

3. Installa driver NVIDIA:
   https://www.nvidia.com/Download/index.aspx

4. Verifica installazione:
   ```cmd
   nvidia-smi
   ```

### 3. Scarica Progetto

1. Scarica ZIP progetto
2. Estrai in `C:\anpr_system`
3. Apri PowerShell/CMD:
   ```cmd
   cd C:\anpr_system
   ```

### 4. Crea Virtual Environment

```cmd
python -m venv venv
venv\Scripts\activate
```

### 5. Installa Dipendenze

```cmd
REM Upgrade pip
python -m pip install --upgrade pip

REM Installa PyTorch con CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

REM Installa altre dipendenze
pip install -r requirements.txt
```

### 6. Verifica Installazione

```cmd
python quick_test.py
```

---

## 🍎 Installazione macOS (solo CPU)

**⚠️ Nota:** macOS non supporta CUDA. Training CRNN non disponibile.  
Possibile solo inferenza su modelli pre-addestrati.

### 1. Installa Python 3.10+

```bash
# Con Homebrew
brew install python@3.10

# Verifica
python3.10 --version
```

### 2. Setup Progetto

```bash
cd ~/Downloads
unzip anpr_system.zip
cd anpr_system

# Virtual environment
python3.10 -m venv venv
source venv/bin/activate

# Installa dipendenze (CPU only)
pip install --upgrade pip
pip install torch torchvision  # CPU version
pip install -r requirements.txt
```

### 3. Verifica

```bash
python quick_test.py
```

**Output atteso (senza GPU):**
```
✅ All modules imported successfully
⚠️  CUDA not available
✅ Project modules OK
✅ Model created successfully
```

---

## 🐳 Installazione con Docker

### Dockerfile

```dockerfile
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

# Install Python
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-venv \
    python3-pip \
    git \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy project
COPY . /app

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Run
CMD ["python", "main.py"]
```

### Build & Run

```bash
# Build image
docker build -t anpr-system .

# Run container (con GPU)
docker run --gpus all -it anpr-system

# Run con volume mounting
docker run --gpus all -it \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/outputs:/app/outputs \
  anpr-system
```

---

## 🔧 Troubleshooting Installazione

### Problema: PyTorch non trova CUDA

**Soluzione:**
```bash
# Disinstalla PyTorch
pip uninstall torch torchvision

# Reinstalla con CUDA support esplicito
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Verifica
python -c "import torch; print(torch.cuda.is_available())"
```

### Problema: Import error `cv2`

**Soluzione:**
```bash
pip install opencv-python-headless
```

### Problema: tkinter non trovato (Linux)

**Soluzione:**
```bash
sudo apt install python3-tk
```

### Problema: Permission denied (Linux)

**Soluzione:**
```bash
# Dai permessi esecuzione a script
chmod +x main.py quick_test.py example_api_usage.py
```

### Problema: VRAM insufficiente

**Soluzione:**
Riduci batch size in training:
```python
# In main.py o config
batch_size = 16  # Da 32 a 16
# O anche 8 per GPU con 4GB VRAM
```

---

## ✅ Checklist Post-Installazione

- [ ] Python 3.10+ installato
- [ ] Virtual environment attivo
- [ ] Tutte dipendenze installate
- [ ] `quick_test.py` passa tutti i test
- [ ] GPU CUDA disponibile (per training)
- [ ] Modello YOLO preparato
- [ ] Dataset immagini preparato

---

## 📦 Aggiornamenti

### Aggiorna dipendenze

```bash
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

pip install --upgrade -r requirements.txt
```

### Aggiorna PyTorch

```bash
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

---

## 🔍 (Opzionale) Super-Resolution ESRGAN / Real-ESRGAN

Se hai crop targa molto piccoli, mossi o compressi, puoi provare ad aggiungere
un passo di super-resolution (Real-ESRGAN) prima dell'OCR CRNN.

### 1) Installa dipendenze

```bash
pip install realesrgan basicsr
```

### 2) Scarica i pesi

Metti i pesi in:

`anpr_system/models/realesrgan/RealESRGAN_x2plus.pth`

Oppure usa un path esplicito via parametro `crnn_esrgan_weights_path`.

### 3) Abilita in inferenza

- `run_inference(...)`: `crnn_use_esrgan=True`
- Script: `CRNNInference(use_esrgan=True, esrgan_weights_path=...)`

Nota (GPU-only): l'ESRGAN è configurato per usare **solo CUDA**. Se CUDA non è disponibile,
il programma stampa un avviso e continua senza super-resolution (no-op), senza fare fallback su CPU.

---

## 🆘 Supporto

Se incontri problemi:

1. Verifica requisiti sistema
2. Controlla logs errore
3. Esegui `quick_test.py`
4. Consulta [USAGE.md](USAGE.md)
5. Apri issue GitHub

---

**Ultimo aggiornamento:** 2026-01-21
