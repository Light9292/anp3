# API ANPR - Guida Utilizzo

Endpoint HTTP locale per inferenza ANPR (YOLO + CRNN) su singole immagini.

---

## 🚀 Setup Iniziale

### 1. Installa dipendenze API (solo prima volta)

```powershell
C:/Users/scugl/Desktop/anpr_system/.conda/python.exe -m pip install fastapi "uvicorn[standard]" python-multipart
```

### 2. Assicurati di avere:
- ✅ Modello YOLO (`.pt` o `.onnx`)
- ✅ Weights CRNN in `outputs/crnn_weights/best.pt` (o `last.pt`)

---

## 📡 Avvio Server

### Opzione A: Script PowerShell (raccomandato)

```powershell
# Avvio con modello YOLO di default (nessun default → devi specificarlo nella richiesta)
.\run_api.ps1

# Avvio specificando modello YOLO di default
.\run_api.ps1 -YoloModel "C:\path\to\yolo_model.pt"

# Custom host/port
.\run_api.ps1 -YoloModel "models\yolo.pt" -Host "0.0.0.0" -Port 9000
```

### Opzione B: Comando diretto

```powershell
C:/Users/scugl/Desktop/anpr_system/.conda/python.exe anpr_system/api_server.py --yolo-model "path/to/model.pt"
```

Il server partirà su **http://127.0.0.1:8000**

---

## 🧪 Test con Postman

### Endpoint: `POST /anpr`

**URL:** `http://127.0.0.1:8000/anpr`

**Headers:** (automatici se usi form-data)

**Body:** `form-data`
- **Key:** `image` (tipo **File**)
- **Value:** seleziona immagine con targa

**Query Parameters (opzionali):**
- `yolo_model_path` (string) - Path modello YOLO (override del default)
- `constrain_italian` (bool) - Preferenza targhe italiane AA999AA (default: `true`)
- `save_debug_crops` (bool) - Salva crop intermedi per debug (default: `false`)
- `bbox_padding` (float) - Padding bbox YOLO 0.0-0.6 (default: `0.15`)

**Esempio richiesta completa:**
```
POST http://127.0.0.1:8000/anpr?constrain_italian=true&save_debug_crops=false&bbox_padding=0.15
Body: form-data
  - image: [file: auto123.jpg]
```

### Risposta JSON

```json
{
  "request_id": "7a3f2b1c...",
  "input_path": "C:/Users/.../risultati/api/7a3f2b1c.../input.jpg",
  "output_dir": "C:/Users/.../risultati/api/7a3f2b1c...",
  "annotated_path": "C:/Users/.../risultati/api/7a3f2b1c.../input_annotated.jpg",
  "crnn_weights": "C:/Users/.../outputs/crnn_weights/best.pt",
  "plate": {
    "text": "AB123CD",
    "confidence": 0.9523,
    "bbox": [245, 180, 420, 265]
  },
  "plates": [
    {
      "text": "AB123CD",
      "confidence": 0.9523,
      "bbox": [245, 180, 420, 265]
    }
  ],
  "raw": { ... }
}
```

**Campi principali:**
- `plate` → migliore targa rilevata (oggetto con `text`, `confidence`, `bbox`)
- `annotated_path` → path immagine annotata (bbox + testo)
- `request_id` → ID univoco richiesta
- `plates` → lista di tutte le targhe rilevate (di solito 1 dopo selezione)

---

## 🔍 Endpoint Aggiuntivi

### Health Check

```
GET http://127.0.0.1:8000/health
```

Risposta:
```json
{
  "status": "ok",
  "default_yolo_model_path": "models/yolo.pt",
  "crnn_best_exists": true,
  "crnn_last_exists": true
}
```

---

## 📂 Output

Ogni richiesta crea una cartella in:
```
risultati/api/<request_id>/
  ├── input.jpg              (foto caricata)
  ├── input_annotated.jpg    (con bbox + testo)
  ├── results.json           (risultati completi)
  └── debug_crops/           (solo se save_debug_crops=true)
```

---

## 🐛 Troubleshooting

### Errore 400: Missing yolo_model_path
**Soluzione:** Avvia server con `--yolo-model` oppure specifica `?yolo_model_path=...` nella richiesta

### Errore 500: CRNN weights not found
**Soluzione:** Assicurati che `outputs/crnn_weights/best.pt` (o `last.pt`) esista. Se mancante, addestra prima il CRNN (menu option [2] nel main.py)

### Server non parte: ModuleNotFoundError
**Soluzione:** Installa dipendenze:
```powershell
C:/Users/scugl/Desktop/anpr_system/.conda/python.exe -m pip install fastapi "uvicorn[standard]" python-multipart
```

---

## 💡 Esempi d'Uso

### 1. Test rapido con curl (PowerShell)

```powershell
curl -X POST "http://127.0.0.1:8000/anpr?constrain_italian=true" `
  -F "image=@C:\path\to\car.jpg"
```

### 2. Test con Python

```python
import requests

url = "http://127.0.0.1:8000/anpr"
files = {"image": open("car.jpg", "rb")}
params = {"constrain_italian": True}

response = requests.post(url, files=files, params=params)
data = response.json()

print(f"Targa: {data['plate']['text']}")
print(f"Confidence: {data['plate']['confidence']:.2%}")
print(f"Immagine annotata: {data['annotated_path']}")
```

### 3. Test con Postman Collection

Importa questa collection in Postman:

```json
{
  "info": {
    "name": "ANPR API",
    "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"
  },
  "item": [
    {
      "name": "Health Check",
      "request": {
        "method": "GET",
        "url": "http://127.0.0.1:8000/health"
      }
    },
    {
      "name": "Detect Plate",
      "request": {
        "method": "POST",
        "url": {
          "raw": "http://127.0.0.1:8000/anpr?constrain_italian=true",
          "query": [
            {"key": "constrain_italian", "value": "true"},
            {"key": "save_debug_crops", "value": "false"}
          ]
        },
        "body": {
          "mode": "formdata",
          "formdata": [
            {
              "key": "image",
              "type": "file",
              "src": []
            }
          ]
        }
      }
    }
  ]
}
```

---

## 🎯 Performance

- **Velocità:** ~200-500ms per immagine (dipende da GPU/CPU e risoluzione)
- **GPU:** Consigliata per inferenza rapida (CRNN + YOLO)
- **Concorrenza:** Il server uvicorn è single-threaded per default; per production usa `--workers N`

---

## 🔒 Sicurezza

⚠️ **Questo endpoint è pensato per uso LOCALE/SVILUPPO:**
- Non esporre su reti pubbliche senza autenticazione
- Non validazione robusta dei file upload (size limits, MIME type checks)
- Nessun rate limiting implementato

Per produzione, aggiungi:
- Autenticazione (OAuth2 / API key)
- Rate limiting
- File size/type validation
- HTTPS/reverse proxy (nginx/caddy)

---

## 📝 Note

- L'endpoint usa **esattamente la stessa pipeline** del menu [3] di `main.py`
- Default: `constrain_italian=true` → preferisce targhe AA999AA
- I crop debug vengono salvati solo se `save_debug_crops=true`
- Il JSON/CSV completo è disponibile in `risultati/api/<request_id>/results.json`

---

**Happy Testing! 🚗📸**
