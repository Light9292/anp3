"""
Utilità generali per il sistema ANPR
"""
import os
import re
import json
from pathlib import Path
from typing import List, Optional, Tuple
import tkinter as tk
from tkinter import filedialog


# Pattern targa italiana: 2 lettere, 3 numeri, 2 lettere
# Lettere escluse: I, O, Q, U (per evitare confusione con 1, 0)
# Lettere valide: A, B, C, D, E, F, G, H, J, K, L, M, N, P, R, S, T, V, W, X, Y, Z (22 lettere)
ITALIAN_PLATE_PATTERN = re.compile(r'^[ABCDEFGHJKLMNPRSTVWXYZ]{2}[0-9]{3}[ABCDEFGHJKLMNPRSTVWXYZ]{2}$')
ITALIAN_PLATE_SEARCH = re.compile(r'[ABCDEFGHJKLMNPRSTVWXYZ]{2}[0-9]{3}[ABCDEFGHJKLMNPRSTVWXYZ]{2}')


def validate_italian_plate(plate: str) -> bool:
    """
    Valida pattern targa italiana.
    
    Args:
        plate: Stringa targa
        
    Returns:
        True se valida, False altrimenti
    """
    return bool(ITALIAN_PLATE_PATTERN.match(plate))


def normalize_plate_label(label: str, validate: bool = True) -> Optional[str]:
    """
    Normalizza label targa:
    - Uppercase
    - Solo A-Z e 0-9
    - Opzionalmente valida pattern italiano
    
    Args:
        label: Label raw da normalizzare
        validate: Se True, valida pattern italiano
        
    Returns:
        Label normalizzata o None se invalida
    """
    # Uppercase
    label = label.upper()
    
    # Rimuovi caratteri non alfanumerici
    label = re.sub(r'[^A-Z0-9]', '', label)
    
    # Valida pattern se richiesto
    if validate and not validate_italian_plate(label):
        return None
    
    return label


def extract_plate_label_from_image_stem(stem: str, validate: bool = True) -> Optional[str]:
    """Estrae la label targa da uno stem filename (senza estensione).

    Supporta filename non "puliti" che contengono anche altro (timestamp, prefissi, ecc.).
    Esempio: "IMG_AB123CD_20260122_101530" -> "AB123CD".

    - Se validate=True: cerca un match italiano AA999AA dentro lo stem ripulito.
    - Se validate=False: ritorna lo stem ripulito (solo A-Z0-9).
    """
    if not stem:
        return None

    cleaned = re.sub(r'[^A-Z0-9]', '', str(stem).upper())
    if not cleaned:
        return None

    if validate:
        m = ITALIAN_PLATE_SEARCH.search(cleaned)
        return m.group(0) if m else None

    return cleaned


def extract_label_from_filename(filename: str) -> Optional[str]:
    """
    Estrae label da nome file crop OCR.

    Formati supportati:
    1) <LABEL>__p<idx>.jpg                   (formato semplice)
    2) PLATE__<LABEL>__<original>__p<idx>.jpg (formato precedente)
    3) PLATE_<LABEL>_<original>-p<idx>.jpg    (formato legacy)
    4) <LABEL>_syn<idx>.jpg                   (formato synthetic)
    5) <LABEL>.jpg                            (formato diretto)
    
    Args:
        filename: Nome file crop
        
    Returns:
        Label estratta o None se pattern invalido
    """
    name = Path(filename).stem

    # Formato synthetic: <LABEL>_syn001
    m_syn = re.match(
        r'^(?P<label>[A-Z0-9]+)_syn(?P<idx>\d+)$',
        name,
        flags=re.IGNORECASE,
    )
    if m_syn:
        return normalize_plate_label(m_syn.group('label'), validate=True)

    # Formato diretto: solo <LABEL> (es: AB123CD.jpg)
    m_direct = re.match(
        r'^(?P<label>[A-Z]{2}[0-9]{3}[A-Z]{2})$',
        name,
        flags=re.IGNORECASE,
    )
    if m_direct:
        return normalize_plate_label(m_direct.group('label'), validate=True)

    # Formato 0: <LABEL>__p01 (oppure <LABEL>_p01)
    # Supporta anche suffisso anti-overwrite: <LABEL>__p01__001
    m_simple = re.match(
        r'^(?P<label>[A-Z0-9]+)(?:__p|_p)(?P<idx>\d+)(?:__(?P<dup>\d+))?$',
        name,
        flags=re.IGNORECASE,
    )
    if m_simple:
        return normalize_plate_label(m_simple.group('label'), validate=True)

    # Formato 1: split su '__'
    if '__' in name:
        parts = name.split('__')
        # Deve avere almeno 4 parti: PLATE, LABEL, original, p<idx>
        if len(parts) < 4 or parts[0] != 'PLATE':
            return None
        label = parts[1]
        return normalize_plate_label(label, validate=True)

    # Formato 2 (legacy): PLATE_<LABEL>_<original>-p01
    if not name.startswith('PLATE_'):
        return None

    legacy_body = name[len('PLATE_'):]  # <LABEL>_<original>-p01

    # Trova suffisso indice (es: -p01 oppure _p01)
    m = re.match(r'^(?P<body>.+?)(?:-p|_p)(?P<idx>\d+)$', legacy_body)
    if not m:
        return None

    body = m.group('body')

    # body atteso: <LABEL>_<original> (ma gestiamo anche solo <LABEL>)
    body_parts = body.split('_', 1)
    raw_label = body_parts[0]
    return normalize_plate_label(raw_label, validate=True)


def build_crop_filename(
    label: str,
    original_filename: str,
    plate_idx: int
) -> str:
    """
    Costruisce nome file crop per training OCR.
    
    Pattern: <LABEL>__p<idx>.jpg
    
    Args:
        label: Label targa (già normalizzata)
        original_filename: Nome file immagine originale (non usato nel naming semplice)
        plate_idx: Indice targa (per multiple targhe nella stessa immagine)
        
    Returns:
        Nome file crop
    """
    # Naming richiesto: solo label + indice
    return f"{label}__p{plate_idx:02d}.jpg"


def select_file(
    title: str = "Seleziona file",
    filetypes: List[Tuple[str, str]] = None
) -> Optional[str]:
    """
    Apre file picker per selezione singolo file.
    
    Args:
        title: Titolo finestra
        filetypes: Lista tuple (descrizione, pattern)
        
    Returns:
        Path file selezionato o None
    """
    root = tk.Tk()
    root.withdraw()
    
    if filetypes is None:
        filetypes = [("All files", "*.*")]
    
    filepath = filedialog.askopenfilename(
        title=title,
        filetypes=filetypes
    )
    
    root.destroy()
    
    return filepath if filepath else None


def select_files(
    title: str = "Seleziona file",
    filetypes: List[Tuple[str, str]] = None
) -> List[str]:
    """
    Apre file picker per selezione multipla file.
    
    Args:
        title: Titolo finestra
        filetypes: Lista tuple (descrizione, pattern)
        
    Returns:
        Lista path file selezionati
    """
    root = tk.Tk()
    root.withdraw()
    
    if filetypes is None:
        filetypes = [("All files", "*.*")]
    
    filepaths = filedialog.askopenfilenames(
        title=title,
        filetypes=filetypes
    )
    
    root.destroy()
    
    return list(filepaths) if filepaths else []


def select_folder(title: str = "Seleziona cartella") -> Optional[str]:
    """
    Apre folder picker.
    
    Args:
        title: Titolo finestra
        
    Returns:
        Path cartella selezionata o None
    """
    root = tk.Tk()
    root.withdraw()
    
    folderpath = filedialog.askdirectory(title=title)
    
    root.destroy()
    
    return folderpath if folderpath else None


def ensure_dir(path: str) -> Path:
    """
    Crea directory se non esiste.
    
    Args:
        path: Path directory
        
    Returns:
        Path object
    """
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def save_json(data: dict, filepath: str):
    """Salva dizionario come JSON."""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(filepath: str) -> dict:
    """Carica JSON come dizionario."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_image_files(directory: str) -> List[str]:
    """
    Ottiene lista file immagine da directory.
    
    Args:
        directory: Path directory
        
    Returns:
        Lista path file immagine
    """
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    
    image_files = []
    for file in Path(directory).rglob('*'):
        if file.suffix.lower() in valid_extensions:
            image_files.append(str(file))
    
    return sorted(image_files)


class ANPRConfig:
    """Configurazione centrale sistema ANPR."""
    
    # Directory outputs
    # Ancora sempre gli output alla root del progetto, così non dipendono dal CWD.
    # utils.py è in: <root>/anpr_system/modules/utils.py -> parents[2] è <root>
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    OUTPUT_DIR = PROJECT_ROOT / "outputs"
    CROPS_DIR = OUTPUT_DIR / "crops_extracted"
    CRNN_WEIGHTS_DIR = OUTPUT_DIR / "crnn_weights"
    # Risultati inferenza (immagini annotate + report). Richiesto: cartella "risultati".
    RESULTS_DIR = PROJECT_ROOT / "risultati"
    
    # CRNN weights
    CRNN_BEST_WEIGHTS = CRNN_WEIGHTS_DIR / "best.pt"
    CRNN_LAST_WEIGHTS = CRNN_WEIGHTS_DIR / "last.pt"
    
    # Charset OCR (lettere italiane + numeri)
    CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    
    # CTC blank token
    BLANK_TOKEN = len(CHARSET)
    
    # Numero totale classi (charset + blank)
    NUM_CLASSES = len(CHARSET) + 1
    
    # Dimensioni immagine crop per CRNN
    CRNN_IMG_HEIGHT = 32
    CRNN_IMG_WIDTH = 128
    
    @classmethod
    def init_directories(cls):
        """Crea directory outputs se non esistono."""
        ensure_dir(cls.CROPS_DIR)
        ensure_dir(cls.CRNN_WEIGHTS_DIR)
        ensure_dir(cls.RESULTS_DIR)
    
    @classmethod
    def char_to_idx(cls, char: str) -> int:
        """Converte carattere a indice."""
        return cls.CHARSET.index(char)
    
    @classmethod
    def idx_to_char(cls, idx: int) -> str:
        """Converte indice a carattere."""
        if idx == cls.BLANK_TOKEN:
            return ''
        return cls.CHARSET[idx]
    
    @classmethod
    def text_to_indices(cls, text: str) -> List[int]:
        """Converte testo a lista indici."""
        return [cls.char_to_idx(c) for c in text if c in cls.CHARSET]
    
    @classmethod
    def indices_to_text(cls, indices: List[int]) -> str:
        """Converte lista indici a testo (con CTC decode)."""
        chars = []
        prev_idx = cls.BLANK_TOKEN
        
        for idx in indices:
            # Skip blank
            if idx == cls.BLANK_TOKEN:
                prev_idx = idx
                continue
            
            # Skip repeats (CTC)
            if idx == prev_idx:
                continue
            
            chars.append(cls.idx_to_char(idx))
            prev_idx = idx
        
        return ''.join(chars)
