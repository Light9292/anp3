"""
Dataset OCR per training CRNN
"""
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Tuple, Optional

from .utils import (
    extract_label_from_filename,
    ANPRConfig
)
from .augmentation import create_augmentation_pipeline


class PlateOCRDataset(Dataset):
    """
    Dataset per OCR targhe.
    
    Carica crop targhe salvati con naming convention:
    <LABEL>__p<idx>.jpg
    
    Estrae label da nome file e converte in sequenza indici.
    """
    
    def __init__(
        self,
        crops_dir: str,
        img_height: int = 32,
        img_width: int = 128,
        augment: bool = False,
        augment_preset: str = 'medium',
        skip_unreadable: bool = False
    ):
        """
        Args:
            crops_dir: Directory contenente crop targhe
            img_height: Altezza target resize
            img_width: Larghezza target resize
            augment: Se True, applica augmentation
            augment_preset: Preset augmentation ('light', 'medium', 'heavy')
        """
        self.crops_dir = Path(crops_dir)
        self.img_height = img_height
        self.img_width = img_width
        self.augment = augment
        self.augment_preset = augment_preset
        self.skip_unreadable = skip_unreadable
        
        # Config
        self.config = ANPRConfig
        
        # Augmentation pipeline (se abilitata)
        if self.augment:
            self.aug_pipeline = create_augmentation_pipeline(
                preset=augment_preset,
                img_height=img_height,
                img_width=img_width
            )
            print(f"   📸 Augmentation: {augment_preset}")
        else:
            self.aug_pipeline = None
        
        # Carica lista samples
        self.samples = self._load_samples()

        # Cache per loggare una sola volta file illeggibili
        self._unreadable_files = set()
        
        print(f"📊 Dataset caricato: {len(self.samples)} samples")
    
    def _load_samples(self) -> List[Tuple[str, str]]:
        """
        Carica samples da directory crop.
        
        Returns:
            Lista tuple (filepath, label)
        """
        samples = []
        skipped_unreadable = 0
        
        # Trova tutti i file immagine (supporta formato semplice + formati precedenti).
        # Nota: i pattern sotto si sovrappongono (es. "*.jpg" include già "*__p*.jpg"),
        # quindi deduplichiamo per non contare lo stesso file più volte.
        crop_paths: List[Path] = []
        crop_paths += list(self.crops_dir.glob("*__p*.jpg"))
        crop_paths += list(self.crops_dir.glob("*_p*.jpg"))
        crop_paths += list(self.crops_dir.glob("PLATE__*.jpg"))
        crop_paths += list(self.crops_dir.glob("PLATE_*.jpg"))
        # Supporto per formato diretto: AB123CD.jpg e AB123CD_syn001.jpg
        crop_paths += list(self.crops_dir.glob("*.jpg"))

        # Dedup preservando ordine
        seen = set()
        unique_crop_paths: List[Path] = []
        for p in crop_paths:
            key = str(p)
            if key in seen:
                continue
            seen.add(key)
            unique_crop_paths.append(p)

        for img_path in unique_crop_paths:
            label = extract_label_from_filename(img_path.name)

            if label is None:
                print(f"⚠️  Skipping invalid: {img_path.name}")
                continue

            # Se richiesto, scarta definitivamente i file non decodificabili.
            if self.skip_unreadable:
                if self._imread_grayscale(str(img_path)) is None:
                    skipped_unreadable += 1
                    continue

            samples.append((str(img_path), label))

        if self.skip_unreadable and skipped_unreadable > 0:
            print(f"🧹 Scartati {skipped_unreadable} file crop illeggibili")
        
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Carica sample.
        
        Returns:
            image: Tensor [1, height, width]
            target: Tensor indici label [seq_len]
            target_length: Lunghezza effettiva target
        """
        img_path, label = self.samples[idx]
        
        # Carica immagine (unicode-safe su Windows)
        image = self._imread_grayscale(img_path)

        if image is None:
            # Idealmente non dovrebbe accadere se skip_unreadable=True (prefilter).
            if img_path not in self._unreadable_files:
                print(f"⚠️  Immagine illeggibile, uso fallback: {img_path}")
                self._unreadable_files.add(img_path)
            image = np.zeros((self.img_height, self.img_width), dtype=np.uint8)

        # Resize mantenendo aspect ratio + padding (evita deformazioni caratteri)
        image = self._resize_with_padding(
            image,
            target_height=self.img_height,
            target_width=self.img_width,
            pad_value=255,
        )
        
        # Augmentation con pipeline robusta
        if self.augment and self.aug_pipeline is not None:
            image = self.aug_pipeline(image)
        
        # Normalizza [0,255] -> [0,1] e centra a [-1,1] (tipico per OCR/CRNN)
        image = image.astype(np.float32) / 255.0
        image = (image - 0.5) / 0.5
        
        # To tensor [1, H, W]
        image = torch.from_numpy(image).unsqueeze(0)
        
        # Label -> indici
        target_indices = self.config.text_to_indices(label)
        target = torch.LongTensor(target_indices)
        target_length = len(target_indices)
        
        return image, target, target_length

    @staticmethod
    def _resize_with_padding(
        image: np.ndarray,
        target_height: int,
        target_width: int,
        pad_value: int = 255,
    ) -> np.ndarray:
        """Resize preservando aspect ratio e aggiunge padding fino a (H,W) target.

        Per OCR targhe è preferibile al resize "stirato" perché mantiene la forma
        dei caratteri. Padding default bianco (255) per assomigliare allo sfondo targa.
        """
        if image is None:
            return np.full((target_height, target_width), pad_value, dtype=np.uint8)

        if image.dtype != np.uint8:
            img_u8 = np.clip(image, 0, 255).astype(np.uint8)
        else:
            img_u8 = image

        h, w = img_u8.shape[:2]
        if h == 0 or w == 0:
            return np.full((target_height, target_width), pad_value, dtype=np.uint8)

        scale = min(float(target_width) / float(w), float(target_height) / float(h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(img_u8, (new_w, new_h), interpolation=interp)

        canvas = np.full((target_height, target_width), pad_value, dtype=np.uint8)
        y0 = (target_height - new_h) // 2
        x0 = (target_width - new_w) // 2
        canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized

        return canvas

    @staticmethod
    def _imread_grayscale(img_path: str) -> Optional[np.ndarray]:
        """Legge immagini da path potenzialmente Unicode (Windows-safe).

        Usa `cv2.imdecode` su buffer letto con `np.fromfile` per evitare
        problemi di encoding di `cv2.imread`.
        """
        try:
            data = np.fromfile(img_path, dtype=np.uint8)
            if data.size == 0:
                return None
            img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
            return img
        except Exception:
            return None



def collate_fn(batch: List[Tuple]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Custom collate function per DataLoader.
    
    Gestisce sequenze di lunghezza variabile per CTC Loss.
    
    Args:
        batch: Lista samples dal Dataset
        
    Returns:
        images: [batch, 1, height, width]
        targets: [sum(target_lengths)]
        input_lengths: [batch]
        target_lengths: [batch]
    """
    images = []
    targets = []
    target_lengths = []
    
    for image, target, target_length in batch:
        images.append(image)
        targets.append(target)
        target_lengths.append(target_length)
    
    # Stack images
    images = torch.stack(images, dim=0)
    
    # Concatena targets
    targets = torch.cat(targets)
    
    # Target lengths
    target_lengths = torch.LongTensor(target_lengths)
    
    # Input lengths (seq_len dal modello CRNN)
    # Con questa architettura la width viene ridotta di un fattore 4 (due MaxPool 2x2).
    # Calcoliamo dinamicamente dalla width dell'immagine (robusto a cambi img_width).
    seq_len = int(images.shape[-1] // 4)
    seq_len = max(1, seq_len)
    input_lengths = torch.full(size=(len(batch),), fill_value=seq_len, dtype=torch.long)
    
    return images, targets, input_lengths, target_lengths


def create_dataloaders(
    crops_dir: str,
    batch_size: int = 32,
    train_split: float = 0.8,
    num_workers: int = 4,
    augment_train: bool = True,
    augment_preset: str = 'medium'
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Crea DataLoader train e validation.
    
    Args:
        crops_dir: Directory crop
        batch_size: Batch size
        train_split: Frazione train (rest = validation)
        num_workers: Worker per DataLoader
        augment_train: Augmentation su train
        augment_preset: Preset augmentation ('light', 'medium', 'heavy')
        
    Returns:
        (train_loader, val_loader)
    """
    # NOTE (Windows): DataLoader multiprocessing spawns extra Python processes.
    # Each process loads PyTorch + CUDA DLLs, which can trigger WinError 1455
    # (pagefile too small) on machines with limited commit limit.
    effective_num_workers = num_workers
    if os.name == 'nt' and num_workers != 0:
        print(
            f"⚠️  Windows rilevato: forzo num_workers=0 (era {num_workers}) "
            "per evitare errori di memoria/paging file con CUDA DLL."
        )
        effective_num_workers = 0

    pin_memory = bool(torch.cuda.is_available())

    # Dataset completo
    full_dataset = PlateOCRDataset(
        crops_dir,
        img_height=ANPRConfig.CRNN_IMG_HEIGHT,
        img_width=ANPRConfig.CRNN_IMG_WIDTH,
        augment=False,
        augment_preset=augment_preset,
        skip_unreadable=True
    )
    
    # Split train/val
    dataset_size = len(full_dataset)
    train_size = int(train_split * dataset_size)
    val_size = dataset_size - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset,
        [train_size, val_size]
    )
    
    # Abilita augmentation su train
    if augment_train:
        # Crea nuovo dataset con augmentation
        train_dataset_aug = PlateOCRDataset(
            crops_dir,
            img_height=ANPRConfig.CRNN_IMG_HEIGHT,
            img_width=ANPRConfig.CRNN_IMG_WIDTH,
            augment=True,
            augment_preset=augment_preset,
            skip_unreadable=True
        )
        # Usa stessi indici
        train_dataset = torch.utils.data.Subset(
            train_dataset_aug,
            train_dataset.indices
        )
    
    # DataLoaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=effective_num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=effective_num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory
    )
    
    print(f"\n📊 Dataset split:")
    print(f"   Train: {len(train_dataset)} samples")
    print(f"   Val:   {len(val_dataset)} samples")
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Test dataset
    print("🧪 Test PlateOCRDataset\n")
    
    # Mock directory (dovrebbe esistere con crop reali)
    test_dir = "outputs/crops"
    
    if Path(test_dir).exists():
        dataset = PlateOCRDataset(test_dir)
        
        if len(dataset) > 0:
            # Test primo sample
            image, target, target_length = dataset[0]
            
            print(f"Image shape: {image.shape}")
            print(f"Target: {target}")
            print(f"Target length: {target_length}")
            
            # Decodifica target
            label = ANPRConfig.indices_to_text(target.tolist())
            print(f"Decoded label: {label}")
        else:
            print("⚠️  Dataset vuoto")
    else:
        print(f"⚠️  Directory non trovata: {test_dir}")
