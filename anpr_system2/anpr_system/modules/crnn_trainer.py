"""CRNN trainer.

Per default richiede GPU CUDA.
In ambienti senza CUDA e solo per debug/sperimentazione, puo' essere abilitato
un fallback su CPU (molto piu' lento).
"""
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from tqdm import tqdm
from typing import Optional
import csv
import datetime

from .crnn_model import create_crnn
from .dataset import create_dataloaders
from .utils import ANPRConfig, ensure_dir


class CRNNTrainer:
    """
    Trainer per modello CRNN OCR.
    
    Richiede GPU CUDA per training.
    """
    
    def __init__(
        self,
        crops_dir: str,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        epochs: int = 50,
        train_split: float = 0.8,
        num_workers: int = 4,
        augment_preset: str = 'medium',
        live_plots: bool = True,
        live_plot_update_every: int = 1,
        use_amp: bool = True,
        allow_cpu: bool = False,
    ):
        """
        Args:
            crops_dir: Directory contenente crop targhe
            batch_size: Batch size
            learning_rate: Learning rate
            epochs: Numero epochs
            train_split: Frazione train
            num_workers: Worker DataLoader
            augment_preset: Preset augmentation ('light', 'medium', 'heavy')
        """
        self.crops_dir = crops_dir
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.augment_preset = augment_preset

        # Live plots
        self.live_plots = bool(live_plots)
        self.live_plot_update_every = max(1, int(live_plot_update_every))
        self._live_plot_ready = False
        self._live_plot_fig = None
        self._live_plot_axes = None
        self._live_plot_lines = {}
        
        # Device check (GPU di default; opzionale fallback CPU)
        self.allow_cpu = bool(allow_cpu)
        self.device = self._check_gpu()

        # AMP (mixed precision) per velocità/stabilità su CUDA
        self.use_amp = bool(use_amp) and (self.device.type == 'cuda')
        self._amp_scaler = None
        if self.use_amp:
            try:
                # torch>=2.x: prefer torch.amp
                self._amp_scaler = torch.amp.GradScaler('cuda')
                print("⚡ AMP attivo (mixed precision)")
            except Exception:
                self.use_amp = False
                self._amp_scaler = None
        
        # Config
        self.config = ANPRConfig
        
        # Crea directories output
        self.config.init_directories()
        
        # Model
        print("\n🏗️  Creazione modello CRNN...")
        self.model = create_crnn(
            img_height=self.config.CRNN_IMG_HEIGHT,
            num_classes=self.config.NUM_CLASSES
        )
        self.model = self.model.to(self.device)
        
        # Loss: CTC Loss
        self.criterion = nn.CTCLoss(
            blank=self.config.BLANK_TOKEN,
            reduction='mean',
            zero_infinity=True
        )
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate
        )
        
        # Scheduler (adattato per training lunghi 400+ epoche)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=15,  # Aumentato da 5 a 15 per 400 epoche
            verbose=False,
            min_lr=1e-6  # LR minimo per evitare che scenda troppo
        )
        
        # DataLoaders
        print("\n📦 Creazione DataLoaders...")
        self.train_loader, self.val_loader = create_dataloaders(
            crops_dir=crops_dir,
            batch_size=batch_size,
            train_split=train_split,
            num_workers=num_workers,
            augment_train=True,
            augment_preset=augment_preset
        )
        
        # Tracking
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        self.last_val_metrics = {}
        self.val_accs: list[float] = []
        self.val_cers: list[float] = []
        self.lrs: list[float] = []
        self.epochs_ran: list[int] = []

        # Output artifacts
        self.training_run_id = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')

    def _init_live_plots(self):
        """Inizializza i grafici live (finestra) aggiornati a ogni epoca."""
        if not self.live_plots:
            return

        try:
            import matplotlib

            # Se siamo su backend non-interattivo (es. dopo un save con Agg o env MPLBACKEND)
            # prova a passare a TkAgg (Windows + tkinter).
            backend = str(matplotlib.get_backend()).lower()
            if ('agg' in backend) or ('inline' in backend):
                try:
                    matplotlib.use('TkAgg')
                except Exception:
                    pass

            import matplotlib.pyplot as plt
        except Exception:
            print("⚠️  matplotlib non disponibile: disabilito grafici live.")
            self.live_plots = False
            return

        try:
            plt.ion()
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            ax1, ax2, ax3, ax4 = axes.flatten()

            (l_train,) = ax1.plot([], [], label='train_loss', marker='o', markersize=3)
            (l_val,) = ax1.plot([], [], label='val_loss', marker='o', markersize=3)
            ax1.set_title('Loss')
            ax1.set_xlabel('Epoch')
            ax1.grid(True, alpha=0.3)
            ax1.legend()

            (l_acc,) = ax2.plot([], [], label='val_acc', marker='o', markersize=3)
            ax2.set_title('Validation Accuracy')
            ax2.set_xlabel('Epoch')
            ax2.set_ylim(0.0, 1.0)
            ax2.grid(True, alpha=0.3)
            ax2.legend()

            (l_cer,) = ax3.plot([], [], label='val_CER', marker='o', markersize=3)
            ax3.set_title('Validation CER (lower is better)')
            ax3.set_xlabel('Epoch')
            ax3.set_ylim(0.0, 1.0)
            ax3.grid(True, alpha=0.3)
            ax3.legend()

            (l_lr,) = ax4.plot([], [], label='lr', marker='o', markersize=3)
            ax4.set_title('Learning Rate')
            ax4.set_xlabel('Epoch')
            ax4.grid(True, alpha=0.3)
            ax4.legend()

            fig.tight_layout()
            fig.canvas.manager.set_window_title('CRNN Training (Live)')

            # Forza la creazione/render iniziale della finestra
            try:
                fig.show()
                plt.pause(0.1)
            except Exception:
                pass

            self._live_plot_fig = fig
            self._live_plot_axes = (ax1, ax2, ax3, ax4)
            self._live_plot_lines = {
                'train_loss': l_train,
                'val_loss': l_val,
                'val_acc': l_acc,
                'val_cer': l_cer,
                'lr': l_lr,
            }
            self._live_plot_ready = True
            print("📈 Grafici live attivi (aggiornamento per epoca)")
        except Exception:
            print("⚠️  Impossibile inizializzare grafici live (GUI/back-end). Procedo senza.")
            self.live_plots = False
            self._live_plot_ready = False

    def _update_live_plots(self):
        """Aggiorna i grafici live con i dati correnti."""
        if not (self.live_plots and self._live_plot_ready):
            return

        # Update throttling
        if self.epochs_ran and (self.epochs_ran[-1] % self.live_plot_update_every) != 0:
            return

        try:
            import matplotlib.pyplot as plt
        except Exception:
            return

        epochs = self.epochs_ran
        if not epochs:
            return

        # Evita limiti x degeneri quando c'è una sola epoca
        if len(epochs) == 1:
            x_left, x_right = epochs[0] - 0.5, epochs[0] + 0.5
        else:
            x_left, x_right = min(epochs), max(epochs)

        # Update line data
        self._live_plot_lines['train_loss'].set_data(epochs, self.train_losses)
        self._live_plot_lines['val_loss'].set_data(epochs, self.val_losses)
        self._live_plot_lines['val_acc'].set_data(epochs, self.val_accs)
        self._live_plot_lines['val_cer'].set_data(epochs, self.val_cers)
        self._live_plot_lines['lr'].set_data(epochs, self.lrs)

        ax1, ax2, ax3, ax4 = self._live_plot_axes

        # Rescale axes
        ax1.relim(); ax1.autoscale_view()
        ax4.relim(); ax4.autoscale_view()

        # Keep fixed y-limits for acc/cer but still update x
        ax2.set_xlim(x_left, x_right)
        ax3.set_xlim(x_left, x_right)
        ax4.set_xlim(x_left, x_right)
        ax1.set_xlim(x_left, x_right)

        # Forza refresh GUI (Windows spesso richiede flush_events)
        try:
            self._live_plot_fig.canvas.draw()
            self._live_plot_fig.canvas.flush_events()
        except Exception:
            self._live_plot_fig.canvas.draw_idle()
        plt.pause(0.05)

    def _close_live_plots(self):
        """Chiude la finestra dei grafici live (se aperta)."""
        if not self._live_plot_ready:
            return
        try:
            import matplotlib.pyplot as plt

            plt.ioff()
            plt.close(self._live_plot_fig)
        except Exception:
            pass
        finally:
            self._live_plot_ready = False
            self._live_plot_fig = None
            self._live_plot_axes = None
            self._live_plot_lines = {}

    def _save_training_history(self):
        """Salva CSV/JSON con le metriche per-epoch."""
        self.config.init_directories()
        out_dir = Path(self.config.RESULTS_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)

        csv_path = out_dir / f"crnn_training_history_{self.training_run_id}.csv"
        json_path = out_dir / f"crnn_training_history_{self.training_run_id}.json"

        # CSV
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(
                f,
                fieldnames=['epoch', 'train_loss', 'val_loss', 'val_acc', 'val_cer', 'lr'],
            )
            writer.writeheader()
            for i, epoch in enumerate(self.epochs_ran):
                writer.writerow(
                    {
                        'epoch': int(epoch),
                        'train_loss': float(self.train_losses[i]) if i < len(self.train_losses) else None,
                        'val_loss': float(self.val_losses[i]) if i < len(self.val_losses) else None,
                        'val_acc': float(self.val_accs[i]) if i < len(self.val_accs) else None,
                        'val_cer': float(self.val_cers[i]) if i < len(self.val_cers) else None,
                        'lr': float(self.lrs[i]) if i < len(self.lrs) else None,
                    }
                )

        # JSON
        history = {
            'run_id': self.training_run_id,
            'epochs': self.epochs_ran,
            'train_loss': self.train_losses,
            'val_loss': self.val_losses,
            'val_acc': self.val_accs,
            'val_cer': self.val_cers,
            'lr': self.lrs,
            'best_val_loss': self.best_val_loss,
            'best_weights': str(self.config.CRNN_BEST_WEIGHTS),
            'last_weights': str(self.config.CRNN_LAST_WEIGHTS),
        }
        try:
            import json

            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(history, f, indent=2)
        except Exception:
            pass

        print(f"📈 Training history salvato: {csv_path}")
        print(f"📈 Training history salvato: {json_path}")

    def _save_training_plots(self):
        """Salva grafici tipici dell'addestramento (PNG)."""
        try:
            import matplotlib.pyplot as plt
        except Exception:
            print("⚠️  matplotlib non disponibile: salto i grafici (history CSV/JSON salvato).")
            return

        self.config.init_directories()
        out_dir = Path(self.config.RESULTS_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        png_path = out_dir / f"crnn_training_curves_{self.training_run_id}.png"

        epochs = self.epochs_ran

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        ax1, ax2, ax3, ax4 = axes.flatten()

        # Losses
        if self.train_losses:
            ax1.plot(epochs, self.train_losses, label='train_loss')
        if self.val_losses:
            ax1.plot(epochs, self.val_losses, label='val_loss')
        ax1.set_title('Loss')
        ax1.set_xlabel('Epoch')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # Accuracy
        if self.val_accs:
            ax2.plot(epochs, self.val_accs, label='val_acc')
        ax2.set_title('Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylim(0.0, 1.0)
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        # CER
        if self.val_cers:
            ax3.plot(epochs, self.val_cers, label='val_CER')
        ax3.set_title('Validation CER (lower is better)')
        ax3.set_xlabel('Epoch')
        ax3.set_ylim(0.0, 1.0)
        ax3.grid(True, alpha=0.3)
        ax3.legend()

        # LR
        if self.lrs:
            ax4.plot(epochs, self.lrs, label='lr')
        ax4.set_title('Learning Rate')
        ax4.set_xlabel('Epoch')
        ax4.grid(True, alpha=0.3)
        ax4.legend()

        fig.tight_layout()
        fig.savefig(png_path, dpi=160)
        plt.close(fig)

        print(f"📈 Grafici training salvati: {png_path}")

    @staticmethod
    def _edit_distance(a: str, b: str) -> int:
        """Levenshtein distance (piccole stringhe: targhe)."""
        if a == b:
            return 0
        if not a:
            return len(b)
        if not b:
            return len(a)

        # DP su righe (O(len(a)*len(b)))
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, start=1):
            cur = [i]
            for j, cb in enumerate(b, start=1):
                cost = 0 if ca == cb else 1
                cur.append(
                    min(
                        prev[j] + 1,      # delete
                        cur[j - 1] + 1,   # insert
                        prev[j - 1] + cost  # substitute
                    )
                )
            prev = cur
        return prev[-1]

    def _targets_to_texts(self, targets: torch.Tensor, target_lengths: torch.Tensor) -> list[str]:
        """Converte target concatenati in lista stringhe ground-truth."""
        texts: list[str] = []
        offset = 0
        for length in target_lengths.tolist():
            seq = targets[offset : offset + length].tolist()
            offset += length
            texts.append(''.join(self.config.idx_to_char(i) for i in seq))
        return texts
    
    def _check_gpu(self) -> torch.device:
        """
        Verifica disponibilità GPU.
        Training CRNN richiede GPU.
        
        Returns:
            torch.device
        
        Raises:
            RuntimeError: Se GPU non disponibile
        """
        if not torch.cuda.is_available():
            if self.allow_cpu:
                print("\n⚠️  CUDA non disponibile: avvio training su CPU (molto lento).")
                print("   Consiglio: usa una GPU NVIDIA + PyTorch CUDA per training reale.")
                return torch.device('cpu')

            print("\n❌ ERRORE: GPU CUDA non disponibile!")
            print("Training CRNN richiede GPU con CUDA support.")
            print("\nPer continuare, assicurati di:")
            print("1. Avere GPU NVIDIA con CUDA support")
            print("2. Driver NVIDIA installati")
            print("3. PyTorch con CUDA installato:")
            print("   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
            print("\nOppure abilita fallback CPU (sconsigliato) passando allow_cpu=True")
            raise RuntimeError("GPU CUDA non disponibile")
        
        device = torch.device('cuda')
        
        # Stampa info GPU
        print("\n🎮 GPU Rilevata:")
        print(f"   Device: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")
        print(f"   VRAM Totale: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        print(f"   VRAM Disponibile: {torch.cuda.mem_get_info()[0] / 1e9:.2f} GB")
        
        return device
    
    def train_epoch(self) -> float:
        """
        Train singolo epoch.
        
        Returns:
            Average train loss
        """
        self.model.train()
        
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc="Training")
        
        for images, targets, input_lengths, target_lengths in pbar:
            # Move to device
            images = images.to(self.device)
            targets = targets.to(self.device)
            input_lengths = input_lengths.to(self.device)
            target_lengths = target_lengths.to(self.device)
            
            self.optimizer.zero_grad(set_to_none=True)

            if self.use_amp and self._amp_scaler is not None:
                # Forward in AMP, but compute CTC loss in fp32 (ctc_loss_cuda not implemented for Half)
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    outputs = self.model(images)

                loss = self.criterion(
                    outputs.float().log_softmax(2),
                    targets,
                    input_lengths,
                    target_lengths
                )

                self._amp_scaler.scale(loss).backward()
                # Unscale prima del clipping
                self._amp_scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self._amp_scaler.step(self.optimizer)
                self._amp_scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(
                    outputs.log_softmax(2),
                    targets,
                    input_lengths,
                    target_lengths
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def validate(self) -> float:
        """
        Validation.
        
        Returns:
            Average validation loss
        """
        self.model.eval()
        
        total_loss = 0.0
        num_batches = 0

        total_edits = 0
        total_chars = 0
        exact_matches = 0
        near1_matches = 0  # edit distance <= 1
        near2_matches = 0  # edit distance <= 2
        total_samples = 0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation")
            
            for images, targets, input_lengths, target_lengths in pbar:
                # Move to device
                images = images.to(self.device)
                targets = targets.to(self.device)
                input_lengths = input_lengths.to(self.device)
                target_lengths = target_lengths.to(self.device)
                
                # Forward (AMP opzionale anche in validation)
                if self.use_amp:
                    with torch.amp.autocast('cuda', dtype=torch.float16):
                        outputs = self.model(images)
                else:
                    outputs = self.model(images)
                
                # Loss
                loss = self.criterion(
                    outputs.float().log_softmax(2),
                    targets,
                    input_lengths,
                    target_lengths
                )
                
                total_loss += loss.item()
                num_batches += 1

                # Metrics (greedy decode)
                # outputs: [seq_len, batch, num_classes]
                preds = outputs.argmax(2)  # [seq_len, batch]
                batch_size = preds.shape[1]

                gt_texts = self._targets_to_texts(targets, target_lengths)
                for b in range(batch_size):
                    pred_indices = preds[:, b].detach().cpu().numpy().tolist()
                    pred_text = self.config.indices_to_text(pred_indices)
                    gt_text = gt_texts[b]

                    total_samples += 1
                    if pred_text == gt_text:
                        exact_matches += 1

                    ed = self._edit_distance(pred_text, gt_text)
                    total_edits += ed
                    if ed <= 1:
                        near1_matches += 1
                    if ed <= 2:
                        near2_matches += 1
                    total_chars += max(1, len(gt_text))
                
                pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / num_batches

        cer = (float(total_edits) / float(total_chars)) if total_chars > 0 else 1.0
        acc = (float(exact_matches) / float(total_samples)) if total_samples > 0 else 0.0
        acc_ed1 = (float(near1_matches) / float(total_samples)) if total_samples > 0 else 0.0
        acc_ed2 = (float(near2_matches) / float(total_samples)) if total_samples > 0 else 0.0
        self.last_val_metrics = {
            'cer': cer,
            'acc': acc,
            'acc_ed1': acc_ed1,
            'acc_ed2': acc_ed2,
            'samples': int(total_samples),
        }
        return avg_loss
    
    def train(self):
        """Esegue training completo."""
        print("\n" + "="*60)
        print("🚀 INIZIO TRAINING CRNN")
        print("="*60)
        print(f"Epochs: {self.epochs}")
        print(f"Batch Size: {self.batch_size}")
        print(f"Learning Rate: {self.learning_rate}")
        print(f"Device: {self.device}")
        print(f"Train Samples: {len(self.train_loader.dataset)}")
        print(f"Val Samples: {len(self.val_loader.dataset)}")
        print("="*60 + "\n")

        # Live plots window
        self._init_live_plots()
        
        for epoch in range(1, self.epochs + 1):
            print(f"\n📅 Epoch {epoch}/{self.epochs}")
            
            # Train
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss = self.validate()
            self.val_losses.append(val_loss)

            # Track metrics
            self.epochs_ran.append(epoch)
            
            # Scheduler step
            self.scheduler.step(val_loss)
            
            # Print metrics
            current_lr = self.optimizer.param_groups[0]['lr']
            self.lrs.append(float(current_lr))
            print(f"\n📊 Epoch {epoch} Results:")
            print(f"   Train Loss: {train_loss:.4f}")
            print(f"   Val Loss:   {val_loss:.4f}")
            print(f"   LR:         {current_lr:.6f}")

            # Extra metrics
            if self.last_val_metrics:
                acc = float(self.last_val_metrics.get('acc', 0.0))
                cer = float(self.last_val_metrics.get('cer', 1.0))
                acc_ed1 = float(self.last_val_metrics.get('acc_ed1', 0.0))
                acc_ed2 = float(self.last_val_metrics.get('acc_ed2', 0.0))
                self.val_accs.append(acc)
                self.val_cers.append(cer)
                print(f"   Val Acc:    {acc:.4f}")
                print(f"   Val CER:    {cer:.4f}")
                print(f"   Val Acc≤1:  {acc_ed1:.4f} (edit distance ≤ 1)")
                print(f"   Val Acc≤2:  {acc_ed2:.4f} (edit distance ≤ 2)")
            else:
                self.val_accs.append(0.0)
                self.val_cers.append(1.0)

            # Live plot update (per epoca)
            self._update_live_plots()
            
            # VRAM usage
            if torch.cuda.is_available():
                vram_used = torch.cuda.max_memory_allocated() / 1e9
                print(f"   VRAM Peak:  {vram_used:.2f} GB")
                torch.cuda.reset_peak_memory_stats()
            
            # Save last weights
            self.save_checkpoint(
                epoch,
                val_loss,
                self.config.CRNN_LAST_WEIGHTS
            )
            
            # Save best weights
            if val_loss < self.best_val_loss:
                print(f"   ✅ Nuovo best model! (val_loss: {val_loss:.4f})")
                self.best_val_loss = val_loss
                self.save_checkpoint(
                    epoch,
                    val_loss,
                    self.config.CRNN_BEST_WEIGHTS
                )
        
        print("\n" + "="*60)
        print("✅ TRAINING COMPLETATO")
        print("="*60)
        print(f"Best Val Loss: {self.best_val_loss:.4f}")
        print(f"Best Weights: {self.config.CRNN_BEST_WEIGHTS}")
        print(f"Last Weights: {self.config.CRNN_LAST_WEIGHTS}")
        print("="*60 + "\n")

        # Close live plots window (se aperta)
        self._close_live_plots()

        # Save artifacts (history + plots)
        self._save_training_history()
        self._save_training_plots()
    
    def save_checkpoint(self, epoch: int, loss: float, filepath: str):
        """
        Salva checkpoint modello.
        
        Args:
            epoch: Numero epoch
            loss: Loss value
            filepath: Path output
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': loss,
            'config': {
                'img_height': self.config.CRNN_IMG_HEIGHT,
                'img_width': self.config.CRNN_IMG_WIDTH,
                'num_classes': self.config.NUM_CLASSES,
                'charset': self.config.CHARSET
            }
        }
        
        torch.save(checkpoint, filepath)
    
    def load_checkpoint(self, filepath: str, load_optimizer_state: bool = True):
        """
        Carica checkpoint.
        
        Args:
            filepath: Path checkpoint
        """
        checkpoint = torch.load(filepath, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        if load_optimizer_state and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        print(f"✅ Checkpoint caricato da: {filepath}")
        print(f"   Epoch: {checkpoint['epoch']}")
        print(f"   Loss: {checkpoint['loss']:.4f}")
        if not load_optimizer_state:
            print("   Optimizer: reset (fine-tune mode)")


def train_crnn_from_crops(
    crops_dir: str,
    batch_size: int = 32,
    epochs: int = 50,
    learning_rate: float = 1e-3,
    augment_preset: str = 'medium',
    resume_from: Optional[str] = None,
    load_optimizer_state: bool = False,
    live_plots: bool = True,
    live_plot_update_every: int = 1,
    allow_cpu: bool = False,
):
    """
    Funzione helper per avviare training CRNN.
    
    Args:
        crops_dir: Directory crop targhe
        batch_size: Batch size
        epochs: Numero epochs
        learning_rate: Learning rate
        augment_preset: Preset augmentation ('light', 'medium', 'heavy')
    """
    trainer = CRNNTrainer(
        crops_dir=crops_dir,
        batch_size=batch_size,
        learning_rate=learning_rate,
        epochs=epochs,
        augment_preset=augment_preset,
        live_plots=bool(live_plots),
        live_plot_update_every=int(live_plot_update_every),
        allow_cpu=bool(allow_cpu),
    )

    if resume_from:
        ckpt = Path(resume_from)
        if ckpt.exists():
            print(f"\n🔁 Fine-tune / resume da checkpoint: {ckpt}")
            trainer.load_checkpoint(str(ckpt), load_optimizer_state=bool(load_optimizer_state))
        else:
            print(f"⚠️  Checkpoint non trovato: {ckpt} (procedo da zero)")
    
    trainer.train()


if __name__ == "__main__":
    # Test training
    print("🧪 Test CRNNTrainer\n")
    
    test_crops_dir = "outputs/crops"
    
    if Path(test_crops_dir).exists():
        train_crnn_from_crops(
            crops_dir=test_crops_dir,
            batch_size=16,
            epochs=2
        )
    else:
        print(f"⚠️  Directory crop non trovata: {test_crops_dir}")
        print("Esegui prima: python main.py -> [1] Genera dataset OCR")
