"""
Augmentation avanzate per OCR targhe
Simula condizioni reali: blur, luminosità, rumore, prospettiva, occlusioni

NOVITÀ: AntiInversionAugmentation per prevenire inversione sequenze numeriche
"""
import cv2
import numpy as np
from typing import Optional, Tuple
import albumentations as A
import inspect
from albumentations.core.transforms_interface import ImageOnlyTransform


class AntiInversionTransform(ImageOnlyTransform):
    """
    Trasformazione custom per prevenire inversione sequenze numeriche.
    
    Strategia:
    1. NON applica mai flip orizzontale (causa principale inversioni)
    2. Enfatizza contrasto nella zona centrale (dove stanno i numeri)
    3. Applica blur selettivo solo ai bordi laterali
    """
    
    def __init__(self, enhance_center: bool = True, blur_edges: bool = True, always_apply=False, p=0.5):
        super().__init__(always_apply, p)
        self.enhance_center = enhance_center
        self.blur_edges = blur_edges
    
    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        """Applica trasformazione anti-inversione."""
        if img is None or img.size == 0:
            return img
        
        h, w = img.shape[:2]
        result = img.copy()
        
        # 1. Enfatizza zona centrale (numeri) con CLAHE locale
        if self.enhance_center and w > 40:
            # Zona centrale: caratteri 2,3,4 (numeri)
            center_start = int(w * 0.25)
            center_end = int(w * 0.75)
            
            if len(result.shape) == 3:
                # BGR/RGB
                center_crop = result[:, center_start:center_end]
                gray_center = cv2.cvtColor(center_crop, cv2.COLOR_BGR2GRAY)
            else:
                # Grayscale
                gray_center = result[:, center_start:center_end]
            
            # CLAHE aggressivo solo sui numeri
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
            enhanced_center = clahe.apply(gray_center)
            
            # Ripristina
            if len(result.shape) == 3:
                result[:, center_start:center_end, 0] = enhanced_center
                result[:, center_start:center_end, 1] = enhanced_center
                result[:, center_start:center_end, 2] = enhanced_center
            else:
                result[:, center_start:center_end] = enhanced_center
        
        # 2. Blur leggero ai bordi (lettere) per forzare focus sui numeri
        if self.blur_edges and w > 40:
            edge_width = int(w * 0.20)
            
            # Blur bordo sinistro
            if len(result.shape) == 3:
                result[:, :edge_width] = cv2.GaussianBlur(
                    result[:, :edge_width], (3, 3), 0
                )
                # Blur bordo destro
                result[:, -edge_width:] = cv2.GaussianBlur(
                    result[:, -edge_width:], (3, 3), 0
                )
            else:
                result[:, :edge_width] = cv2.GaussianBlur(
                    result[:, :edge_width], (3, 3), 0
                )
                result[:, -edge_width:] = cv2.GaussianBlur(
                    result[:, -edge_width:], (3, 3), 0
                )
        
        return result
    
    def get_transform_init_args_names(self):
        return ("enhance_center", "blur_edges")


class PlateAugmentation:
    """
    Pipeline augmentation per crop targhe OCR.
    
    Simula condizioni reali:
    - Qualità immagine (blur, rumore, compressione JPEG)
    - Illuminazione (luminosità, contrasto, gamma)
    - Geometria (rotazione, prospettiva)
    - Occlusioni (cutout, ombre)
    """
    
    def __init__(
        self,
        preset: str = 'medium',
        img_height: int = 32,
        img_width: int = 128
    ):
        """
        Args:
            preset: Preset augmentation ('light', 'medium', 'heavy')
            img_height: Altezza target immagine
            img_width: Larghezza target immagine
        """
        self.preset = preset
        self.img_height = img_height
        self.img_width = img_width
        
        # Crea pipeline albumentations
        self.transform = self._build_pipeline(preset)

    @staticmethod
    def _gauss_noise_from_var_limit(var_limit: Tuple[float, float], p: float) -> A.BasicTransform:
        """Compat helper: albumentations v1 used var_limit; v2 uses std_range."""
        var_low, var_high = var_limit
        # Convert variance-in-pixel-units -> std normalized to [0,1] (assuming uint8 0..255)
        std_range = (float(np.sqrt(var_low)) / 255.0, float(np.sqrt(var_high)) / 255.0)
        try:
            return A.GaussNoise(std_range=std_range, p=p)
        except TypeError:
            return A.GaussNoise(var_limit=var_limit, p=p)

    @staticmethod
    def _jpeg_compression(quality_lower: int, quality_upper: int, p: float) -> A.BasicTransform:
        """Compat helper: albumentations v2 uses quality_range + compression_type string."""
        try:
            return A.ImageCompression(
                compression_type="jpeg",
                quality_range=(int(quality_lower), int(quality_upper)),
                p=p,
            )
        except TypeError:
            # albumentations v1.x
            compression_type = None
            if hasattr(A.ImageCompression, "ImageCompressionType"):
                compression_type = A.ImageCompression.ImageCompressionType.JPEG

            kwargs = {
                "quality_lower": int(quality_lower),
                "quality_upper": int(quality_upper),
                "p": p,
            }
            if compression_type is not None:
                kwargs["compression_type"] = compression_type
            return A.ImageCompression(**kwargs)
    
    def _build_pipeline(self, preset: str) -> A.Compose:
        """
        Costruisce pipeline augmentation basata su preset.
        
        Args:
            preset: 'light', 'medium', 'heavy'
            
        Returns:
            Pipeline albumentations
        """
        if preset == 'light':
            return self._light_pipeline()
        elif preset == 'medium':
            return self._medium_pipeline()
        elif preset == 'heavy':
            return self._heavy_pipeline()
        else:
            raise ValueError(f"Preset invalido: {preset}. Usa 'light', 'medium', 'heavy'")
    
    def _light_pipeline(self) -> A.Compose:
        """Pipeline leggera per training base."""
        return A.Compose([
            # IMPORTANTE: NO HorizontalFlip - causerebbe inversione sequenze (012→210)
            
            # Blur leggero
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 5), p=0.3),
                A.MedianBlur(blur_limit=3, p=0.2),
            ], p=0.3),
            
            # Luminosità/Contrasto
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5
            ),
            
            # Rumore leggero
            self._gauss_noise_from_var_limit((5.0, 15.0), p=0.2),
            
            # Gamma
            A.RandomGamma(gamma_limit=(85, 115), p=0.3),
        ])
    
    def _medium_pipeline(self) -> A.Compose:
        """Pipeline media - bilanciata per produzione."""
        return A.Compose([
            # ANTI-INVERSIONE: Enfatizza numeri centrali
            AntiInversionTransform(
                enhance_center=True,
                blur_edges=True,
                p=0.4
            ),
            
            # Blur variato
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 7), p=0.4),
                A.MedianBlur(blur_limit=5, p=0.3),
                A.MotionBlur(blur_limit=5, p=0.3),
            ], p=0.5),
            
            # Luminosità/Contrasto/Gamma
            A.OneOf([
                A.RandomBrightnessContrast(
                    brightness_limit=0.3,
                    contrast_limit=0.3,
                    p=0.5
                ),
                A.RandomGamma(gamma_limit=(75, 125), p=0.3),
                A.CLAHE(clip_limit=2.0, p=0.2),
            ], p=0.6),
            
            # Rumore
            A.OneOf([
                self._gauss_noise_from_var_limit((10.0, 30.0), p=0.4),
                A.ISONoise(
                    color_shift=(0.01, 0.05),
                    intensity=(0.1, 0.3),
                    p=0.3
                ),
            ], p=0.4),
            
            # Compressione JPEG
            self._jpeg_compression(quality_lower=70, quality_upper=95, p=0.3),
            
            # Rotazione piccola
            self._alb(A.Rotate,
                limit=2,  # ±2 gradi
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                p=0.3
            ),

            # Affine (shear/translate) per simulare riprese laterali
            self._alb(A.Affine,
                scale=(0.92, 1.08),
                translate_percent=(-0.06, 0.06),
                shear=(-10, 10),
                rotate=(-2, 2),
                cval=0,
                mode=cv2.BORDER_CONSTANT,
                p=0.25
            ),
            
            # Prospettiva lieve
            A.Perspective(
                scale=(0.02, 0.05),
                p=0.2
            ),
            
            # Cutout piccolo (occlusioni)
            self._alb(A.CoarseDropout,
                num_holes_range=(1, 2),
                hole_height_range=(4, 8),
                hole_width_range=(4, 8),
                fill=0,
                p=0.2
            ),
        ])
    
    def _heavy_pipeline(self) -> A.Compose:
        """Pipeline pesante - augmentation aggressive per robustezza massima."""
        return A.Compose([            # ANTI-INVERSIONE: Enfatizza numeri centrali (sempre attivo in heavy)
            AntiInversionTransform(
                enhance_center=True,
                blur_edges=True,
                p=0.6
            ),
                        # Blur forte
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 9), p=0.4),
                A.MedianBlur(blur_limit=7, p=0.3),
                A.MotionBlur(blur_limit=7, p=0.3),
                A.Defocus(radius=(1, 3), alias_blur=(0.1, 0.3), p=0.2),
            ], p=0.6),
            
            # Luminosità/Contrasto aggressive
            A.OneOf([
                A.RandomBrightnessContrast(
                    brightness_limit=0.4,
                    contrast_limit=0.4,
                    p=0.5
                ),
                A.RandomGamma(gamma_limit=(60, 140), p=0.3),
                A.CLAHE(clip_limit=3.0, p=0.3),
                A.Equalize(p=0.2),
            ], p=0.7),
            
            # Rumore pesante
            A.OneOf([
                self._gauss_noise_from_var_limit((15.0, 50.0), p=0.4),
                A.ISONoise(
                    color_shift=(0.01, 0.10),
                    intensity=(0.2, 0.5),
                    p=0.3
                ),
                A.MultiplicativeNoise(multiplier=(0.9, 1.1), p=0.3),
            ], p=0.5),
            
            # Compressione JPEG forte
            self._jpeg_compression(quality_lower=50, quality_upper=95, p=0.4),
            
            self._alb(A.Rotate,
                limit=3,  # ±3 gradi
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                p=0.4
            ),

            # Affine più aggressivo per targhe riprese lateralmente
            self._alb(A.Affine,
                scale=(0.88, 1.12),
                translate_percent=(-0.08, 0.08),
                shear=(-14, 14),
                rotate=(-3, 3),
                cval=0,
                mode=cv2.BORDER_CONSTANT,
                p=0.35
            ),
            
            # Prospettiva
            A.Perspective(
                scale=(0.04, 0.12),
                p=0.3
            ),
            
            # Occlusioni multiple
            self._alb(A.CoarseDropout,
                num_holes_range=(1, 3),
                hole_height_range=(4, 12),
                hole_width_range=(4, 12),
                fill=0,
                p=0.3
            ),
            
            # Shadow simulation
            self._alb(A.RandomShadow,
                shadow_roi=(0, 0, 1, 1),
                num_shadows_limit=(1, 2),
                shadow_dimension=3,
                p=0.2
            ),
            
            # Elastic transform (deformazioni)
            self._alb(A.ElasticTransform,
                alpha=1,
                sigma=10,
                p=0.1
            ),
        ])

    @staticmethod
    def _alb(transform_cls, **kwargs):
        """Istanzia un transform Albumentations filtrando kwargs non supportati.

        Utile per compatibilità tra versioni (es. Albumentations v2).
        """
        try:
            sig = inspect.signature(transform_cls)
            filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
            return transform_cls(**filtered)
        except Exception:
            return transform_cls(**kwargs)
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        """
        Applica augmentation a immagine.
        
        Args:
            image: Immagine grayscale [H, W] o BGR [H, W, 3]
            
        Returns:
            Immagine augmentata
        """
        # Converti a RGB se grayscale (albumentations richiede 3 canali)
        if len(image.shape) == 2:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            image_rgb = image
        
        # Applica augmentation
        augmented = self.transform(image=image_rgb)
        image_aug = augmented['image']
        
        # Riconverti a grayscale se input era grayscale
        if len(image.shape) == 2:
            image_aug = cv2.cvtColor(image_aug, cv2.COLOR_RGB2GRAY)
        
        return image_aug


class CustomAugmentation:
    """
    Augmentation custom configurabili manualmente.
    Per controllo fine su ogni trasformazione.
    """
    
    @staticmethod
    def motion_blur(
        image: np.ndarray,
        kernel_size: int = 5,
        angle: Optional[float] = None
    ) -> np.ndarray:
        """
        Motion blur direzionale.
        Simula movimento camera/veicolo.
        
        Args:
            image: Input image
            kernel_size: Dimensione kernel
            angle: Angolo blur (None = random)
            
        Returns:
            Blurred image
        """
        if angle is None:
            angle = np.random.uniform(0, 360)
        
        # Crea kernel motion blur
        kernel = np.zeros((kernel_size, kernel_size))
        kernel[int((kernel_size - 1) / 2), :] = np.ones(kernel_size)
        kernel = cv2.warpAffine(
            kernel,
            cv2.getRotationMatrix2D(
                (kernel_size / 2 - 0.5, kernel_size / 2 - 0.5),
                angle,
                1.0
            ),
            (kernel_size, kernel_size)
        )
        kernel = kernel / kernel.sum()
        
        return cv2.filter2D(image, -1, kernel)
    
    @staticmethod
    def rain_drops(
        image: np.ndarray,
        num_drops: int = 5,
        drop_length: int = 10
    ) -> np.ndarray:
        """
        Simula gocce pioggia/sporco su immagine.
        
        Args:
            image: Input image
            num_drops: Numero gocce
            drop_length: Lunghezza gocce
            
        Returns:
            Image con gocce
        """
        output = image.copy()
        h, w = image.shape[:2]
        
        for _ in range(num_drops):
            # Posizione random
            x = np.random.randint(0, w)
            y = np.random.randint(0, h)
            
            # Direzione random
            angle = np.random.uniform(-30, 30)
            length = np.random.randint(drop_length // 2, drop_length)
            
            # Calcola endpoint
            x2 = int(x + length * np.cos(np.radians(angle)))
            y2 = int(y + length * np.sin(np.radians(angle)))
            
            # Clip bounds
            x2 = np.clip(x2, 0, w - 1)
            y2 = np.clip(y2, 0, h - 1)
            
            # Disegna goccia (scurisce area)
            cv2.line(output, (x, y), (x2, y2), 0, 1)
        
        return output
    
    @staticmethod
    def pixel_dropout(
        image: np.ndarray,
        dropout_prob: float = 0.01
    ) -> np.ndarray:
        """
        Dropout random pixel (dead pixels).
        
        Args:
            image: Input image
            dropout_prob: Probabilità dropout per pixel
            
        Returns:
            Image con pixel dropout
        """
        mask = np.random.random(image.shape[:2]) < dropout_prob
        output = image.copy()
        output[mask] = 0
        return output
    
    @staticmethod
    def jpeg_artifacts(
        image: np.ndarray,
        quality: int = 70
    ) -> np.ndarray:
        """
        Simula artefatti compressione JPEG.
        
        Args:
            image: Input image
            quality: Qualità JPEG (1-100)
            
        Returns:
            Compressed image
        """
        # Encode/decode JPEG
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, encoded = cv2.imencode('.jpg', image, encode_param)
        decoded = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
        return decoded
    
    @staticmethod
    def chromatic_aberration(
        image: np.ndarray,
        shift: int = 2
    ) -> np.ndarray:
        """
        Simula aberrazione cromatica (lens distortion).
        
        Args:
            image: Input image BGR
            shift: Shift pixel per canale
            
        Returns:
            Image con aberrazione
        """
        if len(image.shape) != 3:
            return image  # Solo per immagini colore
        
        h, w = image.shape[:2]
        output = np.zeros_like(image)
        
        # Shift canali
        output[:, :, 0] = np.roll(image[:, :, 0], shift, axis=1)  # B
        output[:, :, 1] = image[:, :, 1]  # G (no shift)
        output[:, :, 2] = np.roll(image[:, :, 2], -shift, axis=1)  # R
        
        return output


def create_augmentation_pipeline(
    preset: str = 'medium',
    img_height: int = 32,
    img_width: int = 128
) -> PlateAugmentation:
    """
    Factory function per creare pipeline augmentation.
    
    Args:
        preset: 'light', 'medium', 'heavy'
        img_height: Altezza target
        img_width: Larghezza target
        
    Returns:
        Pipeline augmentation
    """
    return PlateAugmentation(preset, img_height, img_width)


# Presets configurazioni
AUGMENTATION_PRESETS = {
    'light': {
        'description': 'Augmentation leggera per training veloce',
        'use_case': 'Dataset pulito, poche variazioni'
    },
    'medium': {
        'description': 'Augmentation bilanciata per produzione',
        'use_case': 'Dataset reale, condizioni normali'
    },
    'heavy': {
        'description': 'Augmentation aggressiva per robustezza massima',
        'use_case': 'Dataset difficile, condizioni estreme'
    }
}


if __name__ == "__main__":
    """Test augmentation pipeline."""
    print("🧪 Test Augmentation Pipeline\n")
    
    # Crea immagine test
    test_image = np.random.randint(0, 255, (32, 128), dtype=np.uint8)
    
    print("📋 Presets disponibili:\n")
    for preset, info in AUGMENTATION_PRESETS.items():
        print(f"  {preset}:")
        print(f"    - {info['description']}")
        print(f"    - Use case: {info['use_case']}\n")
    
    # Test ogni preset
    for preset in ['light', 'medium', 'heavy']:
        print(f"🔧 Testing preset: {preset}")
        
        aug_pipeline = create_augmentation_pipeline(preset)
        
        # Applica augmentation
        augmented = aug_pipeline(test_image)
        
        print(f"   Input shape:  {test_image.shape}")
        print(f"   Output shape: {augmented.shape}")
        print(f"   ✅ OK\n")
    
    # Test custom augmentations
    print("🎨 Testing custom augmentations:")
    
    custom = CustomAugmentation()
    
    # Motion blur
    blurred = custom.motion_blur(test_image, kernel_size=5)
    print(f"   Motion blur: {blurred.shape} ✅")
    
    # Rain drops
    rain = custom.rain_drops(test_image, num_drops=5)
    print(f"   Rain drops: {rain.shape} ✅")
    
    # Pixel dropout
    dropout = custom.pixel_dropout(test_image, dropout_prob=0.01)
    print(f"   Pixel dropout: {dropout.shape} ✅")
    
    print("\n✅ All tests passed!")