"""
Architettura CRNN per OCR targhe
"""
import torch
import torch.nn as nn
from typing import Tuple


class CRNN(nn.Module):
    """
    CRNN: Convolutional Recurrent Neural Network
    
    Architettura:
    - CNN: Estrae feature visive da immagine
    - RNN: Sequenza temporale caratteri
    - CTC: Connectionist Temporal Classification
    
    Input: [batch, 1, height, width]
    Output: [seq_len, batch, num_classes]
    """
    
    def __init__(
        self,
        img_height: int = 32,
        num_classes: int = 37,  # 26 lettere + 10 numeri + 1 blank
        rnn_hidden: int = 256,
        num_rnn_layers: int = 2
    ):
        """
        Args:
            img_height: Altezza immagine input
            num_classes: Numero classi (charset + blank)
            rnn_hidden: Dimensione hidden state RNN
            num_rnn_layers: Numero layer LSTM
        """
        super(CRNN, self).__init__()
        
        self.img_height = img_height
        self.num_classes = num_classes
        
        # CNN Feature Extractor
        # Input: [batch, 1, 32, 128]
        self.cnn = nn.Sequential(
            # Conv1: [batch, 64, 16, 64]
            nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv2: [batch, 128, 8, 32]
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv3: [batch, 256, 4, 16]
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # Conv4: [batch, 256, 4, 16]
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),  # Pool solo height
            
            # Conv5: [batch, 512, 2, 16]
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            
            # Conv6: [batch, 512, 1, 16]
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),
            # Pool finale per portare height a 1 (con input height=32)
            nn.MaxPool2d(kernel_size=(2, 1))
        )
        
        # Calcola dimensione feature map CNN
        # Dopo CNN: [batch, 512, 1, width//4]
        # Sequenza: width // 4
        self.cnn_output_height = 1
        self.cnn_output_channels = 512
        
        # RNN per sequenza
        # Input: [seq_len, batch, input_size]
        # Output: [seq_len, batch, hidden_size * 2] (bidirectional)
        self.rnn = nn.LSTM(
            input_size=self.cnn_output_channels * self.cnn_output_height,
            hidden_size=rnn_hidden,
            num_layers=num_rnn_layers,
            bidirectional=True,
            batch_first=False
        )
        
        # Linear layer per output CTC
        # Input: [seq_len, batch, hidden_size * 2]
        # Output: [seq_len, batch, num_classes]
        self.fc = nn.Linear(rnn_hidden * 2, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor [batch, 1, height, width]
            
        Returns:
            Output tensor [seq_len, batch, num_classes]
        """
        # CNN features
        # [batch, 1, 32, 128] -> [batch, 512, 1, 32]
        conv_features = self.cnn(x)
        
        # Reshape per RNN
        # [batch, 512, 1, 32] -> [batch, 512, 32]
        batch, channels, height, width = conv_features.size()
        conv_features = conv_features.squeeze(2)  # Rimuovi height=1
        
        # [batch, 512, 32] -> [batch, 32, 512]
        conv_features = conv_features.permute(0, 2, 1)
        
        # [batch, 32, 512] -> [32, batch, 512]
        conv_features = conv_features.permute(1, 0, 2)
        
        # RNN
        # [32, batch, 512] -> [32, batch, 512]
        rnn_out, _ = self.rnn(conv_features)
        
        # Linear
        # [32, batch, 512] -> [32, batch, num_classes]
        output = self.fc(rnn_out)
        
        return output


def create_crnn(
    img_height: int = 32,
    num_classes: int = 37,
    rnn_hidden: int = 256,
    num_rnn_layers: int = 2
) -> CRNN:
    """
    Factory function per creare modello CRNN.
    
    Args:
        img_height: Altezza immagine
        num_classes: Numero classi output
        rnn_hidden: Hidden size RNN
        num_rnn_layers: Numero layer LSTM
        
    Returns:
        Modello CRNN
    """
    model = CRNN(
        img_height=img_height,
        num_classes=num_classes,
        rnn_hidden=rnn_hidden,
        num_rnn_layers=num_rnn_layers
    )
    
    return model


def count_parameters(model: nn.Module) -> int:
    """Conta parametri trainable."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test architettura
    print("🧪 Test architettura CRNN\n")
    
    model = create_crnn()
    
    # Test forward
    batch_size = 4
    img_height = 32
    img_width = 128
    
    x = torch.randn(batch_size, 1, img_height, img_width)
    
    print(f"Input shape: {x.shape}")
    
    output = model(x)
    
    print(f"Output shape: {output.shape}")
    print(f"Parametri trainable: {count_parameters(model):,}")
    print(f"\nSeq length: {output.shape[0]}")
    print(f"Batch size: {output.shape[1]}")
    print(f"Num classes: {output.shape[2]}")
