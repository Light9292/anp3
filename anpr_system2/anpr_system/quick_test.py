#!/usr/bin/env python3
"""
Quick Test - Verifica configurazione sistema ANPR
"""
import sys
from pathlib import Path

print("🧪 ANPR System - Quick Test\n")
print("="*60)

# Test 1: Import modules
print("\n[1/5] Testing module imports...")
try:
    import torch
    import torchvision
    import cv2
    import numpy as np
    from ultralytics import YOLO
    import pandas as pd
    from tqdm import tqdm
    print("✅ All modules imported successfully")
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("\nRun: pip install -r requirements.txt")
    sys.exit(1)

# Test 2: PyTorch version
print("\n[2/5] Checking PyTorch...")
print(f"   PyTorch version: {torch.__version__}")
print(f"   Torchvision version: {torchvision.__version__}")

# Test 3: CUDA availability
print("\n[3/5] Checking CUDA...")
if torch.cuda.is_available():
    print(f"   ✅ CUDA available")
    print(f"   Device: {torch.cuda.get_device_name(0)}")
    print(f"   CUDA version: {torch.version.cuda}")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"   VRAM: {vram_gb:.2f} GB")
else:
    print("   ⚠️  CUDA not available")
    print("   Training CRNN will FAIL without GPU!")
    print("\nTo enable CUDA:")
    print("   1. Install NVIDIA drivers")
    print("   2. Install PyTorch with CUDA:")
    print("      pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")

# Test 4: Project modules
print("\n[4/5] Testing project modules...")
try:
    from modules.utils import ANPRConfig
    from modules.yolo_detector import YOLOPlateDetector
    from modules.crnn_model import create_crnn
    from modules.dataset import PlateOCRDataset
    from modules.crnn_trainer import CRNNTrainer
    from modules.inference import ANPRPipeline
    print("✅ Project modules OK")
except ImportError as e:
    print(f"❌ Project module error: {e}")
    sys.exit(1)

# Test 5: CRNN model creation
print("\n[5/5] Testing CRNN model...")
try:
    model = create_crnn()
    
    # Test forward pass
    x = torch.randn(2, 1, 32, 128)
    with torch.no_grad():
        output = model(x)
    
    print(f"   ✅ Model created successfully")
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {output.shape}")
    
    # Count parameters
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Parameters: {params:,}")
    
except Exception as e:
    print(f"❌ Model test failed: {e}")
    sys.exit(1)

# Summary
print("\n" + "="*60)
print("✅ SYSTEM CHECK PASSED")
print("="*60)
print("\nYou can now:")
print("  1. Prepare your YOLO model (.pt or .onnx)")
print("  2. Prepare training images (filename = plate label)")
print("  3. Run: python main.py")
print("\nFor GPU training, ensure CUDA is available!")
print("="*60 + "\n")
