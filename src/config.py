"""
Simple Configuration - No Complexity
"""
import torch
import os

class Config:
    # ============================================================
    # DATASET PATHS
    # ============================================================
    DATA_ROOT = os.path.join("datasets", "sullychen")
    IMAGES_DIR = os.path.join(DATA_ROOT, "data")
    LABELS_FILE = os.path.join(DATA_ROOT, "data.txt")
    
    # ============================================================
    # MODEL SAVE
    # ============================================================
    CHECKPOINT_DIR = "checkpoints"
    MODEL_SAVE_PATH = os.path.join(CHECKPOINT_DIR, "best_pilot.pth")
    
    # ============================================================
    # IMAGE SIZE (NVIDIA DAVE-2 Standard)
    # ============================================================
    IMAGE_HEIGHT = 66
    IMAGE_WIDTH = 200
    
    # ============================================================
    # TRAINING HYPERPARAMETERS (OPTIMIZED FOR STABILITY)
    # ============================================================
    BATCH_SIZE = 64         # Reduced for better gradients
    EPOCHS = 100
    LEARNING_RATE = 1e-4    # Conservative LR
    WEIGHT_DECAY = 1e-3     # Strong L2 regularization
    
    # ============================================================
    # EARLY STOPPING & SCHEDULER
    # ============================================================
    PATIENCE = 15            # Early stopping patience
    SCHEDULER_PATIENCE = 3  # LR reduction patience
    MIN_LR = 1e-7           # Minimum learning rate
    
    # ============================================================
    # DEVICE
    # ============================================================
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Debug GPU
    if DEVICE == "cuda":
        print(f"✅ GPU Available: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ GPU NOT AVAILABLE - Using CPU (training will be SLOW!)")
        print("   Install PyTorch with CUDA:")
        print("   pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --index-url https://download.pytorch.org/whl/cu118")