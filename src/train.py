"""
Simple Training Script - No Complexity
"""
import sys
import os
sys.path.append(os.getcwd())

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split  # ✅ Added for manual split
from tqdm import tqdm
import math

from src.config import Config
# ✅ CHANGED: Importăm clasa direct, nu funcția care făcea split-ul greșit
from src.dataset import CruiseDataset 
from src.model import CruisePilot

# Try to import utils, if not available, define seed_everything here
try:
    from src.utils import seed_everything
except ImportError:
    def seed_everything(seed=42):
        import random
        import numpy as np
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        print(f"✅ Random seed set to: {seed}")


def train_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    
    loop = tqdm(loader, desc="Training")
    for images, angles in loop:
        images = images.to(device)
        angles = angles.to(device)
        
        # Forward
        optimizer.zero_grad()
        predictions = model(images).squeeze()
        loss = criterion(predictions, angles)
        
        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        
        total_loss += loss.item()
        loop.set_postfix(loss=f"{loss.item():.5f}")
    
    return total_loss / len(loader)


def validate(model, loader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    count = 0
    
    with torch.no_grad():
        for images, angles in loader:
            images = images.to(device)
            angles = angles.to(device)
            
            predictions = model(images).squeeze()
            loss = criterion(predictions, angles)
            
            total_loss += loss.item()
            total_mae += torch.abs(predictions - angles).sum().item()
            count += angles.numel()
    
    avg_loss = total_loss / len(loader)
    avg_mae = total_mae / count if count > 0 else 0.0
    
    return avg_loss, avg_mae


def main():
    # Setup
    seed_everything(42)
    config = Config()
    
    print("="*70)
    print("🚗 CRUISE AI - SIMPLE TRAINING (FIXED)")
    print("="*70)
    print(f"Device: {config.DEVICE}")
    if config.DEVICE == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("="*70)
    
    # Create checkpoint dir
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    
    # ---------------------------------------------------------
    # 📂 DATA LOADING (FIXED SECTION)
    # ---------------------------------------------------------
    print("\n📂 Loading dataset...")
    
    # 1. Instanțiem dataset-ul O SINGURĂ DATĂ (Full Dataset)
    # Folosim 'TRAINING' pentru a încărca toate datele fără filtre agresive inițial
    full_dataset = CruiseDataset(config, mode='TRAINING')
    
    total_size = len(full_dataset)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size
    
    print(f"✅ Full Dataset Loaded: {total_size} images")
    print(f"   Split: Train={train_size} | Val={val_size}")

    # 2. Facem split-ul pe același obiect (garantează indici valizi)
    train_set, val_set = random_split(
        full_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # 3. Creăm DataLoaderii
    # Num_workers=0 este mai sigur pe Windows pentru debug. Poți pune 4 dacă merge stabil.
    train_loader = DataLoader(
        train_set, 
        batch_size=config.BATCH_SIZE, 
        shuffle=True, 
        num_workers=4, 
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_set, 
        batch_size=config.BATCH_SIZE, 
        shuffle=False, 
        num_workers=4, 
        pin_memory=True
    )
    # ---------------------------------------------------------

    # Create model
    print("\n🏗️ Building model...")
    model = CruisePilot().to(config.DEVICE)
    
    # Optimizer & Loss
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    criterion = nn.MSELoss()
    
    # Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=config.SCHEDULER_PATIENCE,
        min_lr=config.MIN_LR,
        verbose=True
    )
    
    print(f"\n⚙️ Config:")
    print(f"   Batch Size: {config.BATCH_SIZE}")
    print(f"   Learning Rate: {config.LEARNING_RATE}")
    print(f"   Weight Decay: {config.WEIGHT_DECAY}")
    print(f"   Epochs: {config.EPOCHS}")
    print(f"   Early Stopping Patience: {config.PATIENCE}")
    
    # Training loop
    print("\n🚀 Starting training...\n")
    
    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    
    for epoch in range(config.EPOCHS):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch+1}/{config.EPOCHS}")
        print(f"{'='*70}")
        
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, config.DEVICE)
        
        # Validate
        val_loss, val_mae = validate(model, val_loader, criterion, config.DEVICE)
        
        # Calculate metrics
        rmse_rad = math.sqrt(val_loss)
        rmse_deg = rmse_rad * 57.2958
        mae_deg = val_mae * 57.2958
        
        # Calculate gap
        gap = abs(train_loss - val_loss)
        gap_pct = (gap / val_loss * 100) if val_loss > 0 else 0
        
        # Print results
        print(f"\n📊 Results:")
        print(f"   Train Loss: {train_loss:.5f}")
        print(f"   Val Loss:   {val_loss:.5f}")
        print(f"   RMSE:       {rmse_rad:.4f} rad ({rmse_deg:.2f}°)")
        print(f"   MAE:        {val_mae:.4f} rad ({mae_deg:.2f}°)")
        print(f"   Gap:        {gap:.5f} ({gap_pct:.1f}%)")
        print(f"   LR:         {optimizer.param_groups[0]['lr']:.6f}")
        
        # Update scheduler
        scheduler.step(val_loss)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            patience_counter = 0
            
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
            print(f"   💾 Best model saved! (Epoch {best_epoch})")
        else:
            patience_counter += 1
            print(f"   ⏱️  No improvement ({patience_counter}/{config.PATIENCE})")
        
        # Early stopping
        if patience_counter >= config.PATIENCE:
            print(f"\n⏹️  Early stopping triggered!")
            print(f"   Best epoch: {best_epoch}")
            print(f"   Best val loss: {best_val_loss:.5f}")
            print(f"   Best RMSE: {math.sqrt(best_val_loss) * 57.2958:.2f}°")
            break
    
    print("\n" + "="*70)
    print("✅ Training complete!")
    print(f"   Best model: Epoch {best_epoch}")
    print(f"   Val Loss: {best_val_loss:.5f}")
    print(f"   RMSE: {math.sqrt(best_val_loss) * 57.2958:.2f}°")
    print(f"   Model saved: {config.MODEL_SAVE_PATH}")
    print("="*70)


if __name__ == "__main__":
    main()