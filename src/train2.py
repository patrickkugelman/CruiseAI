import sys
import os
import time
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm  # ✅ IMPORT NOU PENTRU BARA DE PROGRES

sys.path.append(os.getcwd())

from src.config import Config
from src.dataset import CruiseDataset
from src.model import CruisePilot

class ImprovedTrainer:
    def __init__(self):
        self.device = Config.DEVICE
        self.model = CruisePilot().to(self.device)
        
        # Load weights
        load_path = "checkpoints/best_pilot.pth"
        if os.path.exists(load_path):
            print(f"📥 Loading existing model from {load_path}")
            try:
                self.model.load_state_dict(torch.load(load_path, map_location=self.device))
                print(f"   ✅ Model restored! Starting fine-tuning form Epoch 100 state...")
            except Exception as e:
                print(f"   ⚠️ Error loading weights: {e}")
        else:
            print(f"❌ Could not find {load_path}. Starting fresh.")
        
        self.criterion = nn.SmoothL1Loss(reduction='none') 
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4, weight_decay=0.01)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-7, verbose=True
        )
        self.best_mae = float('inf')
        self.patience_counter = 0
        self.patience = 20 

    def weighted_loss(self, predictions, targets):
        loss_per_item = self.criterion(predictions, targets)
        weights = torch.where(
            torch.abs(targets) > 0.1, 
            torch.tensor(3.0).to(self.device),
            torch.tensor(1.0).to(self.device)
        )
        return (loss_per_item * weights).mean()

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        
        # ✅ AICI ESTE MODIFICAREA: Folosim tqdm
        loop = tqdm(train_loader, desc="Training", leave=False)
        
        for images, angles in loop:
            images = images.to(self.device)
            angles = angles.to(self.device)
            
            self.optimizer.zero_grad()
            predictions = self.model(images).squeeze()
            loss = self.weighted_loss(predictions, angles)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Actualizăm bara de progres cu loss-ul curent
            loop.set_postfix(loss=loss.item())
            
        return total_loss / len(train_loader)

    def validate(self, val_loader):
        self.model.eval()
        total_loss = 0
        total_mae = 0
        count = 0
        
        # Punem tqdm și la validare
        loop = tqdm(val_loader, desc="Validating", leave=False)
        
        with torch.no_grad():
            for images, angles in loop:
                images = images.to(self.device)
                angles = angles.to(self.device)
                
                predictions = self.model(images).squeeze()
                loss = nn.MSELoss()(predictions, angles)
                
                total_loss += loss.item()
                total_mae += torch.abs(predictions - angles).sum().item()
                count += angles.numel()
        
        return total_loss / len(val_loader), total_mae / count

    def run(self, train_loader, val_loader, epochs=50):
        print(f"\n🚀 STARTING FINE-TUNING (Target MAE < 5°)")
        print(f"   Base Model: best_pilot.pth")
        print(f"   Saving To:  checkpoints/best_pilot_advanced.pth")
        print("-" * 60)
        
        for epoch in range(epochs):
            start_time = time.time()
            
            # Train
            train_loss = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_mae = self.validate(val_loader)
            
            mae_deg = val_mae * 57.2958
            duration = time.time() - start_time
            current_lr = self.optimizer.param_groups[0]['lr']
            
            print(f"Epoch {epoch+1}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val MAE: {mae_deg:.2f}° | "
                  f"LR: {current_lr:.2e} | "
                  f"Time: {duration:.1f}s")
            
            self.scheduler.step(val_loss)
            
            if val_mae < self.best_mae:
                self.best_mae = val_mae
                self.patience_counter = 0
                torch.save(self.model.state_dict(), "checkpoints/best_pilot_advanced.pth")
                print(f"   💾 NEW BEST SAVED! ({mae_deg:.2f}°)")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print("\n⏹️ Early Stopping Triggered!")
                    break

def main():
    config = Config()
    print("\n📂 Loading Dataset...")
    full_dataset = CruiseDataset(config, mode='TRAINING')
    
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    train_set, val_set = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Num_workers=0 este cel mai sigur pe Windows
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False, num_workers=0)
    
    print(f"✅ Ready: {len(train_set)} train images | {len(val_set)} val images")
    
    trainer = ImprovedTrainer()
    trainer.run(train_loader, val_loader, epochs=50)

if __name__ == "__main__":
    main()