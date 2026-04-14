import os
import cv2
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

class CruiseDataset(Dataset):
    """
    Unified Dataset for Self-Driving Car
    Handles Sully Chen + Udacity data with correct steering augmentation.
    """
    
    def __init__(self, config, mode='TRAINING'):
        """
        Args:
            config: Config object containing paths
            mode: 'TRAINING' or 'VALIDATION'
        """
        self.config = config
        self.mode = mode
        self.samples = []
        
        # Paths
        sully_root = os.path.join("datasets", "sullychen")
        udacity_root = os.path.join("datasets", "udacity")
        
        # ------------------------------------------------------------
        # 1. LOAD SULLY CHEN
        # ------------------------------------------------------------
        if os.path.exists(sully_root):
            self._load_sullychen(sully_root)
            
        # ------------------------------------------------------------
        # 2. LOAD UDACITY
        # ------------------------------------------------------------
        if os.path.exists(udacity_root):
            # Always load Left/Right images to maximize dataset size
            # We filter/augment later in __getitem__
            self._load_udacity(udacity_root, use_left_right=True, correction=0.2)
            
        # Summary
        if len(self.samples) == 0:
            print("❌ ERROR: No images found in datasets/sullychen or datasets/udacity")
        else:
            angles = [s[1] for s in self.samples]
            print(f"✅ Dataset ({mode}): {len(self.samples)} images loaded.")
            print(f"   Angle Mean: {np.mean(angles):.3f} | Std: {np.std(angles):.3f}")

        # ------------------------------------------------------------
        # 3. SETUP TRANSFORMS
        # ------------------------------------------------------------
        # Base transforms (Always apply: Resize -> Normalize -> Tensor)
        self.base_transform = A.Compose([
            A.Resize(66, 200),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        # Augmentations (Only brightness/shadows/noise here)
        # NOTE: We do FLIPS manually in __getitem__ to handle steering angle!
        self.aug_transform = A.Compose([
            A.RandomBrightnessContrast(p=0.4),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.MotionBlur(blur_limit=3, p=0.1),
        ])

    def _load_sullychen(self, root):
        path = os.path.join(root, "data.txt")
        img_dir = os.path.join(root, "data")
        
        if not os.path.exists(path): return
        
        with open(path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2: continue
                
                img_name = os.path.basename(parts[0])
                img_path = os.path.join(img_dir, img_name)
                
                try:
                    # SullyChen is usually in degrees or radians depending on version
                    # Assuming degrees if > 1.0, otherwise radians
                    raw_angle = float(parts[1].split(',')[0])
                    angle = np.deg2rad(raw_angle) if abs(raw_angle) > 1.5 else raw_angle
                    
                    self.samples.append((img_path, angle))
                except:
                    continue

    def _load_udacity(self, root, use_left_right=True, correction=0.2):
        csv_path = os.path.join(root, "driving_log.csv")
        if not os.path.exists(csv_path): return
        
        try:
            df = pd.read_csv(csv_path)
            for _, row in df.iterrows():
                # Center
                steering = float(row['steering']) * 0.436 # Normalized -1..1 to approx radians
                
                # Check paths (Udacity CSVs vary in formatting)
                center = row['center'].strip()
                self.samples.append((os.path.join(root, center), steering))
                
                if use_left_right:
                    left = row['left'].strip()
                    right = row['right'].strip()
                    
                    # Left cam = steer right (+ correction)
                    self.samples.append((os.path.join(root, left), steering + correction))
                    
                    # Right cam = steer left (- correction)
                    self.samples.append((os.path.join(root, right), steering - correction))
        except Exception as e:
            print(f"⚠️ Error loading Udacity CSV: {e}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, angle = self.samples[idx]
        
        # 1. Load Image
        image = cv2.imread(img_path)
        if image is None:
            # Fallback for corrupt images
            image = np.zeros((66, 200, 3), dtype=np.uint8)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
        # 2. Apply Augmentations (Only if TRAINING)
        # Since we use random_split in train.py, the 'mode' variable here 
        # is shared. But we can still apply logic if we wanted.
        # For simplicity in this fix, we apply random flips to everything 
        # OR we rely on the robustness of the model. 
        
        # CRITICAL FIX: Manual Horizontal Flip
        # We handle this manually to ensure angle is inverted correctly
        if self.mode == 'TRAINING' and np.random.rand() < 0.5:
            image = cv2.flip(image, 1) # 1 = horizontal flip
            angle = -angle             # Invert steering angle
            
        # Apply texture augmentations (Noise, Brightness)
        if self.mode == 'TRAINING':
            image = self.aug_transform(image=image)['image']
            
        # 3. Final Transform (Resize, Normalize, Tensor)
        image = self.base_transform(image=image)['image']
        
        # 4. Return
        return image, torch.tensor(angle, dtype=torch.float32)