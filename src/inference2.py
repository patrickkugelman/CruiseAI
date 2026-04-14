import sys
import os
sys.path.append(os.getcwd())

import torch
import cv2
import numpy as np
from collections import deque
import time
import albumentations as A
from albumentations.pytorch import ToTensorV2
from ultralytics import YOLO

from src.config import Config
from src.model import CruisePilot

# ============================================================
# 🎯 TARGET MODEL
# ============================================================
# Aici setăm explicit să caute modelul nou, antrenat pe curbe
TARGET_MODEL_PATH = "checkpoints/best_pilot_advanced.pth"

# ============================================================
# VIDEO PLAYLIST
# ============================================================
VIDEO_PLAYLIST = [
    {"path": "test_video.mp4", "skip": 52, "name": "Highway Test"},
    {"path": "traffic_video.mp4", "skip": 0, "name": "Traffic Scene"}
]

# ============================================================
# CONFIGURATION - PROFESSIONAL SMOOTHING
# ============================================================
HISTORY_LEN = 40        # 40 frames (1.33s @ 30fps)
SMOOTHING_ALPHA = 0.93  # 0.93 (foarte smooth)
MAX_CHANGE = 0.012      # 0.69°/frame limită
VELOCITY_WEIGHT = 0.20  # Predicție redusă

# YOLO optimization
YOLO_SKIP_FRAMES = 2
YOLO_CONF = 0.4
DEBUG_MODE = True

# Brake thresholds
BRAKE_AREA_THRESHOLD = 0.12
CURVE_THRESHOLD = 0.12

class VideoInference:
    def __init__(self):
        self.device = Config.DEVICE
        
        print("="*70)
        print("🚗 CRUISE AI - ADVANCED INFERENCE")
        print("="*70)
        print(f"🎯 Target Model: {TARGET_MODEL_PATH}")
        print("="*70)

        # Playlist check
        print(f"📹 Playlist: {len(VIDEO_PLAYLIST)} videos")
        for i, video in enumerate(VIDEO_PLAYLIST, 1):
            status = "✅" if os.path.exists(video['path']) else "❌"
            print(f"   {i}. {status} {video['name']} ({video['path']})")

        print("\nLoading models...")
        
        # Load pilot model
        self.pilot = CruisePilot().to(self.device)
        
        # ✅ LOGICA DE ÎNCĂRCARE A MODELULUI NOU
        if os.path.exists(TARGET_MODEL_PATH):
            print(f"🚀 Loading ADVANCED weights from: {TARGET_MODEL_PATH}")
            weights = torch.load(TARGET_MODEL_PATH, map_location=self.device)
        elif os.path.exists(Config.MODEL_SAVE_PATH):
            print(f"⚠️ Advanced model not found yet. Falling back to: {Config.MODEL_SAVE_PATH}")
            weights = torch.load(Config.MODEL_SAVE_PATH, map_location=self.device)
        else:
            print(f"❌ No models found! Train first.")
            sys.exit(1)

        self.pilot.load_state_dict(weights)
        self.pilot.eval()
        print("✅ Pilot model loaded")
        
        # Load YOLO
        try:
            self.yolo = YOLO("yolov8n.pt")
            print("✅ YOLO model loaded")
        except:
            print("⚠️ YOLO not found, downloading...")
            self.yolo = YOLO("yolov8n.pt")
        
        # Setup transforms
        self.transform = A.Compose([
            A.Resize(66, 200),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        print("✅ Ready!\n")
    
    def reset_state(self):
        """Reset state for new video"""
        self.angle_history = deque(maxlen=HISTORY_LEN)
        self.current_steering = 0.0
        self.current_speed = 80.0
        self.cached_objects = []
        self.frame_count = 0
        
        # Kalman filter state
        self.velocity = 0.0
        self.last_filtered = 0.0
        
        # Flags
        self.last_brake_frame = -999
        self.last_curve_frame = -999
    
    def preprocess_image(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        transformed = self.transform(image=rgb)
        tensor = transformed['image'].unsqueeze(0).to(self.device)
        return tensor
    
    def smooth_steering_kalman(self, raw_angle):
        # Step 1: Add to history
        self.angle_history.append(raw_angle)
        
        # Step 2: Weighted Moving Average
        if len(self.angle_history) >= 5:
            weights = np.linspace(0.5, 1.0, len(self.angle_history))
            weights /= weights.sum()
            avg_angle = sum(a * w for a, w in zip(self.angle_history, weights))
        else:
            avg_angle = sum(self.angle_history) / len(self.angle_history)
        
        # Step 3: EMA
        alpha = SMOOTHING_ALPHA
        ema = alpha * self.current_steering + (1 - alpha) * avg_angle
        
        # Step 4: Velocity Estimation
        if len(self.angle_history) >= 5:
            recent = list(self.angle_history)[-5:]
            velocity = (recent[-1] - recent[0]) / 4.0
            self.velocity = 0.75 * self.velocity + 0.25 * velocity
            predicted = ema + self.velocity * VELOCITY_WEIGHT
        else:
            predicted = ema
        
        # Step 5: Rate Limiting
        delta = predicted - self.current_steering
        delta = np.clip(delta, -MAX_CHANGE, MAX_CHANGE)
        
        # Step 6: Apply
        filtered = self.current_steering + delta
        
        # Deadzone
        if abs(filtered - self.current_steering) < 0.006:
            filtered = self.current_steering
        
        # Stability check
        if abs(filtered - avg_angle) > 0.2:
            filtered = 0.7 * filtered + 0.3 * avg_angle
        
        self.last_filtered = filtered
        return filtered
    
    def detect_objects(self, frame):
        if self.frame_count % YOLO_SKIP_FRAMES == 0:
            results = self.yolo(frame, classes=[2,3,5,7], conf=YOLO_CONF, verbose=False)
            self.cached_objects = []
            
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    self.cached_objects.append({
                        'box': (x1, y1, x2, y2),
                        'class': int(box.cls[0]),
                        'conf': float(box.conf[0])
                    })
        return self.cached_objects
    
    def calculate_risk(self, objects, frame_shape):
        h, w = frame_shape[:2]
        frame_area = h * w
        risk = 0.0
        should_brake = False
        reason = ""
        brake_logged = False
        
        for obj in objects:
            x1, y1, x2, y2 = obj['box']
            area = (x2 - x1) * (y2 - y1)
            area_ratio = area / frame_area
            
            obj_center_x = (x1 + x2) / 2
            obj_center_y = (y1 + y2) / 2
            
            if area_ratio > BRAKE_AREA_THRESHOLD:
                risk = 1.0
                should_brake = True
                reason = "OBSTACLE VERY CLOSE"
                break
            
            is_centered = abs(obj_center_x - w/2) < w * 0.4
            is_low = obj_center_y > h * 0.4
            
            if is_centered and is_low and area_ratio > 0.05:
                risk = max(risk, 0.8)
                should_brake = True
                reason = f"OBJECT ON PATH ({area_ratio*100:.1f}%)"
        
        if abs(self.current_steering) > CURVE_THRESHOLD:
            risk = max(risk, 0.5)
            if not should_brake:
                reason = f"SHARP CURVE ({abs(self.current_steering)*57.2958:.1f}°)"
        
        return risk, should_brake, reason
    
    def update_speed(self, should_brake, reason):
        print_curve = self.frame_count > self.last_curve_frame + 10
        
        if should_brake and "VERY CLOSE" in reason:
            target = 0.0
        elif should_brake and "PATH" in reason:
            target = 30.0
        elif abs(self.current_steering) > CURVE_THRESHOLD:
            curve_factor = min(abs(self.current_steering) / 0.3, 1.0)
            target = 100.0 - (curve_factor * 60.0)
        else:
            target = 100.0
        
        alpha = 0.15 if should_brake else 0.03
        self.current_speed = self.current_speed * (1 - alpha) + target * alpha
    
    def draw_hud(self, frame, objects, risk, should_brake, reason, fps, video_name):
        h, w = frame.shape[:2]
        
        # Objects
        for obj in objects:
            x1, y1, x2, y2 = obj['box']
            area_ratio = ((x2-x1)*(y2-y1)) / (w*h)
            color = (0, 0, 255) if area_ratio > 0.15 else ((0, 165, 255) if area_ratio > 0.08 else (0, 255, 0))
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        
        # Steering Line
        angle_display = self.current_steering * 2.5
        line_len = 280
        cx, cy = w//2, h-10
        ex = int(cx + line_len * np.sin(angle_display))
        ey = int(cy - line_len * np.cos(angle_display))
        
        line_color = (0, 100, 255) if abs(self.current_steering) > 0.20 else ((0, 200, 255) if abs(self.current_steering) > 0.10 else (0, 255, 0))
        
        cv2.line(frame, (cx, cy), (ex, ey), (0, 0, 0), 16)
        cv2.line(frame, (cx, cy), (ex, ey), line_color, 10)
        cv2.circle(frame, (cx, cy), 8, (255, 255, 255), -1)
        
        # Panel
        cv2.rectangle(frame, (10, 10), (400, 250), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (400, 250), (100, 100, 100), 2)
        
        # Info
        cv2.putText(frame, "ADVANCED PILOT", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 255, 100), 2)
        speed_color = (255, 255, 255) if not should_brake else (0, 0, 255)
        cv2.putText(frame, f"{int(self.current_speed)} km/h", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.8, speed_color, 4)
        
        status, color = ("BRAKING", (0,0,255)) if should_brake else (("TURNING", (0,255,255)) if abs(self.current_steering) > 0.1 else ("CRUISING", (0,255,0)))
        cv2.putText(frame, status, (30, 145), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
        
        # Angle Info
        angle_deg = self.current_steering * 57.2958
        cv2.putText(frame, f"Angle: {angle_deg:+.1f}°", (30, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if should_brake and reason:
            cv2.putText(frame, reason[:30], (30, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
        cv2.putText(frame, f"FPS: {int(fps)}", (w-150, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        return frame
    
    def play_video(self, video_info):
        video_path = video_info['path']
        skip_seconds = video_info['skip']
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened(): return True
        
        self.reset_state()
        
        if skip_seconds > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(skip_seconds * cap.get(cv2.CAP_PROP_FPS)))
            
        fps_history = deque(maxlen=30)
        last_time = time.time()
        
        print(f"▶️ Playing: {video_info['name']}")
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            self.frame_count += 1
            tensor = self.preprocess_image(frame)
            
            with torch.no_grad():
                raw_angle = self.pilot(tensor).item()
            
            self.current_steering = self.smooth_steering_kalman(raw_angle)
            
            objects = self.detect_objects(frame)
            risk, should_brake, reason = self.calculate_risk(objects, frame.shape)
            self.update_speed(should_brake, reason)
            
            # Draw
            display = cv2.resize(frame, (1280, 720))
            
            # Scale objects for display
            sx, sy = 1280/frame.shape[1], 720/frame.shape[0]
            scaled_objs = []
            for obj in objects:
                x1, y1, x2, y2 = obj['box']
                scaled_objs.append({'box': (x1*sx, y1*sy, x2*sx, y2*sy)})

            now = time.time()
            fps_history.append(1.0 / (now - last_time) if now > last_time else 0)
            fps = sum(fps_history) / len(fps_history)
            last_time = now
            
            final = self.draw_hud(display, scaled_objs, risk, should_brake, reason, fps, video_info['name'])
            
            # 🔥 TITLU NOU PENTRU FERESTRĂ
            cv2.imshow("Cruise AI - ADVANCED MODEL", final)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): 
                cap.release()
                return False
            elif key == ord('n'):
                cap.release()
                return True
        
        cap.release()
        return True

    def run_playlist(self):
        for video in VIDEO_PLAYLIST:
            if not self.play_video(video): break
        cv2.destroyAllWindows()

if __name__ == "__main__":
    VideoInference().run_playlist()