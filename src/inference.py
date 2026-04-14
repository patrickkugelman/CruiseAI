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
from src.UART import uart_brake, uart_cruise



# ============================================================
# SINGLE VIDEO
# ============================================================
VIDEO_PLAYLIST = [
    {"path": "traffic_video.mp4", "skip": 0, "name": "Traffic Scene"}
]

# ============================================================
# SMOOTHING PARAMETERS
# ============================================================
HISTORY_LEN = 40
SMOOTHING_ALPHA = 0.93
MAX_CHANGE = 0.012
VELOCITY_WEIGHT = 0.20

YOLO_SKIP_FRAMES = 2
YOLO_CONF = 0.4

DEBUG_MODE = False   # varianta simplă → fără spam debug

BRAKE_AREA_THRESHOLD = 0.12
CURVE_THRESHOLD = 0.12



class VideoInference:
    def __init__(self):
        self.device = Config.DEVICE

        print("="*70)
        print("🚗 CRUISE AI – UART SIMPLE EDITION")
        print("="*70)

        # Car steering model
        self.pilot = CruisePilot().to(self.device)

        if not os.path.exists(Config.MODEL_SAVE_PATH):
            print(f"❌ Model not found: {Config.MODEL_SAVE_PATH}")
            sys.exit(1)

        self.pilot.load_state_dict(
            torch.load(Config.MODEL_SAVE_PATH, map_location=self.device)
        )
        self.pilot.eval()
        print("✅ Pilot model loaded")

        # YOLO detections
        self.yolo = YOLO("yolov8n.pt")
        print("✅ YOLO model loaded")

        # Preprocessing
        self.transform = A.Compose([
            A.Resize(66, 200),
            A.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])


    def reset_state(self):
        self.angle_history = deque(maxlen=HISTORY_LEN)
        self.current_steering = 0.0
        self.current_speed = 80.0

        self.cached_objects = []
        self.frame_count = 0

        self.velocity = 0.0
        self.last_filtered = 0.0

        self.last_uart_frame = -999   # pentru anti-spam UART


    def preprocess_image(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        transformed = self.transform(image=rgb)
        return transformed['image'].unsqueeze(0).to(self.device)



    def smooth_steering_kalman(self, raw_angle):
        self.angle_history.append(raw_angle)

        # Weighted average
        if len(self.angle_history) >= 5:
            weights = np.linspace(0.5, 1.0, len(self.angle_history))
            weights /= weights.sum()
            avg_angle = sum(a*w for a, w in zip(self.angle_history, weights))
        else:
            avg_angle = sum(self.angle_history) / len(self.angle_history)

        # EMA smoothing
        ema = SMOOTHING_ALPHA * self.current_steering + (1-SMOOTHING_ALPHA) * avg_angle

        # Predict using velocity
        if len(self.angle_history) >= 5:
            recent = list(self.angle_history)[-5:]
            velocity = (recent[-1] - recent[0]) / 4.0
            self.velocity = 0.75*self.velocity + 0.25*velocity
            predicted = ema + self.velocity * VELOCITY_WEIGHT
        else:
            predicted = ema

        delta = np.clip(predicted - self.current_steering, -MAX_CHANGE, MAX_CHANGE)
        filtered = self.current_steering + delta

        # small deadzone
        if abs(filtered - self.current_steering) < 0.006:
            filtered = self.current_steering

        self.last_filtered = filtered
        return filtered



    def detect_objects(self, frame):
        if self.frame_count % YOLO_SKIP_FRAMES == 0:
            results = self.yolo(frame, conf=YOLO_CONF, verbose=False)
            self.cached_objects = []

            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    self.cached_objects.append({
                        "box": (x1,y1,x2,y2),
                        "class": int(box.cls[0]),
                        "conf": float(box.conf[0])
                    })

        return self.cached_objects



    def calculate_risk(self, objects, frame_shape):
        h, w = frame_shape[:2]
        area_frame = h * w

        for obj in objects:
            x1, y1, x2, y2 = obj["box"]
            area = (x2-x1)*(y2-y1)
            ratio = area / area_frame

            cx = (x1+x2)/2
            cy = (y1+y2)/2

            if ratio > BRAKE_AREA_THRESHOLD:
                return 1.0, True, "VERY CLOSE OBSTACLE"

            if abs(cx - w/2) < w*0.4 and cy > h*0.4 and ratio > 0.05:
                return 0.8, True, "OBJECT ON PATH"

        if abs(self.current_steering) > CURVE_THRESHOLD:
            return 0.5, False, "CURVE"

        return 0.0, False, ""


    def update_speed(self, should_brake, reason):
        if should_brake:
            target = 0.0
        else:
            target = 100.0

        alpha = 0.15 if should_brake else 0.03
        self.current_speed = self.current_speed*(1-alpha) + target*alpha



    # ================================
    # HUD COMPLET
    # ================================
    def draw_hud(self, frame, objects, risk, should_brake, reason, fps, video_name):
        h, w = frame.shape[:2]

        # Object boxes
        for obj in objects:
            x1, y1, x2, y2 = obj["box"]
            cv2.rectangle(frame,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,0),2)

        # Steering line
        cx, cy = w//2, h-10
        L = 260
        a = self.current_steering * 2.5
        ex = int(cx + L * np.sin(a))
        ey = int(cy - L * np.cos(a))
        cv2.line(frame,(cx,cy),(ex,ey),(0,255,0),8)

        # HUD panel
        overlay = frame.copy()
        cv2.rectangle(overlay,(10,10),(400,260),(0,0,0),-1)
        cv2.addWeighted(overlay,0.65,frame,0.35,0,frame)

        cv2.putText(frame,video_name,(25,40),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,(100,200,255),2)

        # Speed
        col = (0,0,255) if should_brake else (255,255,255)
        cv2.putText(frame,f"{int(self.current_speed)} km/h",(30,95),
                    cv2.FONT_HERSHEY_SIMPLEX,1.8,col,4)

        # Status
        status = "BRAKING" if should_brake else "CRUISING"
        col = (0,0,255) if should_brake else (0,255,0)
        cv2.putText(frame,status,(30,145),
                    cv2.FONT_HERSHEY_SIMPLEX,1.2,col,3)

        # Angle
        cv2.putText(frame,f"Angle: {self.current_steering*57.3:+.1f}°",(30,185),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

        # Reason
        if should_brake:
            cv2.putText(frame,reason,(30,230),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)

        # FPS
        cv2.putText(frame,f"FPS: {int(fps)}",(w-150,40),
                    cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)

        # RISK meter
        bar_x, bar_y = w-60, 100
        bar_w, bar_h = 40, 200
        cv2.rectangle(frame,(bar_x,bar_y),(bar_x+bar_w,bar_y+bar_h),(60,60,60),-1)

        fill = int(bar_h * min(risk,1.0))
        cv2.rectangle(frame,(bar_x,bar_y+bar_h-fill),(bar_x+bar_w,bar_y+bar_h),(0,0,255),-1)

        return frame



    # ==========================================
    # PLAY VIDEO
    # ==========================================
    def play_video(self, vid):
        path = vid["path"]
        skip = vid["skip"]
        name = vid["name"]

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print("❌ Cannot open video")
            return True

        self.reset_state()

        fps_cap = cap.get(cv2.CAP_PROP_FPS)
        if skip > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(skip*fps_cap))

        fps_history = deque(maxlen=30)
        last = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                return True

            self.frame_count += 1

            # Steering prediction
            img = self.preprocess_image(frame)
            with torch.no_grad():
                raw = self.pilot(img).item()

            self.current_steering = self.smooth_steering_kalman(raw)

            # YOLO detection
            objs = self.detect_objects(frame)

            # Risk
            risk, brake, reason = self.calculate_risk(objs, frame.shape)

            # Speed control
            self.update_speed(brake, reason)

            # UART control (simple)
            if self.frame_count > self.last_uart_frame + 12:  # ~4/sec
                if brake:
                    print("UART → BRAKE (STOP)")
                    uart_brake(port="COM3")
                else:
                    print("UART → CRUISE (MF)")
                    uart_cruise(port="COM3")
                self.last_uart_frame = self.frame_count

            # HUD
            disp = cv2.resize(frame,(1280,720))

            scaled = []
            sx = 1280/frame.shape[1]
            sy = 720/frame.shape[0]
            for ob in objs:
                x1,y1,x2,y2 = ob["box"]
                scaled.append({"box":(x1*sx,y1*sy,x2*sx,y2*sy)})

            now = time.time()
            fps_history.append(1/(now-last))
            last = now
            fps = sum(fps_history)/len(fps_history)

            final = self.draw_hud(disp, scaled, risk, brake, reason, fps, name)
            cv2.imshow("CruiseAI UART Edition", final)

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                return False
            if k == ord("n"):
                return True



    # ==========================================
    def run_playlist(self):
        for v in VIDEO_PLAYLIST:
            cont = self.play_video(v)
            if not cont:
                break
        cv2.destroyAllWindows()



if __name__ == "__main__":
    app = VideoInference()
    app.run_playlist()
