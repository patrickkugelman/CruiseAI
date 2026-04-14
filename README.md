# CruiseAI — Autonomous Driving System

A real-time autonomous driving system combining deep learning-based lane following with object detection and physical vehicle control via UART.

## Features

- **Lane Following** — NVIDIA DAVE-2 inspired CNN predicts steering angle in real time
- **Object Detection** — YOLOv8n detects obstacles, pedestrians and vehicles
- **Cruise Control** — Automatic speed management: maintains speed or brakes based on risk
- **Hardware Control** — UART serial communication with a microcontroller (`MF`, `SP100`, `STOP` commands)
- **Steering Smoothing** — Hybrid EMA + velocity-based filter for stable, jitter-free steering
- **Real-time HUD** — Live overlay showing speed, steering angle, risk meter and FPS

## Architecture

```
Input Frame (video/camera)
        │
        ├──► CruisePilot (CNN) ──► Steering Angle
        │         NVIDIA DAVE-2
        │         5 Conv + 4 FC layers
        │
        ├──► YOLOv8n ──► Object Detection ──► Risk Assessment
        │
        └──► UART ──► Microcontroller ──► Physical Vehicle
```

## Model

`CruisePilot` is a PyTorch implementation of the NVIDIA DAVE-2 architecture with added Dropout regularization:

- Input: `3 x 66 x 200` RGB image
- 5 Convolutional layers (24 → 36 → 48 → 64 → 64 filters)
- 4 Fully Connected layers (1152 → 100 → 50 → 10 → 1)
- Output: Steering angle in radians

## Datasets

Trained on two public self-driving datasets:

- [SullyChen Driving Dataset](https://github.com/SullyChen/driving-datasets)
- [Udacity Self-Driving Car Dataset](https://github.com/udacity/self-driving-car)

> Dataset image folders are not included in this repo due to size. Download them separately and place in `datasets/sullychen/data/` and `datasets/udacity/IMG/`.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

**Train the model:**
```bash
python -m src.train
```

**Run inference on video:**
```bash
python -m src.inference
```

## Tech Stack

- Python, PyTorch, OpenCV
- YOLOv8 (Ultralytics)
- Albumentations
- UART / Serial communication
- CUDA support
