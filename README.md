# Hybrid Multi-Model Obstacle Detection using Confidence-Based Model Switching and Majority Voting

This repository contains a modular, research-grade obstacle detection system designed for real-time robotic or assistive navigation. The system combines a high-performance primary object detector (YOLOv8) with a secondary classification fallback pipeline consisting of three lightweight classifiers (MobileNetV3, EfficientNet-B0, and SqueezeNet). By implementing confidence-based switching and democratic voting, the system improves detection reliability on ambiguous or low-confidence predictions while maintaining near real-time performance.

---

## Pipeline Architecture

The processing flow for each captured video frame is structured as follows:

```mermaid
graph TD
    A[Camera Frame] --> B[YOLOv8 Detector]
    B --> C{Confidence >= 0.60?}
    C -->|Yes| D[Display YOLO Label]
    C -->|No| E[Crop Bounding Box]
    E --> F[Fallback Pipeline]
    F --> F1[MobileNetV3 Classifier]
    F --> F2[EfficientNet-B0 Classifier]
    F --> F3[SqueezeNet Classifier]
    F1 --> G[ImageNet-to-COCO Mapper]
    F2 --> G
    F3 --> G
    G --> H[Voting Engine]
    B --> H
    H --> H1{Voting Tally}
    H1 -->|Clear Majority Winner| I[Accept Majority Class]
    H1 -->|Tie or All Different| J[Apply Weighted Confidence Math]
    I --> K[Display Final Decided Label]
    J --> K
    K --> L[Log to CSV & Save Retraining Crop]
```

---

## Features

1. **Dual-Stage Architecture**:
   - **Primary Stage**: YOLOv8n scans the camera frame, yielding high-speed bounding boxes and classifications. Detections exceeding the threshold (60%) bypass the fallback pipeline to minimize latency.
   - **Secondary Stage**: Detections falling below the threshold trigger localized bounding box cropping and feed into MobileNetV3-Large, EfficientNet-B0, and SqueezeNet 1.0.
2. **Robust Mapping & Majority Voting**:
   - Matches 1000 ImageNet categories to the 80 COCO categories using a tokenized synonym mapper.
   - Computes vote counts. If a clear majority exists, it updates the class label. If there's a tie or all models disagree, the system calculates a weighted confidence score based on individual model weights.
3. **Hardware Acceleration**:
   - Automatically utilizes Apple Silicon GPUs (`mps`), Nvidia CUDA GPUs (`cuda`), or fallbacks to CPU, ensuring minimal latency.
4. **Research Logging & Dataset Gathering**:
   - Low-confidence cropped obstacles are saved to `dataset/low_confidence/<label>/` automatically for future fine-tuning or analysis.
   - Keeps a detailed CSV history containing raw and mapped model predictions, confidence scores, and frame latency statistics in `logs/obstacle_log.csv`.
5. **Interactive HUD**:
   - Displays real-time FPS, inference latency, bounding boxes, decision history (e.g., "Majority Voting (2/4)", "Weighted Voting (Tie-breaker)"), and active pipeline modes.
6. **Multi-Mode Audio Feedback (Beep & Speak)**:
   - **Heavy Obstacle Beeps**: Triggers a warning beep sound if a heavy obstacle is detected (e.g., person, chair, couch, dining table, car, etc.).
   - **Speech Telling**: Announces the name of detected obstacles via Text-to-Speech ("<label> detected") in real-time.
   - **Performance Optimized**: Both beep and speech modules are run asynchronously in daemon threads using macOS native CLI utilities (`afplay` and `say`), preventing video lagging.
   - **Rate Limiting**: Implements a per-label cooldown timer (default: 2.5s) to avoid overlapping announcements and audio stutter.

---

## Folder Structure

```
project/
├── main.py           # Entry point and main GUI event loop
├── camera.py         # OpenCV Camera driver and auto-detection
├── detector.py       # YOLOv8 primary detector wrapper
├── fallback.py       # MobileNet, EfficientNet, SqueezeNet classifier pipeline
├── voting.py         # Majority voting engine and decision resolver
├── config.py         # System settings (thresholds, weights, device, colors)
├── utils.py          # CSV Logger, image overlays, HUD drawings, class mapper
├── verify.py         # Unit & integration verification test suite
├── requirements.txt  # Project requirements
├── obstacle_log.csv  # Auto-generated CSV logging file (created on run)
├── dataset/          # Saved crops of low-confidence obstacles (created on run)
└── README.md         # Documentation
```

---

## System Requirements

- **Operating System**: macOS (Ventura+ recommended for Continuity Camera) or Windows/Linux
- **Python**: 3.11+
- **Hardware**: Web camera, USB-connected iPhone with Continuity Camera active, or integrated webcam.

---

## Installation & Setup

1. **Clone or Download the Project**:
   Ensure all files are placed in the project directory.

2. **Install Dependencies**:
   Install the required libraries using pip:
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify the Pipeline**:
   Run the verification test suite to ensure that models download and execute properly:
   ```bash
   python verify.py
   ```
   *Note: On first run, verification may take a few moments to download the pretrained weights from PyTorch and Ultralytics hub.*

---

## Running the Application

To run the real-time obstacle detection system:

```bash
python main.py
```

### Keyboard Shortcuts
While the video window is active:
- **`q`**: Exit the application.
- **`s`**: Take a screenshot of the current visual frame and save it as a JPEG.

---

## Configuration Tuning

You can tweak the system parameters in `config.py`:
* **YOLO Confidence Threshold**: Change `YOLO_CONF_THRESHOLD` (default: `0.60`). Lower values trust YOLO more; higher values trigger fallback classification more frequently.
* **Camera Selection**: Adjust `CAMERA_INDICES` if you have multiple cameras plugged in. iPhone Continuity Camera usually initializes as the first available external camera.
* **Voting Weights**: Adjust weights inside `VOTING_WEIGHTS` to configure individual model influence (YOLO, MobileNet, EfficientNet, SqueezeNet) during voting ties.

---

## Future Improvements

- **Fine-Tuning**: Periodically retrain YOLOv8 and the fallback models on the collected low-confidence crop dataset to minimize future fallbacks.
- **Asynchronous Execution**: Implement threading/multiprocessing for the fallback pipeline so secondary model evaluations don't block the main video display loop, maintaining a constant 30+ FPS.
- **Depth Map Integration**: Combine spatial information from an iPhone's LiDAR/depth sensor to get accurate physical distances to obstacles.
