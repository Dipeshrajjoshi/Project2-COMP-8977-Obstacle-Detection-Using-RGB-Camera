import os
from pathlib import Path
import torch
import ssl

# Workaround for macOS Python SSL certificate verification issues when downloading models
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except AttributeError:
    pass

class Config:
    # ----------------------------------------------------
    # Model Configurations
    # ----------------------------------------------------
    # Primary Model (YOLOv8)
    YOLO_MODEL_NAME = "yolov8n.pt"
    YOLO_CONF_THRESHOLD = 0.60  # Default confidence threshold for YOLO prediction

    # Secondary Models (Torchvision pre-trained)
    # We will use MobileNetV3 Large, EfficientNet-B0, and SqueezeNet 1.0
    FALLBACK_MODELS = {
        "mobilenet": "mobilenet_v3_large",
        "efficientnet": "efficientnet_b0",
        "squeezenet": "squeezenet1_0"
    }

    # Device configuration
    # Check for Apple Silicon GPU (mps), CUDA GPU, or CPU
    if torch.backends.mps.is_available():
        DEVICE = torch.device("mps")
    elif torch.cuda.is_available():
        DEVICE = torch.device("cuda")
    else:
        DEVICE = torch.device("cpu")

    # ----------------------------------------------------
    # Camera Configurations
    # ----------------------------------------------------
    # A list of camera indices to check. Index 0 is typically the built-in webcam.
    # On macOS, Continuity Camera (iPhone) can be index 1 or 2.
    CAMERA_INDICES = [0, 1, 2, 3]
    CAMERA_WIDTH = 1280
    CAMERA_HEIGHT = 720
    CAMERA_FPS = 30

    # ----------------------------------------------------
    # Dataset & Logging Configurations
    # ----------------------------------------------------
    # Directory to save low-confidence bounding box crops for future training
    DATASET_DIR = Path("dataset/low_confidence")
    SAVE_LOW_CONF_CROPS = True

    # Path to the CSV detection log file
    LOG_CSV_PATH = Path("logs/obstacle_log.csv")

    # ----------------------------------------------------
    # Voting & Class Mapping Configurations
    # ----------------------------------------------------
    # Voting Weights for secondary decision when predictions differ.
    # Higher weights reflect higher trust in specific models.
    # Format: [YOLO, MobileNetV3, EfficientNetB0, SqueezeNet]
    VOTING_WEIGHTS = {
        "yolo": 0.40,
        "mobilenet": 0.25,
        "efficientnet": 0.25,
        "squeezenet": 0.10
    }

    # ----------------------------------------------------
    # Audio Feedback Configurations
    # ----------------------------------------------------
    ENABLE_BEEP = True             # Beep if a heavy obstacle is detected
    ENABLE_TTS = False             # Speak the name of the detected obstacle (Text-To-Speech)
    AUDIO_COOLDOWN_SEC = 8.0       # Cooldown in seconds before announcing the same label again
    GLOBAL_AUDIO_COOLDOWN_SEC = 4.0 # Minimum silent period in seconds between any two audio warnings
    AUDIO_CONF_THRESHOLD = 0.70    # Minimum confidence to trigger audio warnings (prevents false alarms)
    ONLY_ANNOUNCE_HEAVY = True     # If True, audio only fires for objects in the HEAVY_OBSTACLES set
    MIN_BOX_AREA_PCT = 0.03        # Minimum obstacle area relative to frame size (e.g. 0.03 = 3%) to warrant audio warnings (ignores distant objects)

    # Set of obstacles defined as heavy/large which trigger the warning beep
    HEAVY_OBSTACLES = {
        "person", "chair", "couch", "bed", "dining table", "toilet", "tv", 
        "refrigerator", "oven", "microwave", "sink", "car", "truck", "bus", 
        "train", "motorcycle", "bicycle"
    }

    # ----------------------------------------------------
    # Visual Configurations (UI / Overlay)
    # ----------------------------------------------------
    # Colors in BGR (OpenCV format)
    COLOR_YOLO = (0, 255, 0)         # Green for YOLO high-confidence detections
    COLOR_FALLBACK = (0, 165, 255)   # Orange for fallback voting detections
    COLOR_TEXT = (255, 255, 255)     # White for text
    COLOR_BG = (40, 40, 40)          # Dark grey for panel background

    FONT_SCALE = 0.5
    FONT_THICKNESS = 1

    @classmethod
    def setup_directories(cls):
        """Creates the dataset and log directories if they do not exist."""
        cls.DATASET_DIR.mkdir(parents=True, exist_ok=True)
        cls.LOG_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Directories verified: {cls.DATASET_DIR} and {cls.LOG_CSV_PATH.parent}")
