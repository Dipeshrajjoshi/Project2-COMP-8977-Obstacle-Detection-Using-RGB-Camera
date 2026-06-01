import os
import csv
import datetime
from pathlib import Path
import cv2
import numpy as np
import threading
import subprocess
import time
from config import Config

# List of 80 COCO classes for standard verification
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 
    'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 
    'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 
    'toothbrush'
]

def map_imagenet_to_coco(imagenet_label: str) -> str:
    """
    Maps a 1000-class ImageNet label to a corresponding 80-class COCO label
    using synonym matching and substring comparisons. If no match is found,
    returns the cleaned ImageNet label.
    """
    # Normalize label string
    label = imagenet_label.lower().replace("_", " ").replace("-", " ").strip()
    
    # Hand-tuned dictionary mapping ImageNet concepts/synonyms to COCO classes
    synonyms = {
        "dog": ["retriever", "terrier", "spaniel", "collie", "beagle", "poodle", "dalmatian", 
                "husky", "pug", "chihuahua", "shepherd", "kelpie", "dhole", "dingo", "wolf", "hyena", "malamute", "whippet"],
        "cat": ["tabby", "egyptian cat", "persian cat", "siamese cat", "cougar", "leopard", "lion", "tiger", "cheetah", "lynx"],
        "car": ["cab", "limousine", "sports car", "convertible", "minivan", "jeep", "ambulance", "police van", "racer", "taxi"],
        "truck": ["pickup", "moving van", "garbage truck", "trailer truck", "fire engine"],
        "bus": ["streetcar", "trolley", "double decker", "school bus"],
        "cup": ["mug", "teacup", "coffeepot", "goblet", "chalice", "coffee mug"],
        "bottle": ["beer bottle", "wine bottle", "water bottle", "pop bottle"],
        "chair": ["folding chair", "armchair", "barber chair", "rocking chair", "throne", "desk chair"],
        "dining table": ["desk", "dining table", "stand", "bureau", "table"],
        "bed": ["crib", "four poster", "studio couch", "sofa bed"],
        "couch": ["sofa", "daybed", "settee"],
        "cell phone": ["cellular telephone", "dial telephone", "smartphone", "mobile phone"],
        "laptop": ["notebook computer", "laptop computer"],
        "keyboard": ["computer keyboard", "typewriter keyboard"],
        "mouse": ["computer mouse"],
        "tv": ["television", "monitor", "screen", "crt monitor"],
        "backpack": ["rucksack", "haversack", "backpacking"],
        "handbag": ["purse", "pocketbook", "clutch bag"],
        "suitcase": ["valise", "trunk", "baggage", "luggage"],
        "bird": ["hen", "rooster", "chicken", "ostrich", "penguin", "macaw", "parrot", "finch", "jay", 
                "eagle", "vulture", "hawk", "owl", "flamingo", "swan", "duck", "goose", "partridge", "pheasant"],
        "boat": ["ship", "canoe", "lifeboat", "gondola", "catamaran", "speedboat", "trimaran", "liner", "container ship"],
        "book": ["notebook", "journal", "novel", "dictionary", "comic book"],
        "bicycle": ["velocipede", "mountain bike", "tricycle"],
        "motorcycle": ["motorbike", "scooter", "moped"],
        "potted plant": ["houseplant", "fern", "bonsai"],
        "person": ["man", "woman", "child", "boy", "girl", "pedestrian", "athlete"],
        "sports ball": ["soccer ball", "tennis ball", "basketball", "baseball", "rugby ball", "croquet ball"]
    }
    
    # Check for direct synonym matches
    for coco_class, syn_list in synonyms.items():
        for syn in syn_list:
            if syn in label:
                return coco_class
                
    # Check if a COCO class is a exact substring of ImageNet label (e.g. "wine glass" in ImageNet)
    for coco_class in COCO_CLASSES:
        if len(coco_class) > 3 and coco_class in label:
            return coco_class
        elif coco_class in label.split():
            return coco_class
            
    return label

class CSVLogger:
    """Thread-safe and persistent CSV Logger for storing obstacle detection stats."""
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self._init_csv()

    def _init_csv(self):
        """Initializes the CSV file with headers if it doesn't exist."""
        if not self.log_path.exists():
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, mode='w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "Timestamp", 
                    "YOLO_Label", "YOLO_Conf", 
                    "MobileNet_Label", "MobileNet_Conf",
                    "EfficientNet_Label", "EfficientNet_Conf",
                    "SqueezeNet_Label", "SqueezeNet_Conf",
                    "Final_Label", "Decision_Source", 
                    "Inference_Time_MS"
                ])

    def log_detection(self, 
                      yolo_lbl: str, yolo_conf: float, 
                      mobilenet_lbl: str, mobilenet_conf: float,
                      effnet_lbl: str, effnet_conf: float,
                      squeezenet_lbl: str, squeezenet_conf: float,
                      final_lbl: str, decision: str, 
                      inf_time_ms: float):
        """Appends a new detection record to the CSV file."""
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        try:
            with open(self.log_path, mode='a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    timestamp,
                    yolo_lbl, f"{yolo_conf:.4f}",
                    mobilenet_lbl, f"{mobilenet_conf:.4f}",
                    effnet_lbl, f"{effnet_conf:.4f}",
                    squeezenet_lbl, f"{squeezenet_conf:.4f}",
                    final_lbl, decision,
                    f"{inf_time_ms:.1f}"
                ])
        except Exception as e:
            print(f"[ERROR] Failed to write to CSV log: {e}")

def save_crop_image(crop: np.ndarray, label: str) -> bool:
    """
    Saves a low-confidence crop to the dataset folder categorized by the final voted label.
    """
    if crop is None or crop.size == 0:
        return False
    
    # Clean label for folder names
    folder_name = label.replace(" ", "_").lower()
    save_dir = Config.DATASET_DIR / folder_name
    save_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"crop_{timestamp}.jpg"
    filepath = save_dir / filename
    
    try:
        cv2.imwrite(str(filepath), crop)
        return True
    except Exception as e:
        print(f"[ERROR] Failed to save crop: {e}")
        return False

def draw_hud(frame: np.ndarray, fps: float, avg_latency: float, current_mode: str):
    """
    Draws a premium HUD status panel in the top-left of the display.
    """
    h, w, _ = frame.shape
    panel_w, panel_h = 300, 100
    
    # Draw semi-transparent background overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), Config.COLOR_BG, -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    # Border
    cv2.rectangle(frame, (10, 10), (10 + panel_w, 10 + panel_h), (100, 100, 100), 1)
    
    # Texts
    cv2.putText(frame, "OBSTACLE DETECTION HUD", (20, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, Config.COLOR_TEXT, 1, cv2.LINE_AA)
    
    cv2.putText(frame, f"Inference Latency: {avg_latency:.1f} ms", (20, 70), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, Config.COLOR_TEXT, 1, cv2.LINE_AA)
    
    # Mode color selection
    mode_color = Config.COLOR_YOLO if current_mode == "YOLO-ONLY" else Config.COLOR_FALLBACK
    cv2.putText(frame, f"System Mode: {current_mode}", (20, 90), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, mode_color, 1, cv2.LINE_AA)

def draw_detection_box(frame: np.ndarray, 
                       box: tuple, 
                       label: str, 
                       conf: float, 
                       decision_src: str, 
                       is_fallback: bool):
    """
    Draws a premium bounding box around the detected obstacle.
    Differentiates visually between primary YOLO and fallback voting.
    """
    x1, y1, x2, y2 = box
    color = Config.COLOR_FALLBACK if is_fallback else Config.COLOR_YOLO
    
    # Draw bounding box (thick edges, double borders for premium look)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    # Label Background panel
    label_text = f"{label} ({conf * 100:.1f}%) | {decision_src}"
    (text_w, text_h), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
    
    # Draw label text box (placed above box, or inside if too high)
    text_y = y1 - 8 if y1 - 8 > text_h + 10 else y1 + text_h + 8
    text_x = x1
    
    # Semi-transparent label background
    overlay = frame.copy()
    cv2.rectangle(overlay, (text_x, text_y - text_h - 4), (text_x + text_w + 10, text_y + baseline + 2), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    # Top-accent line
    cv2.rectangle(frame, (text_x, text_y - text_h - 4), (text_x + text_w + 10, text_y - text_h - 2), color, -1)
    
    # Draw label text
    cv2.putText(frame, label_text, (text_x + 5, text_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, Config.COLOR_TEXT, 1, cv2.LINE_AA)

class AudioFeedbackManager:
    """
    Manages non-blocking audio feedback (system beep and TTS).
    Implements a per-label cooldown window to prevent audio stutter or overlap.
    """
    def __init__(self):
        self.last_announced = {}  # Cache of {label_string: timestamp}
        self.last_global_announcement = 0.0
        self.cooldown = Config.AUDIO_COOLDOWN_SEC
        self.global_cooldown = Config.GLOBAL_AUDIO_COOLDOWN_SEC
        self.lock = threading.Lock()

    def _play_beep_worker(self):
        """Worker thread task for playing sound beep (macOS afplay)."""
        try:
            # Play built-in macOS Warning sound (Ping)
            subprocess.run(["afplay", "/System/Library/Sounds/Ping.aiff"], 
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            # Fallback print ASCII bell if afplay is missing
            print("\a", end="", flush=True)

    def _say_worker(self, text: str):
        """Worker thread task for TTS (macOS say command)."""
        try:
            # Native offline TTS on macOS
            subprocess.run(["say", text], 
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

    def trigger_feedback(self, label: str, conf: float, box_area_pct: float):
        """
        Triggers warning sounds and speech feedback under strict guidelines:
        - Filters out predictions below the threshold (preventing noise).
        - Ignores small or distant objects using the area percentage criteria (preventing clutter).
        - Limits updates to priority heavy obstacles if configured.
        - Enforces global and individual cooldown timers to stop process lag and volume spam.
        """
        if not Config.ENABLE_BEEP and not Config.ENABLE_TTS:
            return

        label_clean = label.lower().strip()

        # Filter 1: Confidence threshold check
        if conf < Config.AUDIO_CONF_THRESHOLD:
            return

        # Filter 2: Proximity/Size threshold check (ignore tiny background items)
        if box_area_pct < Config.MIN_BOX_AREA_PCT:
            return

        # Filter 3: Restrict strictly to heavy obstacles list if configured
        if Config.ONLY_ANNOUNCE_HEAVY and (label_clean not in Config.HEAVY_OBSTACLES):
            return

        now = time.time()
        
        with self.lock:
            # Filter 4: Global audio output cooldown (prevent concurrent overlaps)
            if now - self.last_global_announcement < self.global_cooldown:
                return
                
            # Filter 5: Per-object label cooldown
            last_time = self.last_announced.get(label_clean, 0.0)
            if now - last_time < self.cooldown:
                return  
                
            # Accept triggers and refresh timers
            self.last_announced[label_clean] = now
            self.last_global_announcement = now

        # 1. Beep check for heavy obstacles
        if Config.ENABLE_BEEP and (label_clean in Config.HEAVY_OBSTACLES):
            threading.Thread(target=self._play_beep_worker, daemon=True).start()

        # 2. Text-To-Speech announcement
        if Config.ENABLE_TTS:
            threading.Thread(target=self._say_worker, args=(f"{label} detected",), daemon=True).start()
