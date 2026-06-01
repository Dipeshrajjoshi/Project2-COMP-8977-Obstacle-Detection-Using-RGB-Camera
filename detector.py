import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from ultralytics import YOLO
from config import Config

class YOLODetector:
    """
    Wrapper for Ultralytics YOLOv8 object detector.
    Handles model initialization, inference, bounding box mapping, and crop extraction.
    """
    def __init__(self):
        print(f"[INFO] Initializing YOLO model '{Config.YOLO_MODEL_NAME}' on device: {Config.DEVICE}...")
        try:
            self.model = YOLO(Config.YOLO_MODEL_NAME)
            # Warmup inference to initialize CUDA/MPS memory structures
            dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
            # Use appropriate device format (e.g. string name)
            device_str = "mps" if Config.DEVICE.type == "mps" else str(Config.DEVICE)
            self.model(dummy_img, device=device_str, verbose=False)
            print("[SUCCESS] YOLO model loaded successfully.")
        except Exception as e:
            print(f"[ERROR] Failed to load YOLO model: {e}")
            raise e

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Performs object detection on the input frame.
        
        Args:
            frame (np.ndarray): The input BGR image frame from the camera.
            
        Returns:
            List[Dict[str, Any]]: A list of detections. Each detection is a dictionary:
                {
                    "box": (x1, y1, x2, y2),
                    "class_id": int,
                    "label": str,
                    "confidence": float,
                    "crop": np.ndarray or None
                }
        """
        detections = []
        if frame is None or frame.size == 0:
            return detections

        h, w, _ = frame.shape
        device_str = "mps" if Config.DEVICE.type == "mps" else str(Config.DEVICE)

        try:
            # Run inference
            results = self.model(frame, device=device_str, verbose=False)
            
            # Process results (results is a list, we take the first element for single frame)
            if len(results) > 0:
                result = results[0]
                boxes = result.boxes
                
                for box in boxes:
                    # Bounding box coordinates
                    xyxy = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = xyxy
                    
                    # Round and clip to image boundaries to prevent out-of-bound errors
                    x1_c = max(0, min(int(round(x1)), w - 1))
                    y1_c = max(0, min(int(round(y1)), h - 1))
                    x2_c = max(0, min(int(round(x2)), w))
                    y2_c = max(0, min(int(round(y2)), h))
                    
                    confidence = float(box.conf[0].cpu().item())
                    class_id = int(box.cls[0].cpu().item())
                    label = self.model.names[class_id]
                    
                    # Extract crop image
                    crop = None
                    if x2_c > x1_c and y2_c > y1_c:
                        crop = frame[y1_c:y2_c, x1_c:x2_c].copy()
                        
                    detections.append({
                        "box": (x1_c, y1_c, x2_c, y2_c),
                        "class_id": class_id,
                        "label": label,
                        "confidence": confidence,
                        "crop": crop
                    })
        except Exception as e:
            print(f"[ERROR] Exception during YOLO inference: {e}")
            
        return detections
