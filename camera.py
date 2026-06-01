import time
import cv2
import numpy as np
from typing import Tuple, Optional
from config import Config

class Camera:
    """
    Wrapper for OpenCV VideoCapture that automatically detects available camera devices
    and handles live streaming with resolution configuration and error handling.
    """
    def __init__(self):
        self.cap: Optional[cv2.VideoCapture] = None
        self.active_index: int = -1
        self.auto_detect_and_open()

    def auto_detect_and_open(self) -> bool:
        """
        Iterates over configuration camera indices to open the first active camera device.
        """
        print("[INFO] Attempting to auto-detect and open camera...")
        for idx in Config.CAMERA_INDICES:
            print(f"[INFO] Testing camera index {idx}...")
            # On macOS, using CAP_AVFOUNDATION is preferred for faster startup
            cap = cv2.VideoCapture(idx)
            
            # Allow camera a split second to warm up
            time.sleep(0.5)
            
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    self.cap = cap
                    self.active_index = idx
                    
                    # Set custom resolution
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_WIDTH)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_HEIGHT)
                    
                    # Log actual configured size
                    w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    
                    print(f"[SUCCESS] Successfully opened camera index {self.active_index} with resolution: {w}x{h}")
                    return True
                else:
                    cap.release()
                    print(f"[WARNING] Camera at index {idx} opened but failed to capture a valid frame.")
            else:
                print(f"[INFO] Camera index {idx} not available.")
                
        print("[ERROR] No working cameras detected. Please connect a webcam or iPhone via USB.")
        return False

    def is_ready(self) -> bool:
        """Returns True if the camera is successfully opened and active."""
        return self.cap is not None and self.cap.isOpened()

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Reads a single frame from the camera.
        Returns:
            Tuple[bool, Optional[np.ndarray]]: success status, and the image frame or None.
        """
        if not self.is_ready():
            # Try to reinitialize camera once
            print("[WARNING] Camera not active. Attempting reconnection...")
            if not self.auto_detect_and_open():
                return False, None

        try:
            ret, frame = self.cap.read()
            if not ret or frame is None or frame.size == 0:
                print("[WARNING] Captured empty frame or read failure.")
                return False, None
            return True, frame
        except Exception as e:
            print(f"[ERROR] Exception during frame capture: {e}")
            return False, None

    def release(self):
        """Releases the camera resource."""
        if self.cap is not None:
            self.cap.release()
            print(f"[INFO] Released camera index {self.active_index}")
            self.cap = None
            self.active_index = -1
