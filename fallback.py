import cv2
import torch
import torchvision.transforms as transforms
from torchvision.models import (
    mobilenet_v3_large, MobileNet_V3_Large_Weights,
    efficientnet_b0, EfficientNet_B0_Weights,
    squeezenet1_0, SqueezeNet1_0_Weights
)
from typing import Dict, Any, Optional
import numpy as np
from config import Config

class FallbackPipeline:
    """
    Manages the secondary classification fallback pipeline.
    Loads MobileNetV3, EfficientNet-B0, and SqueezeNet 1.0 models pre-trained on ImageNet.
    Pre-processes bounding box crops and executes inference across all three classifiers.
    """
    def __init__(self):
        print(f"[INFO] Initializing fallback models on device: {Config.DEVICE}...")
        self.device = Config.DEVICE
        
        # Load models with default weights (pre-trained on ImageNet)
        try:
            # 1. MobileNetV3 Large
            print("[INFO] Loading MobileNetV3 Large...")
            self.mobilenet_weights = MobileNet_V3_Large_Weights.DEFAULT
            self.mobilenet = mobilenet_v3_large(weights=self.mobilenet_weights).to(self.device)
            self.mobilenet.eval()
            
            # 2. EfficientNet-B0
            print("[INFO] Loading EfficientNet-B0...")
            self.effnet_weights = EfficientNet_B0_Weights.DEFAULT
            self.efficientnet = efficientnet_b0(weights=self.effnet_weights).to(self.device)
            self.efficientnet.eval()
            
            # 3. SqueezeNet 1.0
            print("[INFO] Loading SqueezeNet 1.0...")
            self.squeezenet_weights = SqueezeNet1_0_Weights.DEFAULT
            self.squeezenet = squeezenet1_0(weights=self.squeezenet_weights).to(self.device)
            self.squeezenet.eval()
            
            # Extract categories metadata (ImageNet 1000 classes list)
            # All three models are trained on ImageNet and share the same class IDs
            self.categories = self.mobilenet_weights.meta["categories"]
            print(f"[SUCCESS] Loaded {len(self.categories)} ImageNet categories and initialized all fallback models.")
        except Exception as e:
            print(f"[ERROR] Failed to load fallback models: {e}")
            raise e

        # Define standard ImageNet preprocessing transforms
        # 1. Convert OpenCV array to PyTorch Tensor & Scale pixels to [0, 1]
        # 2. Resize shorter side to 256
        # 3. Center crop to 224x224
        # 4. Normalize with ImageNet channel means and standard deviations
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def preprocess(self, crop: np.ndarray) -> torch.Tensor:
        """
        Preprocesses a BGR crop from OpenCV for the PyTorch classification models.
        """
        # Convert OpenCV BGR to RGB (vital for color-based classification)
        rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        
        # Apply torchvision transformations
        tensor_crop = self.transform(rgb_crop)
        
        # Add batch dimension (1, C, H, W) and transfer to the configured device
        return tensor_crop.unsqueeze(0).to(self.device)

    def _infer_model(self, model: torch.nn.Module, tensor_input: torch.Tensor) -> Dict[str, Any]:
        """
        Performs inference using a specific model and extracts the top prediction.
        """
        with torch.no_grad():
            outputs = model(tensor_input)
            probabilities = torch.softmax(outputs, dim=1)[0]
            
            # Get the top 1 result
            top_prob, top_idx = torch.topk(probabilities, 1)
            
            confidence = float(top_prob.item())
            class_id = int(top_idx.item())
            label = self.categories[class_id]
            
            return {
                "label": label,
                "confidence": confidence,
                "class_id": class_id
            }

    def predict_all(self, crop: np.ndarray) -> Optional[Dict[str, Dict[str, Any]]]:
        """
        Executes prediction on the crop using MobileNet, EfficientNet, and SqueezeNet.
        
        Args:
            crop (np.ndarray): The cropped object bounding box.
            
        Returns:
            Dict[str, Dict[str, Any]]: A dictionary containing outputs for each model:
                {
                    "mobilenet": {"label": str, "confidence": float, "class_id": int},
                    "efficientnet": {"label": str, "confidence": float, "class_id": int},
                    "squeezenet": {"label": str, "confidence": float, "class_id": int}
                }
        """
        if crop is None or crop.size == 0:
            print("[WARNING] Empty crop passed to fallback pipeline.")
            return None
            
        try:
            # Preprocess the crop once
            tensor_input = self.preprocess(crop)
            
            # Run inference on all 3 models
            mobilenet_res = self._infer_model(self.mobilenet, tensor_input)
            effnet_res = self._infer_model(self.efficientnet, tensor_input)
            squeezenet_res = self._infer_model(self.squeezenet, tensor_input)
            
            return {
                "mobilenet": mobilenet_res,
                "efficientnet": effnet_res,
                "squeezenet": squeezenet_res
            }
        except Exception as e:
            print(f"[ERROR] Exception in fallback pipeline prediction: {e}")
            return None
