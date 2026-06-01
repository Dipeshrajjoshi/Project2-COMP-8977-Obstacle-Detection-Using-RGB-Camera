import sys
import numpy as np
import torch
from config import Config
from utils import map_imagenet_to_coco
from voting import VotingEngine
from fallback import FallbackPipeline
from detector import YOLODetector
from utils import AudioFeedbackManager

def run_tests():
    print("="*60)
    print("RUNNING PIPELINE DIAGNOSTIC VERIFICATION SUITE")
    print("="*60)

    # ----------------------------------------------------
    # Test 1: Config Parameters
    # ----------------------------------------------------
    print("\n[TEST 1] Verifying System Configuration...")
    try:
        assert hasattr(Config, "YOLO_MODEL_NAME"), "YOLO model name config missing"
        assert hasattr(Config, "YOLO_CONF_THRESHOLD"), "YOLO confidence threshold config missing"
        assert hasattr(Config, "DEVICE"), "Device config missing"
        assert hasattr(Config, "VOTING_WEIGHTS"), "Voting weights config missing"
        print(f"  - Config target device detected: {Config.DEVICE}")
        print(f"  - Config YOLO threshold: {Config.YOLO_CONF_THRESHOLD}")
        print("  [PASS] Configuration verified successfully.")
    except AssertionError as e:
        print(f"  [FAIL] Configuration error: {e}")
        return False

    # ----------------------------------------------------
    # Test 2: Category Mapper Mappings
    # ----------------------------------------------------
    print("\n[TEST 2] Verifying ImageNet to COCO Class Mapping...")
    test_cases = {
        "beer_bottle": "bottle",
        "wine_bottle": "bottle",
        "water_bottle": "bottle",
        "folding_chair": "chair",
        "barber_chair": "chair",
        "cab": "car",
        "sports_car": "car",
        "teacup": "cup",
        "coffee_mug": "cup",
        "dining_table": "dining table",
        "notebook_computer": "laptop",
        "cellular_telephone": "cell phone",
        "golden_retriever": "dog",
        "tabby": "cat",
        "streetcar": "bus",
        "garbage_truck": "truck"
    }
    
    passed_mapping = True
    for image_net, expected_coco in test_cases.items():
        mapped = map_imagenet_to_coco(image_net)
        if mapped != expected_coco:
            print(f"  [FAIL] ImageNet label '{image_net}' mapped to '{mapped}' (expected '{expected_coco}')")
            passed_mapping = False
        else:
            print(f"  - Mapped '{image_net}' -> '{mapped}' (matches expected)")
            
    if passed_mapping:
        print("  [PASS] ImageNet to COCO label mapping verified successfully.")
    else:
        return False

    # ----------------------------------------------------
    # Test 3: Voting Engine Logic
    # ----------------------------------------------------
    print("\n[TEST 3] Verifying Majority Voting & Tie-Breaker Math...")
    voting_engine = VotingEngine()
    
    # Scenario A: Clear Majority (3 models agree, 1 differs)
    yolo_pred_a = {"label": "bottle", "confidence": 0.40}
    fb_preds_a = {
        "mobilenet": {"label": "beer_bottle", "confidence": 0.80},
        "efficientnet": {"label": "wine_bottle", "confidence": 0.75},
        "squeezenet": {"label": "teacup", "confidence": 0.60} # mapped: cup
    }
    
    res_a = voting_engine.vote(yolo_pred_a, fb_preds_a)
    print("  Scenario A (3 bottle, 1 cup):")
    print(f"    - Final label: '{res_a['final_label']}'")
    print(f"    - Decision path: '{res_a['decision_source']}'")
    print(f"    - Matched models: {res_a['matched_models']}")
    print(f"    - Statistics: {res_a['statistics']}")
    try:
        assert res_a["final_label"] == "bottle", "Scenario A final label should be bottle"
        assert "Majority Voting" in res_a["decision_source"], "Scenario A should use Majority Voting"
        assert set(res_a["matched_models"]) == {"yolo", "mobilenet", "efficientnet"}, "Scenario A matched models mismatch"
    except AssertionError as e:
        print(f"  [FAIL] Scenario A: {e}")
        return False

    # Scenario B: Tie-Breaker (2 bottle vs 2 cup)
    # yolo: bottle (weight 0.4, conf 0.4) -> score: 0.16
    # mobilenet: beer_bottle -> bottle (weight 0.25, conf 0.5) -> score: 0.125
    #   Total bottle score: 0.16 + 0.125 = 0.285
    # efficientnet: teacup -> cup (weight 0.25, conf 0.8) -> score: 0.20
    # squeezenet: coffee_mug -> cup (weight 0.1, conf 0.9) -> score: 0.09
    #   Total cup score: 0.20 + 0.09 = 0.29
    # Winner should be cup by weighted conf (0.29 vs 0.285)
    yolo_pred_b = {"label": "bottle", "confidence": 0.40}
    fb_preds_b = {
        "mobilenet": {"label": "beer_bottle", "confidence": 0.50},
        "efficientnet": {"label": "teacup", "confidence": 0.80},
        "squeezenet": {"label": "coffee_mug", "confidence": 0.90}
    }
    res_b = voting_engine.vote(yolo_pred_b, fb_preds_b)
    print("  Scenario B (2 bottle vs 2 cup, tie resolved by weighted confidence):")
    print(f"    - Final label: '{res_b['final_label']}'")
    print(f"    - Decision path: '{res_b['decision_source']}'")
    print(f"    - Matched models: {res_b['matched_models']}")
    print(f"    - Statistics: {res_b['statistics']}")
    try:
        assert res_b["final_label"] == "cup", f"Scenario B final label should be cup, got '{res_b['final_label']}'"
        assert "Tie-breaker" in res_b["decision_source"], "Scenario B should indicate tie-breaker"
    except AssertionError as e:
        print(f"  [FAIL] Scenario B: {e}")
        return False

    # Scenario C: All Different (yolo: chair, mobilenet: table, effnet: dog, squeezenet: cat)
    # Weights: yolo: 0.4, mobilenet: 0.25, effnet: 0.25, squeezenet: 0.10
    # Let's verify it resolves to highest weighted score.
    # yolo chair (conf 0.3) -> 0.12
    # mobilenet table (conf 0.9) -> 0.225 (Winner)
    # effnet dog (conf 0.5) -> 0.125
    # squeezenet cat (conf 0.7) -> 0.07
    yolo_pred_c = {"label": "chair", "confidence": 0.30}
    fb_preds_c = {
        "mobilenet": {"label": "dining_table", "confidence": 0.90},
        "efficientnet": {"label": "golden_retriever", "confidence": 0.50},
        "squeezenet": {"label": "tabby", "confidence": 0.70}
    }
    res_c = voting_engine.vote(yolo_pred_c, fb_preds_c)
    print("  Scenario C (All 4 different, resolved by highest weighted confidence):")
    print(f"    - Final label: '{res_c['final_label']}'")
    print(f"    - Decision path: '{res_c['decision_source']}'")
    print(f"    - Matched models: {res_c['matched_models']}")
    print(f"    - Statistics: {res_c['statistics']}")
    try:
        assert res_c["final_label"] == "dining table", f"Scenario C final label should be dining table, got '{res_c['final_label']}'"
        assert "All Different" in res_c["decision_source"], "Scenario C should indicate all different"
    except AssertionError as e:
        print(f"  [FAIL] Scenario C: {e}")
        return False

    print("  [PASS] Voting logic and tie-breaker arithmetic verified successfully.")

    # ----------------------------------------------------
    # Test 4: Model loading check
    # ----------------------------------------------------
    print("\n[TEST 4] Dry-run Loading AI Models & Basic Forward Passes...")
    try:
        # Dry load YOLO
        yolo_det = YOLODetector()
        # Create a dummy image
        dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
        # Execute basic detection
        _ = yolo_det.detect(dummy_img)
        print("  - YOLO model loading and dummy execution succeeded.")
        
        # Dry load Fallback pipeline
        fb_pipeline = FallbackPipeline()
        # Execute basic inference on a dummy crop (crop must be valid size)
        dummy_crop = np.zeros((50, 50, 3), dtype=np.uint8)
        res_pipeline = fb_pipeline.predict_all(dummy_crop)
        print("  - Fallback models loading and dummy execution succeeded.")
        assert res_pipeline is not None, "Fallback pipeline output was None"
        assert "mobilenet" in res_pipeline, "MobileNet output missing"
        assert "efficientnet" in res_pipeline, "EfficientNet output missing"
        assert "squeezenet" in res_pipeline, "SqueezeNet output missing"
        
        print("  [PASS] AI models dry run loading verified successfully.")
    except Exception as e:
        print(f"  [FAIL] Model execution dry-run failed: {e}")
        return False

    # ----------------------------------------------------
    # Test 5: Audio Feedback Manager Check
    # ----------------------------------------------------
    print("\n[TEST 5] Verifying Audio Feedback Manager...")
    try:
        audio_manager = AudioFeedbackManager()
        assert hasattr(audio_manager, "trigger_feedback"), "AudioFeedbackManager has no trigger_feedback method"
        print("  - AudioFeedbackManager successfully instantiated.")
        # Call test trigger with mock confidence (85%) and mock box area percentage (5%)
        audio_manager.trigger_feedback("person", 0.85, 0.05)
        print("  - Audio feedback test trigger initiated.")
        print("  [PASS] Audio Feedback Manager verified successfully.")
    except Exception as e:
        print(f"  [FAIL] Audio Feedback Manager instantiation failed: {e}")
        return False

    print("\n" + "="*60)
    print("ALL INTEGRATION AND LOGICAL TESTS PASSED SUCCESSFULLY!")
    print("="*60 + "\n")
    return True

if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
