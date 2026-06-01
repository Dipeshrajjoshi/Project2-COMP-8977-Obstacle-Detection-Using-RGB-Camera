import time
import sys
import cv2
import numpy as np
from config import Config
from camera import Camera
from detector import YOLODetector
from fallback import FallbackPipeline
from voting import VotingEngine
from utils import CSVLogger, draw_hud, draw_detection_box, save_crop_image, AudioFeedbackManager

def main():
    # 1. Initialize configuration and create required directories
    Config.setup_directories()
    
    # 2. Instantiate system logger and audio feedback manager
    logger = CSVLogger(Config.LOG_CSV_PATH)
    audio_manager = AudioFeedbackManager()
    print(f"[INFO] System Logger initialized at: {Config.LOG_CSV_PATH}")

    # 3. Initialize models
    try:
        detector = YOLODetector()
        fallback_pipeline = FallbackPipeline()
        voting_engine = VotingEngine()
    except Exception as e:
        print(f"[CRITICAL] Failed to initialize AI models: {e}")
        sys.exit(1)

    # 4. Initialize Camera
    camera = Camera()
    if not camera.is_ready():
        print("[CRITICAL] Camera could not be started. Exiting.")
        sys.exit(1)

    print("\n" + "="*50)
    print("HYBRID OBSTACLE DETECTION RUNNING")
    print("Press 'q' in the window to Exit.")
    print("Press 's' in the window to save a screenshot.")
    print("="*50 + "\n")

    # Metrics trackers
    frame_count = 0
    total_yolo_detections = 0
    total_fallbacks_triggered = 0
    
    # Timing variables for FPS
    prev_time = time.time()
    fps_ema = 0.0
    
    # Latency tracking
    latency_history = []

    try:
        while True:
            # Capture frame
            success, frame = camera.read_frame()
            if not success or frame is None:
                print("[WARNING] Skipping empty frame.")
                time.sleep(0.03)
                continue

            frame_count += 1
            frame_display = frame.copy()
            
            # Start measuring inference latency for this frame
            t_start = time.time()
            
            # Run primary YOLO detection
            detections = detector.detect(frame)
            
            # Track if fallback was used in this frame
            fallback_active_this_frame = False
            
            for det in detections:
                total_yolo_detections += 1
                box = det["box"]
                yolo_lbl = det["label"]
                yolo_conf = det["confidence"]
                crop = det["crop"]
                
                # Calculate box area percentage relative to frame dimensions to ignore tiny/distant background items
                x1, y1, x2, y2 = box
                box_area = (x2 - x1) * (y2 - y1)
                frame_area = frame.shape[0] * frame.shape[1]
                box_area_pct = float(box_area) / float(frame_area) if frame_area > 0 else 0.0
                
                # Check confidence threshold
                if yolo_conf >= Config.YOLO_CONF_THRESHOLD:
                    # High confidence: Accept YOLO detection directly
                    draw_detection_box(
                        frame_display, 
                        box, 
                        yolo_lbl, 
                        yolo_conf, 
                        decision_src="YOLO Primary", 
                        is_fallback=False
                    )
                    
                    # Trigger audio feedback (beep for heavy, speech for labels - with strict filters)
                    audio_manager.trigger_feedback(yolo_lbl, yolo_conf, box_area_pct)
                    
                    # Log to CSV (fallback models are marked as N/A)
                    logger.log_detection(
                        yolo_lbl=yolo_lbl, yolo_conf=yolo_conf,
                        mobilenet_lbl="N/A", mobilenet_conf=0.0,
                        effnet_lbl="N/A", effnet_conf=0.0,
                        squeezenet_lbl="N/A", squeezenet_conf=0.0,
                        final_lbl=yolo_lbl, decision="YOLO Primary",
                        inf_time_ms=(time.time() - t_start) * 1000.0
                    )
                else:
                    # Low confidence: Run secondary fallback pipeline
                    total_fallbacks_triggered += 1
                    fallback_active_this_frame = True
                    
                    # Make sure we have a valid crop
                    if crop is not None and crop.size > 0:
                        t_fallback_start = time.time()
                        
                        # Run secondary predictions
                        fb_preds = fallback_pipeline.predict_all(crop)
                        
                        if fb_preds:
                            # Apply voting engine
                            vote_result = voting_engine.vote(
                                yolo_pred={"label": yolo_lbl, "confidence": yolo_conf},
                                fallback_preds=fb_preds
                            )
                            
                            final_lbl = vote_result["final_label"]
                            decision = vote_result["decision_source"]
                            
                            # Draw bounding box (with fallback formatting)
                            # Display mapped final voted label and the highest confidence score among models
                            all_confs = [
                                yolo_conf, 
                                fb_preds["mobilenet"]["confidence"],
                                fb_preds["efficientnet"]["confidence"],
                                fb_preds["squeezenet"]["confidence"]
                            ]
                            max_conf = max(all_confs)
                            
                            draw_detection_box(
                                frame_display, 
                                box, 
                                final_lbl, 
                                max_conf, 
                                decision_src=decision, 
                                is_fallback=True
                            )
                            
                            # Trigger audio feedback (beep for heavy, speech for labels - with strict filters)
                            audio_manager.trigger_feedback(final_lbl, max_conf, box_area_pct)
                            
                            # Save crop to dataset folder for future retraining
                            if Config.SAVE_LOW_CONF_CROPS:
                                save_crop_image(crop, final_lbl)
                            
                            # Calculate latency up to fallback complete
                            inf_time = (time.time() - t_start) * 1000.0
                            
                            # Log detailed results to CSV
                            logger.log_detection(
                                yolo_lbl=yolo_lbl, yolo_conf=yolo_conf,
                                mobilenet_lbl=fb_preds["mobilenet"]["label"], 
                                mobilenet_conf=fb_preds["mobilenet"]["confidence"],
                                effnet_lbl=fb_preds["efficientnet"]["label"], 
                                effnet_conf=fb_preds["efficientnet"]["confidence"],
                                squeezenet_lbl=fb_preds["squeezenet"]["label"], 
                                squeezenet_conf=fb_preds["squeezenet"]["confidence"],
                                final_lbl=final_lbl, decision=decision,
                                inf_time_ms=inf_time
                            )
                        else:
                            # Fallback model execution failed: use original YOLO
                            draw_detection_box(
                                frame_display, box, yolo_lbl, yolo_conf, 
                                decision_src="YOLO (Fallback Failed)", is_fallback=False
                            )
                            # Trigger audio feedback (beep for heavy, speech for labels - with strict filters)
                            audio_manager.trigger_feedback(yolo_lbl, yolo_conf, box_area_pct)
                    else:
                        # Empty crop (bounding box too small or at borders)
                        draw_detection_box(
                            frame_display, box, yolo_lbl, yolo_conf, 
                            decision_src="YOLO (Invalid Crop)", is_fallback=False
                        )
                        # Trigger audio feedback (beep for heavy, speech for labels - with strict filters)
                        audio_manager.trigger_feedback(yolo_lbl, yolo_conf, box_area_pct)

                        
            # Calculate total frame inference latency
            t_end = time.time()
            latency_ms = (t_end - t_start) * 1000.0
            latency_history.append(latency_ms)
            if len(latency_history) > 100:  # Keep last 100 frames for rolling average
                latency_history.pop(0)
                
            avg_latency = sum(latency_history) / len(latency_history)
            
            # Compute FPS
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time)
            prev_time = curr_time
            
            # Smooth FPS using Exponential Moving Average (EMA)
            if fps_ema == 0.0:
                fps_ema = fps
            else:
                fps_ema = 0.9 * fps_ema + 0.1 * fps

            # Draw top HUD dashboard
            mode_str = "FALLBACK ACTIVE" if fallback_active_this_frame else "YOLO-ONLY"
            draw_hud(frame_display, fps_ema, avg_latency, mode_str)
            
            # Display result
            cv2.imshow("Hybrid Multi-Model Obstacle Detection", frame_display)
            
            # Keyboard triggers
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Manual screenshot save
                screenshot_filename = f"screenshot_{int(time.time())}.jpg"
                cv2.imwrite(screenshot_filename, frame_display)
                print(f"[INFO] Saved screenshot: {screenshot_filename}")

    except KeyboardInterrupt:
        print("[INFO] Run interrupted by user (KeyboardInterrupt).")
    finally:
        # 5. Cleanup resources
        camera.release()
        cv2.destroyAllWindows()
        
        # 6. Print session report
        print("\n" + "="*50)
        print("SESSION RUN SUMMARY")
        print("="*50)
        print(f"Total Frames Processed:    {frame_count}")
        print(f"Total Objects Detected:    {total_yolo_detections}")
        print(f"Fallbacks Triggered:       {total_fallbacks_triggered}")
        if total_yolo_detections > 0:
            pct = (total_fallbacks_triggered / total_yolo_detections) * 100
            print(f"Fallback Execution Rate:   {pct:.1f}%")
        if len(latency_history) > 0:
            print(f"Average Inference Latency: {sum(latency_history)/len(latency_history):.1f} ms")
        print(f"Low-Confidence Crops Saved:{Config.SAVE_LOW_CONF_CROPS}")
        print(f"Logs Saved to:             {Config.LOG_CSV_PATH}")
        print("="*50 + "\n")

if __name__ == "__main__":
    main()
