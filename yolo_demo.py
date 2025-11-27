"""
YOLOv5 Demo Script for Sign2Text-ISL

This script demonstrates the YOLOv5 integration for emergency gesture detection.
"""

import cv2
import numpy as np
from utils.yolo_integration import load_yolo_model

def main():
    print("YOLOv5 Emergency Gesture Detection Demo")
    print("=" * 40)
    
    # Load model
    print("Loading YOLOv5 model...")
    model = load_yolo_model(weights_path='yolo_weights/yolov5s.pt', device='cpu')
    
    if model is None:
        print("❌ Failed to load model")
        return
    
    print("✅ Model loaded successfully!")
    print(f"Available classes: {model.names}")
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam")
        return
    
    print("\nPress 'q' to quit, 's' to save image")
    print("Emergency detection is active...")
    
    # Test if OpenCV GUI is available
    try:
        test_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.imshow('Test', test_frame)
        cv2.destroyAllWindows()
        gui_available = True
        print("✅ OpenCV GUI is available")
    except Exception as e:
        gui_available = False
        print(f"⚠️ OpenCV GUI not available: {e}")
        print("Running in headless mode (will save images instead of displaying)")
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Run detection every 5 frames for better performance
        if frame_count % 5 == 0:
            # Detect emergency gestures
            emergency_results = model.detect_emergency_gestures(frame)
            
            if emergency_results['emergency_detected']:
                print(f"🚨 EMERGENCY DETECTED! ({emergency_results['total_detections']} detections)")
                for detection in emergency_results['detections']:
                    print(f"  - {detection['class_name']} (confidence: {detection['confidence']:.2f})")
            
            # Get full detection results with annotations
            results = model.detect(frame, return_annotated=True)
            display_frame = results.get('annotated_image', frame)
        else:
            display_frame = frame
        
        if gui_available:
            # Show frame
            cv2.imshow('YOLOv5 Emergency Detection', display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                cv2.imwrite('emergency_detection_demo.jpg', display_frame)
                print("Image saved as 'emergency_detection_demo.jpg'")
        else:
            # In headless mode, save images periodically
            if frame_count % 30 == 0:  # Save every 30 frames
                cv2.imwrite(f'emergency_detection_frame_{frame_count}.jpg', display_frame)
                print(f"Frame {frame_count} saved as 'emergency_detection_frame_{frame_count}.jpg'")
            
            # Run for limited time in headless mode
            if frame_count > 150:  # Run for 150 frames
                break
    
    cap.release()
    if gui_available:
        cv2.destroyAllWindows()
    print("Demo completed!")

if __name__ == "__main__":
    main()
