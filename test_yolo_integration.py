"""
Test script for YOLOv5 integration in Sign2Text-ISL project
"""

import os
import sys
import cv2
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from utils.yolo_integration import load_yolo_model
except ImportError:
    from utils.yolo_simple import load_yolo_model

def test_yolo_loading():
    """Test YOLOv5 model loading"""
    print("Testing YOLOv5 model loading...")
    
    try:
        # Test loading the model
        model = load_yolo_model(weights_path='yolo_weights/yolov5s.pt', device='cpu')
        print("✅ YOLOv5 model loaded successfully!")
        print(f"Model device: {model.device}")
        print(f"Model classes: {model.names}")
        return model
    except Exception as e:
        print(f"❌ Failed to load YOLOv5 model: {e}")
        return None

def test_yolo_detection(model):
    """Test YOLOv5 detection on a sample image"""
    print("\nTesting YOLOv5 detection...")
    
    if model is None:
        print("❌ No model available for testing")
        return
    
    # Create a test image (random noise for testing)
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    try:
        # Test detection
        results = model.detect(test_image, return_annotated=True)
        print("✅ YOLOv5 detection completed successfully!")
        print(f"Number of detections: {len(results['boxes'])}")
        print(f"Classes detected: {results.get('class_names', [])}")
        
        # Test emergency detection
        emergency_results = model.detect_emergency_gestures(test_image)
        print(f"Emergency detected: {emergency_results['emergency_detected']}")
        print(f"Emergency detections: {emergency_results['total_detections']}")
        
        return True
    except Exception as e:
        print(f"❌ Detection failed: {e}")
        return False

def test_with_webcam():
    """Test YOLOv5 with webcam (if available)"""
    print("\nTesting YOLOv5 with webcam...")
    
    model = load_yolo_model(weights_path='yolo_weights/yolov5s.pt', device='cpu')
    if model is None:
        print("❌ No model available for webcam testing")
        return
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam")
        return
    
    print("✅ Webcam opened successfully!")
    print("Press 'q' to quit, 's' to save a test image")
    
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
            print("❌ Failed to read from webcam")
            break
        
        frame_count += 1
        
        # Run detection every 10 frames to avoid performance issues
        if frame_count % 10 == 0:
            try:
                results = model.detect(frame, return_annotated=True)
                annotated_frame = results.get('annotated_image', frame)
                
                if gui_available:
                    # Show frame with detections
                    cv2.imshow('YOLOv5 Test', annotated_frame)
                else:
                    # Save frame instead of displaying
                    if frame_count % 50 == 0:  # Save every 50 frames
                        cv2.imwrite(f'yolo_test_frame_{frame_count}.jpg', annotated_frame)
                
                # Print detection info
                if len(results['boxes']) > 0:
                    print(f"Frame {frame_count}: {len(results['boxes'])} detections")
                    for i, (box, conf, cls_name) in enumerate(zip(results['boxes'], results['confidences'], results.get('class_names', []))):
                        print(f"  Detection {i+1}: {cls_name} (confidence: {conf:.2f})")
            except Exception as e:
                print(f"Detection error: {e}")
                if gui_available:
                    cv2.imshow('YOLOv5 Test', frame)
        else:
            if gui_available:
                cv2.imshow('YOLOv5 Test', frame)
        
        if gui_available:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save test image
                cv2.imwrite('yolo_test_image.jpg', frame)
                print("Test image saved as 'yolo_test_image.jpg'")
        else:
            # In headless mode, run for a limited time
            if frame_count > 100:  # Run for 100 frames
                break
    
    cap.release()
    if gui_available:
        cv2.destroyAllWindows()
    print("✅ Webcam test completed!")

def main():
    """Main test function"""
    print("=" * 50)
    print("YOLOv5 Integration Test for Sign2Text-ISL")
    print("=" * 50)
    
    # Test 1: Model loading
    model = test_yolo_loading()
    
    # Test 2: Detection on sample image
    if model:
        test_yolo_detection(model)
    
    # Test 3: Webcam test (optional)
    print("\n" + "=" * 50)
    print("Webcam Test (Optional)")
    print("=" * 50)
    user_input = input("Do you want to test with webcam? (y/n): ").lower().strip()
    if user_input == 'y':
        test_with_webcam()
    
    print("\n" + "=" * 50)
    print("Test completed!")
    print("=" * 50)

if __name__ == "__main__":
    main()
