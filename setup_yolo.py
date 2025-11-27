"""
YOLOv5 Setup Script for Sign2Text-ISL Project

This script helps set up YOLOv5 integration for the Sign2Text-ISL project.
It downloads weights, sets up the environment, and tests the integration.
"""

import os
import sys
import subprocess
import requests
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible"""
    print("Checking Python version...")
    if sys.version_info < (3, 7):
        print("❌ Python 3.7 or higher is required")
        return False
    print(f"✅ Python {sys.version.split()[0]} is compatible")
    return True

def install_requirements():
    """Install required packages"""
    print("\nInstalling requirements...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False

def download_yolo_weights():
    """Download YOLOv5 weights if not present"""
    print("\nChecking YOLOv5 weights...")
    
    weights_dir = Path("yolo_weights")
    weights_dir.mkdir(exist_ok=True)
    
    weights_files = {
        "yolov5s.pt": "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt",
        "yolov5m.pt": "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5m.pt"
    }
    
    for weight_name, url in weights_files.items():
        weight_path = weights_dir / weight_name
        if not weight_path.exists():
            print(f"Downloading {weight_name}...")
            try:
                response = requests.get(url, stream=True)
                response.raise_for_status()
                
                with open(weight_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                
                print(f"✅ {weight_name} downloaded successfully")
            except Exception as e:
                print(f"❌ Failed to download {weight_name}: {e}")
                return False
        else:
            print(f"✅ {weight_name} already exists")
    
    return True

def setup_yolo_structure():
    """Set up YOLOv5 directory structure"""
    print("\nSetting up YOLOv5 structure...")
    
    # Check if yolov5-master exists
    yolo_path = Path("yolov5-master/yolov5-master")
    if not yolo_path.exists():
        print("❌ YOLOv5 directory not found. Please ensure yolov5-master folder exists.")
        return False
    
    print("✅ YOLOv5 directory found")
    return True

def test_integration():
    """Test the YOLOv5 integration"""
    print("\nTesting YOLOv5 integration...")
    
    try:
        # Import our integration
        from utils.yolo_integration import load_yolo_model
        
        # Test loading
        model = load_yolo_model(weights_path='yolo_weights/yolov5s.pt', device='cpu')
        if model is None:
            print("❌ Failed to load YOLOv5 model")
            return False
        
        print("✅ YOLOv5 integration test passed")
        return True
        
    except Exception as e:
        print(f"❌ YOLOv5 integration test failed: {e}")
        return False

def create_demo_script():
    """Create a demo script for testing"""
    print("\nCreating demo script...")
    
    demo_content = '''"""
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
    
    print("\\nPress 'q' to quit, 's' to save image")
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
'''
    
    with open("yolo_demo.py", "w", encoding='utf-8') as f:
        f.write(demo_content)
    
    print("✅ Demo script created: yolo_demo.py")

def main():
    """Main setup function"""
    print("=" * 60)
    print("YOLOv5 Setup for Sign2Text-ISL Project")
    print("=" * 60)
    
    # Step 1: Check Python version
    if not check_python_version():
        return False
    
    # Step 2: Install requirements
    if not install_requirements():
        return False
    
    # Step 3: Set up YOLOv5 structure
    if not setup_yolo_structure():
        return False
    
    # Step 4: Download weights
    if not download_yolo_weights():
        return False
    
    # Step 5: Test integration
    if not test_integration():
        return False
    
    # Step 6: Create demo script
    create_demo_script()
    
    print("\n" + "=" * 60)
    print("✅ YOLOv5 setup completed successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Run 'python yolo_demo.py' to test the integration")
    print("2. Run 'streamlit run web_app/streamlit_app.py' to use the full app")
    print("3. The YOLOv5 model is now integrated for emergency gesture detection")
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        print("\n❌ Setup failed. Please check the errors above.")
        sys.exit(1)
    else:
        print("\n🎉 Setup completed successfully!")
