"""
YOLOv5 Integration Module for Sign2Text-ISL Project

This module provides utilities for loading and using YOLOv5 models
for emergency gesture detection in the Indian Sign Language project.
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path
import logging

# Add YOLOv5 to path
YOLO_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'yolov5-master', 'yolov5-master')
if YOLO_PATH not in sys.path:
    sys.path.append(YOLO_PATH)

try:
    from models.experimental import attempt_load
    from utils.general import non_max_suppression, scale_coords
    from utils.torch_utils import select_device
    from utils.augmentations import letterbox
    YOLO_AVAILABLE = True
except ImportError as e:
    logging.warning(f"YOLOv5 modules not found: {e}")
    logging.warning("Make sure YOLOv5 is properly installed and yolov5-master folder exists")
    YOLO_AVAILABLE = False

class YOLOv5Detector:
    """
    YOLOv5 detector for emergency gesture detection
    """
    
    def __init__(self, weights_path=None, device='cpu', conf_threshold=0.5, iou_threshold=0.45):
        """
        Initialize YOLOv5 detector
        
        Args:
            weights_path (str): Path to YOLOv5 weights file
            device (str): Device to run inference on ('cpu', 'cuda', 'mps')
            conf_threshold (float): Confidence threshold for detections
            iou_threshold (float): IoU threshold for NMS
        """
        if not YOLO_AVAILABLE:
            logging.error("YOLOv5 modules not available. Please install YOLOv5 properly.")
            self.device = None
            self.conf_threshold = conf_threshold
            self.iou_threshold = iou_threshold
            self.model = None
            self.names = None
            self.weights_path = weights_path
            return
        
        self.device = select_device(device)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.model = None
        self.names = None
        
        # Default weights path
        if weights_path is None:
            weights_path = os.path.join(YOLO_PATH, 'weights', 'yolov5s.pt')
        
        self.weights_path = weights_path
        self.load_model()
    
    def load_model(self):
        """Load YOLOv5 model from weights file"""
        if not YOLO_AVAILABLE:
            logging.error("Cannot load model: YOLOv5 modules not available")
            self.model = None
            self.names = None
            return
        
        try:
            if not os.path.exists(self.weights_path):
                raise FileNotFoundError(f"Weights file not found: {self.weights_path}")
            
            # Load model
            self.model = attempt_load(self.weights_path, map_location=self.device)
            self.model.to(self.device)
            self.model.eval()
            
            # Get class names
            if hasattr(self.model, 'module'):
                self.names = self.model.module.names
            else:
                self.names = self.model.names
            
            logging.info(f"YOLOv5 model loaded successfully from {self.weights_path}")
            logging.info(f"Model device: {self.device}")
            logging.info(f"Classes: {self.names}")
            
        except Exception as e:
            logging.error(f"Failed to load YOLOv5 model: {e}")
            self.model = None
            self.names = None
    
    def preprocess_image(self, image, img_size=640):
        """
        Preprocess image for YOLOv5 inference
        
        Args:
            image (numpy.ndarray): Input image (BGR or RGB)
            img_size (int): Target image size
            
        Returns:
            tuple: (processed_image, original_shape, processed_shape)
        """
        # Convert BGR to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Store original shape
        original_shape = image.shape[:2]  # (height, width)
        
        # Apply letterbox transformation
        processed_image = letterbox(image, img_size, stride=32, auto=True)[0]
        
        # Convert to tensor and normalize
        processed_image = processed_image.transpose((2, 0, 1))[::-1]  # HWC to CHW, BGR to RGB
        processed_image = np.ascontiguousarray(processed_image)
        processed_image = torch.from_numpy(processed_image).to(self.device)
        processed_image = processed_image.float() / 255.0
        
        if processed_image.ndimension() == 3:
            processed_image = processed_image.unsqueeze(0)
        
        return processed_image, original_shape, processed_image.shape[2:]
    
    def detect(self, image, return_annotated=False):
        """
        Run YOLOv5 inference on image
        
        Args:
            image (numpy.ndarray): Input image
            return_annotated (bool): Whether to return annotated image
            
        Returns:
            dict: Detection results containing boxes, confidences, classes, and optionally annotated image
        """
        if self.model is None:
            return {
                'boxes': [],
                'confidences': [],
                'classes': [],
                'annotated_image': image if return_annotated else None
            }
        
        try:
            # Preprocess image
            processed_image, original_shape, processed_shape = self.preprocess_image(image)
            
            # Run inference
            with torch.no_grad():
                predictions = self.model(processed_image)[0]
            
            # Apply NMS
            predictions = non_max_suppression(
                predictions, 
                conf_thres=self.conf_threshold, 
                iou_thres=self.iou_threshold
            )[0]
            
            # Process detections
            boxes = []
            confidences = []
            classes = []
            
            if predictions is not None and len(predictions) > 0:
                # Scale boxes back to original image size
                predictions[:, :4] = scale_coords(processed_shape, predictions[:, :4], original_shape).round()
                
                for *box, conf, cls in predictions:
                    x1, y1, x2, y2 = map(int, box)
                    boxes.append([x1, y1, x2, y2])
                    confidences.append(float(conf))
                    classes.append(int(cls))
            
            result = {
                'boxes': boxes,
                'confidences': confidences,
                'classes': classes,
                'class_names': [self.names[cls] if cls < len(self.names) else f'class_{cls}' for cls in classes]
            }
            
            # Create annotated image if requested
            if return_annotated:
                annotated_image = self.annotate_image(image, boxes, confidences, classes)
                result['annotated_image'] = annotated_image
            
            return result
            
        except Exception as e:
            logging.error(f"Error during YOLOv5 inference: {e}")
            return {
                'boxes': [],
                'confidences': [],
                'classes': [],
                'annotated_image': image if return_annotated else None
            }
    
    def annotate_image(self, image, boxes, confidences, classes):
        """
        Annotate image with detection results
        
        Args:
            image (numpy.ndarray): Original image
            boxes (list): List of bounding boxes
            confidences (list): List of confidence scores
            classes (list): List of class indices
            
        Returns:
            numpy.ndarray: Annotated image
        """
        import cv2
        
        annotated_image = image.copy()
        
        for i, (box, conf, cls) in enumerate(zip(boxes, confidences, classes)):
            x1, y1, x2, y2 = box
            
            # Get class name
            class_name = self.names[cls] if cls < len(self.names) else f'class_{cls}'
            
            # Draw bounding box
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f'{class_name}: {conf:.2f}'
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(annotated_image, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), (0, 255, 0), -1)
            cv2.putText(annotated_image, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        return annotated_image
    
    def detect_emergency_gestures(self, image, emergency_classes=None):
        """
        Detect emergency gestures specifically
        
        Args:
            image (numpy.ndarray): Input image
            emergency_classes (list): List of class indices considered as emergency gestures
            
        Returns:
            dict: Emergency detection results
        """
        if emergency_classes is None:
            # Default emergency classes (adjust based on your trained model)
            emergency_classes = [0]  # Assuming class 0 is emergency
        
        results = self.detect(image)
        
        # Filter for emergency classes
        emergency_detections = []
        for i, (box, conf, cls) in enumerate(zip(results['boxes'], results['confidences'], results['classes'])):
            if cls in emergency_classes:
                emergency_detections.append({
                    'box': box,
                    'confidence': conf,
                    'class': cls,
                    'class_name': results['class_names'][i]
                })
        
        return {
            'emergency_detected': len(emergency_detections) > 0,
            'detections': emergency_detections,
            'total_detections': len(emergency_detections)
        }

def load_yolo_model(weights_path=None, device='cpu'):
    """
    Convenience function to load YOLOv5 model
    
    Args:
        weights_path (str): Path to weights file
        device (str): Device to use
        
    Returns:
        YOLOv5Detector: Loaded detector instance
    """
    return YOLOv5Detector(weights_path=weights_path, device=device)

# Example usage and testing
if __name__ == "__main__":
    import cv2
    
    # Test the detector
    detector = load_yolo_model()
    
    # Test with a sample image (if available)
    test_image_path = "test_image.jpg"
    if os.path.exists(test_image_path):
        image = cv2.imread(test_image_path)
        results = detector.detect(image, return_annotated=True)
        print(f"Detections: {len(results['boxes'])}")
        print(f"Classes: {results['class_names']}")
        
        # Save annotated image
        if 'annotated_image' in results:
            cv2.imwrite("annotated_test.jpg", results['annotated_image'])
            print("Annotated image saved as 'annotated_test.jpg'")
    else:
        print("No test image found. Please provide a test image to run the detector.")
