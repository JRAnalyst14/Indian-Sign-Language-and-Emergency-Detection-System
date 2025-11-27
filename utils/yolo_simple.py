"""
Simple YOLOv5 Integration using torch.hub

This module provides a simpler YOLOv5 integration using torch.hub
as a fallback when the full YOLOv5 source is not available.
"""

import os
import sys
import torch
import numpy as np
import cv2
import logging

class SimpleYOLOv5Detector:
    """
    Simple YOLOv5 detector using torch.hub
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
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.model = None
        self.names = None
        
        # Default weights path
        if weights_path is None:
            weights_path = 'yolo_weights/yolov5s.pt'
        
        self.weights_path = weights_path
        self.load_model()
    
    def load_model(self):
        """Load YOLOv5 model from weights file using torch.hub"""
        try:
            if not os.path.exists(self.weights_path):
                # Try to download from torch.hub
                logging.info(f"Weights not found at {self.weights_path}, downloading from torch.hub...")
                self.model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
            else:
                # Load custom weights
                self.model = torch.hub.load('ultralytics/yolov5', 'custom', path=self.weights_path, force_reload=True)
            
            # Set device and confidence threshold
            self.model.to(self.device)
            self.model.conf = self.conf_threshold
            self.model.iou = self.iou_threshold
            
            # Get class names
            self.names = self.model.names
            
            logging.info(f"YOLOv5 model loaded successfully")
            logging.info(f"Model device: {self.device}")
            logging.info(f"Classes: {list(self.names.values())}")
            
        except Exception as e:
            logging.error(f"Failed to load YOLOv5 model: {e}")
            self.model = None
            self.names = None
    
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
                'class_names': [],
                'annotated_image': image if return_annotated else None
            }
        
        try:
            # Run inference
            results = self.model(image)
            
            # Get detections
            detections = results.pandas().xyxy[0]  # Convert to pandas DataFrame
            
            boxes = []
            confidences = []
            classes = []
            class_names = []
            
            for _, detection in detections.iterrows():
                if detection['confidence'] >= self.conf_threshold:
                    x1, y1, x2, y2 = int(detection['xmin']), int(detection['ymin']), int(detection['xmax']), int(detection['ymax'])
                    boxes.append([x1, y1, x2, y2])
                    confidences.append(detection['confidence'])
                    classes.append(int(detection['class']))
                    class_names.append(detection['name'])
            
            result = {
                'boxes': boxes,
                'confidences': confidences,
                'classes': classes,
                'class_names': class_names
            }
            
            # Create annotated image if requested
            if return_annotated:
                annotated_image = self.annotate_image(image, boxes, confidences, class_names)
                result['annotated_image'] = annotated_image
            
            return result
            
        except Exception as e:
            logging.error(f"Error during YOLOv5 inference: {e}")
            return {
                'boxes': [],
                'confidences': [],
                'classes': [],
                'class_names': [],
                'annotated_image': image if return_annotated else None
            }
    
    def annotate_image(self, image, boxes, confidences, class_names):
        """
        Annotate image with detection results
        
        Args:
            image (numpy.ndarray): Original image
            boxes (list): List of bounding boxes
            confidences (list): List of confidence scores
            class_names (list): List of class names
            
        Returns:
            numpy.ndarray: Annotated image
        """
        annotated_image = image.copy()
        
        for i, (box, conf, cls_name) in enumerate(zip(boxes, confidences, class_names)):
            x1, y1, x2, y2 = box
            
            # Draw bounding box
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f'{cls_name}: {conf:.2f}'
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
            emergency_classes (list): List of class names considered as emergency gestures
            
        Returns:
            dict: Emergency detection results
        """
        if emergency_classes is None:
            # Default emergency classes (adjust based on your needs)
            emergency_classes = ['person']  # For now, using 'person' as emergency class
        
        results = self.detect(image)
        
        # Filter for emergency classes
        emergency_detections = []
        for i, (box, conf, cls_name) in enumerate(zip(results['boxes'], results['confidences'], results['class_names'])):
            if cls_name in emergency_classes:
                emergency_detections.append({
                    'box': box,
                    'confidence': conf,
                    'class_name': cls_name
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
        SimpleYOLOv5Detector: Loaded detector instance
    """
    return SimpleYOLOv5Detector(weights_path=weights_path, device=device)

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
