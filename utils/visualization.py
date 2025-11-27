"""
Visualization Module for ISL Sign2Text System
Provides graphical representations of recognition accuracy and performance metrics
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
import streamlit as st
from datetime import datetime
import json

class RecognitionVisualizer:
    """Handles visualization of recognition accuracy and performance metrics"""
    
    def __init__(self):
        self.accuracy_history = []
        self.confidence_scores = []
        self.gesture_counts = {}
        self.emergency_detections = []
        self.performance_metrics = {
            'total_gestures': 0,
            'correct_predictions': 0,
            'emergency_detections': 0,
            'average_confidence': 0.0,
            'response_time': []
        }
        
        # Set up plotting style
        plt.style.use('default')
        sns.set_palette("husl")
    
    def update_accuracy(self, predicted_gesture: str, confidence: float, is_correct: bool = None):
        """Update accuracy tracking with new prediction"""
        timestamp = datetime.now()
        
        self.accuracy_history.append({
            'timestamp': timestamp,
            'gesture': predicted_gesture,
            'confidence': confidence,
            'is_correct': is_correct
        })
        
        self.confidence_scores.append(confidence)
        
        # Update gesture counts
        if predicted_gesture not in self.gesture_counts:
            self.gesture_counts[predicted_gesture] = 0
        self.gesture_counts[predicted_gesture] += 1
        
        # Update performance metrics
        self.performance_metrics['total_gestures'] += 1
        if is_correct:
            self.performance_metrics['correct_predictions'] += 1
    
    def update_emergency_detection(self, emergency_type: str, confidence: float):
        """Update emergency detection tracking"""
        timestamp = datetime.now()
        
        self.emergency_detections.append({
            'timestamp': timestamp,
            'type': emergency_type,
            'confidence': confidence
        })
        
        self.performance_metrics['emergency_detections'] += 1
    
    def get_current_accuracy_rate(self) -> float:
        """Calculate current accuracy rate"""
        if not self.accuracy_history:
            return 0.0
        
        # Count explicit correct/incorrect feedback
        explicit_correct = sum(1 for entry in self.accuracy_history if entry['is_correct'] is True)
        explicit_incorrect = sum(1 for entry in self.accuracy_history if entry['is_correct'] is False)
        explicit_total = explicit_correct + explicit_incorrect
        
        # If we have explicit feedback, use it
        if explicit_total > 0:
            return explicit_correct / explicit_total
        
        # Otherwise, estimate based on confidence scores
        if self.confidence_scores:
            # Estimate accuracy based on confidence distribution
            # High confidence predictions are more likely to be correct
            high_confidence_count = sum(1 for score in self.confidence_scores if score > 0.8)
            medium_confidence_count = sum(1 for score in self.confidence_scores if 0.6 <= score <= 0.8)
            low_confidence_count = sum(1 for score in self.confidence_scores if score < 0.6)
            
            # Weighted accuracy estimation
            total_predictions = len(self.confidence_scores)
            if total_predictions > 0:
                estimated_accuracy = (
                    high_confidence_count * 0.9 +  # 90% accuracy for high confidence
                    medium_confidence_count * 0.7 +  # 70% accuracy for medium confidence
                    low_confidence_count * 0.3  # 30% accuracy for low confidence
                ) / total_predictions
                return estimated_accuracy
        
        return 0.0
    
    def get_confidence_distribution(self) -> Dict[str, float]:
        """Get confidence score distribution"""
        if not self.confidence_scores:
            return {'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0}
        
        scores = np.array(self.confidence_scores)
        return {
            'mean': float(np.mean(scores)),
            'std': float(np.std(scores)),
            'min': float(np.min(scores)),
            'max': float(np.max(scores))
        }
    
    def create_accuracy_chart(self) -> plt.Figure:
        """Create accuracy tracking chart"""
        if not self.accuracy_history:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Recognition Accuracy Over Time')
            return fig
        
        # Prepare data
        timestamps = [entry['timestamp'] for entry in self.accuracy_history]
        confidences = [entry['confidence'] for entry in self.accuracy_history]
        gestures = [entry['gesture'] for entry in self.accuracy_history]
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Plot confidence over time
        ax1.plot(timestamps, confidences, marker='o', linewidth=2, markersize=4)
        ax1.set_title('Recognition Confidence Over Time')
        ax1.set_ylabel('Confidence Score')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 1)
        
        # Add accuracy line
        accuracy_rate = self.get_current_accuracy_rate()
        ax1.axhline(y=accuracy_rate, color='red', linestyle='--', 
                   label=f'Current Accuracy: {accuracy_rate:.2%}')
        ax1.legend()
        
        # Plot gesture frequency
        gesture_counts = pd.Series(gestures).value_counts().head(10)
        ax2.bar(gesture_counts.index, gesture_counts.values)
        ax2.set_title('Most Frequently Recognized Gestures')
        ax2.set_ylabel('Count')
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        return fig
    
    def create_confidence_histogram(self) -> plt.Figure:
        """Create confidence score histogram"""
        if not self.confidence_scores:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.text(0.5, 0.5, 'No confidence data available', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Confidence Score Distribution')
            return fig
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Create histogram
        ax.hist(self.confidence_scores, bins=20, alpha=0.7, edgecolor='black')
        ax.set_title('Confidence Score Distribution')
        ax.set_xlabel('Confidence Score')
        ax.set_ylabel('Frequency')
        ax.grid(True, alpha=0.3)
        
        # Add statistics
        stats = self.get_confidence_distribution()
        ax.axvline(stats['mean'], color='red', linestyle='--', 
                  label=f'Mean: {stats["mean"]:.3f}')
        ax.axvline(stats['mean'] + stats['std'], color='orange', linestyle=':', 
                  label=f'+1 Std: {stats["mean"] + stats["std"]:.3f}')
        ax.axvline(stats['mean'] - stats['std'], color='orange', linestyle=':', 
                  label=f'-1 Std: {stats["mean"] - stats["std"]:.3f}')
        
        ax.legend()
        return fig
    
    def create_emergency_detection_chart(self) -> plt.Figure:
        """Create emergency detection visualization"""
        if not self.emergency_detections:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, 'No emergency detections', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Emergency Detection History')
            return fig
        
        # Prepare data
        emergency_types = [entry['type'] for entry in self.emergency_detections]
        emergency_confidences = [entry['confidence'] for entry in self.emergency_detections]
        emergency_timestamps = [entry['timestamp'] for entry in self.emergency_detections]
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Emergency type distribution
        emergency_counts = pd.Series(emergency_types).value_counts()
        ax1.pie(emergency_counts.values, labels=emergency_counts.index, autopct='%1.1f%%')
        ax1.set_title('Emergency Type Distribution')
        
        # Emergency confidence over time
        ax2.plot(emergency_timestamps, emergency_confidences, marker='o', linewidth=2, markersize=6, color='red')
        ax2.set_title('Emergency Detection Confidence Over Time')
        ax2.set_ylabel('Confidence Score')
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 1)
        
        plt.tight_layout()
        return fig
    
    def create_performance_dashboard(self) -> plt.Figure:
        """Create comprehensive performance dashboard"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('ISL Recognition Performance Dashboard', fontsize=16)
        
        # Overall accuracy
        accuracy_rate = self.get_current_accuracy_rate()
        ax1.pie([accuracy_rate, 1-accuracy_rate], 
               labels=[f'Correct ({accuracy_rate:.1%})', f'Incorrect ({1-accuracy_rate:.1%})'],
               autopct='%1.1f%%', startangle=90)
        ax1.set_title('Overall Recognition Accuracy')
        
        # Performance metrics
        metrics = self.performance_metrics
        metric_names = ['Total Gestures', 'Correct Predictions', 'Emergency Detections']
        metric_values = [metrics['total_gestures'], metrics['correct_predictions'], metrics['emergency_detections']]
        
        bars = ax2.bar(metric_names, metric_values)
        ax2.set_title('Performance Metrics')
        ax2.set_ylabel('Count')
        
        # Add value labels on bars
        for bar, value in zip(bars, metric_values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                    str(value), ha='center', va='bottom')
        
        # Confidence distribution
        if self.confidence_scores:
            ax3.hist(self.confidence_scores, bins=15, alpha=0.7, edgecolor='black')
            stats = self.get_confidence_distribution()
            ax3.axvline(stats['mean'], color='red', linestyle='--', 
                       label=f'Mean: {stats["mean"]:.3f}')
            ax3.legend()
        
        ax3.set_title('Confidence Score Distribution')
        ax3.set_xlabel('Confidence Score')
        ax3.set_ylabel('Frequency')
        ax3.grid(True, alpha=0.3)
        
        # Top recognized gestures
        if self.gesture_counts:
            top_gestures = dict(sorted(self.gesture_counts.items(), key=lambda x: x[1], reverse=True)[:8])
            ax4.bar(range(len(top_gestures)), list(top_gestures.values()))
            ax4.set_xticks(range(len(top_gestures)))
            ax4.set_xticklabels(list(top_gestures.keys()), rotation=45, ha='right')
            ax4.set_title('Top Recognized Gestures')
            ax4.set_ylabel('Count')
        
        plt.tight_layout()
        return fig
    
    def get_performance_summary(self) -> Dict:
        """Get comprehensive performance summary"""
        stats = self.get_confidence_distribution()
        
        return {
            'accuracy_rate': self.get_current_accuracy_rate(),
            'total_gestures': self.performance_metrics['total_gestures'],
            'correct_predictions': self.performance_metrics['correct_predictions'],
            'emergency_detections': self.performance_metrics['emergency_detections'],
            'confidence_stats': stats,
            'top_gestures': dict(sorted(self.gesture_counts.items(), key=lambda x: x[1], reverse=True)[:5]),
            'session_duration': len(self.accuracy_history)
        }
    
    def export_data(self, filename: str = None):
        """Export visualization data to JSON"""
        if filename is None:
            filename = f"recognition_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        export_data = {
            'accuracy_history': [
                {
                    'timestamp': entry['timestamp'].isoformat(),
                    'gesture': entry['gesture'],
                    'confidence': entry['confidence'],
                    'is_correct': entry['is_correct']
                }
                for entry in self.accuracy_history
            ],
            'emergency_detections': [
                {
                    'timestamp': entry['timestamp'].isoformat(),
                    'type': entry['type'],
                    'confidence': entry['confidence']
                }
                for entry in self.emergency_detections
            ],
            'performance_metrics': self.performance_metrics,
            'gesture_counts': self.gesture_counts,
            'performance_summary': self.get_performance_summary()
        }
        
        with open(filename, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        return filename

# Global visualizer instance
visualizer = RecognitionVisualizer()

def update_recognition_accuracy(predicted_gesture: str, confidence: float, is_correct: bool = None):
    """Update recognition accuracy tracking"""
    visualizer.update_accuracy(predicted_gesture, confidence, is_correct)

def update_emergency_detection(emergency_type: str, confidence: float):
    """Update emergency detection tracking"""
    visualizer.update_emergency_detection(emergency_type, confidence)

def get_current_accuracy_rate() -> float:
    """Get current accuracy rate"""
    return visualizer.get_current_accuracy_rate()

def create_accuracy_visualization():
    """Create accuracy visualization"""
    return visualizer.create_accuracy_chart()

def create_performance_dashboard():
    """Create performance dashboard"""
    return visualizer.create_performance_dashboard()

def get_performance_summary():
    """Get performance summary"""
    return visualizer.get_performance_summary()
