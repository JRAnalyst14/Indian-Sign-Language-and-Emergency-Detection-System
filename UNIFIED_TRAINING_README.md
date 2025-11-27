# Unified Training for ISL Sign2Text

This document explains how to use the unified training script that combines both letter landmarks and emergency gesture landmarks for training a single model capable of recognizing both types of signs.

## Overview

The `unified_training.py` script loads landmark data from both:
- `data/landmarks/` - Letter landmarks (A-Z)
- `data/emergency/landmarks/` - Emergency gesture landmarks (ACCIDENT, AMBULANCE, DANGER, DOCTOR, EMERGENCY, FIRE, HELP, POLICE)

It trains a unified model that can recognize all 34 classes (26 letters + 8 emergency gestures).

## Data Format

### Letter Landmarks
- Location: `data/landmarks/{letter}/landmarks_*.npz`
- Structure: Each .npz file contains a 'landmarks' key with shape (63,) representing 21 hand landmarks × 3 coordinates (x, y, z)
- Label: Inferred from the folder name (A, B, C, ..., Z)

### Emergency Landmarks
- Location: `data/emergency/landmarks/{gesture}/gesture_files.npz`
- Structure: Each .npz file contains 'landmarks' key with shape (63,) and 'class_name' key with the gesture name
- Label: Stored in the 'class_name' field within each .npz file

## Usage

### Method 1: Direct Execution
```bash
python unified_training.py
```

### Method 2: Using the Run Script
```bash
python run_unified_training.py
```

## Requirements

Make sure you have all required packages installed:
```bash
pip install -r requirements.txt
```

Key dependencies:
- tensorflow (or tensorflow-cpu)
- numpy
- scikit-learn
- matplotlib
- pathlib

## Model Architecture

The unified model uses:
- Dense layers with Batch Normalization
- Dropout for regularization
- Adam optimizer with learning rate scheduling
- Early stopping and model checkpointing

## Output

The training script saves:
1. **Model files**: `models/checkpoints/unified_model.keras`
2. **Label classes**: `models/checkpoints/unified_label_classes.npy`
3. **Training results**: `results/unified_results_{timestamp}.json`
4. **Visualizations**: `results/unified_results_{timestamp}.png`

## Training Parameters

- **Epochs**: 50 (with early stopping)
- **Batch size**: 32
- **Validation split**: 20%
- **Test split**: 20%
- **Features**: 63 (21 landmarks × 3 coordinates)

## Expected Results

After successful training, you should see:
- A unified model capable of recognizing 34 different sign classes
- Training/validation accuracy plots
- Classification metrics (precision, recall, F1-score)
- Top-3 accuracy for gesture recognition
- Confusion matrix and per-class accuracy

## Testing the Model

After training, you can test the model using your existing web application or create a simple test script:

```python
import numpy as np
import tensorflow as tf

# Load the trained model
model = tf.keras.models.load_model('models/checkpoints/unified_model.keras')
label_classes = np.load('models/checkpoints/unified_label_classes.npy')

# Your landmark data here
# landmark_data = np.array([...])  # Shape: (63,)

# Make prediction
prediction = model.predict(landmark_data.reshape(1, -1))
predicted_class = label_classes[np.argmax(prediction)]
print(f"Predicted: {predicted_class}")
```

## Troubleshooting

### Common Issues

1. **TensorFlow Import Error**
   ```bash
   pip install tensorflow-cpu  # CPU-only version
   # or
   pip install tensorflow  # GPU version (if CUDA available)
   ```

2. **No Data Found**
   - Check that `data/landmarks/` and `data/emergency/landmarks/` exist
   - Verify .npz files are present in the subdirectories

3. **Memory Issues**
   - Reduce batch size in the script
   - Use a smaller subset of data for testing

4. **Training Too Slow**
   - The script uses CPU by default
   - Consider using Google Colab or a GPU instance for faster training

### Data Loading Test

Before running full training, test data loading:
```bash
python test_data_loading.py
```

This will verify that your data can be loaded correctly without training.

## Integration with Existing System

The trained unified model can be integrated into your existing Streamlit or Flask applications by:

1. Loading the model: `tf.keras.models.load_model('models/checkpoints/unified_model.keras')`
2. Loading labels: `np.load('models/checkpoints/unified_label_classes.npy')`
3. Using the same landmark extraction pipeline as your existing system

## Performance Expectations

- **Training time**: 10-60 minutes depending on hardware and data size
- **Expected accuracy**: 85-95% for letters, 70-90% for emergency gestures
- **Model size**: ~500KB - 2MB depending on architecture

## Next Steps

After successful training:
1. Evaluate model performance on test data
2. Fine-tune hyperparameters if needed
3. Deploy the model in your application
4. Consider collecting more diverse training data for better performance
