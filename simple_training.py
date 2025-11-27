"""
Simplified Training Script for ISL Sign2Text System
Works with existing data structure and creates enhanced models
"""

import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from models.landmark_bilstm import create_bilstm_classifier

def load_existing_data():
    """Load data from existing landmarks directory"""
    data_dir = Path("data/processed/landmarks")
    
    if not data_dir.exists():
        print("Landmarks directory not found. Please run data preparation first.")
        return None, None
    
    sequences, labels = [], []
    
    # Load all .npz files recursively from subdirectories
    npz_files = list(data_dir.rglob("*.npz"))
    print(f"Found {len(npz_files)} .npz files in {data_dir}")
    
    for npz_file in npz_files:
        try:
            with np.load(npz_file) as data:
                sequences.append(data['data'])
                labels.append(str(data['label']))
        except Exception as e:
            print(f"Skipping {npz_file}: {e}")
            continue
    
    if not sequences:
        print("No valid data found in landmarks directory")
        return None, None
    
    print(f"Loaded {len(sequences)} sequences")
    return sequences, labels

def prepare_data(sequences, labels):
    """Prepare data for training"""
    print("Preparing data for training...")
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(labels)
    onehot_encoder = OneHotEncoder(sparse_output=False)
    y_onehot = onehot_encoder.fit_transform(y_encoded.reshape(-1, 1))
    num_classes = len(label_encoder.classes_)
    
    # Handle sequences - ensure they're the right shape
    X_processed = []
    for seq in sequences:
        if len(seq.shape) == 1:
            # Single frame, reshape to (1, features)
            X_processed.append(seq.reshape(1, -1))
        elif len(seq.shape) == 2:
            # Already (frames, features)
            X_processed.append(seq)
        else:
            print(f"⚠️ Unexpected sequence shape: {seq.shape}")
            continue
    
    # Pad sequences to same length
    max_length = max(len(seq) for seq in X_processed)
    X_padded = []
    
    for seq in X_processed:
        if len(seq) < max_length:
            # Pad with zeros
            padding = np.zeros((max_length - len(seq), seq.shape[1]))
            padded_seq = np.vstack([seq, padding])
        else:
            padded_seq = seq
        X_padded.append(padded_seq)
    
    X_padded = np.array(X_padded)
    
    # Determine number of features
    num_features = X_padded.shape[2]
    
    print(f"Data shape: {X_padded.shape}")
    print(f"Labels shape: {y_onehot.shape}")
    print(f"Number of classes: {num_classes}")
    print(f"Features per sample: {num_features}")
    print(f"Classes: {list(label_encoder.classes_)}")
    
    return X_padded, y_onehot, label_encoder, num_features, num_classes

def train_model(X_train, X_val, y_train, y_val, num_features, num_classes, label_encoder):
    """Train the BiLSTM model"""
    print("Training BiLSTM model...")
    
    # Create model
    model = create_bilstm_classifier(
        input_shape=(X_train.shape[1], num_features),
        num_classes=num_classes
    )
    
    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', 
            patience=10, 
            restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath='models/checkpoints/enhanced_model.keras',
            save_best_only=True,
            monitor='val_accuracy',
            mode='max'
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', 
            factor=0.5, 
            patience=5, 
            min_lr=1e-6
        )
    ]
    
    # Train model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,  # Reduced for faster training
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )
    
    return model, history

def evaluate_model(model, X_test, y_test, label_encoder):
    """Evaluate model and generate metrics"""
    print("Evaluating model...")
    
    # Get predictions
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_true, y_pred)
    
    # Top-3 accuracy
    top3_correct = 0
    for i in range(len(y_true)):
        true_label = y_true[i]
        top3_preds = np.argsort(y_pred_probs[i])[-3:]
        if true_label in top3_preds:
            top3_correct += 1
    top3_accuracy = top3_correct / len(y_true)
    
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Top-3 Accuracy: {top3_accuracy:.4f}")
    
    # Classification report
    report = classification_report(
        y_true, y_pred, 
        target_names=label_encoder.classes_,
        output_dict=True
    )
    
    return accuracy, top3_accuracy, report

def create_visualizations(history, label_encoder, accuracy):
    """Create training visualizations"""
    print("Creating visualizations...")
    
    # Create results directory
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    # Training history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss
    ax1.plot(history.history['loss'], label='Training Loss')
    ax1.plot(history.history['val_loss'], label='Validation Loss')
    ax1.set_title('Model Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy
    ax2.plot(history.history['accuracy'], label='Training Accuracy')
    ax2.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax2.set_title('Model Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    # Add final accuracy to plot
    ax2.text(0.02, 0.98, f'Final Test Accuracy: {accuracy:.3f}', 
             transform=ax2.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(results_dir / 'training_results.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Visualizations saved to {results_dir / 'training_results.png'}")

def main():
    """Main training function"""
    print("Starting Simplified Training for ISL Sign2Text System")
    print("=" * 60)
    
    # Load data
    sequences, labels = load_existing_data()
    if sequences is None:
        return False
    
    # Prepare data
    X, y, label_encoder, num_features, num_classes = prepare_data(sequences, labels)
    
    # Split data
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Validation samples: {X_val.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")
    
    # Train model
    model, history = train_model(X_train, X_val, y_train, y_val, num_features, num_classes, label_encoder)
    
    # Evaluate model
    accuracy, top3_accuracy, report = evaluate_model(model, X_test, y_test, label_encoder)
    
    # Create visualizations
    create_visualizations(history, label_encoder, accuracy)
    
    # Save label classes
    np.save('models/checkpoints/enhanced_label_classes.npy', label_encoder.classes_)
    
    print("\nTraining completed successfully!")
    print(f"Final Test Accuracy: {accuracy:.3f}")
    print(f"Top-3 Accuracy: {top3_accuracy:.3f}")
    print("Model saved to: models/checkpoints/enhanced_model.keras")
    print("Label classes saved to: models/checkpoints/enhanced_label_classes.npy")
    print("Visualizations saved to: results/training_results.png")
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        print("\nTraining failed. Please check the errors above.")
        exit(1)
    else:
        print("\nTraining completed successfully!")
