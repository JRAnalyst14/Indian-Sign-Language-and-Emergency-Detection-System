"""
Unified Training Script for ISL Sign2Text
Trains models using both letter landmarks and emergency landmarks
"""

import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
from pathlib import Path
import json
from datetime import datetime

def load_emergency_landmarks(emergency_dir):
    """Load emergency gesture landmarks from the emergency directory"""
    sequences, labels = [], []

    emergency_path = Path(emergency_dir)
    if not emergency_path.exists():
        print(f"Emergency directory {emergency_dir} not found")
        return sequences, labels

    # Get all emergency gesture folders
    gesture_folders = [f for f in emergency_path.iterdir() if f.is_dir() and f.name not in ['extraction_stats.json']]

    for gesture_folder in gesture_folders:
        gesture_name = gesture_folder.name
        print(f"Loading {gesture_name} landmarks...")

        # Load all .npz files in this gesture folder
        for npz_file in gesture_folder.glob("*.npz"):
            try:
                with np.load(npz_file) as data:
                    landmarks = data['landmarks']  # Shape: (63,)
                    sequences.append(landmarks)
                    labels.append(gesture_name)
            except Exception as e:
                print(f"Skipping {npz_file}: {e}")
                continue

    print(f"Loaded {len(sequences)} emergency sequences from {len(gesture_folders)} classes")
    return sequences, labels

def load_letter_landmarks(letters_dir):
    """Load letter landmarks from the letters directory"""
    sequences, labels = [], []

    letters_path = Path(letters_dir)
    if not letters_path.exists():
        print(f"Letters directory {letters_dir} not found")
        return sequences, labels

    # Get all letter folders (A-Z)
    letter_folders = [f for f in letters_path.iterdir() if f.is_dir()]

    for letter_folder in letter_folders:
        letter_name = letter_folder.name
        print(f"Loading {letter_name} landmarks...")

        # Load all .npz files in this letter folder
        for npz_file in letter_folder.glob("*.npz"):
            try:
                with np.load(npz_file) as data:
                    landmarks = data['landmarks']  # Shape: (63,)
                    sequences.append(landmarks)
                    labels.append(letter_name)
            except Exception as e:
                print(f"Skipping {npz_file}: {e}")
                continue

    print(f"Loaded {len(sequences)} letter sequences from {len(letter_folders)} classes")
    return sequences, labels

def load_all_landmarks(letters_dir="data/landmarks", emergency_dir="data/emergency/landmarks"):
    """Load both letter and emergency landmarks"""
    print("Loading all landmark data...")

    # Load letter landmarks
    letter_sequences, letter_labels = load_letter_landmarks(letters_dir)

    # Load emergency landmarks
    emergency_sequences, emergency_labels = load_emergency_landmarks(emergency_dir)

    # Combine all data
    all_sequences = letter_sequences + emergency_sequences
    all_labels = letter_labels + emergency_labels

    print(f"Total sequences: {len(all_sequences)}")
    print(f"Letter sequences: {len(letter_sequences)}")
    print(f"Emergency sequences: {len(emergency_sequences)}")

    # Get unique classes
    unique_labels = sorted(list(set(all_labels)))
    print(f"Total classes: {len(unique_labels)}")
    print(f"Classes: {unique_labels}")

    return all_sequences, all_labels

def create_unified_model(num_features, num_classes):
    """Create a unified model for both letters and emergency gestures"""
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(256, activation='relu', input_shape=(num_features,)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

def train_unified_model(sequences, labels, model_name="unified", epochs=50):
    """Train the unified model"""
    print(f"\n=== Training {model_name} Model ===")

    # Convert to numpy arrays
    X = np.array(sequences)
    y = np.array(labels)

    print(f"Data shape: {X.shape}")

    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    onehot_encoder = OneHotEncoder(sparse_output=False)
    y_onehot = onehot_encoder.fit_transform(y_encoded.reshape(-1, 1))

    num_features = X.shape[1]
    num_classes = len(label_encoder.classes_)

    print(f"Number of classes: {num_classes}")
    print(f"Features per sample: {num_features}")
    print(f"Classes: {list(label_encoder.classes_)}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_onehot, test_size=0.2, random_state=42, stratify=y_onehot
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    print(f"Training samples: {X_train.shape[0]}")
    print(f"Validation samples: {X_val.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")

    # Create model
    model = create_unified_model(num_features, num_classes)

    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=15, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=f'models/checkpoints/{model_name}_best_model.keras',
            save_best_only=True,
            monitor='val_accuracy',
            mode='max'
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=7, min_lr=1e-6
        )
    ]

    # Train model
    print("Starting training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )

    # Evaluate model
    print("Evaluating model...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)

    # Get predictions for detailed metrics
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)

    # Top-3 accuracy
    top3_correct = 0
    for i in range(len(y_true)):
        top3_preds = np.argsort(y_pred_probs[i])[-3:]
        if y_true[i] in top3_preds:
            top3_correct += 1
    top3_accuracy = top3_correct / len(y_true)

    # Classification report
    report = classification_report(
        y_true, y_pred,
        target_names=label_encoder.classes_,
        output_dict=True
    )

    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Top-3 Accuracy: {top3_accuracy:.4f}")

    # Save model and label classes
    os.makedirs("models/checkpoints", exist_ok=True)
    model.save(f"models/checkpoints/{model_name}_model.keras")
    np.save(f"models/checkpoints/{model_name}_label_classes.npy", label_encoder.classes_)

    # Save training results
    results = {
        'model_name': model_name,
        'accuracy': float(accuracy),
        'top3_accuracy': float(top3_accuracy),
        'test_loss': float(test_loss),
        'num_classes': num_classes,
        'num_features': num_features,
        'training_samples': len(X_train),
        'validation_samples': len(X_val),
        'test_samples': len(X_test),
        'classes': list(label_encoder.classes_),
        'classification_report': report,
        'training_history': {
            'loss': [float(x) for x in history.history['loss']],
            'val_loss': [float(x) for x in history.history['val_loss']],
            'accuracy': [float(x) for x in history.history['accuracy']],
            'val_accuracy': [float(x) for x in history.history['val_accuracy']]
        }
    }

    # Save results
    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f"results/{model_name}_results_{timestamp}.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Model saved as: models/checkpoints/{model_name}_model.keras")
    print(f"Label classes saved as: models/checkpoints/{model_name}_label_classes.npy")
    print(f"Results saved as: {results_file}")

    return model, accuracy, results

def create_training_visualizations(results, model_name):
    """Create training visualizations"""
    print("Creating training visualizations...")

    history = results['training_history']

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'{model_name.upper()} Model - Training Results', fontsize=16)

    # Training history
    axes[0, 0].plot(history['loss'], label='Training Loss')
    axes[0, 0].plot(history['val_loss'], label='Validation Loss')
    axes[0, 0].set_title('Model Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[0, 1].plot(history['accuracy'], label='Training Accuracy')
    axes[0, 1].plot(history['val_accuracy'], label='Validation Accuracy')
    axes[0, 1].set_title('Model Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # Class distribution
    classes = results['classes']
    class_counts = []
    for cls in classes:
        count = sum(1 for label in results.get('all_labels', []) if label == cls)
        class_counts.append(count)

    axes[1, 0].bar(range(len(classes)), class_counts)
    axes[1, 0].set_title('Class Distribution')
    axes[1, 0].set_xlabel('Class')
    axes[1, 0].set_ylabel('Number of Samples')
    axes[1, 0].set_xticks(range(len(classes)))
    axes[1, 0].set_xticklabels(classes, rotation=45, ha='right')

    # Model performance summary
    axes[1, 1].text(0.1, 0.8, f'Final Accuracy: {results["accuracy"]:.4f}', fontsize=12)
    axes[1, 1].text(0.1, 0.7, f'Top-3 Accuracy: {results["top3_accuracy"]:.4f}', fontsize=12)
    axes[1, 1].text(0.1, 0.6, f'Number of Classes: {results["num_classes"]}', fontsize=12)
    axes[1, 1].text(0.1, 0.5, f'Training Samples: {results["training_samples"]}', fontsize=12)
    axes[1, 1].text(0.1, 0.4, f'Test Samples: {results["test_samples"]}', fontsize=12)
    axes[1, 1].set_title('Model Summary')
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].axis('off')

    plt.tight_layout()

    # Save plot
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plot_path = f"results/{model_name}_results_{timestamp}.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Visualizations saved to: {plot_path}")

def main():
    """Main training function"""
    print("ISL Sign2Text - Unified Training")
    print("=" * 50)

    # Load all landmark data
    sequences, labels = load_all_landmarks()

    if not sequences:
        print("No landmark data found. Please check your data directories.")
        return False

    # Train unified model
    model, accuracy, results = train_unified_model(sequences, labels, model_name="unified")

    # Create visualizations
    create_training_visualizations(results, "unified")

    print("\n=== Training Summary ===")
    print(f"Final Accuracy: {results['accuracy']:.4f}")
    print(f"Number of classes: {results['num_classes']}")
    print(f"Training samples: {results['training_samples']}")
    print(f"Test samples: {results['test_samples']}")
    print(f"Model saved: models/checkpoints/unified_model.keras")
    print(f"Label classes saved: models/checkpoints/unified_label_classes.npy")

    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\nUnified training completed successfully!")
        print("You can now use the trained model for both letter and emergency gesture recognition.")
    else:
        print("\nTraining failed. Please check your data and try again.")
