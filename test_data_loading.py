"""
Test script to verify data loading functionality
"""

import os
import numpy as np
from pathlib import Path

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

def main():
    """Test data loading"""
    print("Testing Data Loading for ISL Sign2Text")
    print("=" * 50)

    # Load all landmark data
    sequences, labels = load_all_landmarks()

    if not sequences:
        print("No landmark data found. Please check your data directories.")
        return False

    # Analyze the data
    print("\n=== Data Analysis ===")

    # Check data shapes
    sequence_shapes = [seq.shape for seq in sequences]
    unique_shapes = set(sequence_shapes)
    print(f"Sequence shapes found: {unique_shapes}")

    # Check label distribution
    from collections import Counter
    label_counts = Counter(labels)
    print(f"Label distribution:")
    for label, count in sorted(label_counts.items()):
        print(f"  {label}: {count} samples")

    # Check data ranges
    all_data = np.array(sequences)
    print(f"Data shape: {all_data.shape}")
    print(f"Data range: [{all_data.min():.3f}, {all_data.max():.3f}]")
    print(f"Data mean: {all_data.mean():.3f}")
    print(f"Data std: {all_data.std():.3f}")

    print("\n=== Test Results ===")
    print("✓ Data loading successful")
    print(f"✓ Total samples: {len(sequences)}")
    print(f"✓ Total classes: {len(set(labels))}")
    print(f"✓ Features per sample: {all_data.shape[1]}")

    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\nData loading test completed successfully!")
        print("The unified training script should work with this data.")
    else:
        print("\nData loading test failed.")
