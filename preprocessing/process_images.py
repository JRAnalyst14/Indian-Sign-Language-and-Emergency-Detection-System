import cv2
import mediapipe as mp
import numpy as np
import os

# --- Configuration ---
# Build paths relative to the script's location for robustness
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SOURCE_IMAGE_DIR = os.path.join(PROJECT_ROOT, 'data', 'ISL_Dataset')
LANDMARK_OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'data', 'landmarks')
NUM_FEATURES = 2 * 21 * 3  # 2 hands * 21 landmarks * 3 coords

# --- MediaPipe Setup ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def normalize_landmarks(landmarks):
    """
    Normalize landmarks by translating them to the wrist (landmark 0) as the origin
    and scaling them based on the maximum distance from the origin.
    """
    landmarks_np = np.array([[lm.x, lm.y, lm.z] for lm in landmarks.landmark])
    origin = landmarks_np[0].copy()
    landmarks_translated = landmarks_np - origin
    max_val = np.max(np.abs(landmarks_translated))
    if max_val == 0:
        return landmarks_translated.flatten()
    landmarks_normalized = landmarks_translated / max_val
    return landmarks_normalized.flatten()

def process_image_dataset(source_dir, output_dir):
    """
    Iterates through a directory of labeled image folders, extracts hand landmarks
    from each image, and saves them as .npz files.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Clearing old data from '{output_dir}'...")
    for f in os.listdir(output_dir):
        if f.endswith('.npz'):
            os.remove(os.path.join(output_dir, f))

    with mp_hands.Hands(
        static_image_mode=True, # Use True for images
        max_num_hands=2,
        min_detection_confidence=0.5) as hands:

        for label in os.listdir(source_dir):
            label_dir = os.path.join(source_dir, label)
            if not os.path.isdir(label_dir):
                continue

            print(f"\nProcessing label: {label}")
            image_files = [f for f in os.listdir(label_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            for image_name in image_files:
                image_path = os.path.join(label_dir, image_name)
                image = cv2.imread(image_path)
                if image is None:
                    print(f"  - Warning: Could not read image {image_name}")
                    continue

                # Process the image
                results = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

                if not results.multi_hand_landmarks:
                    print(f"  - Warning: No hands detected in {image_name}")
                    continue

                # Extract landmarks
                frame_landmarks = np.zeros(NUM_FEATURES, dtype=np.float32)
                for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    normalized_landmarks = normalize_landmarks(hand_landmarks)
                    handedness = results.multi_handedness[hand_idx].classification[0].label
                    
                    if handedness == 'Left':
                        frame_landmarks[:NUM_FEATURES//2] = normalized_landmarks
                    elif handedness == 'Right':
                        frame_landmarks[NUM_FEATURES//2:] = normalized_landmarks
                
                # Save the single frame of landmarks as a sequence of length 1
                sequence_array = np.array([frame_landmarks]) # Shape: (1, 126)
                
                # Save the data
                file_id = os.path.splitext(image_name)[0]
                output_path = os.path.join(output_dir, f"{label}_{file_id}.npz")
                np.savez_compressed(output_path, data=sequence_array, label=label)

    print("\nImage dataset processing complete.")

if __name__ == '__main__':
    process_image_dataset(SOURCE_IMAGE_DIR, LANDMARK_OUTPUT_DIR)